//! Headless wgpu renderer: draws a `Scene` into an offscreen MSAA target and
//! reads the resolved image back to the CPU.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::util::DeviceExt;

use crate::args::Background;
use crate::camera::Camera;
use crate::scene::{Scene, Vertex};

const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniform {
    view_proj: [[f32; 4]; 4],
    key: [f32; 4],
    fill: [f32; 4],
    eye: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialUniform {
    color: [f32; 4],
    params: [f32; 4],
}

struct Draw {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    count: u32,
    material: usize,
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    frame: wgpu::Buffer,
    frame_group: wgpu::BindGroup,
    materials: Vec<wgpu::BindGroup>,
    draws: Vec<Draw>,
    msaa: Option<wgpu::TextureView>,
    resolved: wgpu::Texture,
    depth: wgpu::TextureView,
    readback: wgpu::Buffer,
    width: u32,
    height: u32,
    padded_row: u32,
    background: Background,
    pub adapter: String,
}

pub struct Image {
    pub width: u32,
    pub height: u32,
    /// Straight (non-premultiplied) sRGB RGBA8.
    pub rgba: Vec<u8>,
}

impl Renderer {
    pub fn new(
        scene: &Scene,
        width: u32,
        height: u32,
        background: Background,
    ) -> Result<Renderer, String> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = [false, true]
            .into_iter()
            .find_map(|fallback| {
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: fallback,
                    compatible_surface: None,
                    ..Default::default()
                }))
                .ok()
            })
            .ok_or("no GPU adapter (install a Vulkan driver, e.g. mesa lavapipe)")?;
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type);

        let limits = adapter.limits();
        let max = limits.max_texture_dimension_2d;
        if width > max || height > max {
            return Err(format!(
                "{width}x{height} exceeds the adapter limit of {max}px"
            ));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gltf-preview"),
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(|e| format!("cannot open device: {e}"))?;

        let samples = if adapter
            .get_texture_format_features(COLOR)
            .flags
            .sample_count_supported(4)
            && adapter
                .get_texture_format_features(DEPTH)
                .flags
                .sample_count_supported(4)
        {
            4
        } else {
            1
        };

        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pipeline"),
            bind_group_layouts: &[Some(&frame_layout), Some(&material_layout)],
            immediate_size: 0,
        });
        let attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attributes,
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size: size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame.as_entire_binding(),
            }],
        });

        let sampler = |mag_filter| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                mag_filter,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            })
        };
        let (linear, nearest) = (
            sampler(wgpu::FilterMode::Linear),
            sampler(wgpu::FilterMode::Nearest),
        );
        let white = upload_texture(&device, &queue, 1, 1, &[255; 4]);
        let textures: Vec<wgpu::TextureView> = scene
            .textures
            .iter()
            .map(|t| upload_texture(&device, &queue, t.width, t.height, &t.rgba))
            .collect();
        let materials = scene
            .materials
            .iter()
            .map(|m| {
                let uniform = MaterialUniform {
                    color: m.color,
                    params: [m.alpha_cutoff, 0.0, 0.0, 0.0],
                };
                let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("material"),
                    contents: bytemuck::bytes_of(&uniform),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let view = m.texture.and_then(|i| textures.get(i)).unwrap_or(&white);
                let sampler = if m.nearest { &nearest } else { &linear };
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("material"),
                    layout: &material_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                    ],
                })
            })
            .collect();

        let fallback = scene.materials.len() - 1;
        let draws = scene
            .meshes
            .iter()
            .map(|m| Draw {
                vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("vertices"),
                    contents: bytemuck::cast_slice(&m.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
                indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("indices"),
                    contents: bytemuck::cast_slice(&m.indices),
                    usage: wgpu::BufferUsages::INDEX,
                }),
                count: m.indices.len() as u32,
                material: if m.material < fallback {
                    m.material
                } else {
                    fallback
                },
            })
            .collect();

        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let target = |label, format, samples, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let resolved = target(
            "resolved",
            COLOR,
            1,
            attachment | wgpu::TextureUsages::COPY_SRC,
        );
        let msaa = (samples > 1)
            .then(|| target("msaa", COLOR, samples, attachment).create_view(&Default::default()));
        let depth = target("depth", DEPTH, samples, attachment).create_view(&Default::default());

        let padded_row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Ok(Renderer {
            device,
            queue,
            pipeline,
            frame,
            frame_group,
            materials,
            draws,
            msaa,
            resolved,
            depth,
            readback,
            width,
            height,
            padded_row,
            background,
            adapter: adapter_name,
        })
    }

    pub fn render(&self, camera: &Camera) -> Result<Image, String> {
        let forward = (camera.target - camera.eye).normalize();
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(forward);
        // Key light above and to the left of the camera, fill from the right.
        let key = (-forward + up * 0.8 - right * 0.6).normalize();
        let fill = (-forward * 0.5 + right - up * 0.2).normalize();
        let uniform = FrameUniform {
            view_proj: camera.view_proj.to_cols_array_2d(),
            key: key.extend(0.0).to_array(),
            fill: fill.extend(0.0).to_array(),
            eye: camera.eye.extend(1.0).to_array(),
        };
        self.queue
            .write_buffer(&self.frame, 0, bytemuck::bytes_of(&uniform));

        let resolved = self.resolved.create_view(&Default::default());
        let (view, resolve_target) = match &self.msaa {
            Some(msaa) => (msaa, Some(&resolved)),
            None => (&resolved, None),
        };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color(&self.background)),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.frame_group, &[]);
            for draw in &self.draws {
                pass.set_bind_group(1, &self.materials[draw.material], &[]);
                pass.set_vertex_buffer(0, draw.vertices.slice(..));
                pass.set_index_buffer(draw.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..draw.count, 0, 0..1);
            }
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.resolved,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);

        let (tx, rx) = std::sync::mpsc::channel();
        self.readback.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("device poll failed: {e}"))?;
        rx.recv()
            .map_err(|_| "readback callback dropped".to_string())?
            .map_err(|e| format!("readback failed: {e}"))?;

        let row = (self.width * 4) as usize;
        let mut rgba = Vec::with_capacity(row * self.height as usize);
        {
            let mapped = self
                .readback
                .get_mapped_range(..)
                .map_err(|e| format!("readback map: {e}"))?;
            for line in mapped.chunks_exact(self.padded_row as usize) {
                rgba.extend_from_slice(&line[..row]);
            }
        }
        self.readback.unmap();
        if self.background == Background::Transparent {
            unpremultiply(&mut rgba);
        }
        Ok(Image {
            width: self.width,
            height: self.height,
            rgba,
        })
    }
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> wgpu::TextureView {
    device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("base color"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: COLOR,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            rgba,
        )
        .create_view(&Default::default())
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// The render target is sRGB, so the clear colour is given in linear space.
fn clear_color(background: &Background) -> wgpu::Color {
    match background {
        Background::Transparent => wgpu::Color::TRANSPARENT,
        Background::Color([r, g, b]) => wgpu::Color {
            r: srgb_to_linear(*r) as f64,
            g: srgb_to_linear(*g) as f64,
            b: srgb_to_linear(*b) as f64,
            a: 1.0,
        },
    }
}

/// MSAA resolve against a transparent clear leaves edge pixels premultiplied
/// (in linear space); PNG expects straight alpha.
pub fn unpremultiply(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = px[3];
        if a == 0 || a == 255 {
            continue;
        }
        let alpha = a as f32 / 255.0;
        for c in &mut px[..3] {
            let linear = srgb_to_linear(*c as f32 / 255.0) / alpha;
            *c = (linear_to_srgb(linear.min(1.0)) * 255.0).round() as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs a Vulkan driver (lavapipe is enough); skipped when none exists, unless
    /// `REQUIRE_ADAPTER` is set (CI).
    #[test]
    fn renders_fixture_over_background() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/scene.gltf");
        let scene = Scene::load(&path).unwrap();
        let background = Background::Color([0.0, 0.0, 1.0]);
        let renderer = match Renderer::new(&scene, 160, 120, background) {
            Ok(r) => r,
            Err(e)
                if e.starts_with("no GPU adapter")
                    && std::env::var_os("REQUIRE_ADAPTER").is_none() =>
            {
                eprintln!("skipping: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let turntable = crate::camera::Turntable::new(&scene.bounds, 20.0, 35.0, 160.0 / 120.0);
        let image = renderer.render(&turntable.view(0, 4)).unwrap();
        assert_eq!(image.rgba.len(), 160 * 120 * 4);
        let px = |x: usize, y: usize| &image.rgba[(y * 160 + x) * 4..][..4];
        assert_eq!(px(0, 0), &[0, 0, 255, 255], "corner shows the background");
        let centre = px(80, 60);
        assert!(
            centre[0] > centre[2],
            "centre shows the red cube: {centre:?}"
        );

        let transparent = Renderer::new(&scene, 64, 64, Background::Transparent).unwrap();
        let image = transparent.render(&turntable.view(1, 4)).unwrap();
        assert_eq!(image.rgba[3], 0, "transparent corner");
        assert_eq!(image.rgba[(32 * 64 + 32) * 4 + 3], 255, "opaque model");
    }

    #[test]
    fn srgb_round_trip() {
        for v in [0.0, 0.002, 0.2, 0.5, 1.0] {
            assert!((linear_to_srgb(srgb_to_linear(v)) - v).abs() < 1e-5);
        }
    }

    #[test]
    fn unpremultiply_restores_edge_colour() {
        // Linear 0.5 red at half coverage is stored as sRGB(0.25).
        let half = (linear_to_srgb(0.25) * 255.0).round() as u8;
        let mut px = vec![half, 0, 0, 128, 10, 20, 30, 255, 1, 2, 3, 0];
        unpremultiply(&mut px);
        let expected = (linear_to_srgb(0.5) * 255.0).round() as i32;
        assert!((px[0] as i32 - expected).abs() <= 2, "{px:?}");
        assert_eq!(&px[4..], &[10, 20, 30, 255, 1, 2, 3, 0]);
    }
}
