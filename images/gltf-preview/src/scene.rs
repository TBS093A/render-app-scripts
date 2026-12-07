//! glTF loading: flattens the default scene into world-space triangle meshes
//! with one material each, plus RGBA8 textures and the scene bounds.

use std::path::Path;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub material: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub color: [f32; 4],
    pub texture: Option<usize>,
    /// The texture's sampler asks for nearest-neighbour magnification (pixel art).
    pub nearest: bool,
    /// Fragments with alpha below this are discarded; negative = never.
    pub alpha_cutoff: f32,
}

impl Default for Material {
    fn default() -> Self {
        Material {
            color: [0.8, 0.8, 0.8, 1.0],
            texture: None,
            nearest: false,
            alpha_cutoff: -1.0,
        }
    }
}

pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: Vec3,
    pub max: Vec3,
}

impl Bounds {
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    /// Radius of the bounding sphere around `center`.
    pub fn radius(&self) -> f32 {
        ((self.max - self.min).length() * 0.5).max(1e-4)
    }
}

pub struct Scene {
    pub meshes: Vec<Mesh>,
    /// The last entry is the default material used by primitives without one.
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub bounds: Bounds,
}

impl Scene {
    pub fn load(path: &Path) -> Result<Scene, String> {
        let (doc, buffers, images) =
            gltf::import(path).map_err(|e| format!("cannot load {}: {e}", path.display()))?;

        let textures = images.iter().map(to_rgba).collect();
        let mut materials: Vec<Material> = doc.materials().map(material).collect();
        let fallback = materials.len();
        materials.push(Material::default());

        let mut meshes = Vec::new();
        let scene = doc
            .default_scene()
            .or_else(|| doc.scenes().next())
            .ok_or("no scene in file")?;
        for node in scene.nodes() {
            collect(&node, Mat4::IDENTITY, &buffers, fallback, &mut meshes);
        }
        let bounds = bounds(&meshes).ok_or("scene has no triangles")?;
        Ok(Scene {
            meshes,
            materials,
            textures,
            bounds,
        })
    }
}

fn material(m: gltf::Material) -> Material {
    let pbr = m.pbr_metallic_roughness();
    let alpha_cutoff = match m.alpha_mode() {
        gltf::material::AlphaMode::Mask => m.alpha_cutoff().unwrap_or(0.5),
        // Blended surfaces are drawn opaque, but fully clear texels are cut.
        gltf::material::AlphaMode::Blend => 0.01,
        gltf::material::AlphaMode::Opaque => -1.0,
    };
    let texture = pbr.base_color_texture().map(|t| t.texture());
    Material {
        color: pbr.base_color_factor(),
        texture: texture.as_ref().map(|t| t.source().index()),
        nearest: texture.and_then(|t| t.sampler().mag_filter())
            == Some(gltf::texture::MagFilter::Nearest),
        alpha_cutoff,
    }
}

fn collect(
    node: &gltf::Node,
    parent: Mat4,
    buffers: &[gltf::buffer::Data],
    fallback: usize,
    out: &mut Vec<Mesh>,
) {
    let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
    if let Some(mesh) = node.mesh() {
        for primitive in mesh.primitives() {
            if let Some(m) = primitive_mesh(&primitive, world, buffers, fallback) {
                out.push(m);
            }
        }
    }
    for child in node.children() {
        collect(&child, world, buffers, fallback, out);
    }
}

fn primitive_mesh(
    primitive: &gltf::Primitive,
    world: Mat4,
    buffers: &[gltf::buffer::Data],
    fallback: usize,
) -> Option<Mesh> {
    if primitive.mode() != gltf::mesh::Mode::Triangles {
        return None;
    }
    let reader = primitive.reader(|b| buffers.get(b.index()).map(|d| &d.0[..]));
    let positions: Vec<Vec3> = reader.read_positions()?.map(Vec3::from).collect();
    if positions.is_empty() {
        return None;
    }
    let indices: Vec<u32> = match reader.read_indices() {
        Some(i) => i.into_u32().collect(),
        None => (0..positions.len() as u32).collect(),
    };
    let indices: Vec<u32> = indices
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|t| t.iter().all(|&i| (i as usize) < positions.len()))
        .flatten()
        .copied()
        .collect();
    if indices.is_empty() {
        return None;
    }
    let normals: Vec<Vec3> = match reader.read_normals() {
        Some(n) => n.map(Vec3::from).collect(),
        None => smooth_normals(&positions, &indices),
    };
    let uvs: Vec<[f32; 2]> = match reader.read_tex_coords(0) {
        Some(t) => t.into_f32().collect(),
        None => vec![[0.0, 0.0]; positions.len()],
    };

    let normal_matrix = Mat3::from_mat4(world).inverse().transpose();
    let vertices = positions
        .iter()
        .enumerate()
        .map(|(i, p)| Vertex {
            position: world.transform_point3(*p).to_array(),
            normal: (normal_matrix * normals.get(i).copied().unwrap_or(Vec3::Y))
                .normalize_or_zero()
                .to_array(),
            uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
        })
        .collect();
    Some(Mesh {
        vertices,
        indices,
        material: primitive.material().index().unwrap_or(fallback),
    })
}

/// Area-weighted vertex normals for primitives that ship without them.
pub fn smooth_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for t in indices.as_chunks::<3>().0 {
        let [a, b, c] = [t[0] as usize, t[1] as usize, t[2] as usize];
        let n = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
        for i in [a, b, c] {
            normals[i] += n;
        }
    }
    normals.iter().map(|n| n.normalize_or(Vec3::Y)).collect()
}

fn bounds(meshes: &[Mesh]) -> Option<Bounds> {
    let mut points = meshes
        .iter()
        .flat_map(|m| m.vertices.iter().map(|v| Vec3::from(v.position)));
    let first = points.next()?;
    let (min, max) = points.fold((first, first), |(lo, hi), p| (lo.min(p), hi.max(p)));
    Some(Bounds { min, max })
}

fn to_rgba(image: &gltf::image::Data) -> Texture {
    use gltf::image::Format;
    let px = &image.pixels;
    let rgba: Option<Vec<u8>> = match image.format {
        Format::R8G8B8A8 => Some(px.clone()),
        Format::R8G8B8 => Some(
            px.as_chunks::<3>()
                .0
                .iter()
                .flat_map(|c| [c[0], c[1], c[2], 255])
                .collect(),
        ),
        Format::R8G8 => Some(
            px.as_chunks::<2>()
                .0
                .iter()
                .flat_map(|c| [c[0], c[0], c[0], c[1]])
                .collect(),
        ),
        Format::R8 => Some(px.iter().flat_map(|&v| [v, v, v, 255]).collect()),
        // 16-bit channels: keep the high byte of each little-endian sample.
        Format::R16G16B16A16 => Some(px.as_chunks::<2>().0.iter().map(|c| c[1]).collect()),
        Format::R16G16B16 => Some(
            px.as_chunks::<6>()
                .0
                .iter()
                .flat_map(|c| [c[1], c[3], c[5], 255])
                .collect(),
        ),
        _ => None,
    };
    match rgba {
        Some(rgba) if rgba.len() == (image.width * image.height * 4) as usize => Texture {
            width: image.width,
            height: image.height,
            rgba,
        },
        // Unsupported or malformed: a white texel keeps the material colour.
        _ => Texture {
            width: 1,
            height: 1,
            rgba: vec![255; 4],
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_normals_face_up_for_flat_quad() {
        let p = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::new(1.0, 0.0, -1.0),
            Vec3::new(0.0, 0.0, -1.0),
        ];
        let n = smooth_normals(&p, &[0, 1, 2, 0, 2, 3]);
        assert!(n.iter().all(|v| (*v - Vec3::Y).length() < 1e-5), "{n:?}");
    }

    fn fixture() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/scene.gltf")
    }

    #[test]
    fn loads_fixture_with_world_transforms_and_materials() {
        let scene = Scene::load(&fixture()).unwrap();
        assert_eq!(scene.meshes.len(), 3);
        assert_eq!(scene.textures.len(), 1);
        assert_eq!((scene.textures[0].width, scene.textures[0].height), (2, 2));
        // Three file materials plus the fallback.
        assert_eq!(scene.materials.len(), 4);
        assert_eq!(scene.materials[2].texture, Some(0));
        assert!(scene.materials[2].nearest && !scene.materials[0].nearest);
        // The cube node is lifted by 0.5, so it spans y 0..1; the ground is 4x4 at y 0.
        assert_eq!(scene.bounds.min, Vec3::new(-2.0, 0.0, -2.0));
        assert!(
            (scene.bounds.max.y - 1.1).abs() < 1e-5,
            "{:?}",
            scene.bounds
        );
        // The ground ships without normals or indices: generated ones point up.
        let ground = &scene.meshes[1];
        assert_eq!(ground.indices, (0..6).collect::<Vec<u32>>());
        assert!(
            ground
                .vertices
                .iter()
                .all(|v| (Vec3::from(v.normal) - Vec3::Y).length() < 1e-5)
        );
    }

    #[test]
    fn missing_file_is_an_error() {
        let err = Scene::load(Path::new("/nonexistent.glb")).err().unwrap();
        assert!(err.contains("cannot load"), "{err}");
    }

    #[test]
    fn bounds_cover_every_vertex() {
        let v = |x, y, z| Vertex {
            position: [x, y, z],
            normal: [0.0; 3],
            uv: [0.0; 2],
        };
        let meshes = vec![Mesh {
            vertices: vec![v(-1.0, 0.0, 2.0), v(3.0, -2.0, 0.0)],
            indices: vec![],
            material: 0,
        }];
        let b = bounds(&meshes).unwrap();
        assert_eq!(b.min, Vec3::new(-1.0, -2.0, 0.0));
        assert_eq!(b.max, Vec3::new(3.0, 0.0, 2.0));
        assert_eq!(b.center(), Vec3::new(1.0, -1.0, 1.0));
        assert!(bounds(&[]).is_none());
    }
}
