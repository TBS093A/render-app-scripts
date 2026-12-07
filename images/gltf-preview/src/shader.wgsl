struct Frame {
    view_proj: mat4x4<f32>,
    // Direction towards the key light, world space.
    key: vec4<f32>,
    // Direction towards the fill light, world space.
    fill: vec4<f32>,
    // Camera position, world space.
    eye: vec4<f32>,
};

struct Material {
    color: vec4<f32>,
    // x: alpha cutoff (negative disables it).
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> material: Material;
@group(1) @binding(1) var base_tex: texture_2d<f32>;
@group(1) @binding(2) var base_sampler: sampler;

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) world: vec3<f32>,
};

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
) -> VertexOut {
    var out: VertexOut;
    out.clip = frame.view_proj * vec4<f32>(position, 1.0);
    out.normal = normal;
    out.uv = uv;
    out.world = position;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let base = material.color * textureSample(base_tex, base_sampler, in.uv);
    if (base.a < material.params.x) {
        discard;
    }
    // Shade the side facing the camera: surfaces are drawn double-sided and files in the wild
    // do not always keep the counter-clockwise winding glTF asks for.
    var n = normalize(in.normal);
    if (dot(n, frame.eye.xyz - in.world) < 0.0) {
        n = -n;
    }
    // Studio lighting: hemispheric ambient, a warm key and a cool fill.
    let sky = mix(0.18, 0.32, n.y * 0.5 + 0.5);
    let key = max(dot(n, frame.key.xyz), 0.0) * vec3<f32>(0.78, 0.76, 0.72);
    let fill = max(dot(n, frame.fill.xyz), 0.0) * vec3<f32>(0.22, 0.24, 0.28);
    let light = vec3<f32>(sky) + key + fill;
    return vec4<f32>(base.rgb * light, 1.0);
}
