struct CompositeUniform {
    wells: array<vec4<f32>, 8>, // xy = screen UV, z = radius UV, w = strength
    well_count: u32,
    bloom_intensity: f32,
    time: f32,
    _pad: f32,
};

@group(0) @binding(0)
var<uniform> comp: CompositeUniform;

@group(0) @binding(1)
var scene_tex: texture_2d<f32>;

@group(0) @binding(2)
var bloom_tex: texture_2d<f32>;

@group(0) @binding(3)
var lin_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    let p = positions[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var uv = in.uv;

    // Gravitational lensing distortion around active GravityWells
    let wc = min(comp.well_count, 8u);
    for (var i = 0u; i < wc; i = i + 1u) {
        let w = comp.wells[i];
        let diff = uv - w.xy;
        let dist = length(diff);
        if (dist < w.z && dist > 0.002) {
            let pull = pow(1.0 - dist / w.z, 2.0) * w.w * 0.04;
            let swirl = vec2<f32>(-diff.y, diff.x) * pull * 0.45;
            uv = uv - normalize(diff) * pull + swirl;
        }
    }

    uv = clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999));
    let scene = textureSample(scene_tex, lin_sampler, uv).rgb;
    let bloom = textureSample(bloom_tex, lin_sampler, uv).rgb;
    let hdr = scene + bloom * comp.bloom_intensity;
    let mapped = aces_tonemap(hdr);
    return vec4<f32>(mapped, 1.0);
}
