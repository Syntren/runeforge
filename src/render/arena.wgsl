struct CameraUniform {
    cam_pos: vec2<f32>,
    cam_size: vec2<f32>,
    world_size: vec2<f32>,
    time: f32,
    tod: f32,
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

@group(0) @binding(1)
var terrain_tex: texture_2d<f32>;

@group(0) @binding(2)
var terrain_sampler: sampler;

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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let world_xy = cam.cam_pos + (in.uv - vec2<f32>(0.5, 0.5)) * cam.cam_size;
    let w_uv = world_xy / cam.world_size;

    // Sky gradient based on time of day (0=Day, 1=Dusk, 2=Night)
    let y_t = clamp(w_uv.y, 0.0, 1.0);
    var sky_top = vec3<f32>(0.10, 0.14, 0.28);
    var sky_bot = vec3<f32>(0.24, 0.16, 0.24);
    if (cam.tod < 0.5) {
        sky_top = vec3<f32>(0.16, 0.36, 0.62);
        sky_bot = vec3<f32>(0.52, 0.68, 0.84);
    } else if (cam.tod > 1.5) {
        sky_top = vec3<f32>(0.02, 0.03, 0.08);
        sky_bot = vec3<f32>(0.06, 0.08, 0.16);
    }
    var col = mix(sky_top, sky_bot, y_t);

    if (w_uv.x >= 0.0 && w_uv.x <= 1.0 && w_uv.y >= 0.0 && w_uv.y <= 1.0) {
        let sample = textureSample(terrain_tex, terrain_sampler, w_uv);
        if (sample.a > 0.1) {
            // Subtle stone/material micro-grain
            let grain = fract(sin(dot(floor(world_xy * 0.25), vec2<f32>(12.9898, 78.233))) * 43758.5453);
            col = sample.rgb * (0.90 + 0.18 * grain);
        }
    } else {
        col = col * 0.35;
    }

    return vec4<f32>(col, 1.0);
}
