struct Light {
    pos_rad: vec4<f32>,   // xy = world pos, z = radius, w = intensity
    color_pad: vec4<f32>, // rgb = color, a = unused
};

struct CameraUniform {
    cam_pos: vec2<f32>,
    cam_size: vec2<f32>,
    world_size: vec2<f32>,
    time: f32,
    tod: f32,
    void_y: f32,
    light_count: u32,
    shake_x: f32,
    shake_y: f32,
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

@group(0) @binding(1)
var terrain_tex: texture_2d<f32>;

@group(0) @binding(2)
var terrain_sampler: sampler;

struct LightsUniform {
    items: array<Light, 48>,
};

@group(0) @binding(3)
var<uniform> lights: LightsUniform;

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

// 2D raymarched shadow factor through terrain_tex (12 steps for crisp shadows on Iris Xe)
fn shadow_factor(from_w: vec2<f32>, to_w: vec2<f32>) -> f32 {
    let steps = 12;
    var vis = 1.0;
    for (var s = 1; s < steps; s = s + 1) {
        let t = f32(s) / f32(steps);
        let p = mix(from_w, to_w, t);
        let uv = p / cam.world_size;
        if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
            let samp = textureSampleLevel(terrain_tex, terrain_sampler, uv, 0.0);
            if (samp.a > 0.5) {
                vis = vis * 0.25;
                if (vis < 0.08) {
                    return 0.08;
                }
            }
        }
    }
    return vis;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let cam_p = cam.cam_pos + vec2<f32>(cam.shake_x, cam.shake_y);
    let world_xy = cam_p + (in.uv - vec2<f32>(0.5, 0.5)) * cam.cam_size;
    let w_uv = world_xy / cam.world_size;

    let y_t = clamp(w_uv.y, 0.0, 1.0);
    var sky_top = vec3<f32>(0.08, 0.11, 0.22);
    var sky_bot = vec3<f32>(0.22, 0.13, 0.20);
    var ambient = 0.65;
    if (cam.tod < 0.5) {
        sky_top = vec3<f32>(0.15, 0.34, 0.58);
        sky_bot = vec3<f32>(0.48, 0.62, 0.78);
        ambient = 0.92;
    } else if (cam.tod > 1.5) {
        sky_top = vec3<f32>(0.015, 0.02, 0.055);
        sky_bot = vec3<f32>(0.04, 0.05, 0.11);
        ambient = 0.35;
    }

    // Subtle parallax arcane stars/grid in background
    var base_col = mix(sky_top, sky_bot, y_t);
    var is_solid = false;

    if (w_uv.x >= 0.0 && w_uv.x <= 1.0 && w_uv.y >= 0.0 && w_uv.y <= 1.0) {
        let samp = textureSample(terrain_tex, terrain_sampler, w_uv);
        if (samp.a > 0.1) {
            is_solid = true;
            let grain = fract(sin(dot(floor(world_xy * 0.25), vec2<f32>(12.9898, 78.233))) * 43758.5453);
            base_col = samp.rgb * (0.86 + 0.22 * grain);
        }
    } else {
        base_col = base_col * 0.3;
    }

    // Dynamic 2D shadowed lighting
    var light_accum = vec3<f32>(ambient, ambient, ambient);
    let max_l = min(cam.light_count, 48u);
    for (var i = 0u; i < max_l; i = i + 1u) {
        let l = lights.items[i];
        let diff = world_xy - l.pos_rad.xy;
        let dist = length(diff);
        let rad = l.pos_rad.z;
        if (dist < rad) {
            let att = pow(1.0 - dist / rad, 1.8) * l.pos_rad.w;
            let sh = shadow_factor(l.pos_rad.xy, world_xy);
            let boost = select(0.55, 1.35, is_solid);
            light_accum = light_accum + l.color_pad.rgb * (att * sh * boost);
        }
    }

    var col = base_col * light_accum;

    // Sudden Death rising arcane void wave
    if (world_xy.y > cam.void_y) {
        let depth = clamp((world_xy.y - cam.void_y) / 140.0, 0.0, 1.0);
        let wave = 0.5 + 0.5 * sin(world_xy.x * 0.04 + cam.time * 5.0);
        let void_col = mix(vec3<f32>(0.45, 0.06, 0.85), vec3<f32>(1.1, 0.2, 0.55), wave);
        col = mix(col, void_col, depth * 0.85);
    }

    return vec4<f32>(col, 1.0);
}
