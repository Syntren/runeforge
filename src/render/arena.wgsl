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

fn hash21(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

// Smooth soft-penumbra 2D raymarched shadow (starts at t=0.08 to eliminate hard wall cutoffs)
fn shadow_factor(from_w: vec2<f32>, to_w: vec2<f32>) -> f32 {
    let steps = 10;
    var vis = 1.0;
    for (var s = 1; s < steps; s = s + 1) {
        let t = 0.08 + (f32(s) / f32(steps)) * 0.84;
        let p = mix(from_w, to_w, t);
        let uv = p / cam.world_size;
        if (uv.x >= 0.001 && uv.x <= 0.999 && uv.y >= 0.001 && uv.y <= 0.999) {
            let samp = textureSampleLevel(terrain_tex, terrain_sampler, uv, 0.0);
            if (samp.a > 0.5) {
                vis = vis * 0.62;
            }
        }
    }
    return max(vis, 0.22);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let cam_p = cam.cam_pos + vec2<f32>(cam.shake_x, cam.shake_y);
    let world_xy = cam_p + (in.uv - vec2<f32>(0.5, 0.5)) * cam.cam_size;
    let w_uv = world_xy / cam.world_size;

    // 1. Multi-layer parallax sky, stars, clouds & distant mountain/spire silhouettes
    let y_t = clamp(w_uv.y, 0.0, 1.0);
    var sky_top = vec3<f32>(0.07, 0.10, 0.22);
    var sky_bot = vec3<f32>(0.24, 0.14, 0.24);
    var mtn_far = vec3<f32>(0.11, 0.11, 0.21);
    var mtn_near = vec3<f32>(0.08, 0.08, 0.16);
    var ambient = 0.72;
    if (cam.tod < 0.5) {
        sky_top = vec3<f32>(0.16, 0.38, 0.68);
        sky_bot = vec3<f32>(0.55, 0.72, 0.88);
        mtn_far = vec3<f32>(0.32, 0.44, 0.58);
        mtn_near = vec3<f32>(0.22, 0.30, 0.42);
        ambient = 0.95;
    } else if (cam.tod > 1.5) {
        sky_top = vec3<f32>(0.015, 0.022, 0.06);
        sky_bot = vec3<f32>(0.045, 0.055, 0.12);
        mtn_far = vec3<f32>(0.03, 0.04, 0.09);
        mtn_near = vec3<f32>(0.02, 0.025, 0.06);
        ambient = 0.42;
    }

    var base_col = mix(sky_top, sky_bot, y_t);

    // Crisp 1-2px circular twinkling star dots in Dusk/Night
    if (cam.tod > 0.5 && y_t < 0.68) {
        let star_grid = world_xy * 0.045;
        let star_cell = floor(star_grid);
        let star_f = fract(star_grid);
        let h = hash21(star_cell);
        if (h > 0.92) {
            let jx = 0.2 + 0.6 * hash21(star_cell + vec2<f32>(17.3, 41.7));
            let jy = 0.2 + 0.6 * hash21(star_cell + vec2<f32>(93.1, 11.9));
            let d = length(star_f - vec2<f32>(jx, jy));
            let star_r = mix(0.045, 0.085, hash21(star_cell + vec2<f32>(5.2, 7.8)));
            let dot_mask = smoothstep(star_r, star_r * 0.2, d);
            let tw = 0.55 + 0.45 * sin(cam.time * (2.0 + h * 3.0) + h * 90.0);
            let night_fade = select(0.55, 1.0, cam.tod > 1.5);
            base_col = base_col + vec3<f32>(0.85, 0.90, 1.0) * (dot_mask * tw * night_fade * (1.0 - y_t));
        }
    }

    // Distant parallax mountain & arcane spire silhouettes
    let px_far = world_xy.x * 0.0022;
    let ridge_far = 0.56 + 0.09 * sin(px_far) + 0.05 * cos(px_far * 2.7 + 1.1);
    if (y_t > ridge_far) {
        base_col = mix(base_col, mtn_far, 0.72);
    }
    let px_near = world_xy.x * 0.0045 + 2.0;
    let ridge_near = 0.68 + 0.06 * sin(px_near) + 0.03 * sin(px_near * 3.3);
    if (y_t > ridge_near) {
        base_col = mix(base_col, mtn_near, 0.80);
    }

    // 2. Destructible terrain with procedural brick masonry & top surface crust
    var is_solid = false;
    if (w_uv.x >= 0.0 && w_uv.x <= 1.0 && w_uv.y >= 0.0 && w_uv.y <= 1.0) {
        let samp = textureSample(terrain_tex, terrain_sampler, w_uv);
        if (samp.a > 0.1) {
            is_solid = true;
            let brick_y = floor(world_xy.y / 12.0);
            let brick_x = floor((world_xy.x + (brick_y % 2.0) * 14.0) / 28.0);
            let edge_y = fract(world_xy.y / 12.0);
            let edge_x = fract((world_xy.x + (brick_y % 2.0) * 14.0) / 28.0);
            let mortar = select(1.0, 0.80, edge_y < 0.10 || edge_x < 0.06);
            let grain = hash21(vec2<f32>(brick_x, brick_y)) * 0.16 + hash21(floor(world_xy * 0.25)) * 0.10;
            base_col = samp.rgb * (0.84 + grain) * mortar;

            // Top surface crust highlight (grass/frost/stone bevel when air is directly above)
            let above_uv = w_uv - vec2<f32>(0.0, 4.0 / cam.world_size.y);
            if (above_uv.y >= 0.0) {
                let samp_above = textureSampleLevel(terrain_tex, terrain_sampler, above_uv, 0.0);
                if (samp_above.a < 0.1) {
                    base_col = mix(base_col, base_col * 1.38 + vec3<f32>(0.06, 0.10, 0.08), 0.72);
                }
            }
        }
    } else {
        base_col = vec3<f32>(0.03, 0.035, 0.06);
    }

    // 3. Smooth 2D dynamic shadowed lighting
    var light_accum = vec3<f32>(ambient, ambient, ambient);
    let max_l = min(cam.light_count, 48u);
    for (var i = 0u; i < max_l; i = i + 1u) {
        let l = lights.items[i];
        let diff = world_xy - l.pos_rad.xy;
        let dist = length(diff);
        let rad = l.pos_rad.z;
        if (dist < rad) {
            let falloff = smoothstep(rad, 0.0, dist);
            let att = falloff * falloff * l.pos_rad.w;
            let sh = shadow_factor(l.pos_rad.xy, world_xy);
            let boost = select(0.50, 1.15, is_solid);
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
