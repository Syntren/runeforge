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
    biome_id: u32,
    weather_id: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

struct SplatIn {
    @location(0) pos: vec2<f32>,
    @location(1) radius: f32,
    @location(2) kind: u32,
    @location(3) speed: f32,
    @location(4) weight: f32,
};

struct SplatVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) kind: u32,
    @location(2) speed: f32,
    @location(3) weight: f32,
};

struct SplatOut {
    @location(0) a: vec4<f32>, // [Water, Acid, Lava, Oil]
    @location(1) b: vec4<f32>, // [Smoke, Steam, FireGlow, VelocityFoam]
};

@vertex
fn vs_splat(@builtin(vertex_index) vid: u32, inst: SplatIn) -> SplatVsOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0)
    );
    let q = quad[vid];
    let world_p = inst.pos + q * inst.radius;
    let cam_p = cam.cam_pos + vec2<f32>(cam.shake_x, cam.shake_y);
    let ndc_xy = (world_p - cam_p) / (cam.cam_size * 0.5);
    var out: SplatVsOut;
    out.clip_pos = vec4<f32>(ndc_xy.x, -ndc_xy.y, 0.0, 1.0);
    out.uv = q;
    out.kind = inst.kind;
    out.speed = inst.speed;
    out.weight = inst.weight;
    return out;
}

@fragment
fn fs_splat(in: SplatVsOut) -> SplatOut {
    let r2 = dot(in.uv, in.uv);
    if (r2 >= 1.0) {
        discard;
    }
    let g = exp(-r2 * 3.15) * smoothstep(1.0, 0.72, r2) * in.weight;
    var out: SplatOut;
    out.a = vec4<f32>(0.0);
    out.b = vec4<f32>(0.0);
    if (in.kind == 0u) {
        out.a.x = g;
        out.b.w = g * in.speed;
    } else if (in.kind == 1u) {
        out.a.y = g;
    } else if (in.kind == 2u) {
        out.a.z = g;
    } else if (in.kind == 3u) {
        out.a.w = g;
    } else if (in.kind == 4u) {
        out.b.x = g;
    } else if (in.kind == 5u) {
        out.b.y = g;
    } else {
        out.b.z = g;
    }
    return out;
}

@group(0) @binding(1)
var bg_scene_tex: texture_2d<f32>;

@group(0) @binding(2)
var fluid_tex_a: texture_2d<f32>;

@group(0) @binding(3)
var fluid_tex_b: texture_2d<f32>;

@group(0) @binding(4)
var terrain_tex: texture_2d<f32>;

@group(0) @binding(5)
var lin_sampler: sampler;

@group(0) @binding(6)
var near_sampler: sampler;

struct ResolveVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_resolve(@builtin(vertex_index) vid: u32) -> ResolveVsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>( 3.0,  1.0),
        vec2<f32>(-1.0,  1.0)
    );
    let p = positions[vid];
    var out: ResolveVsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    return fract(dot(q, q + 45.32));
}

fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2(p: vec2<f32>) -> f32 {
    return vnoise(p) * 0.65 + vnoise(p * 2.07 + vec2<f32>(13.1, 7.7)) * 0.35;
}

@fragment
fn fs_resolve(in: ResolveVsOut) -> @location(0) vec4<f32> {
    let uv = in.uv;
    var col = textureSample(bg_scene_tex, lin_sampler, uv).rgb;

    let cam_p = cam.cam_pos + vec2<f32>(cam.shake_x, cam.shake_y);
    let world_pos = cam_p + (uv - vec2<f32>(0.5, 0.5)) * cam.cam_size;
    let world_uv = world_pos / cam.world_size;
    let in_world = world_uv.x >= 0.0 && world_uv.x <= 1.0 && world_uv.y >= 0.0 && world_uv.y <= 1.0;
    let tc = textureSample(terrain_tex, near_sampler, clamp(world_uv, vec2<f32>(0.0), vec2<f32>(1.0)));
    let deep_solid = in_world && tc.a > 0.005 && tc.b < 0.002;

    let dims = vec2<f32>(textureDimensions(fluid_tex_a));
    let dx_uv = vec2<f32>(1.5 / max(dims.x, 1.0), 0.0);
    let dy_uv = vec2<f32>(0.0, 1.5 / max(dims.y, 1.0));

    var d = textureSample(fluid_tex_a, lin_sampler, uv);
    let d_l = textureSample(fluid_tex_a, lin_sampler, uv - dx_uv);
    let d_r = textureSample(fluid_tex_a, lin_sampler, uv + dx_uv);
    let d_u = textureSample(fluid_tex_a, lin_sampler, uv - dy_uv);
    let d_d = textureSample(fluid_tex_a, lin_sampler, uv + dy_uv);
    let b_c = textureSample(fluid_tex_b, lin_sampler, uv);

    // Subtle fire glow aura even around terrain edges
    if (b_c.z > 0.01) {
        col = col + vec3<f32>(0.78, 0.28, 0.04) * min(b_c.z, 1.8) * 0.42;
    }

    if (deep_solid) {
        d = vec4<f32>(0.0);
    }

    // Dominant liquid channel iso-surface resolve (threshold ~0.42, AA 0.36..0.50)
    let max_d = max(max(d.x, d.y), max(d.z, d.w));
    if (max_d > 0.36) {
        var ch = 0u;
        var d_val = d.x;
        var gx = d_l.x - d_r.x;
        var gy = d_u.x - d_d.x;

        if (d.y > d_val) {
            ch = 1u;
            d_val = d.y;
            gx = d_l.y - d_r.y;
            gy = d_u.y - d_d.y;
        }
        if (d.w > d_val) {
            ch = 3u;
            d_val = d.w;
            gx = d_l.w - d_r.w;
            gy = d_u.w - d_d.w;
        }
        if (d.z > d_val * 0.90) {
            ch = 2u;
            d_val = d.z;
            gx = d_l.z - d_r.z;
            gy = d_u.z - d_d.z;
        }

        let alpha = smoothstep(0.36, 0.50, d_val);
        let n2 = vec2<f32>(gx, gy);
        let n3 = normalize(vec3<f32>(n2 * 3.0, 0.36));
        let light_h = normalize(vec3<f32>(-0.32, -0.88, 0.42));
        let spec = pow(max(dot(n3, light_h), 0.0), 34.0);
        let rim = smoothstep(0.36, 0.47, d_val) * (1.0 - smoothstep(0.49, 0.76, d_val));
        let top_face = clamp(-n3.y * 1.35 + 0.25, 0.0, 1.0);

        if (ch == 0u) {
            // Water: translucent deep turquoise-blue + refraction + glossy meniscus + white crest/velocity foam
            let refr_uv = clamp(uv + n2 * 0.018 * alpha, vec2<f32>(0.001), vec2<f32>(0.999));
            let refr_bg = textureSample(bg_scene_tex, lin_sampler, refr_uv).rgb;
            let depth_t = clamp((d_val - 0.36) * 0.78, 0.0, 1.0);
            let deep_col = mix(vec3<f32>(0.08, 0.60, 0.88), vec3<f32>(0.03, 0.28, 0.58), depth_t);
            let bg_tinted = refr_bg * mix(vec3<f32>(0.74, 0.94, 1.0), vec3<f32>(0.34, 0.65, 0.84), depth_t);
            var wcol = mix(bg_tinted, deep_col, 0.34 + 0.34 * depth_t);
            wcol = wcol + vec3<f32>(0.72, 0.95, 1.0) * (rim * top_face * 0.88 + spec * 1.15);

            let ripple = 0.55 + 0.45 * sin(world_pos.x * 0.13 + cam.time * 5.2) * cos(world_pos.y * 0.11 - cam.time * 3.8);
            let crest = clamp(max(-n3.y, 0.0) * 0.52 * (1.0 - smoothstep(0.44, 0.84, d_val)) + b_c.w * 0.82 * ripple, 0.0, 1.0);
            wcol = mix(wcol, vec3<f32>(0.92, 0.98, 1.0), crest * 0.78);
            col = mix(col, wcol, alpha);
        } else if (ch == 1u) {
            // Acid: toxic emerald body + bright lime contour + animated internal bubbles
            let refr_uv = clamp(uv + n2 * 0.010 * alpha, vec2<f32>(0.001), vec2<f32>(0.999));
            let refr_bg = textureSample(bg_scene_tex, lin_sampler, refr_uv).rgb;
            let depth_t = clamp((d_val - 0.36) * 0.85, 0.0, 1.0);
            var acol = mix(refr_bg * vec3<f32>(0.38, 0.88, 0.24), vec3<f32>(0.07, 0.48, 0.11), 0.58 + 0.28 * depth_t);
            let bp = world_pos * 0.085 + vec2<f32>(sin(world_pos.y * 0.04 + cam.time * 2.0) * 0.35, cam.time * 2.4);
            let cell_f = fract(bp) - vec2<f32>(0.5, 0.5);
            let cell_h = hash21(floor(bp));
            let bub = smoothstep(0.24, 0.08, length(cell_f)) * step(0.62, cell_h) * smoothstep(0.44, 0.65, d_val);
            acol = acol + vec3<f32>(0.48, 1.05, 0.24) * (bub * 0.85 + rim * 0.95 + spec * 0.45);
            col = mix(col, acol, alpha * 0.95);
        } else if (ch == 2u) {
            // Lava: dark basalt crust on outer contour + blinding orange-white HDR (> 1.6) incandescent core
            let heat_t = smoothstep(0.42, 0.98, d_val);
            let crack_n = abs(sin(world_pos.x * 0.14 + sin(world_pos.y * 0.11 + cam.time * 0.8)));
            let crust_crack = smoothstep(0.25, 0.03, crack_n) * (1.0 - heat_t);
            let crust_col = mix(vec3<f32>(0.09, 0.05, 0.06), vec3<f32>(1.65, 0.42, 0.06), crust_crack);
            let core_col = mix(vec3<f32>(1.85, 0.58, 0.08), vec3<f32>(2.45, 1.78, 0.68), smoothstep(0.65, 1.38, d_val));
            let lcol = mix(crust_col, core_col, heat_t) + vec3<f32>(0.85, 0.32, 0.05) * (rim * 0.55);
            col = mix(col, lcol, alpha);
        } else {
            // Oil: dense glossy pitch-black tar + subtle violet-petrol iridescent top rim
            let irid = mix(
                vec3<f32>(0.44, 0.18, 0.68),
                vec3<f32>(0.16, 0.50, 0.62),
                0.5 + 0.5 * sin(n3.x * 4.5 + world_pos.x * 0.05 + cam.time * 1.4)
            );
            let ocol = vec3<f32>(0.025, 0.022, 0.032) + irid * (rim * top_face * 0.72 + spec * 0.95);
            col = mix(col, ocol, alpha * 0.96);
        }
    }

    // Soft rising Steam vapor
    if (b_c.y > 0.02) {
        let steam_n = 0.75 + 0.35 * fbm2(world_pos * 0.032 + vec2<f32>(cam.time * 0.3, cam.time * 1.1));
        let st_a = clamp(b_c.y * 0.34 * steam_n, 0.0, 0.52);
        col = mix(col, vec3<f32>(0.80, 0.87, 0.94), st_a);
    }

    // Multi-layered volumetric Smoke cloud (no hard threshold, obscures arena behind it!)
    if (b_c.x > 0.015) {
        let p1 = world_pos * 0.024 + vec2<f32>(cam.time * 0.35, cam.time * 0.55);
        let p2 = world_pos * 0.052 - vec2<f32>(cam.time * 0.28, -cam.time * 0.40);
        let n1 = fbm2(p1);
        let n2_s = fbm2(p2);
        let smoke_d = b_c.x * (0.58 + 0.62 * n1);
        let smoke_a = smoothstep(0.05, 1.15, smoke_d) * 0.94;
        let smoke_col = mix(vec3<f32>(0.07, 0.08, 0.11), vec3<f32>(0.24, 0.26, 0.32), n2_s * 0.85);
        col = mix(col, smoke_col, smoke_a);
    }

    return vec4<f32>(col, 1.0);
}
