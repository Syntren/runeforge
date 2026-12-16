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

struct Light {
    pos_rad: vec4<f32>,   // xy = world pos, z = radius, w = intensity
    color_pad: vec4<f32>, // rgb = color, a = unused
};

struct LightsUniform {
    items: array<Light, 48>,
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

@group(0) @binding(1)
var<uniform> lights: LightsUniform;

struct InstanceIn {
    @location(0) pos: vec2<f32>,
    @location(1) size: vec2<f32>,
    @location(2) color_a: vec4<f32>,
    @location(3) color_b: vec4<f32>,
    @location(4) rot: f32,
    @location(5) kind: u32,
    @location(6) aux: f32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color_a: vec4<f32>,
    @location(2) color_b: vec4<f32>,
    @location(3) @interpolate(flat) kind: u32,
    @location(4) aux: f32,
    @location(5) world_pos: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstanceIn) -> VsOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-0.5, -0.5),
        vec2<f32>( 0.5, -0.5),
        vec2<f32>( 0.5,  0.5),
        vec2<f32>(-0.5, -0.5),
        vec2<f32>( 0.5,  0.5),
        vec2<f32>(-0.5,  0.5)
    );
    let local = quad[vid] * inst.size;
    let c = cos(inst.rot);
    let s = sin(inst.rot);
    let rotated = vec2<f32>(local.x * c - local.y * s, local.x * s + local.y * c);
    let world_p = inst.pos + rotated;

    let cam_p = cam.cam_pos + vec2<f32>(cam.shake_x, cam.shake_y);
    let ndc_xy = (world_p - cam_p) / (cam.cam_size * 0.5);
    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_xy.x, -ndc_xy.y, 0.0, 1.0);
    out.uv = quad[vid] * 2.0; // -1..1
    out.color_a = inst.color_a;
    out.color_b = inst.color_b;
    out.kind = inst.kind;
    out.aux = inst.aux;
    out.world_pos = world_p;
    return out;
}

fn sample_magic_lights(wpos: vec2<f32>) -> vec3<f32> {
    var acc = vec3<f32>(0.0, 0.0, 0.0);
    let max_l = min(cam.light_count, 32u);
    for (var i = 0u; i < max_l; i = i + 1u) {
        let l = lights.items[i];
        let rad = l.pos_rad.z;
        let dist = length(wpos - l.pos_rad.xy);
        if (dist < rad) {
            let f = smoothstep(rad, 0.0, dist);
            acc = acc + l.color_pad.rgb * (f * f * l.pos_rad.w);
        }
    }
    return acc / (vec3<f32>(1.0, 1.0, 1.0) + acc * 0.65);
}

fn hex_dist(p_in: vec2<f32>) -> f32 {
    let p = abs(p_in);
    return max(dot(p, normalize(vec2<f32>(1.0, 1.73205))), p.x);
}

fn sd_seg(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
    return length(pa - ba * h);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r = length(in.uv);
    let ang = atan2(in.uv.y, in.uv.x);

    // kind 0: Soft glowing spark / ember / flash
    if (in.kind == 0u) {
        if (r > 1.0) { discard; }
        let core = pow(1.0 - r, 1.45);
        let col = mix(in.color_a.rgb, in.color_b.rgb, smoothstep(0.32, 0.92, core));
        let alpha = smoothstep(1.0, 0.20, r) * in.color_a.a;
        return vec4<f32>(col * (1.0 + core * in.aux), alpha);
    }

    // kind 1: Single-Hand Procedural Runic Mandala
    if (in.kind == 1u) {
        if (r > 1.0) { discard; }
        let a1 = ang + cam.time * 3.2;
        let ring1 = smoothstep(0.06, 0.0, abs(r - 0.86));
        let ring2 = smoothstep(0.05, 0.0, abs(r - 0.56));
        let runes = step(0.32, sin(a1 * 12.0)) * smoothstep(0.11, 0.0, abs(r - 0.71));
        let star = smoothstep(0.06, 0.0, abs(r - (0.36 + 0.14 * cos(a1 * 6.0))));
        let m = clamp(ring1 + ring2 + runes * 0.9 + star, 0.0, 1.0);
        if (m < 0.05) { discard; }
        return vec4<f32>(in.color_a.rgb * 1.9, m * in.color_a.a);
    }

    // kind 2: Dual Counter-Rotating Resonance Mandala (Single-Spell Elemental Fusion!)
    if (in.kind == 2u) {
        if (r > 1.0) { discard; }
        let a_cw = ang + cam.time * 4.5;
        let a_ccw = ang - cam.time * 5.2;
        let outer = smoothstep(0.055, 0.0, abs(r - 0.90)) + step(0.3, sin(a_cw * 16.0)) * smoothstep(0.09, 0.0, abs(r - 0.76));
        let inner = smoothstep(0.055, 0.0, abs(r - 0.52)) + smoothstep(0.06, 0.0, abs(r - (0.36 + 0.14 * cos(a_ccw * 8.0))));
        let core = pow(max(0.0, 1.0 - r * 2.4), 2.0);
        let grad = 0.5 + 0.5 * sin(ang * 2.0 + cam.time * 3.0);
        let col = mix(in.color_a.rgb, in.color_b.rgb, grad);
        let m = clamp(outer + inner + core, 0.0, 1.0);
        if (m < 0.05) { discard; }
        return vec4<f32>(col * 2.4, m * in.color_a.a);
    }

    // kind 3: Beam / Lightning / Staff / Cape Segment
    // aux in [1.10, 1.30) -> thin pulsing Beam telegraph aiming ray
    // aux >= 1.5 -> animated wavy/zigzag plasma beam or lightning arc!
    if (in.kind == 3u) {
        if (in.aux >= 1.10 && in.aux < 1.30) {
            let dash = 0.62 + 0.38 * sin(in.uv.x * 30.0 - cam.time * 34.0);
            let edge = 1.0 - abs(in.uv.y);
            if (edge <= 0.0) { discard; }
            let core = pow(edge, 2.6);
            let white_line = pow(edge, 7.0);
            let col = mix(in.color_a.rgb, vec3<f32>(1.0, 0.98, 0.92), white_line * 0.85);
            return vec4<f32>(col * 1.9, core * dash * in.color_a.a);
        }
        var y_off = in.uv.y;
        if (in.aux >= 2.2) {
            // Jagged lightning arc
            let zig = sin(in.uv.x * 22.0 + cam.time * 38.0) * 0.24 + sin(in.uv.x * 47.0 - cam.time * 55.0) * 0.14;
            y_off = in.uv.y + zig;
        } else if (in.aux >= 1.5) {
            // Undulating arcane plasma beam
            let wave = sin(in.uv.x * 12.0 - cam.time * 24.0) * 0.14;
            y_off = in.uv.y + wave;
        }
        let edge = 1.0 - abs(y_off);
        if (edge <= 0.0) { discard; }
        let core = pow(edge, 1.9);
        let white_core = pow(edge, 5.0);
        var col = mix(in.color_a.rgb, in.color_b.rgb, core * 0.65) + vec3<f32>(0.85, 0.92, 1.0) * (white_core * step(1.4, in.aux));
        if (in.aux < 0.01 && cam.light_count > 0u) {
            let dyn_l = sample_magic_lights(in.world_pos);
            col = col + col * dyn_l * 0.34 + dyn_l * 0.12;
        }
        return vec4<f32>(col * (1.0 + in.aux * 0.85), core * in.color_a.a);
    }

    // kind 4: Subtle Semi-Transparent Zone / Expanding Ring
    if (in.kind == 4u) {
        if (r > 1.0) { discard; }
        let thickness = max(0.05, in.aux);
        let ring = smoothstep(thickness, 0.0, abs(r - 0.88));
        let pulse = 0.5 + 0.5 * sin(r * 10.0 - cam.time * 4.5);
        let fill = (1.0 - r) * (0.09 + 0.06 * pulse);
        let a = clamp(ring * 0.88 + fill, 0.0, 1.0) * in.color_a.a;
        return vec4<f32>(in.color_a.rgb * (1.0 + ring * 0.95), a);
    }

    // kind 5: Rounded Bar (HP / Mana / Shield)
    if (in.kind == 5u) {
        let q = abs(in.uv) - vec2<f32>(0.90, 0.72);
        let d = length(max(q, vec2<f32>(0.0, 0.0))) - 0.10;
        if (d > 0.05) { discard; }
        let sheen = 0.90 + 0.18 * (1.0 - in.uv.y);
        return vec4<f32>(in.color_a.rgb * sheen, in.color_a.a);
    }

    // kind 6: Detailed Animated Hooded Mage Silhouette + Robe Trim + Directional Eyes
    // in.aux = facing * (1 + sensei_tier): abs(aux) <= 1.5 normal mage, > 1.5 Sensei (tier = abs(aux) - 1.0)
    // in.color_b.a = eye look_y (-1..1), in.color_a.a = opacity (for Warp afterimage!)
    if (in.kind == 6u) {
        let x = in.uv.x;
        let y = in.uv.y;
        let facing = select(-1.0, 1.0, in.aux >= 0.0);
        let sensei_tier_f = max(abs(in.aux) - 1.0, 0.0);
        let is_sensei = sensei_tier_f > 0.5;
        let look_y = clamp(in.color_b.a, -0.6, 0.6);

        // Pointed arcane hood + draped shoulders + flowing lower robe
        let hood_tip = vec2<f32>(-facing * 0.14, -0.88);
        let head_d = length(vec2<f32>(x * 1.12, (y + 0.44) * 1.16));
        let hood_back = length(vec2<f32>((x - hood_tip.x) * 1.45, (y - hood_tip.y) * 1.35));
        let shoulder_w = mix(0.30, 0.70, smoothstep(-0.24, 0.92, y)) + 0.08 * sin((y + 0.2) * 3.5);
        let hem_wave = 0.92 + 0.05 * sin(x * 7.0 + cam.time * 6.0);
        let in_robe = y > -0.22 && y < hem_wave && abs(x) < shoulder_w;
        let in_hood = head_d < 0.43 || (hood_back < 0.30 && y < -0.30);
        let in_body = in_robe || in_hood;

        if (!in_body) {
            let out_robe = y > -0.30 && y < hem_wave + 0.07 && abs(x) < shoulder_w + 0.10;
            let out_hood = head_d < 0.52 || (hood_back < 0.38 && y < -0.26);
            if (out_robe || out_hood) {
                if (is_sensei) {
                    let gold_rim = mix(vec3<f32>(0.68, 0.54, 0.22), vec3<f32>(1.0, 0.92, 0.62), clamp((sensei_tier_f - 1.0) / 9.0, 0.0, 1.0));
                    return vec4<f32>(gold_rim, 0.96 * in.color_a.a);
                }
                return vec4<f32>(0.04, 0.05, 0.09, 0.94 * in.color_a.a);
            }
            discard;
        }

        // Layered cloth shading & folds
        let fold = 0.88 + 0.14 * sin(x * 8.5 + facing * 0.6);
        let rim = smoothstep(0.35, 0.95, abs(x) / max(shoulder_w, 0.2));
        var col = in.color_a.rgb * (0.72 + 0.30 * (1.0 - abs(x) * 0.8)) * fold;
        col = col + in.color_a.rgb * (rim * 0.25);

        // Decorative arcane trim along robe hem, collar & vertical stole
        let on_hem = abs(y - (hem_wave - 0.09)) < 0.055 && abs(x) < shoulder_w - 0.06;
        let on_sash = abs(y - 0.16) < 0.06 && abs(x) < shoulder_w - 0.05;
        let on_stole = y > -0.10 && y < hem_wave - 0.06 && abs(x - facing * 0.05) < 0.075;
        let on_collar = is_sensei && y > -0.26 && y < -0.14 && abs(x) < 0.36;
        if (on_hem || on_sash || on_stole || on_collar) {
            let trim_gold = select(vec3<f32>(0.98, 0.84, 0.42), vec3<f32>(1.0, 0.87, 0.36) * (1.05 + 0.025 * sensei_tier_f), is_sensei);
            col = mix(col, trim_gold, select(0.72, 0.92, is_sensei));
        }

        // Shadowed face recess inside hood + directional glowing eyes
        let face_d = length(vec2<f32>((x - facing * 0.10) * 1.48, (y + 0.42) * 1.55));
        if (face_d < 0.33) {
            col = vec3<f32>(0.04, 0.04, 0.08);
            let eye_y = -0.44 + look_y * 0.08;
            let eye1 = length(vec2<f32>((x - facing * 0.18) * 1.15, (y - eye_y) * 1.35));
            let eye2 = length(vec2<f32>((x - facing * 0.03) * 1.15, (y - eye_y) * 1.35));
            if (eye1 < 0.068 || eye2 < 0.068) {
                return vec4<f32>(in.color_b.rgb * 2.4, in.color_a.a);
            }
        }
        if (in.color_a.a > 0.82 && cam.light_count > 0u) {
            let dyn_l = sample_magic_lights(in.world_pos);
            col = col + col * dyn_l * 0.36 + dyn_l * (0.14 + rim * 0.22);
        }
        return vec4<f32>(col, in.color_a.a);
    }

    // kind 7: Directional Comet / Spear Bolt (oriented along velocity)
    if (in.kind == 7u) {
        let p = in.uv; // +x = tip, -x = tail
        let tip_d = length(vec2<f32>((p.x - 0.42) * 1.65, p.y * 2.4));
        let tail_w = clamp((p.x + 1.0) * 0.36, 0.0, 0.52);
        let in_tail = smoothstep(tail_w, tail_w * 0.15, abs(p.y)) * smoothstep(-1.0, 0.38, p.x);
        let flicker = 0.82 + 0.18 * sin(p.x * 16.0 - cam.time * 28.0);
        let core = smoothstep(0.65, 0.0, tip_d);
        let shape = clamp(core * 1.2 + in_tail * 0.85 * flicker, 0.0, 1.0);
        if (shape < 0.04) { discard; }
        let col = mix(in.color_a.rgb, in.color_b.rgb, smoothstep(0.35, 0.92, core));
        return vec4<f32>(col * (1.25 + core * in.aux), shape * in.color_a.a);
    }

    // kind 8: Pulsing Unstable Orb with rotating core & internal arcs
    if (in.kind == 8u) {
        if (r > 1.0) { discard; }
        let pulse = 0.90 + 0.10 * sin(cam.time * 9.0);
        let core = smoothstep(0.55 * pulse, 0.08, r);
        let arc1 = smoothstep(0.09, 0.0, abs(r - (0.62 + 0.12 * sin(ang * 3.0 + cam.time * 6.5))));
        let arc2 = smoothstep(0.08, 0.0, abs(r - (0.48 + 0.10 * cos(ang * 4.0 - cam.time * 7.5))));
        let shell = smoothstep(1.0, 0.65, r) * 0.45;
        let m = clamp(core + (arc1 + arc2) * 0.75 + shell, 0.0, 1.0);
        let col = mix(in.color_a.rgb, in.color_b.rgb, clamp(core + arc1 * 0.5, 0.0, 1.0));
        return vec4<f32>(col * (1.3 + core * 1.4), m * in.color_a.a);
    }

    // kind 9: Faceted IceShard Crystal / Sharp Debris Shard
    if (in.kind == 9u) {
        let p = in.uv;
        // Diamond / crystalline polygon SDF
        let d = abs(p.x) * 0.85 + abs(p.y) * 1.35;
        if (d > 1.0) { discard; }
        let facet_hi = select(0.76, 1.22, p.x + p.y < 0.0);
        let ridge = smoothstep(0.14, 0.0, abs(p.x - p.y * 0.4)) * 0.45;
        let edge_glow = smoothstep(0.68, 1.0, d) * 0.35;
        let col = mix(in.color_a.rgb * facet_hi, in.color_b.rgb, clamp(ridge + edge_glow, 0.0, 1.0));
        return vec4<f32>(col * (1.0 + in.aux * 0.5), in.color_a.a);
    }

    // kind 10: Fractured Physical TerrainChunk (Stone / Wood / Ice / Metal / Soil / Magma)
    // aux = mat_id (1..7) + (10.0 if magma)
    if (in.kind == 10u) {
        let raw_aux = u32(round(in.aux));
        let is_magma = raw_aux >= 10u;
        let mat_id = raw_aux % 10u;
        // Chipped rectangular-polygonal slab SDF (not a round cartoon blob!)
        let jag = 0.07 * sin(in.uv.x * 5.5 + 0.9) * cos(in.uv.y * 4.5) + 0.05 * cos((in.uv.x - in.uv.y) * 7.0);
        let box_d = max(abs(in.uv.x), abs(in.uv.y)) + jag;
        if (box_d > 0.94) { discard; }

        let light_dot = clamp(0.76 - in.uv.x * 0.24 - in.uv.y * 0.36, 0.35, 1.25);
        var col = in.color_a.rgb * light_dot;

        if (mat_id == 6u) {
            // Wood plank chunk: horizontal wood grain + dark plank splits
            let plank = select(1.0, 0.62, fract((in.uv.y + 1.0) * 1.5) < 0.14);
            let grain = 0.90 + 0.12 * sin(in.uv.x * 14.0 + sin(in.uv.y * 8.0) * 2.0);
            col = vec3<f32>(0.50, 0.32, 0.16) * plank * grain * light_dot;
        } else if (mat_id == 4u) {
            // Ice chunk: translucent faceted crystal slab
            let glint = smoothstep(0.68, 0.96, sin((in.uv.x + in.uv.y) * 7.5)) * 0.42;
            col = vec3<f32>(0.52, 0.88, 1.0) * light_dot + vec3<f32>(0.32, 0.40, 0.48) * glint;
        } else if (mat_id == 5u) {
            // Metal beam chunk: riveted steel sheen
            let rivet = smoothstep(0.14, 0.06, length(abs(in.uv) - vec2<f32>(0.62, 0.48)));
            col = vec3<f32>(0.52, 0.58, 0.68) * light_dot + vec3<f32>(0.22, 0.25, 0.30) * rivet;
        } else {
            // Stone / Soil / CorrodedStone / Magma slab with chiseled cracks
            let seam = select(1.0, 0.74, abs(in.uv.y) < 0.08 || abs(in.uv.x - 0.15) < 0.06);
            let crack_v = abs(sin(in.uv.x * 6.5 + sin(in.uv.y * 4.5)) * cos(in.uv.y * 6.0 - in.uv.x * 3.0));
            let crack = smoothstep(0.13, 0.02, crack_v);
            col = col * seam;
            if (is_magma) {
                col = mix(col * 0.55, vec3<f32>(1.0, 0.42, 0.06) * 2.4, crack);
            } else if (mat_id == 7u) {
                col = mix(col, vec3<f32>(0.32, 0.92, 0.26) * 1.4, crack * 0.75);
            } else if (mat_id == 8u) {
                let thorn = smoothstep(0.55, 0.92, sin((in.uv.x * 7.0 - in.uv.y * 6.0)));
                col = mix(vec3<f32>(0.16, 0.46, 0.18), vec3<f32>(0.54, 0.44, 0.22), thorn * 0.55) * light_dot;
            } else {
                col = mix(col, col * 0.35, crack * 0.70);
            }
        }
        // Crisp beveled top highlight & dark chipped outline
        let top_bevel = smoothstep(-0.62, -0.90, in.uv.y) * 0.25;
        let rim = smoothstep(0.80, 0.94, box_d);
        col = col * (1.0 + top_bevel);
        col = mix(col, vec3<f32>(0.05, 0.06, 0.09), rim * 0.82);
        return vec4<f32>(col, in.color_a.a);
    }

    // kind 11: Animated Flickering Flame Tongue (Fire / BlueFire)
    if (in.kind == 11u) {
        let sway = sin(in.uv.y * 4.5 - cam.time * 16.0) * 0.16 * (1.0 - in.uv.y) * 0.5;
        let x = in.uv.x + sway;
        let y = in.uv.y; // -1 = flame tip (up), +1 = flame base
        let half_w = clamp((y + 1.0) * 0.46 * (1.15 - y * 0.35), 0.0, 0.75);
        let d = abs(x) / max(half_w, 0.02);
        if (d > 1.0 || y < -1.0 || y > 1.0) { discard; }
        let base_fade = smoothstep(1.0, 0.55, y) * smoothstep(-1.0, -0.45, y);
        let core = (1.0 - d) * smoothstep(-0.7, 0.65, y);
        let col = mix(in.color_a.rgb, in.color_b.rgb, smoothstep(0.25, 0.85, core));
        return vec4<f32>(col * (1.2 + core * in.aux), clamp((1.0 - d * d) * base_fade, 0.0, 1.0) * in.color_a.a);
    }

    // kind 12: Refracting Crystal Prism Node (aux = hp_frac 0..1)
    if (in.kind == 12u) {
        let p = in.uv;
        let tri = max(abs(p.x) * 1.15 + p.y * 0.55, -p.y);
        let dia = abs(p.x) * 1.05 + abs(p.y) * 0.88;
        let d = min(tri, dia);
        if (d > 0.92) { discard; }
        let core = smoothstep(0.55, 0.05, d);
        let edge = smoothstep(0.68, 0.92, d);
        let shimmer = vec3<f32>(
            0.75 + 0.25 * sin(cam.time * 5.0 + p.x * 4.0),
            0.85 + 0.15 * sin(cam.time * 5.0 + p.y * 4.0 + 2.09),
            0.95 + 0.05 * sin(cam.time * 5.0 + 4.18)
        );
        let col = mix(in.color_a.rgb, shimmer * in.color_b.rgb, clamp(core + edge * 0.85, 0.0, 1.0));
        return vec4<f32>(col * (1.25 + core * 0.9), clamp(0.45 + core * 0.4 + edge, 0.0, 1.0) * in.color_a.a);
    }

    // kind 13: Warp Portal Rift (aux < 0.5) / GravityWell Singularity (aux >= 0.5)
    if (in.kind == 13u) {
        if (r > 1.0) { discard; }
        if (in.aux < 0.5) {
            // Swirling Warp spatial rift
            let spiral = sin(ang * 4.0 + r * 11.0 - cam.time * 12.0);
            let ring = smoothstep(0.14, 0.0, abs(r - 0.74));
            let core = smoothstep(0.55, 0.0, r);
            let m = clamp(ring + core * (0.65 + 0.35 * spiral), 0.0, 1.0);
            let col = mix(in.color_a.rgb, in.color_b.rgb, clamp(core + ring * 0.6, 0.0, 1.0));
            return vec4<f32>(col * 2.2, m * in.color_a.a);
        } else {
            // GravityWell: dark singularity core + bright thin accretion ring
            let dark_core = smoothstep(0.32, 0.16, r);
            let acc_ring = smoothstep(0.08, 0.0, abs(r - 0.42));
            let swirl = smoothstep(0.12, 0.0, abs(r - (0.66 + 0.10 * sin(ang * 3.0 - cam.time * 6.0))));
            let col = mix(in.color_a.rgb * 1.9, vec3<f32>(0.02, 0.0, 0.06), dark_core);
            let a = clamp(dark_core * 0.85 + acc_ring * 0.95 + swirl * 0.45, 0.0, 1.0) * in.color_a.a;
            return vec4<f32>(col, a);
        }
    }

    // kind 15: Ornate Carved Arcane Staff with Gold Crown Clasp & Glowing Runic Notches
    if (in.kind == 15u) {
        let x = in.uv.x;
        let y = in.uv.y;
        // Sculpted wooden shaft [-0.96..0.68] with slight grip flare & pommel
        let shaft_hw = 0.24 + 0.07 * smoothstep(-0.3, 0.65, x) + 0.08 * smoothstep(-0.85, -0.96, x);
        let in_shaft = step(-0.96, x) * step(x, 0.70) * smoothstep(shaft_hw + 0.08, shaft_hw - 0.02, abs(y));
        // Etched glowing runic notches spiraling along shaft [-0.66..0.46]
        let notch_wave = abs(y - 0.07 * sin(x * 14.0));
        let notch_ticks = smoothstep(0.20, 0.04, abs(fract((x + 0.72) * 5.0) - 0.5)) * step(-0.68, x) * step(x, 0.48);
        let notch_glow = notch_ticks * smoothstep(0.14, 0.02, notch_wave) * (0.85 + 0.35 * sin(cam.time * 6.0 + x * 8.0));

        // Metallic/gold collar [0.52..0.68] + pommel [-0.98..-0.80]
        let gold_col = vec3<f32>(0.96, 0.78, 0.30);
        let dark_wood = vec3<f32>(0.24, 0.14, 0.09);
        let wood_grain = 0.85 + 0.15 * sin(y * 12.0 + x * 4.0);
        let collar = step(0.52, x) * step(x, 0.68) * smoothstep(0.46, 0.34, abs(y));
        let pommel = step(-0.98, x) * step(x, -0.80) * smoothstep(0.40, 0.28, abs(y));

        // Twin golden crown clasp prongs reaching around crystal [0.64..0.98]
        let t_p = clamp((x - 0.64) / 0.34, 0.0, 1.0);
        let prong_y = 0.28 + 0.44 * sin(t_p * 2.2);
        let prongs = step(0.62, x) * step(x, 0.98) * smoothstep(0.16, 0.04, abs(abs(y) - prong_y));

        let alpha = clamp(in_shaft + collar + pommel + prongs, 0.0, 1.0);
        if (alpha < 0.05) { discard; }
        let metal_mask = clamp(collar + pommel + prongs, 0.0, 1.0);
        var col = mix(dark_wood * wood_grain, gold_col * (0.9 + 0.25 * (1.0 - abs(y))), metal_mask);
        col = mix(col, in.color_b.rgb * (1.6 + in.aux), clamp(notch_glow * 0.9, 0.0, 1.0));
        return vec4<f32>(col, alpha * in.color_a.a);
    }

    // kind 16: Faceted Levitating Crystal at Staff Tip
    if (in.kind == 16u) {
        if (r > 1.0) { discard; }
        let p = in.uv;
        let d = abs(p.x) * 0.88 + abs(p.y) * 1.18;
        let halo = pow(max(0.0, 1.0 - r), 2.2) * 0.55;
        if (d > 1.0) {
            if (halo < 0.03) { discard; }
            return vec4<f32>(in.color_a.rgb * (1.3 + in.aux * 0.4), halo * in.color_a.a);
        }
        let bevel = select(0.76, 1.24, p.x * 0.75 + p.y * 0.55 > 0.0) * select(0.86, 1.14, p.x * p.y > 0.0);
        let ridge = smoothstep(0.09, 0.01, abs(p.x * 0.7 - p.y * 0.45)) * 0.45;
        let core = smoothstep(0.55, 0.0, d);
        let col = mix(in.color_a.rgb * bevel, in.color_b.rgb, clamp(core * 0.72 + ridge, 0.0, 1.0));
        return vec4<f32>(col * (1.25 + in.aux * 0.5), clamp(0.94 + halo, 0.0, 1.0) * in.color_a.a);
    }

    // kind 17: Crisp Procedural SDF Rune Glyphs in Thin Light Frame
    if (in.kind == 17u) {
        if (r > 1.0) { discard; }
        let gid = u32(round(in.aux));
        let ring = smoothstep(0.085, 0.02, abs(r - 0.88));
        let bg = smoothstep(0.90, 0.82, r) * 0.72;
        let p = in.uv * 1.42;

        var gd = 1.0;
        if (gid == 0u) {
            // Fire: crisp triangular flame chevron + inner spark
            let c1 = min(sd_seg(p, vec2<f32>(-0.56, 0.44), vec2<f32>(0.0, -0.62)), sd_seg(p, vec2<f32>(0.0, -0.62), vec2<f32>(0.56, 0.44)));
            let c2 = min(sd_seg(p, vec2<f32>(-0.28, 0.44), vec2<f32>(0.0, -0.10)), sd_seg(p, vec2<f32>(0.0, -0.10), vec2<f32>(0.28, 0.44)));
            gd = min(c1, c2);
        } else if (gid == 1u) {
            // Water: double nested wave arcs
            let clip_x = max(0.0, abs(p.x) - 0.60);
            let w1 = abs(p.y + 0.22 - 0.14 * sin(p.x * 5.2));
            let w2 = abs(p.y - 0.22 - 0.14 * sin(p.x * 5.2));
            gd = length(vec2<f32>(clip_x, min(w1, w2)));
        } else if (gid == 2u) {
            // Ice: 6-pointed hex crystal
            let hd = abs(hex_dist(p) - 0.54);
            let sp1 = sd_seg(p, vec2<f32>(-0.62, 0.0), vec2<f32>(0.62, 0.0));
            let sp2 = sd_seg(p, vec2<f32>(-0.31, -0.54), vec2<f32>(0.31, 0.54));
            let sp3 = sd_seg(p, vec2<f32>(-0.31, 0.54), vec2<f32>(0.31, -0.54));
            gd = min(hd, min(sp1, min(sp2, sp3)));
        } else if (gid == 3u) {
            // Lightning: sharp zigzag bolt
            let s1 = sd_seg(p, vec2<f32>(0.24, -0.64), vec2<f32>(-0.36, 0.02));
            let s2 = sd_seg(p, vec2<f32>(-0.36, 0.02), vec2<f32>(0.36, -0.02));
            let s3 = sd_seg(p, vec2<f32>(0.36, -0.02), vec2<f32>(-0.24, 0.64));
            gd = min(s1, min(s2, s3));
        } else if (gid == 4u) {
            // Earth / Shatter: crisp rhombus diamond + cross brace
            let dia = abs(abs(p.x) + abs(p.y) - 0.62);
            let bar = sd_seg(p, vec2<f32>(-0.36, 0.0), vec2<f32>(0.36, 0.0));
            gd = min(dia, bar);
        } else if (gid == 5u) {
            // Wind / ForcePush: swept twin aero chevrons
            let l1 = sd_seg(p, vec2<f32>(-0.56, -0.24), vec2<f32>(0.34, -0.24));
            let l2 = sd_seg(p, vec2<f32>(-0.42, 0.18), vec2<f32>(0.54, 0.18));
            let tip = sd_seg(p, vec2<f32>(0.24, -0.44), vec2<f32>(0.54, 0.18));
            gd = min(l1, min(l2, tip));
        } else if (gid == 6u) {
            // GravityWell: orbital ring + singularity core
            let orbit = abs(length(vec2<f32>(p.x * 0.72, p.y * 1.45)) - 0.50);
            let dot_g = length(p) - 0.14;
            gd = min(orbit, max(dot_g, 0.0));
        } else if (gid == 7u) {
            // Acid / ManaDrain: inverted alchemical crucible triangle
            let s1 = sd_seg(p, vec2<f32>(-0.52, -0.42), vec2<f32>(0.52, -0.42));
            let s2 = sd_seg(p, vec2<f32>(-0.52, -0.42), vec2<f32>(0.0, 0.56));
            let s3 = sd_seg(p, vec2<f32>(0.52, -0.42), vec2<f32>(0.0, 0.56));
            gd = min(s1, min(s2, s3));
        } else if (gid == 8u) {
            // Warp / Swap: double rift spiral loops
            let sp = abs(length(p) - (0.14 + 0.18 * fract(ang / 3.14159 + length(p) * 1.6)));
            let c_ring = abs(length(p) - 0.58);
            gd = min(sp, c_ring);
        } else if (gid == 9u) {
            // Manipulators: directional vector arrow (+x)
            let shaft = sd_seg(p, vec2<f32>(-0.56, 0.0), vec2<f32>(0.52, 0.0));
            let h1 = sd_seg(p, vec2<f32>(0.06, -0.42), vec2<f32>(0.54, 0.0));
            let h2 = sd_seg(p, vec2<f32>(0.06, 0.42), vec2<f32>(0.54, 0.0));
            gd = min(shaft, min(h1, h2));
        } else if (gid == 10u) {
            // Shield / Reflect: heraldic polygon shield outline
            let sh = max(abs(p.x) * 1.15, p.y * 0.95) + select(0.0, abs(p.x) * 0.35, p.y > 0.1);
            gd = abs(sh - 0.56);
        } else if (gid == 11u) {
            // Heal / Cleanse / ManaFont: 8-point Arcane Star
            let st1 = abs(min(abs(p.x) * 2.2 + abs(p.y), abs(p.y) * 2.2 + abs(p.x)) - 0.62);
            let st2 = abs(length(p) - 0.24);
            gd = min(st1, st2);
        } else if (gid == 12u) {
            // Deliveries: crosshair target square
            let sq = abs(max(abs(p.x), abs(p.y)) - 0.46);
            let cx = sd_seg(p, vec2<f32>(-0.62, 0.0), vec2<f32>(0.62, 0.0));
            let cy = sd_seg(p, vec2<f32>(0.0, -0.62), vec2<f32>(0.0, 0.62));
            gd = min(sq, min(cx, cy));
        } else if (gid == 13u) {
            // Triggers: interlocked link nodes
            let n1 = abs(length(p - vec2<f32>(-0.22, 0.0)) - 0.30);
            let n2 = abs(length(p - vec2<f32>(0.22, 0.0)) - 0.30);
            gd = min(n1, n2);
        } else if (gid == 14u) {
            // Modifiers: twin ascending chevrons
            let u1 = min(sd_seg(p, vec2<f32>(-0.46, 0.04), vec2<f32>(0.0, -0.44)), sd_seg(p, vec2<f32>(0.0, -0.44), vec2<f32>(0.46, 0.04)));
            let u2 = min(sd_seg(p, vec2<f32>(-0.46, 0.44), vec2<f32>(0.0, -0.04)), sd_seg(p, vec2<f32>(0.0, -0.04), vec2<f32>(0.46, 0.44)));
            gd = min(u1, u2);
        } else if (gid == 15u) {
            // Meteor: falling comet streaks onto ground bar
            let m1 = sd_seg(p, vec2<f32>(-0.18, -0.60), vec2<f32>(-0.18, 0.24));
            let m2 = sd_seg(p, vec2<f32>(0.18, -0.60), vec2<f32>(0.18, 0.24));
            let m3 = sd_seg(p, vec2<f32>(-0.54, 0.48), vec2<f32>(0.54, 0.48));
            gd = min(m1, min(m2, m3));
        } else if (gid == 16u) {
            // Tether: chained endpoint nodes with taut wire
            let wire = sd_seg(p, vec2<f32>(-0.42, 0.34), vec2<f32>(0.42, -0.34));
            let e1 = abs(length(p - vec2<f32>(-0.44, 0.36)) - 0.16);
            let e2 = abs(length(p - vec2<f32>(0.44, -0.36)) - 0.16);
            gd = min(wire, min(e1, e2));
        } else if (gid == 17u) {
            // Nova: 4-axis starburst rays
            let h = sd_seg(p, vec2<f32>(-0.58, 0.0), vec2<f32>(0.58, 0.0));
            let v = sd_seg(p, vec2<f32>(0.0, -0.58), vec2<f32>(0.0, 0.58));
            let d1 = sd_seg(p, vec2<f32>(-0.42, -0.42), vec2<f32>(0.42, 0.42));
            let d2 = sd_seg(p, vec2<f32>(-0.42, 0.42), vec2<f32>(0.42, -0.42));
            gd = min(min(h, v), min(d1, d2));
        } else if (gid == 18u) {
            // Boomerang: curved swept V-blade
            let b1 = sd_seg(p, vec2<f32>(-0.46, 0.44), vec2<f32>(0.36, -0.02));
            let b2 = sd_seg(p, vec2<f32>(0.36, -0.02), vec2<f32>(-0.34, -0.50));
            gd = min(b1, b2);
        } else if (gid == 19u) {
            // Prism: upright triangle + 3 outgoing split rays
            let s1 = sd_seg(p, vec2<f32>(-0.42, 0.40), vec2<f32>(0.0, -0.52));
            let s2 = sd_seg(p, vec2<f32>(0.0, -0.52), vec2<f32>(0.32, 0.40));
            let s3 = sd_seg(p, vec2<f32>(-0.42, 0.40), vec2<f32>(0.32, 0.40));
            let ray = sd_seg(p, vec2<f32>(0.18, -0.06), vec2<f32>(0.64, -0.26));
            gd = min(min(s1, s2), min(s3, ray));
        } else if (gid == 20u) {
            // Sticky: 4-prong clamp around core dot
            let c1 = abs(length(p) - 0.22);
            let k1 = sd_seg(p, vec2<f32>(-0.48, -0.48), vec2<f32>(0.48, 0.48));
            let k2 = sd_seg(p, vec2<f32>(-0.48, 0.48), vec2<f32>(0.48, -0.48));
            gd = min(c1, min(k1, k2));
        } else if (gid == 21u) {
            // Proximity: concentric sonar rings + dot
            let r1 = abs(length(p) - 0.56);
            let r2 = abs(length(p) - 0.28);
            gd = min(r1, r2);
        } else if (gid == 22u) {
            // Phase: wall bar crossed by pierce arrow
            let wall_v = sd_seg(p, vec2<f32>(0.0, -0.56), vec2<f32>(0.0, 0.56));
            let arr = sd_seg(p, vec2<f32>(-0.58, 0.0), vec2<f32>(0.58, 0.0));
            let tip = sd_seg(p, vec2<f32>(0.32, -0.24), vec2<f32>(0.58, 0.0));
            gd = min(wall_v, min(arr, tip));
        } else if (gid == 23u) {
            // Cluster: quartet of sub-node dots
            let d1 = length(p - vec2<f32>(-0.28, -0.28)) - 0.14;
            let d2 = length(p - vec2<f32>(0.28, -0.28)) - 0.14;
            let d3 = length(p - vec2<f32>(-0.28, 0.28)) - 0.14;
            let d4 = length(p - vec2<f32>(0.28, 0.28)) - 0.14;
            gd = min(min(d1, d2), min(d3, d4));
        } else if (gid == 24u) {
            // Sacrifice: crimson droplet / altar triangle + slash
            let l1 = sd_seg(p, vec2<f32>(0.0, -0.56), vec2<f32>(-0.42, 0.36));
            let l2 = sd_seg(p, vec2<f32>(0.0, -0.56), vec2<f32>(0.42, 0.36));
            let bar = sd_seg(p, vec2<f32>(-0.48, 0.08), vec2<f32>(0.48, 0.08));
            gd = min(min(l1, l2), bar);
        } else if (gid == 25u) {
            // OnShieldBreak: cracked shield polygon
            let sh = abs(max(abs(p.x) * 1.15, p.y * 0.95) - 0.50);
            let cr1 = sd_seg(p, vec2<f32>(-0.18, -0.45), vec2<f32>(0.12, 0.0));
            let cr2 = sd_seg(p, vec2<f32>(0.12, 0.0), vec2<f32>(-0.16, 0.48));
            gd = min(sh, min(cr1, cr2));
        } else if (gid == 26u) {
            // Oil: viscous heavy droplet + wide slick pool
            let drop = length(vec2<f32>(p.x * 1.1, (p.y + 0.14) * 0.9)) - 0.32;
            let pool = sd_seg(p, vec2<f32>(-0.56, 0.44), vec2<f32>(0.56, 0.44));
            gd = min(abs(drop), pool);
        } else if (gid == 27u) {
            // Smoke: overlapping billowing cloud rings
            let c1 = abs(length(p - vec2<f32>(-0.20, 0.10)) - 0.28);
            let c2 = abs(length(p - vec2<f32>(0.20, -0.08)) - 0.30);
            gd = min(c1, c2);
        } else if (gid == 28u) {
            // Magnet: U-horseshoe + poles
            let l1 = sd_seg(p, vec2<f32>(-0.36, -0.46), vec2<f32>(-0.36, 0.12));
            let l2 = sd_seg(p, vec2<f32>(0.36, -0.46), vec2<f32>(0.36, 0.12));
            let arc = abs(length(p - vec2<f32>(0.0, 0.12)) - 0.36);
            let bot = max(arc, -p.y + 0.12);
            gd = min(min(l1, l2), bot);
        } else if (gid == 29u) {
            // Quake: seismograph jagged surface fracture
            let q1 = sd_seg(p, vec2<f32>(-0.62, 0.24), vec2<f32>(-0.22, -0.34));
            let q2 = sd_seg(p, vec2<f32>(-0.22, -0.34), vec2<f32>(0.16, 0.32));
            let q3 = sd_seg(p, vec2<f32>(0.16, 0.32), vec2<f32>(0.62, -0.24));
            gd = min(q1, min(q2, q3));
        } else if (gid == 30u) {
            // FrostSpike: 3 sharp upward spires from base
            let s1 = sd_seg(p, vec2<f32>(-0.38, 0.48), vec2<f32>(-0.32, -0.28));
            let s2 = sd_seg(p, vec2<f32>(0.0, 0.48), vec2<f32>(0.0, -0.60));
            let s3 = sd_seg(p, vec2<f32>(0.38, 0.48), vec2<f32>(0.32, -0.28));
            let base = sd_seg(p, vec2<f32>(-0.56, 0.48), vec2<f32>(0.56, 0.48));
            gd = min(min(s1, s2), min(s3, base));
        } else if (gid == 31u) {
            // Dispel: slash + negated circle
            let circ = abs(length(p) - 0.46);
            let sl1 = sd_seg(p, vec2<f32>(-0.54, 0.54), vec2<f32>(0.54, -0.54));
            gd = min(circ, sl1);
        } else if (gid == 32u) {
            // Stasis: chrono clock dial + perpendicular hands
            let circ = abs(length(p) - 0.54);
            let h1 = sd_seg(p, vec2<f32>(0.0, 0.0), vec2<f32>(0.0, -0.42));
            let h2 = sd_seg(p, vec2<f32>(0.0, 0.0), vec2<f32>(0.36, 0.14));
            gd = min(circ, min(h1, h2));
        } else if (gid == 33u) {
            // Jinx: hexagram X-seal lock
            let x1 = sd_seg(p, vec2<f32>(-0.48, -0.48), vec2<f32>(0.48, 0.48));
            let x2 = sd_seg(p, vec2<f32>(-0.48, 0.48), vec2<f32>(0.48, -0.48));
            let bar = sd_seg(p, vec2<f32>(-0.54, 0.0), vec2<f32>(0.54, 0.0));
            gd = min(bar, min(x1, x2));
        } else if (gid == 34u) {
            // Decoy: mirrored twin diamond silhouettes
            let d1 = abs(abs(p.x + 0.26) + abs(p.y) - 0.34);
            let d2 = abs(abs(p.x - 0.26) + abs(p.y) - 0.34);
            gd = min(d1, d2);
        } else if (gid == 35u) {
            // Anchor: vertical stem + crossbar + bottom flukes
            let stem = sd_seg(p, vec2<f32>(0.0, -0.52), vec2<f32>(0.0, 0.52));
            let bar = sd_seg(p, vec2<f32>(-0.34, -0.20), vec2<f32>(0.34, -0.20));
            let f1 = sd_seg(p, vec2<f32>(-0.44, 0.22), vec2<f32>(0.0, 0.52));
            let f2 = sd_seg(p, vec2<f32>(0.44, 0.22), vec2<f32>(0.0, 0.52));
            gd = min(min(stem, bar), min(f1, f2));
        } else if (gid == 36u) {
            // Levitator: upward arrows beneath floating core
            let u1 = min(sd_seg(p, vec2<f32>(-0.42, -0.06), vec2<f32>(0.0, -0.52)), sd_seg(p, vec2<f32>(0.0, -0.52), vec2<f32>(0.42, -0.06)));
            let orb = abs(length(p - vec2<f32>(0.0, 0.32)) - 0.20);
            gd = min(u1, orb);
        } else if (gid == 37u) {
            // Pulverize: heavy smash bar + fractured radial shards
            let ham = sd_seg(p, vec2<f32>(-0.48, -0.28), vec2<f32>(0.48, -0.28));
            let sh1 = sd_seg(p, vec2<f32>(-0.36, 0.42), vec2<f32>(-0.10, 0.06));
            let sh2 = sd_seg(p, vec2<f32>(0.36, 0.42), vec2<f32>(0.10, 0.06));
            gd = min(ham, min(sh1, sh2));
        } else if (gid == 38u) {
            // Multiply: mitosis twin overlapping circles + center bar
            let m1 = abs(length(p - vec2<f32>(-0.24, 0.0)) - 0.34);
            let m2 = abs(length(p - vec2<f32>(0.24, 0.0)) - 0.34);
            let plus = min(sd_seg(p, vec2<f32>(-0.16, 0.0), vec2<f32>(0.16, 0.0)), sd_seg(p, vec2<f32>(0.0, -0.16), vec2<f32>(0.0, 0.16)));
            gd = min(min(m1, m2), plus);
        } else if (gid == 39u) {
            // Obelisk: tall tapered monolith spire + glowing floating diamond apex
            let s1 = sd_seg(p, vec2<f32>(-0.26, 0.56), vec2<f32>(-0.14, -0.26));
            let s2 = sd_seg(p, vec2<f32>(0.26, 0.56), vec2<f32>(0.14, -0.26));
            let tip = min(sd_seg(p, vec2<f32>(-0.14, -0.26), vec2<f32>(0.0, -0.58)), sd_seg(p, vec2<f32>(0.14, -0.26), vec2<f32>(0.0, -0.58)));
            let base = sd_seg(p, vec2<f32>(-0.34, 0.56), vec2<f32>(0.34, 0.56));
            gd = min(min(s1, s2), min(tip, base));
        } else if (gid == 40u) {
            // AstralEcho: twin offset spectral crescents
            let c1 = abs(length(p - vec2<f32>(-0.18, 0.0)) - 0.42);
            let c2 = abs(length(p - vec2<f32>(0.22, 0.0)) - 0.34);
            let link = sd_seg(p, vec2<f32>(-0.18, 0.0), vec2<f32>(0.22, 0.0));
            gd = min(min(c1, c2), link);
        } else if (gid == 41u) {
            // BlackHole: dark singularity core + tilted accretion ellipse
            let core = abs(length(p) - 0.24);
            let ring_e = abs(length(vec2<f32>(p.x * 0.72, p.y * 1.95)) - 0.44);
            gd = min(core, ring_e);
        } else if (gid == 42u) {
            // Maelstrom: stacked tornado funnel spirals
            let t1 = sd_seg(p, vec2<f32>(-0.50, -0.44), vec2<f32>(0.50, -0.44));
            let t2 = sd_seg(p, vec2<f32>(-0.36, -0.14), vec2<f32>(0.36, -0.14));
            let t3 = sd_seg(p, vec2<f32>(-0.22, 0.16), vec2<f32>(0.22, 0.16));
            let t4 = sd_seg(p, vec2<f32>(-0.08, 0.48), vec2<f32>(0.12, 0.48));
            gd = min(min(t1, t2), min(t3, t4));
        } else if (gid == 43u) {
            // WorldSlash: razor diagonal dimensional cleave + twin rift sparks
            let cut = sd_seg(p, vec2<f32>(-0.58, 0.52), vec2<f32>(0.58, -0.52));
            let sp1 = sd_seg(p, vec2<f32>(-0.26, -0.26), vec2<f32>(0.02, -0.02));
            let sp2 = sd_seg(p, vec2<f32>(0.26, 0.26), vec2<f32>(0.02, 0.02));
            gd = min(cut, min(sp1, sp2));
        } else if (gid == 44u) {
            // Portal: twin linked oval gates + bridge arrow
            let p1 = abs(length(vec2<f32>((p.x + 0.34) * 1.6, p.y)) - 0.44);
            let p2 = abs(length(vec2<f32>((p.x - 0.34) * 1.6, p.y)) - 0.44);
            let br = sd_seg(p, vec2<f32>(-0.16, 0.0), vec2<f32>(0.16, 0.0));
            gd = min(min(p1, p2), br);
        } else if (gid == 45u) {
            // Rewind: counter-clockwise temporal loop + back-arrow
            let arc = abs(length(p) - 0.46);
            let arr1 = sd_seg(p, vec2<f32>(-0.46, -0.06), vec2<f32>(-0.26, -0.30));
            let arr2 = sd_seg(p, vec2<f32>(-0.46, -0.06), vec2<f32>(-0.22, 0.16));
            gd = min(arc, min(arr1, arr2));
        } else if (gid == 46u) {
            // Mimic: mirrored twin masks / reflection axis
            let axis = sd_seg(p, vec2<f32>(0.0, -0.54), vec2<f32>(0.0, 0.54));
            let m1 = abs(length(p - vec2<f32>(-0.30, 0.0)) - 0.24);
            let m2 = abs(length(p - vec2<f32>(0.30, 0.0)) - 0.24);
            gd = min(axis, min(m1, m2));
        } else if (gid == 47u) {
            // SpiritWalk: ethereal hooded silhouette + phase bars
            let head = abs(length(p - vec2<f32>(0.0, -0.26)) - 0.22);
            let cloak1 = sd_seg(p, vec2<f32>(-0.36, 0.52), vec2<f32>(-0.18, -0.08));
            let cloak2 = sd_seg(p, vec2<f32>(0.36, 0.52), vec2<f32>(0.18, -0.08));
            gd = min(head, min(cloak1, cloak2));
        } else if (gid == 48u) {
            // Domain: grand outer circle + inscribed 6-point star hex
            let outer = abs(length(p) - 0.56);
            let h1 = sd_seg(p, vec2<f32>(0.0, -0.52), vec2<f32>(0.45, 0.28));
            let h2 = sd_seg(p, vec2<f32>(0.45, 0.28), vec2<f32>(-0.45, 0.28));
            let h3 = sd_seg(p, vec2<f32>(-0.45, 0.28), vec2<f32>(0.0, -0.52));
            gd = min(min(outer, h1), min(h2, h3));
        } else if (gid == 49u) {
            // Devour: open arcane vortex jaws converging inward
            let j1 = sd_seg(p, vec2<f32>(0.50, -0.44), vec2<f32>(-0.42, 0.0));
            let j2 = sd_seg(p, vec2<f32>(0.50, 0.44), vec2<f32>(-0.42, 0.0));
            let orb = abs(length(p - vec2<f32>(0.22, 0.0)) - 0.16);
            gd = min(min(j1, j2), orb);
        } else if (gid == 50u) {
            // ChronoHaste: double speed chevrons + hourglass bar
            let c1 = min(sd_seg(p, vec2<f32>(-0.42, -0.36), vec2<f32>(-0.04, 0.0)), sd_seg(p, vec2<f32>(-0.04, 0.0), vec2<f32>(-0.42, 0.36)));
            let c2 = min(sd_seg(p, vec2<f32>(0.06, -0.36), vec2<f32>(0.44, 0.0)), sd_seg(p, vec2<f32>(0.44, 0.0), vec2<f32>(0.06, 0.36)));
            gd = min(c1, c2);
        } else if (gid == 51u) {
            // Golem: broad stone shoulders + hexagonal chest core
            let top = sd_seg(p, vec2<f32>(-0.46, -0.34), vec2<f32>(0.46, -0.34));
            let lft = sd_seg(p, vec2<f32>(-0.46, -0.34), vec2<f32>(-0.28, 0.48));
            let rgt = sd_seg(p, vec2<f32>(0.46, -0.34), vec2<f32>(0.28, 0.48));
            let core = abs(length(p - vec2<f32>(0.0, 0.02)) - 0.18);
            gd = min(min(top, core), min(lft, rgt));
        } else if (gid == 52u) {
            // Architect: masonry bridge beam + structural pillars
            let beam = sd_seg(p, vec2<f32>(-0.54, -0.22), vec2<f32>(0.54, -0.22));
            let p1 = sd_seg(p, vec2<f32>(-0.34, -0.22), vec2<f32>(-0.34, 0.48));
            let p2 = sd_seg(p, vec2<f32>(0.34, -0.22), vec2<f32>(0.34, 0.48));
            gd = min(beam, min(p1, p2));
        } else if (gid == 53u) {
            // Solidify (gid == 53u): crystalline cube with inner facet
            let b1 = sd_seg(p, vec2<f32>(-0.40, -0.40), vec2<f32>(0.40, -0.40));
            let b2 = sd_seg(p, vec2<f32>(0.40, -0.40), vec2<f32>(0.40, 0.40));
            let b3 = sd_seg(p, vec2<f32>(0.40, 0.40), vec2<f32>(-0.40, 0.40));
            let b4 = sd_seg(p, vec2<f32>(-0.40, 0.40), vec2<f32>(-0.40, -0.40));
            let diag = sd_seg(p, vec2<f32>(-0.40, -0.40), vec2<f32>(0.40, 0.40));
            gd = min(min(min(b1, b2), min(b3, b4)), diag);
        } else if (gid == 54u) {
            // Briar (gid == 54u): S-curve thorny vine with opposing barbs
            let s1 = sd_seg(p, vec2<f32>(-0.44, 0.46), vec2<f32>(0.02, 0.08));
            let s2 = sd_seg(p, vec2<f32>(0.02, 0.08), vec2<f32>(-0.08, -0.18));
            let s3 = sd_seg(p, vec2<f32>(-0.08, -0.18), vec2<f32>(0.42, -0.48));
            let t1 = sd_seg(p, vec2<f32>(-0.18, 0.26), vec2<f32>(-0.48, 0.06));
            let t2 = sd_seg(p, vec2<f32>(0.16, -0.32), vec2<f32>(0.46, -0.10));
            gd = min(min(s1, s2), min(s3, min(t1, t2)));
        } else if (gid == 55u) {
            // SoulLink (gid == 55u): twin linked soul rings + karmic bridge
            let c1 = abs(length(p - vec2<f32>(-0.28, 0.0)) - 0.24);
            let c2 = abs(length(p - vec2<f32>(0.28, 0.0)) - 0.24);
            let br = sd_seg(p, vec2<f32>(-0.12, 0.0), vec2<f32>(0.12, 0.0));
            gd = min(min(c1, c2), br);
        } else if (gid == 56u) {
            // NullField (gid == 56u): anti-magic circle with diagonal slash
            let ring_n = abs(length(p) - 0.42);
            let slash = sd_seg(p, vec2<f32>(-0.34, 0.34), vec2<f32>(0.34, -0.34));
            let dot_c = length(p) - 0.09;
            gd = min(min(ring_n, slash), max(dot_c, 0.0));
        } else {
            // Catalyst (gid == 57u): 4-point detonation diamond + radial burst spokes
            let d1 = sd_seg(p, vec2<f32>(0.0, -0.48), vec2<f32>(0.34, 0.0));
            let d2 = sd_seg(p, vec2<f32>(0.34, 0.0), vec2<f32>(0.0, 0.48));
            let d3 = sd_seg(p, vec2<f32>(0.0, 0.48), vec2<f32>(-0.34, 0.0));
            let d4 = sd_seg(p, vec2<f32>(-0.34, 0.0), vec2<f32>(0.0, -0.48));
            let sp1 = sd_seg(p, vec2<f32>(-0.48, -0.44), vec2<f32>(-0.24, -0.22));
            let sp2 = sd_seg(p, vec2<f32>(0.48, 0.44), vec2<f32>(0.24, 0.22));
            gd = min(min(min(d1, d2), min(d3, d4)), min(sp1, sp2));
        }

        let glyph = smoothstep(0.115, 0.025, gd);
        let frame_col = mix(in.color_a.rgb, in.color_b.rgb, 0.72) * 1.45;
        let glyph_col = in.color_a.rgb * 1.95 + in.color_b.rgb * 0.35;
        var out_col = vec3<f32>(0.05, 0.07, 0.13);
        out_col = mix(out_col, frame_col, ring);
        out_col = mix(out_col, glyph_col, glyph);
        let out_a = clamp(bg * 0.78 + ring + glyph, 0.0, 1.0) * in.color_a.a;
        if (out_a < 0.04) { discard; }
        return vec4<f32>(out_col, out_a);
    }

    // kind 20: v4.6.0 Expressive Cast Mandala (aux: 1.0=T1 clean sigil, 2.0=T2 double seal, 3.0=T3-T4 grand hex/octagram)
    if (in.kind == 20u) {
        if (r > 1.0) { discard; }
        let tier = clamp(in.aux, 1.0, 3.0);
        let a_cw = ang + cam.time * (3.6 + tier * 1.4);
        let a_ccw = ang - cam.time * (4.2 + tier * 1.6);
        let outer_r = smoothstep(0.065, 0.012, abs(r - 0.88));
        let inner_r = smoothstep(0.052, 0.010, abs(r - 0.56)) * select(0.35, 0.92, tier >= 1.8);
        let ticks = step(0.25, sin(a_cw * select(8.0, 16.0, tier >= 2.5))) * smoothstep(0.085, 0.01, abs(r - 0.72));
        let poly_n = select(select(3.0, 6.0, tier >= 1.8), 8.0, tier >= 2.6);
        let poly1 = smoothstep(0.055, 0.01, abs(r - (0.42 + 0.14 * cos(a_cw * poly_n))));
        let poly2 = smoothstep(0.050, 0.01, abs(r - (0.42 + 0.14 * cos(a_ccw * poly_n + 0.39)))) * select(0.0, 0.85, tier >= 2.6);
        let core = pow(max(0.0, 1.0 - r * 2.1), 2.2) * (0.45 + 0.25 * tier);
        let m = clamp(outer_r + inner_r + ticks * 0.78 + poly1 * 0.85 + poly2 + core, 0.0, 1.0);
        if (m < 0.03) { discard; }
        let grad = 0.5 + 0.5 * sin(ang * poly_n * 0.5 + cam.time * 5.0);
        let col = mix(in.color_a.rgb, in.color_b.rgb, clamp(grad * 0.55 + core * 0.6, 0.0, 1.0));
        let hdr = 1.45 + (tier - 1.0) * 0.52;
        return vec4<f32>(col * hdr, m * in.color_a.a);
    }

    // kind 18: Rotating Faceted Arcane Crystal with HDR Glow (v3.6.0)
    // kind 19: v3.9.0 Resonance Geometric Halo Ring (aux = tier 2..=4)
    // T2: crisp sapphire twin-arc ring; T3: 6-petal rotating amethyst sigil; T4: 8-fold ascended gold star-mandala
    if (in.kind == 19u) {
        if (r > 1.0) { discard; }
        let tier = clamp(in.aux, 2.0, 4.0);
        let petals = select(select(4.0, 6.0, tier >= 2.5), 8.0, tier >= 3.5);
        let ring_r = 0.78 + 0.05 * sin(ang * petals + cam.time * 4.2);
        let outer = smoothstep(0.085, 0.015, abs(r - ring_r));
        let inner = smoothstep(0.06, 0.01, abs(r - 0.56)) * select(0.35, 0.78, tier >= 3.0);
        let spokes = smoothstep(0.14, 0.0, abs(sin(ang * petals * 0.5))) * smoothstep(0.92, 0.50, r) * smoothstep(0.32, 0.52, r) * select(0.0, 0.55, tier >= 3.0);
        let core_star = smoothstep(0.36, 0.0, r) * select(0.15, 0.55, tier >= 3.5);
        let m = clamp(outer + inner + spokes + core_star, 0.0, 1.0);
        if (m < 0.02) { discard; }
        let hdr = 1.25 + (tier - 2.0) * 0.42;
        let col = mix(in.color_a.rgb, in.color_b.rgb, clamp(inner * 0.6 + core_star, 0.0, 1.0));
        return vec4<f32>(col * hdr, m * in.color_a.a);
    }

    if (in.kind == 18u) {
        if (r > 1.0) { discard; }
        let ca = cos(cam.time * 1.15);
        let sa = sin(cam.time * 1.15);
        let p = vec2<f32>(in.uv.x * ca - in.uv.y * sa, in.uv.x * sa + in.uv.y * ca);
        let d_oct = max(abs(p.x) * 1.18 + abs(p.y) * 0.72, abs(p.y) * 0.92);
        let pulse = 0.85 + 0.15 * sin(cam.time * 5.2);
        let outer_halo = pow(max(0.0, 1.0 - r), 2.1) * (0.68 * pulse);
        if (d_oct > 0.78) {
            if (outer_halo < 0.03) { discard; }
            let halo_col = mix(in.color_a.rgb, in.color_b.rgb, 0.35 + 0.35 * sin(ang * 4.0 + cam.time * 2.5));
            return vec4<f32>(halo_col * (1.7 + in.aux * 0.6), outer_halo * in.color_a.a);
        }
        let facet1 = select(0.74, 1.28, p.x * 0.8 + p.y * 0.45 > 0.0);
        let facet2 = select(0.84, 1.18, p.x * p.y > 0.0);
        let ridge = smoothstep(0.075, 0.01, abs(p.x * 0.85 - p.y * 0.25)) * 0.55
                  + smoothstep(0.075, 0.01, abs(p.x * 0.40 + p.y * 0.60)) * 0.35;
        let core = smoothstep(0.45, 0.0, d_oct);
        let rim = smoothstep(0.62, 0.78, d_oct) * 0.75;
        let col = mix(in.color_a.rgb * facet1 * facet2, in.color_b.rgb, clamp(core * 0.65 + ridge + rim, 0.0, 1.0));
        return vec4<f32>(col * (1.55 + in.aux * 0.95), clamp(0.95 + outer_halo, 0.0, 1.0) * in.color_a.a);
    }

    // kind 14: Multi-VFX (Manipulators, HexShield, ReflectArc, RuneTrap, FrozenCrystal, RunicCursor)
    let sub = u32(round(in.aux));
    if (sub == 0u) {
        // Gather: inward spiraling tendrils
        if (r > 1.0) { discard; }
        let tendrils = smoothstep(0.45, 0.95, sin(ang * 6.0 + r * 9.0 + cam.time * 10.0));
        let mask = tendrils * smoothstep(1.0, 0.15, r) * smoothstep(0.05, 0.3, r);
        if (mask < 0.04) { discard; }
        return vec4<f32>(in.color_a.rgb * 2.0, mask * in.color_a.a);
    }
    if (sub == 1u) {
        // Hurl: directional kinetic shock cone (+x forward)
        let cone = smoothstep(0.12, 0.0, abs(abs(in.uv.y) - clamp((0.85 - in.uv.x) * 0.55, 0.0, 0.95))) * step(-0.7, in.uv.x) * step(in.uv.x, 0.88);
        let speed_lines = smoothstep(0.06, 0.0, abs(fract(in.uv.y * 3.5) - 0.5)) * smoothstep(1.0, 0.2, abs(in.uv.x)) * 0.45;
        let m = clamp(cone + speed_lines, 0.0, 1.0);
        if (m < 0.04) { discard; }
        return vec4<f32>(in.color_a.rgb * 2.1, m * in.color_a.a);
    }
    if (sub == 2u) {
        // Transmute: alchemical hexagonal flash ring
        let hd = hex_dist(in.uv);
        let ring = smoothstep(0.09, 0.0, abs(hd - 0.78)) + smoothstep(0.07, 0.0, abs(r - 0.52));
        if (ring < 0.05) { discard; }
        let col = mix(in.color_a.rgb, in.color_b.rgb, 0.5 + 0.5 * sin(ang * 3.0 + cam.time * 8.0));
        return vec4<f32>(col * 2.2, clamp(ring, 0.0, 1.0) * in.color_a.a);
    }
    if (sub == 3u) {
        // Redirect: curved telekinetic deflection arc (+x forward)
        if (r > 1.0 || in.uv.x < -0.15) { discard; }
        let arc = smoothstep(0.11, 0.0, abs(r - 0.78)) * smoothstep(-0.15, 0.35, in.uv.x);
        let inner = smoothstep(0.08, 0.0, abs(r - 0.56)) * smoothstep(0.0, 0.45, in.uv.x) * 0.6;
        let m = clamp(arc + inner, 0.0, 1.0);
        if (m < 0.04) { discard; }
        return vec4<f32>(in.color_a.rgb * 2.2, m * in.color_a.a);
    }
    if (sub == 4u) {
        // HexShield v3.8.4: 4 distinct visual tiers decoded from in.color_b.a (1.0..=4.0)
        if (r > 1.0) { discard; }
        let tier = clamp(round(in.color_b.a), 1.0, 4.0);
        if (tier < 1.5) {
            // Tier 1 (1x): classic thin translucent cyan-blue arcane sphere
            let rim = smoothstep(0.085, 0.0, abs(r - 0.90));
            let fill = 0.11 * smoothstep(1.0, 0.58, r);
            let a = clamp(rim * 0.88 + fill, 0.0, 1.0) * in.color_a.a;
            return vec4<f32>(in.color_a.rgb * (1.15 + rim * 0.95), a);
        } else if (tier < 2.5) {
            // Tier 2 (2x): double sapphire-turquoise ring with crisp hexagonal pattern
            let rim1 = smoothstep(0.085, 0.0, abs(r - 0.92));
            let rim2 = smoothstep(0.065, 0.0, abs(r - 0.78)) * 0.72;
            let gp = in.uv * 4.6;
            let hex_line = smoothstep(0.40, 0.48, hex_dist(fract(gp) - vec2<f32>(0.5, 0.5)));
            let fill = (0.14 + hex_line * 0.34) * smoothstep(1.0, 0.50, r);
            let a = clamp(rim1 * 0.95 + rim2 + fill, 0.0, 1.0) * in.color_a.a;
            let col = mix(in.color_a.rgb, in.color_b.rgb, clamp(rim2 * 0.7 + hex_line * 0.45, 0.0, 1.0));
            return vec4<f32>(col * (1.25 + rim1 * 1.05), a);
        } else if (tier < 3.5) {
            // Tier 3 (3x): bright cyan-violet runic aegis with rotating runic arcs & crystal facets
            let rim1 = smoothstep(0.085, 0.0, abs(r - 0.93));
            let rim2 = smoothstep(0.055, 0.0, abs(r - 0.79)) * 0.75;
            let a_rot = ang + cam.time * 2.2;
            let arcs = step(0.18, sin(a_rot * 6.0)) * smoothstep(0.075, 0.0, abs(r - 0.86)) * 0.85;
            let facet = smoothstep(0.06, 0.0, abs(hex_dist(in.uv) - 0.72)) * 0.55;
            let gp = in.uv * 5.2;
            let hex_line = smoothstep(0.39, 0.48, hex_dist(fract(gp) - vec2<f32>(0.5, 0.5)));
            let fill = (0.15 + hex_line * 0.34) * smoothstep(1.0, 0.42, r);
            let a = clamp(rim1 + rim2 + arcs + facet + fill, 0.0, 1.0) * in.color_a.a;
            let col = mix(in.color_a.rgb, in.color_b.rgb, clamp(arcs * 0.85 + facet * 0.7 + 0.25 * sin(a_rot * 3.0), 0.0, 1.0));
            return vec4<f32>(col * (1.35 + (rim1 + arcs) * 1.05), a);
        } else {
            // Tier 4 (4x): Imperial Bastion — multi-layered violet-gold hex dome with counter-rotating runic seals
            let rim1 = smoothstep(0.09, 0.0, abs(r - 0.94));
            let rim2 = smoothstep(0.055, 0.0, abs(r - 0.80)) * 0.82;
            let a_cw = ang + cam.time * 2.4;
            let a_ccw = ang - cam.time * 3.1;
            let seal_outer = step(0.22, sin(a_cw * 12.0)) * smoothstep(0.075, 0.0, abs(r - 0.87)) * 0.95;
            let seal_inner = step(0.26, cos(a_ccw * 8.0)) * smoothstep(0.065, 0.0, abs(r - 0.67)) * 0.75;
            let hex_crest = smoothstep(0.055, 0.0, abs(hex_dist(in.uv) - 0.78)) * 0.65;
            let gp = in.uv * 5.8;
            let hex_line = smoothstep(0.38, 0.48, hex_dist(fract(gp) - vec2<f32>(0.5, 0.5)));
            let pulse = 0.90 + 0.10 * sin(cam.time * 5.5 + r * 7.0);
            let fill = (0.18 + hex_line * 0.38) * smoothstep(1.0, 0.35, r) * pulse;
            let gold_w = clamp(seal_outer + seal_inner * 0.85 + hex_crest * 0.9 + rim1 * 0.55, 0.0, 1.0);
            let col = mix(in.color_a.rgb, in.color_b.rgb, gold_w);
            let a = clamp(rim1 + rim2 + seal_outer + seal_inner + hex_crest + fill, 0.0, 1.0) * in.color_a.a;
            return vec4<f32>(col * (1.45 + gold_w * 1.15), a);
        }
    }
    if (sub == 5u) {
        // ReflectArc: prismatic mirror shield ahead of mage (+x)
        if (r > 1.0 || in.uv.x < 0.05) { discard; }
        let arc = smoothstep(0.12, 0.0, abs(r - 0.84)) * smoothstep(0.05, 0.45, in.uv.x);
        if (arc < 0.04) { discard; }
        let prism = vec3<f32>(
            0.7 + 0.3 * sin(ang * 4.0 + cam.time * 8.0),
            0.7 + 0.3 * sin(ang * 4.0 + cam.time * 8.0 + 2.1),
            0.7 + 0.3 * sin(ang * 4.0 + cam.time * 8.0 + 4.2)
        );
        return vec4<f32>(prism * 2.2, arc * in.color_a.a);
    }
    if (sub == 6u) {
        // RuneTrap: pulsing center glyph + dashed trigger radius ring
        if (r > 1.0) { discard; }
        let dash = step(0.15, sin(ang * 14.0 + cam.time * 2.0));
        let ring = smoothstep(0.055, 0.0, abs(r - 0.88)) * dash;
        let glyph = smoothstep(0.24, 0.06, r) * (0.65 + 0.35 * sin(cam.time * 6.0));
        let m = clamp(ring * 0.75 + glyph, 0.0, 1.0);
        if (m < 0.04) { discard; }
        return vec4<f32>(in.color_a.rgb * 1.75, m * in.color_a.a);
    }
    if (sub == 7u) {
        // FrozenCrystal: translucent faceted ice block around frozen mage
        let d = max(abs(in.uv.x) * 1.15, abs(in.uv.y) * 0.95) + abs(in.uv.x) * 0.25;
        if (d > 1.0) { discard; }
        let edge = smoothstep(0.75, 1.0, d);
        let glint = smoothstep(0.12, 0.0, abs(in.uv.x - in.uv.y * 0.7)) * 0.55;
        let col = mix(vec3<f32>(0.42, 0.84, 1.0), vec3<f32>(0.94, 0.99, 1.0), clamp(edge + glint, 0.0, 1.0));
        return vec4<f32>(col * 1.25, (0.34 + edge * 0.52 + glint * 0.35) * in.color_a.a);
    }

    if (sub == 9u) {
        // BarrierDome: translucent hexagonal energy dome that dims as barrier_hp drops
        if (r > 1.0) { discard; }
        let rim = smoothstep(0.08, 0.0, abs(r - 0.94));
        let inner_ring = smoothstep(0.05, 0.0, abs(r - 0.84)) * 0.45;
        let gp = in.uv * 6.4;
        let hex_line = smoothstep(0.39, 0.48, hex_dist(fract(gp) - vec2<f32>(0.5, 0.5)));
        let pulse = 0.88 + 0.12 * sin(cam.time * 4.5 + r * 6.0);
        let fill = (0.10 + hex_line * 0.34) * smoothstep(1.0, 0.45, r) * pulse;
        let a = clamp(rim * 0.95 + inner_ring + fill, 0.0, 1.0) * in.color_a.a;
        let col = mix(in.color_a.rgb, in.color_b.rgb, clamp(rim * 0.65 + hex_line * 0.25, 0.0, 1.0));
        return vec4<f32>(col * (1.15 + rim * 1.15), a);
    }

    if (sub == 10u) {
        // Stasis Chrono-Dome: rotating gear/clockwork ticks + frost-cyan dome
        if (r > 1.0) { discard; }
        let rim = smoothstep(0.06, 0.0, abs(r - 0.94));
        let inner = smoothstep(0.04, 0.0, abs(r - 0.62)) * step(0.15, sin(ang * 12.0 + cam.time * 1.2));
        let hand1 = smoothstep(0.035, 0.0, sd_seg(in.uv, vec2<f32>(0.0), vec2<f32>(cos(cam.time * 0.6) * 0.55, sin(cam.time * 0.6) * 0.55)));
        let fill = smoothstep(1.0, 0.2, r) * 0.14;
        let a = clamp(rim + inner * 0.8 + hand1 * 0.9 + fill, 0.0, 1.0) * in.color_a.a;
        return vec4<f32>(mix(in.color_a.rgb, in.color_b.rgb, rim + hand1) * 1.5, a);
    }

    if (sub == 11u) {
        // Levitator Anti-Gravity Field: upward rippling chevrons inside violet aura
        if (r > 1.0) { discard; }
        let rim = smoothstep(0.07, 0.0, abs(r - 0.92));
        let wave = smoothstep(0.45, 0.98, sin((in.uv.y - cam.time * 2.2) * 14.0)) * smoothstep(0.92, 0.2, r) * 0.45;
        let a = clamp(rim * 0.85 + wave + 0.10 * smoothstep(1.0, 0.3, r), 0.0, 1.0) * in.color_a.a;
        return vec4<f32>(in.color_a.rgb * 1.65, a);
    }

    if (sub == 12u || sub == 13u) {
        // Anchor Beacon (12) / Expanding Burst Starburst Ring (13)
        if (r > 1.0) { discard; }
        let ring = smoothstep(0.09, 0.0, abs(r - 0.86));
        let star = smoothstep(0.32, 0.98, sin(ang * 6.0 + cam.time * 7.0)) * smoothstep(0.95, 0.2, r) * 0.42;
        let a = clamp(ring + star, 0.0, 1.0) * in.color_a.a;
        if (a < 0.04) { discard; }
        return vec4<f32>(mix(in.color_a.rgb, in.color_b.rgb, ring) * 1.85, a);
    }

    if (sub == 14u) {
        // Portal Twin Ring: swirling cyan/violet dimensional vortex gate
        if (r > 1.0) { discard; }
        let outer = smoothstep(0.10, 0.0, abs(r - 0.86));
        let swirl = smoothstep(0.35, 0.98, sin(ang * 5.0 - cam.time * 8.0 + r * 6.0)) * smoothstep(0.88, 0.22, r);
        let core = smoothstep(0.42, 0.0, r) * 0.55;
        let a = clamp(outer * 0.95 + swirl * 0.65 + core, 0.0, 1.0) * in.color_a.a;
        if (a < 0.04) { discard; }
        let col = mix(in.color_a.rgb, in.color_b.rgb, clamp(outer + swirl * 0.4, 0.0, 1.0));
        return vec4<f32>(col * 1.9, a);
    }

    if (sub == 15u) {
        // BlackHole Accretion Disk & Singularity Event Horizon
        if (r > 1.0) { discard; }
        let horizon = smoothstep(0.36, 0.24, r);
        let lens = smoothstep(0.08, 0.0, abs(r - 0.40));
        let disk = smoothstep(0.18, 0.0, abs(r - 0.68)) * (0.65 + 0.35 * sin(ang * 6.0 - cam.time * 10.0));
        let a = clamp(horizon * 0.96 + lens * 0.95 + disk * 0.85, 0.0, 1.0) * in.color_a.a;
        let col = mix(mix(in.color_a.rgb * 2.1, in.color_b.rgb * 2.4, lens), vec3<f32>(0.02, 0.0, 0.05), horizon);
        return vec4<f32>(col, a);
    }

    if (sub == 16u) {
        // Maelstrom Swirling Funnel Vortex
        let taper = mix(0.28, 0.95, clamp(0.5 - in.uv.y * 0.5, 0.0, 1.0));
        let dx = abs(in.uv.x) / taper;
        if (dx > 1.0) { discard; }
        let band = smoothstep(0.30, 0.95, sin((in.uv.y * 12.0 - cam.time * 11.0) + in.uv.x * 5.0));
        let edge = smoothstep(1.0, 0.45, dx);
        let a = clamp((0.28 + band * 0.62) * edge, 0.0, 1.0) * in.color_a.a;
        if (a < 0.04) { discard; }
        return vec4<f32>(mix(in.color_a.rgb, in.color_b.rgb, band) * 1.7, a);
    }

    if (sub == 17u) {
        // Domain Grand Arena Aura (340px physics-altering circle)
        if (r > 1.0) { discard; }
        let rim = smoothstep(0.035, 0.0, abs(r - 0.96));
        let runes = smoothstep(0.025, 0.0, abs(r - 0.89)) * step(0.1, sin(ang * 24.0 + cam.time * 1.8));
        let fill = smoothstep(1.0, 0.3, r) * 0.075;
        let a = clamp(rim * 0.88 + runes * 0.65 + fill, 0.0, 1.0) * in.color_a.a;
        return vec4<f32>(mix(in.color_a.rgb, in.color_b.rgb, rim) * 1.55, a);
    }

    if (sub == 18u) {
        // Devour Arcane Suction Cone
        if (r > 1.0) { discard; }
        let cone = step(-0.25, in.uv.x) * smoothstep(0.95, 0.4, abs(atan2(in.uv.y, max(in.uv.x, 0.001))));
        let wave = smoothstep(0.35, 0.98, sin(r * 16.0 + cam.time * 14.0));
        let a = cone * (0.28 + wave * 0.62) * smoothstep(1.0, 0.15, r) * in.color_a.a;
        if (a < 0.04) { discard; }
        return vec4<f32>(mix(in.color_a.rgb, in.color_b.rgb, wave) * 1.85, a);
    }

    if (sub == 19u) {
        // Golem Faceted Silhouette with glowing eye-core
        let d = max(abs(in.uv.x) * 1.05, abs(in.uv.y) * 0.95) + abs(in.uv.x * in.uv.y) * 0.35;
        if (d > 1.0) { discard; }
        let rim = smoothstep(0.76, 1.0, d);
        let core = smoothstep(0.26, 0.06, length(in.uv - vec2<f32>(0.0, -0.18)));
        let col = mix(in.color_a.rgb * (0.75 + rim * 0.45), in.color_b.rgb * 2.2, core);
        return vec4<f32>(col, in.color_a.a);
    }

    if (sub == 20u) {
        // 3v1 Solo Boss Crimson-Gold Aura Ring & Royal Crown Halo (v3.9.1 GUI-only)
        if (r > 1.0) { discard; }
        let pulse = 0.88 + 0.12 * sin(cam.time * 4.2);
        let outer_ring = smoothstep(0.065, 0.0, abs(r - 0.86)) * (0.68 + 0.32 * sin(ang * 6.0 + cam.time * 2.4));
        let inner_ring = smoothstep(0.045, 0.0, abs(r - 0.68)) * 0.52;
        let aura_fill = smoothstep(0.92, 0.30, r) * 0.13 * pulse;
        // Crisp 3-point golden crown silhouette above mage head (in.uv.y in [-0.95, -0.48])
        let cy = in.uv.y + 0.68;
        let cx = abs(in.uv.x);
        let crown_band = step(cx, 0.34) * smoothstep(0.11, 0.04, abs(cy - 0.06));
        let peak_mid = smoothstep(0.07, 0.0, cx) * step(-0.20, cy) * step(cy, 0.06);
        let peak_side = smoothstep(0.065, 0.0, abs(cx - 0.24)) * step(-0.14, cy) * step(cy, 0.06);
        let crown = clamp(crown_band + peak_mid + peak_side, 0.0, 1.0);
        let a = clamp((outer_ring * 0.88 + inner_ring + aura_fill + crown * 0.96) * in.color_a.a, 0.0, 1.0);
        if (a < 0.03) { discard; }
        let ring_col = mix(in.color_a.rgb, in.color_b.rgb, outer_ring * 0.55 + 0.25);
        let col = mix(ring_col * 1.45, in.color_b.rgb * 1.95, crown);
        return vec4<f32>(col, a);
    }

    if (sub == 21u) {
        // v4.6.0 Faceted Hexagonal Crystal / Shield Shatter Shard
        let hd = hex_dist(vec2<f32>(in.uv.x * 1.15, in.uv.y * 0.92));
        if (hd > 0.92) { discard; }
        let rim = smoothstep(0.55, 0.90, hd);
        let facet = select(0.82, 1.24, in.uv.x * 0.7 + in.uv.y * 0.5 > 0.0);
        let core = smoothstep(0.55, 0.0, hd);
        let col = mix(in.color_a.rgb * facet, in.color_b.rgb, clamp(rim * 0.7 + core * 0.35, 0.0, 1.0));
        let a = smoothstep(0.92, 0.68, hd) * in.color_a.a;
        if (a < 0.03) { discard; }
        return vec4<f32>(col * 1.55, a);
    }

    if (sub == 22u) {
        // v4.6.0 Terrain Combat Decal (color_b.a encodes kind: 0=Scorch, 1=Frost, 2=Acid, 3=ArcaneBurn)
        if (r > 1.0) { discard; }
        let dkind = u32(round(in.color_b.a));
        let jagged = 0.80 + 0.16 * sin(ang * 5.0 + in.uv.x * 4.0) + 0.08 * cos(ang * 9.0);
        let edge = smoothstep(jagged, jagged * 0.25, r);
        if (edge < 0.04) { discard; }
        if (dkind == 0u) {
            // Charred dark soot with cooling ember rim
            let rim_glow = smoothstep(0.24, 0.0, abs(r - jagged * 0.68)) * in.color_a.a;
            let soot = vec3<f32>(0.04, 0.03, 0.035);
            let ember = vec3<f32>(1.15, 0.36, 0.08) * rim_glow * 1.2;
            let col = soot + ember;
            return vec4<f32>(col, edge * (0.62 * in.color_a.a + rim_glow * 0.32));
        } else if (dkind == 1u) {
            // Frost / crystalline ice rime
            let crystal = 0.65 + 0.35 * abs(sin(ang * 6.0));
            let col = mix(vec3<f32>(0.55, 0.86, 1.0), vec3<f32>(0.90, 0.98, 1.0), crystal * edge);
            return vec4<f32>(col * 1.15, edge * 0.58 * in.color_a.a);
        } else if (dkind == 2u) {
            // Dull toxic-green acid corrosion mark
            let pit = smoothstep(0.55, 0.1, r);
            let col = mix(vec3<f32>(0.18, 0.44, 0.12), vec3<f32>(0.42, 0.86, 0.20), pit * 0.65);
            return vec4<f32>(col * 1.05, edge * 0.56 * in.color_a.a);
        } else {
            // Violet-gold arcane burn scar
            let scar = smoothstep(0.22, 0.0, abs(r - jagged * 0.58));
            let col = mix(vec3<f32>(0.24, 0.08, 0.38), vec3<f32>(0.98, 0.78, 0.32) * 1.35, scar);
            return vec4<f32>(col, edge * 0.64 * in.color_a.a);
        }
    }

    // sub == 8: Informative Runic 2D Cursor Reticle
    if (r > 1.0) { discard; }
    let ring = smoothstep(0.11, 0.0, abs(r - 0.74));
    let ticks = (smoothstep(0.07, 0.0, abs(in.uv.x)) + smoothstep(0.07, 0.0, abs(in.uv.y))) * step(0.32, r) * step(r, 0.96);
    let dot_c = smoothstep(0.16, 0.06, r);
    let m = clamp(ring * 0.9 + ticks * 0.75 + dot_c, 0.0, 1.0);
    if (m < 0.04) { discard; }
    return vec4<f32>(in.color_a.rgb * 1.85, m * in.color_a.a);
}
