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
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r = length(in.uv);
    let ang = atan2(in.uv.y, in.uv.x);

    // kind 0: Cohesive fluid metaball droplet / glowing elemental orb / projectile
    if (in.kind == 0u) {
        if (r > 1.0) { discard; }
        let core = pow(1.0 - r, 1.35);
        let col = mix(in.color_a.rgb, in.color_b.rgb, smoothstep(0.35, 0.95, core));
        let alpha = smoothstep(1.0, 0.25, r) * in.color_a.a;
        return vec4<f32>(col * (1.0 + core * in.aux), alpha);
    }

    // kind 1: Single-Hand Procedural Runic Mandala
    if (in.kind == 1u) {
        if (r > 1.0) { discard; }
        let a1 = ang + cam.time * 3.2;
        let ring1 = smoothstep(0.06, 0.0, abs(r - 0.85));
        let ring2 = smoothstep(0.05, 0.0, abs(r - 0.56));
        let runes = step(0.35, sin(a1 * 12.0)) * smoothstep(0.11, 0.0, abs(r - 0.71));
        let star = smoothstep(0.06, 0.0, abs(r - (0.36 + 0.14 * cos(a1 * 6.0))));
        let m = clamp(ring1 + ring2 + runes * 0.9 + star, 0.0, 1.0);
        if (m < 0.05) { discard; }
        return vec4<f32>(in.color_a.rgb * 1.85, m * in.color_a.a);
    }

    // kind 2: Dual Counter-Rotating Resonance Mandala (Dual-Cast Weaving!)
    if (in.kind == 2u) {
        if (r > 1.0) { discard; }
        let a_cw = ang + cam.time * 4.5;
        let a_ccw = ang - cam.time * 5.2;
        let outer = smoothstep(0.055, 0.0, abs(r - 0.90)) + step(0.3, sin(a_cw * 16.0)) * smoothstep(0.09, 0.0, abs(r - 0.76));
        let inner = smoothstep(0.055, 0.0, abs(r - 0.52)) + smoothstep(0.06, 0.0, abs(r - (0.36 + 0.14 * cos(a_ccw * 8.0))));
        let core = pow(max(0.0, 1.0 - r * 2.5), 2.0);
        let grad = 0.5 + 0.5 * sin(ang * 2.0 + cam.time * 3.0);
        let col = mix(in.color_a.rgb, in.color_b.rgb, grad);
        let m = clamp(outer + inner + core, 0.0, 1.0);
        if (m < 0.05) { discard; }
        return vec4<f32>(col * 2.4, m * in.color_a.a);
    }

    // kind 3: Beam / Lightning / Staff / Cape Segment
    if (in.kind == 3u) {
        let edge = 1.0 - abs(in.uv.y);
        if (edge <= 0.0) { discard; }
        let core = pow(edge, 1.8);
        let col = mix(in.color_a.rgb, in.color_b.rgb, core * 0.55);
        return vec4<f32>(col * (1.0 + in.aux), core * in.color_a.a);
    }

    // kind 4: Subtle Semi-Transparent Ring / Shield Dome / Zone / GravityWell / Reticle
    if (in.kind == 4u) {
        if (r > 1.0) { discard; }
        let thickness = max(0.05, in.aux);
        let ring = smoothstep(thickness, 0.0, abs(r - 0.88));
        let fill = (1.0 - r) * 0.08;
        let a = clamp(ring * 0.85 + fill, 0.0, 1.0) * in.color_a.a;
        return vec4<f32>(in.color_a.rgb * (1.0 + ring * 0.9), a);
    }

    // kind 5: Solid rect (HP / Mana / Shield bar)
    if (in.kind == 5u) {
        return in.color_a;
    }

    // kind 6: Detailed Hooded Mage Silhouette with crisp dark outline & glowing eyes!
    // in.uv.y: -1 = top of hood, +1 = bottom of robe; in.aux = facing (+1 right, -1 left)
    let x = in.uv.x;
    let y = in.uv.y;
    let head_d = length(vec2<f32>(x * 1.15, (y + 0.48) * 1.15));
    let robe_half_w = mix(0.28, 0.68, clamp((y + 0.25) / 1.25, 0.0, 1.0));
    let in_robe = y > -0.25 && y < 0.95 && abs(x) < robe_half_w;
    let in_hood = head_d < 0.44;
    let in_body = in_robe || in_hood;
    if (!in_body) {
        // Soft outer silhouette outline for crystal-clear readability on any background
        let outline_robe = y > -0.32 && y < 1.0 && abs(x) < robe_half_w + 0.11;
        let outline_hood = head_d < 0.54;
        if (outline_robe || outline_hood) {
            return vec4<f32>(0.05, 0.06, 0.10, 0.92);
        }
        discard;
    }

    var col = in.color_a.rgb * (0.78 + 0.28 * (1.0 - abs(x)));
    // Dark shadowy face inside hood + glowing arcane eyes
    let face_d = length(vec2<f32>((x - in.aux * 0.08) * 1.5, (y + 0.44) * 1.6));
    if (face_d < 0.34) {
        col = vec3<f32>(0.05, 0.05, 0.09);
        let eye1 = length(vec2<f32>(x - in.aux * 0.14, y + 0.46));
        let eye2 = length(vec2<f32>(x - in.aux * 0.02, y + 0.46));
        if (eye1 < 0.075 || eye2 < 0.075) {
            return vec4<f32>(in.color_b.rgb * 2.2, 1.0);
        }
    }
    // Golden robe trim sash
    if (abs(y - 0.18) < 0.07 && abs(x) < robe_half_w - 0.05) {
        col = mix(col, vec3<f32>(0.98, 0.85, 0.45), 0.7);
    }
    return vec4<f32>(col, 1.0);
}
