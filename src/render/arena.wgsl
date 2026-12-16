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
    biome_id: u32,
    weather_id: u32,
    _pad0: u32,
    _pad1: u32,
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

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Crisp cellular crack network for damaged terrain (hp_ratio < 0.85)
fn crack_pattern(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let g = vec2<f32>(f32(x), f32(y));
            let o = vec2<f32>(
                hash21(i + g),
                hash21(i + g + vec2<f32>(37.2, 17.9))
            );
            let r = g + o - f;
            let d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    return sqrt(d2) - sqrt(d1);
}

// Smooth soft-penumbra 2D raymarched shadow
fn shadow_factor(from_w: vec2<f32>, to_w: vec2<f32>) -> f32 {
    let steps = 10;
    var vis = 1.0;
    for (var s = 1; s < steps; s = s + 1) {
        let t = 0.08 + (f32(s) / f32(steps)) * 0.84;
        let p = mix(from_w, to_w, t);
        let uv = p / cam.world_size;
        if (uv.x >= 0.001 && uv.x <= 0.999 && uv.y >= 0.001 && uv.y <= 0.999) {
            let samp = textureSampleLevel(terrain_tex, terrain_sampler, uv, 0.0);
            if (samp.a > 0.002) {
                vis = vis * 0.62;
            }
        }
    }
    return max(vis, 0.24);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let cam_p = cam.cam_pos + vec2<f32>(cam.shake_x, cam.shake_y);
    let world_xy = cam_p + (in.uv - vec2<f32>(0.5, 0.5)) * cam.cam_size;
    let w_uv = world_xy / cam.world_size;
    let y_t = clamp(w_uv.y, 0.0, 1.0);

    // 1. Biome + TimeOfDay atmospheric sky gradient
    var sky_top = vec3<f32>(0.05, 0.07, 0.17);
    var sky_bot = vec3<f32>(0.20, 0.12, 0.24);
    var layer_far = vec3<f32>(0.09, 0.10, 0.20);
    var layer_mid = vec3<f32>(0.07, 0.08, 0.16);
    var layer_near = vec3<f32>(0.05, 0.06, 0.12);
    var ambient = 0.72;

    if (cam.tod < 0.5) {
        sky_top = vec3<f32>(0.14, 0.34, 0.64);
        sky_bot = vec3<f32>(0.52, 0.68, 0.86);
        layer_far = vec3<f32>(0.30, 0.42, 0.58);
        layer_mid = vec3<f32>(0.22, 0.32, 0.46);
        layer_near = vec3<f32>(0.16, 0.23, 0.35);
        ambient = 0.94;
    } else if (cam.tod > 1.5) {
        sky_top = vec3<f32>(0.012, 0.018, 0.052);
        sky_bot = vec3<f32>(0.042, 0.050, 0.115);
        layer_far = vec3<f32>(0.028, 0.036, 0.082);
        layer_mid = vec3<f32>(0.020, 0.026, 0.062);
        layer_near = vec3<f32>(0.015, 0.018, 0.044);
        ambient = 0.44;
    }

    // Subtle biome atmosphere tinting
    if (cam.biome_id == 1u) {
        // Obsidian Magma Rift: warm volcanic glow from below
        sky_bot = mix(sky_bot, vec3<f32>(0.42, 0.12, 0.06), 0.55);
        layer_far = mix(layer_far, vec3<f32>(0.18, 0.07, 0.06), 0.5);
        layer_near = mix(layer_near, vec3<f32>(0.11, 0.04, 0.05), 0.5);
    } else if (cam.biome_id == 2u) {
        // Sunken Flooded Temple: deep teal-aquamarine haze
        sky_bot = mix(sky_bot, vec3<f32>(0.08, 0.24, 0.28), 0.48);
        layer_far = mix(layer_far, vec3<f32>(0.06, 0.16, 0.22), 0.45);
    } else if (cam.biome_id == 3u) {
        // Shattered Sky Islands: crisp cerulean/lavender horizon
        sky_bot = mix(sky_bot, vec3<f32>(0.24, 0.30, 0.48), 0.35);
    } else if (cam.biome_id == 4u) {
        // Alchemical Vault: toxic-emerald / arcane-indigo glow
        sky_bot = mix(sky_bot, vec3<f32>(0.12, 0.22, 0.16), 0.45);
        layer_far = mix(layer_far, vec3<f32>(0.07, 0.13, 0.12), 0.45);
    } else if (cam.biome_id == 5u) {
        // Frozen Glacier Citadel: crisp arctic cyan/indigo twilight
        sky_top = mix(sky_top, vec3<f32>(0.03, 0.09, 0.20), 0.55);
        sky_bot = mix(sky_bot, vec3<f32>(0.14, 0.34, 0.46), 0.52);
        layer_far = mix(layer_far, vec3<f32>(0.12, 0.26, 0.38), 0.55);
        layer_mid = mix(layer_mid, vec3<f32>(0.09, 0.20, 0.32), 0.55);
        layer_near = mix(layer_near, vec3<f32>(0.06, 0.14, 0.24), 0.55);
    } else if (cam.biome_id == 6u) {
        // Obsidian Prism Sanctum: deep obsidian-violet & magenta prism glow
        sky_top = mix(sky_top, vec3<f32>(0.04, 0.02, 0.11), 0.65);
        sky_bot = mix(sky_bot, vec3<f32>(0.22, 0.09, 0.30), 0.55);
        layer_far = mix(layer_far, vec3<f32>(0.10, 0.05, 0.18), 0.60);
        layer_mid = mix(layer_mid, vec3<f32>(0.07, 0.04, 0.13), 0.60);
        layer_near = mix(layer_near, vec3<f32>(0.05, 0.02, 0.09), 0.60);
    }

    var base_col = mix(sky_top, sky_bot, pow(y_t, 0.85));

    // Moon / Sun celestial body in upper sky (parallax-anchored)
    let celestial_uv = vec2<f32>(in.uv.x - (cam_p.x / cam.world_size.x - 0.5) * 0.12, in.uv.y);
    let cel_pos = vec2<f32>(0.76, 0.20);
    let cel_d = length((celestial_uv - cel_pos) * vec2<f32>(1.6, 1.0));
    if (cam.tod < 0.5) {
        let sun_disc = smoothstep(0.065, 0.045, cel_d);
        let sun_halo = exp(-cel_d * 10.0) * 0.45;
        base_col = base_col + vec3<f32>(1.0, 0.92, 0.72) * (sun_disc * 0.85 + sun_halo);
    } else {
        let moon_disc = smoothstep(0.048, 0.036, cel_d);
        let moon_halo = exp(-cel_d * 12.0) * 0.28;
        let moon_col = select(vec3<f32>(0.96, 0.82, 0.72), vec3<f32>(0.78, 0.86, 1.0), cam.tod > 1.5);
        base_col = base_col + moon_col * (moon_disc * 0.9 + moon_halo);
    }

    // Crisp twinkling stars in Dusk / Night
    if (cam.tod > 0.5 && y_t < 0.72) {
        let star_p = (world_xy - cam_p * 0.78) * 0.042;
        let star_cell = floor(star_p);
        let star_f = fract(star_p);
        let h = hash21(star_cell);
        if (h > 0.915) {
            let jx = 0.2 + 0.6 * hash21(star_cell + vec2<f32>(17.3, 41.7));
            let jy = 0.2 + 0.6 * hash21(star_cell + vec2<f32>(93.1, 11.9));
            let d = length(star_f - vec2<f32>(jx, jy));
            let star_r = mix(0.04, 0.08, hash21(star_cell + vec2<f32>(5.2, 7.8)));
            let dot_mask = smoothstep(star_r, star_r * 0.15, d);
            let tw = 0.52 + 0.48 * sin(cam.time * (1.8 + h * 3.2) + h * 90.0);
            let night_fade = select(0.55, 1.0, cam.tod > 1.5);
            base_col = base_col + vec3<f32>(0.86, 0.91, 1.0) * (dot_mask * tw * night_fade * (1.0 - y_t));
        }
    }

    // 3-Layer Biome-Aware Parallax Background Silhouettes
    let p_far_x = (world_xy.x - cam_p.x * 0.72) * 0.0022;
    let p_mid_x = (world_xy.x - cam_p.x * 0.52) * 0.0040;
    let p_near_x = (world_xy.x - cam_p.x * 0.30) * 0.0062;

    var ridge_far = 0.52 + 0.08 * sin(p_far_x) + 0.04 * cos(p_far_x * 2.9 + 1.1);
    var ridge_mid = 0.64 + 0.06 * sin(p_mid_x + 1.4) + 0.03 * cos(p_mid_x * 3.1);
    var ridge_near = 0.75 + 0.045 * sin(p_near_x + 2.6) + 0.025 * sin(p_near_x * 2.7);

    if (cam.biome_id == 0u || cam.biome_id == 4u) {
        // Distant arcane spires & cathedral towers
        let spire_cell = fract(p_far_x * 0.65);
        let spire_h = step(0.42, spire_cell) * step(spire_cell, 0.58) * 0.14 * (1.0 - abs(spire_cell - 0.5) * 11.0);
        ridge_far = ridge_far - max(0.0, spire_h);
        let arch_col = step(0.44, fract(p_mid_x * 0.55)) * step(fract(p_mid_x * 0.55), 0.56);
        ridge_mid = ridge_mid - arch_col * 0.08;
    } else if (cam.biome_id == 1u) {
        // Jagged volcanic crags
        ridge_far = ridge_far - abs(sin(p_far_x * 1.9)) * 0.09;
        ridge_mid = ridge_mid - abs(cos(p_mid_x * 2.4)) * 0.06;
    } else if (cam.biome_id == 2u) {
        // Sunken temple colonnade arches
        let col_m = smoothstep(0.18, 0.14, abs(fract(p_mid_x * 0.6) - 0.5));
        ridge_mid = ridge_mid - col_m * 0.10;
    } else if (cam.biome_id == 3u) {
        // Floating sky-island silhouettes
        let isl_x = fract(p_far_x * 0.45) - 0.5;
        let isl_y = y_t - (0.36 + 0.08 * sin(floor(p_far_x * 0.45) * 3.7));
        if (abs(isl_x) < 0.16 && isl_y > 0.0 && isl_y < (0.06 * (1.0 - abs(isl_x) * 5.8))) {
            base_col = mix(base_col, layer_far, 0.68);
        }
    } else if (cam.biome_id == 5u) {
        // Frozen Glacier Citadel: Aurora Borealis ribbons + sharp glacial peaks
        if (y_t < 0.58) {
            let ax = p_far_x * 1.15 + sin(y_t * 7.0 + cam.time * 0.45) * 0.55;
            let band = exp(-pow((y_t - (0.20 + 0.07 * sin(ax * 1.6 + cam.time * 0.35))) * 11.0, 2.0));
            let curtain = 0.5 + 0.5 * sin(ax * 5.2 - cam.time * 0.7);
            let aurora_col = mix(vec3<f32>(0.15, 0.95, 0.68), vec3<f32>(0.38, 0.55, 1.0), 0.45 + 0.45 * sin(ax));
            base_col = base_col + aurora_col * (band * curtain * 0.28);
        }
        ridge_far = ridge_far - abs(sin(p_far_x * 1.45 + 0.3)) * 0.13;
        ridge_mid = ridge_mid - abs(cos(p_mid_x * 1.85)) * 0.08;
        ridge_near = ridge_near - abs(sin(p_near_x * 2.2)) * 0.05;
    } else if (cam.biome_id == 6u) {
        // Obsidian Prism Sanctum: tall obsidian monoliths & floating prism diamonds
        let mono_f = fract(p_far_x * 0.55);
        let mono_h = step(0.40, mono_f) * step(mono_f, 0.60) * 0.16;
        ridge_far = ridge_far - mono_h;
        let mono_m = fract(p_mid_x * 0.48);
        let mono_mh = step(0.43, mono_m) * step(mono_m, 0.57) * 0.11;
        ridge_mid = ridge_mid - mono_mh;
        let px = fract(p_far_x * 0.50) - 0.5;
        let py = y_t - (0.30 + 0.05 * sin(cam.time * 0.9 + floor(p_far_x * 0.50) * 2.3));
        if (abs(px) * 4.5 + abs(py) * 9.0 < 0.28) {
            base_col = mix(base_col, vec3<f32>(0.55, 0.24, 0.86), 0.40);
        }
    }

    if (y_t > ridge_far) {
        base_col = mix(base_col, layer_far, 0.68);
    }
    if (y_t > ridge_mid) {
        base_col = mix(base_col, layer_mid, 0.76);
    }
    if (y_t > ridge_near) {
        base_col = mix(base_col, layer_near, 0.84);
    }

    // Subtle weather overlay in sky (1=Rain, 2=Windstorm, 3=Ashfall)
    if (cam.weather_id == 1u) {
        let rp = vec2<f32>(world_xy.x * 0.06 + world_xy.y * 0.018, world_xy.y * 0.012 - cam.time * 14.0);
        let rc = floor(rp);
        let rf = fract(rp);
        if (hash21(rc) > 0.88 && abs(rf.x - 0.5) < 0.08 && rf.y < 0.65) {
            base_col = base_col + vec3<f32>(0.22, 0.30, 0.42) * 0.42;
        }
    } else if (cam.weather_id == 2u) {
        let wp = vec2<f32>(world_xy.x * 0.008 - cam.time * 2.8, world_xy.y * 0.045);
        let streak = smoothstep(0.76, 0.95, noise2(wp)) * 0.16;
        base_col = base_col + vec3<f32>(0.55, 0.66, 0.82) * streak;
    } else if (cam.weather_id == 3u) {
        let ap = vec2<f32>(world_xy.x * 0.035 + sin(cam.time + world_xy.y * 0.01) * 0.8, world_xy.y * 0.035 - cam.time * 1.6);
        let ac = floor(ap);
        let af = fract(ap);
        if (hash21(ac) > 0.94 && length(af - vec2<f32>(0.5, 0.5)) < 0.14) {
            let glow = 0.5 + 0.5 * sin(cam.time * 5.0 + hash21(ac) * 40.0);
            base_col = base_col + vec3<f32>(1.0, 0.45, 0.16) * (0.45 * glow);
        }
    }

    // 2. Destructible terrain decoded from Rgba8Unorm metadata texture
    // R = material_id (0..7), G = hp_ratio (0..1), B = air_mask (bits 0..3), A = cell_var (0=empty)
    var is_solid = false;
    var emissive = vec3<f32>(0.0, 0.0, 0.0);
    if (w_uv.x >= 0.0 && w_uv.x <= 1.0 && w_uv.y >= 0.0 && w_uv.y <= 1.0) {
        let samp = textureSample(terrain_tex, terrain_sampler, w_uv);
        if (samp.a > 0.002) {
            is_solid = true;
            let mat_id = u32(round(samp.r * 255.0));
            let hp_ratio = samp.g;
            let air_mask = u32(round(samp.b * 255.0));
            let top_air = (air_mask & 1u) != 0u;
            let bot_air = (air_mask & 2u) != 0u;
            let left_air = (air_mask & 4u) != 0u;
            let right_air = (air_mask & 8u) != 0u;
            let cell_f = fract(world_xy * 0.25);
            let n_fine = noise2(world_xy * 0.14);
            let n_med = noise2(world_xy * 0.045);

            var mat_col = vec3<f32>(0.42, 0.45, 0.52);

            if (mat_id == 1u) {
                // Soil: layered earthy grain + biome top crust (emerald moss / charred crust / wet silt)
                let strata = sin(world_xy.y * 0.16 + n_med * 3.0) * 0.08;
                let pebble = hash21(floor(world_xy * 0.22)) * 0.14;
                mat_col = vec3<f32>(0.36, 0.25, 0.17) * (0.86 + strata + pebble + n_fine * 0.16);
                if (top_air) {
                    var crust_col = vec3<f32>(0.18, 0.56, 0.28); // Emerald moss (Grand Mage Spire / Sky)
                    if (cam.biome_id == 1u) {
                        crust_col = vec3<f32>(0.28, 0.14, 0.10); // Charred volcanic crust
                        emissive = emissive + vec3<f32>(0.18, 0.04, 0.01) * (1.0 - cell_f.y);
                    } else if (cam.biome_id == 2u) {
                        crust_col = vec3<f32>(0.16, 0.40, 0.36); // Damp temple moss/silt
                    } else if (cam.biome_id == 4u) {
                        crust_col = vec3<f32>(0.24, 0.46, 0.22); // Alchemical lichen
                    }
                    let top_blend = smoothstep(0.95, 0.15, cell_f.y);
                    mat_col = mix(mat_col, crust_col * (0.9 + n_fine * 0.25), top_blend * 0.92);
                }
            } else if (mat_id == 2u) {
                // Stone: multi-tone hewn ashlar masonry with dark mortar seams
                let row = floor(world_xy.y / 14.0);
                let bx = (world_xy.x + (row % 2.0) * 16.0) / 32.0;
                let by = world_xy.y / 14.0;
                let bid = vec2<f32>(floor(bx), row);
                let bf = vec2<f32>(fract(bx), fract(by));
                let tone = 0.84 + hash21(bid) * 0.24;
                let seam = smoothstep(0.0, 0.07, bf.x) * smoothstep(0.0, 0.11, bf.y);
                let block_bevel = mix(0.88, 1.08, 1.0 - bf.y);
                mat_col = vec3<f32>(0.38, 0.41, 0.49) * tone * block_bevel * (0.72 + 0.28 * seam) * (0.92 + n_fine * 0.16);
            } else if (mat_id == 3u) {
                // Bedrock: dark volcanic basalt + faint purple-gold arcane rune veins
                let vein_d = crack_pattern(world_xy * 0.028);
                let vein = smoothstep(0.07, 0.015, vein_d);
                mat_col = vec3<f32>(0.11, 0.12, 0.17) * (0.85 + n_fine * 0.30);
                let vein_col = mix(vec3<f32>(0.48, 0.22, 0.85), vec3<f32>(0.92, 0.72, 0.28), n_med);
                emissive = emissive + vein_col * (vein * 0.28);
            } else if (mat_id == 4u) {
                // Ice: translucent faceted crystals with diagonal cold specular streaks
                let facet = crack_pattern(world_xy * 0.055);
                let diag = sin((world_xy.x + world_xy.y) * 0.14 + n_med * 2.0);
                let glint = smoothstep(0.72, 0.96, diag) * 0.32;
                mat_col = mix(vec3<f32>(0.38, 0.76, 0.96), vec3<f32>(0.76, 0.94, 1.0), clamp(facet * 1.4, 0.0, 1.0));
                mat_col = mat_col + vec3<f32>(0.25, 0.32, 0.40) * glint;
                if (top_air || left_air || right_air) {
                    mat_col = mix(mat_col, vec3<f32>(0.92, 0.98, 1.0), 0.55);
                }
            } else if (mat_id == 5u) {
                // Metal: riveted steel plates with specular sheen & faint electric shimmer
                let px = fract(world_xy.x / 28.0);
                let py = fract(world_xy.y / 28.0);
                let plate_seam = select(1.0, 0.68, px < 0.06 || py < 0.06);
                let rivet_d = length(vec2<f32>(abs(px - 0.5) - 0.36, abs(py - 0.5) - 0.36));
                let rivet = smoothstep(0.07, 0.03, rivet_d);
                let sheen = 0.85 + 0.26 * sin((world_xy.x - world_xy.y) * 0.08 + cam.time * 0.6);
                mat_col = vec3<f32>(0.48, 0.54, 0.64) * plate_seam * sheen + vec3<f32>(0.18, 0.20, 0.24) * rivet;
                let elec = smoothstep(0.92, 0.99, sin(world_xy.x * 0.12 + cam.time * 3.5) * cos(world_xy.y * 0.10 - cam.time * 2.2));
                emissive = emissive + vec3<f32>(0.28, 0.62, 1.0) * (elec * 0.22);
            } else if (mat_id == 6u) {
                // Wood: horizontal timber planks with grain fibers & dark plank seams (NO brick grid!)
                let plank_y = fract(world_xy.y / 10.0);
                let plank_id = floor(world_xy.y / 10.0);
                let joint_x = fract((world_xy.x + hash21(vec2<f32>(plank_id, 3.1)) * 40.0) / 56.0);
                let seam = select(1.0, 0.62, plank_y < 0.11 || joint_x < 0.035);
                let grain = sin(world_xy.x * 0.18 + noise2(vec2<f32>(world_xy.x * 0.06, world_xy.y * 0.4)) * 5.0) * 0.09;
                let tone = 0.86 + hash21(vec2<f32>(plank_id, floor(world_xy.x / 56.0))) * 0.22;
                mat_col = vec3<f32>(0.47, 0.30, 0.15) * tone * seam * (0.94 + grain);
            } else if (mat_id == 7u) {
                // CorrodedStone: acid-eaten porous stone with faintly glowing toxic-green fissures
                let pores = crack_pattern(world_xy * 0.085);
                let fissure = smoothstep(0.08, 0.02, pores);
                mat_col = vec3<f32>(0.28, 0.36, 0.24) * (0.78 + n_fine * 0.34);
                emissive = emissive + vec3<f32>(0.24, 0.88, 0.22) * (fissure * 0.45);
            } else if (mat_id == 8u) {
                // Briar (v4.0.0): tangled thorny emerald-forest vine mass with dark bark fibers & thorn highlights
                let vine = sin(world_xy.x * 0.24 + world_xy.y * 0.19 + n_fine * 4.5);
                let thorn = smoothstep(0.68, 0.94, sin(world_xy.x * 0.55 - world_xy.y * 0.48));
                mat_col = mix(vec3<f32>(0.12, 0.34, 0.14), vec3<f32>(0.26, 0.58, 0.22), 0.5 + 0.5 * vine);
                mat_col = mix(mat_col, vec3<f32>(0.58, 0.46, 0.24), thorn * 0.45);
                emissive = emissive + vec3<f32>(0.10, 0.34, 0.12) * (0.20 + 0.18 * thorn);
            }

            // Crisp architectural bevels & drop-shadows from air_mask
            if (top_air) {
                let top_hi = smoothstep(0.85, 0.0, cell_f.y);
                mat_col = mat_col * (1.0 + top_hi * 0.34) + vec3<f32>(0.05, 0.06, 0.08) * top_hi;
            }
            if (bot_air) {
                let bot_sh = smoothstep(0.20, 1.0, cell_f.y);
                mat_col = mat_col * (1.0 - bot_sh * 0.38);
            }
            if (left_air) {
                let l_hi = smoothstep(0.75, 0.0, cell_f.x);
                mat_col = mat_col * (1.0 + l_hi * 0.16);
            }
            if (right_air) {
                let r_sh = smoothstep(0.25, 1.0, cell_f.x);
                mat_col = mat_col * (1.0 - r_sh * 0.22);
            }

            // Dynamic destruction cracks when cell hp_ratio < 0.85!
            if (hp_ratio < 0.85 && mat_id != 3u) {
                let dmg_t = clamp((0.85 - hp_ratio) / 0.85, 0.0, 1.0);
                let cd = crack_pattern(world_xy * 0.09);
                let crack_w = mix(0.03, 0.14, dmg_t);
                let crack = smoothstep(crack_w, crack_w * 0.2, cd);
                mat_col = mix(mat_col, vec3<f32>(0.03, 0.03, 0.05), crack * (0.55 + 0.45 * dmg_t));
            }

            base_col = mat_col;
        }
    } else {
        base_col = vec3<f32>(0.025, 0.03, 0.05);
    }

    // 3. Smooth 2D dynamic shadowed lighting (v4.6.0: capped at 32 active lights + soft highlight compression)
    var light_extra = vec3<f32>(0.0, 0.0, 0.0);
    let max_l = min(cam.light_count, 32u);
    for (var i = 0u; i < max_l; i = i + 1u) {
        let l = lights.items[i];
        let diff = world_xy - l.pos_rad.xy;
        let dist = length(diff);
        let rad = l.pos_rad.z;
        if (dist < rad) {
            let falloff = smoothstep(rad, 0.0, dist);
            let att = falloff * falloff * l.pos_rad.w;
            let sh = shadow_factor(l.pos_rad.xy, world_xy);
            let boost = select(0.42, 1.24, is_solid);
            light_extra = light_extra + l.color_pad.rgb * (att * sh * boost);
        }
    }
    // Soft Reinhard-style highlight rolloff prevents white blowout and preserves Dark Arcane contrast
    let soft_extra = light_extra / (vec3<f32>(1.0, 1.0, 1.0) + light_extra * 0.42);
    let light_accum = vec3<f32>(ambient, ambient, ambient) + soft_extra;

    var col = base_col * light_accum + emissive;

    // Sudden Death rising arcane void wave
    if (world_xy.y > cam.void_y) {
        let depth = clamp((world_xy.y - cam.void_y) / 140.0, 0.0, 1.0);
        let wave = 0.5 + 0.5 * sin(world_xy.x * 0.04 + cam.time * 5.0);
        let void_col = mix(vec3<f32>(0.45, 0.06, 0.85), vec3<f32>(1.1, 0.2, 0.55), wave);
        col = mix(col, void_col, depth * 0.85);
    }

    return vec4<f32>(col, 1.0);
}
