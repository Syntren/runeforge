use crate::runes::{valid_rune_mask, RUNE_ACTION_COUNT};
use crate::sim::{
    ArenaMode, Material, ParticleKind, SimState, CELL_SIZE, GRID_H, GRID_W, MAGE_MAX_HP,
    MAGE_MAX_MANA, SUDDEN_DEATH_START, WORLD_H, WORLD_W,
};

pub const LOCAL_W: usize = 15;
pub const LOCAL_H: usize = 11;
pub const LOCAL_CH: usize = 6;
pub const LOCAL_CELL_WORLD: f32 = 64.0;
pub const LOCAL_FLAT: usize = LOCAL_CH * LOCAL_H * LOCAL_W; // 990

pub const GLOBAL_W: usize = 16;
pub const GLOBAL_H: usize = 8;
pub const GLOBAL_CH: usize = 4;
pub const GLOBAL_FLAT: usize = GLOBAL_CH * GLOBAL_H * GLOBAL_W; // 512

pub const SPATIAL_POOL_DIM: usize = 152; // Local 6x5x4 (120) + Global 4x4x2 (32)
pub const SCALAR_OBS_DIM: usize = 192;
pub const OPP_BASE: usize = 54;
pub const OPP_STRIDE: usize = 46;

#[derive(Debug, Clone)]
pub struct SpatialObservation {
    pub local_grid: [f32; LOCAL_FLAT],
    pub global_grid: [f32; GLOBAL_FLAT],
    pub scalar: [f32; SCALAR_OBS_DIM],
}

impl Default for SpatialObservation {
    fn default() -> Self {
        Self {
            local_grid: [0.0; LOCAL_FLAT],
            global_grid: [0.0; GLOBAL_FLAT],
            scalar: [0.0; SCALAR_OBS_DIM],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LiveActionMask {
    pub main_rune: [bool; RUNE_ACTION_COUNT],
    pub off_rune: [bool; RUNE_ACTION_COUNT],
}

impl Default for LiveActionMask {
    fn default() -> Self {
        let mut m = [false; RUNE_ACTION_COUNT];
        m[0] = true;
        Self {
            main_rune: m,
            off_rune: m,
        }
    }
}

#[inline]
pub fn local_idx(ch: usize, y: usize, x: usize) -> usize {
    (ch * LOCAL_H + y) * LOCAL_W + x
}

#[inline]
pub fn global_idx(ch: usize, y: usize, x: usize) -> usize {
    (ch * GLOBAL_H + y) * GLOBAL_W + x
}

pub fn compute_live_action_mask(sim: &SimState, mage_id: usize) -> LiveActionMask {
    let Some(m) = sim.mages.get(mage_id) else {
        return LiveActionMask::default();
    };
    let silenced = !m.alive || m.statuses.silenced > 0.0 || m.statuses.frozen > 0.0;
    LiveActionMask {
        main_rune: valid_rune_mask(
            &m.main_buf,
            m.mana,
            MAGE_MAX_MANA,
            silenced,
            sim.max_live_buffer_len,
        ),
        off_rune: valid_rune_mask(
            &m.off_buf,
            m.mana,
            MAGE_MAX_MANA,
            silenced,
            sim.max_live_buffer_len,
        ),
    }
}

/// Zero-allocation builder for the full v2.0 2D Spatial Vision + Live Opponent Telegraphing observation.
/// Strictly preserves world-Y alignment (no Y-flip: gy=0 is above mage, gy=LOCAL_H-1 is below mage).
pub fn build_spatial_observation_into(
    sim: &SimState,
    mage_id: usize,
    round_boundary: bool,
    my_series_wins: u8,
    opp_series_wins: u8,
    out: &mut SpatialObservation,
) {
    out.local_grid.fill(0.0);
    out.global_grid.fill(0.0);
    out.scalar.fill(0.0);

    let Some(me) = sim.mages.get(mage_id) else {
        return;
    };

    // 1. Local Egocentric Grid (6 x 15 x 11, step = 64 world units, centered at me.x, me.y)
    let half_w = (LOCAL_W / 2) as f32; // 7.0
    let half_h = (LOCAL_H / 2) as f32; // 5.0
    let origin_x = me.x - half_w * LOCAL_CELL_WORLD;
    let origin_y = me.y - half_h * LOCAL_CELL_WORLD;

    for ly in 0..LOCAL_H {
        let wy = origin_y + (ly as f32) * LOCAL_CELL_WORLD;
        for lx in 0..LOCAL_W {
            let wx = origin_x + (lx as f32) * LOCAL_CELL_WORLD;
            if wx < 0.0 || wx >= WORLD_W || wy < 0.0 || wy >= WORLD_H {
                out.local_grid[local_idx(0, ly, lx)] = 1.0; // arena boundary / abyss wall
                continue;
            }
            // Sample 2x2 terrain cells inside this 64x64 local tile
            let mut solid_hits = 0.0_f32;
            let mut metal_hits = 0.0_f32;
            for oy in [-16.0_f32, 16.0] {
                for ox in [-16.0_f32, 16.0] {
                    let mat = sim.terrain.material_at_world(wx + ox, wy + oy);
                    if mat != Material::Empty {
                        solid_hits += 0.25;
                        if mat == Material::Metal {
                            metal_hits += 0.25;
                        }
                    }
                }
            }
            out.local_grid[local_idx(0, ly, lx)] = solid_hits;
            if metal_hits > 0.0 {
                out.local_grid[local_idx(1, ly, lx)] = metal_hits;
            }
            let (f_wx, f_wy) = sim.fields.sample_wind(wx, wy);
            let wmag = ((f_wx * f_wx + f_wy * f_wy).sqrt() / 600.0).min(1.0);
            out.local_grid[local_idx(4, ly, lx)] = wmag;
        }
    }

    // 2. Global Arena Overview Map (4 x 16 x 8 covering 3200x1600 -> 200x200 world units per cell)
    const GW_STEP: f32 = WORLD_W / GLOBAL_W as f32; // 200.0
    const GH_STEP: f32 = WORLD_H / GLOBAL_H as f32; // 200.0
    for gy in 0..GLOBAL_H {
        let wy0 = (gy as f32) * GH_STEP;
        for gx in 0..GLOBAL_W {
            let wx0 = (gx as f32) * GW_STEP;
            let mut solid = 0.0_f32;
            let mut metal = 0.0_f32;
            // Fast 2x2 coarse sample per 200x200 tile
            for sy in [50.0_f32, 150.0] {
                for sx in [50.0_f32, 150.0] {
                    let tgx = (((wx0 + sx) / CELL_SIZE) as usize).min(GRID_W - 1);
                    let tgy = (((wy0 + sy) / CELL_SIZE) as usize).min(GRID_H - 1);
                    let mat = sim.terrain.cells[tgy * GRID_W + tgx];
                    if mat != Material::Empty {
                        solid += 0.25;
                        if mat == Material::Metal {
                            metal += 0.25;
                        }
                    }
                }
            }
            out.global_grid[global_idx(0, gy, gx)] = solid;
            out.global_grid[global_idx(1, gy, gx)] = metal;
            if wy0 + GH_STEP > sim.void_level_y {
                out.global_grid[global_idx(2, gy, gx)] = 1.0;
            }
        }
    }

    // Scatter particles into LocalGrid (Ch1=Water, Ch2=Fire/BlueFire/Acid/Lava) & GlobalGrid
    let p_step = if sim.fields.particle_count() > 800 { 2 } else { 1 };
    let inv_local = 1.0 / LOCAL_CELL_WORLD;
    let inv_gw = 1.0 / GW_STEP;
    let inv_gh = 1.0 / GH_STEP;

    for i in (0..sim.fields.particle_count()).step_by(p_step) {
        let px = sim.fields.px[i];
        let py = sim.fields.py[i];
        let kind = sim.fields.pkind[i];
        let (lch, gch) = match kind {
            ParticleKind::Water => (1, 1),
            ParticleKind::Fire | ParticleKind::BlueFire | ParticleKind::Acid | ParticleKind::Lava => {
                (2, 2)
            }
            _ => continue,
        };
        let lx = ((px - origin_x) * inv_local + 0.5).floor() as isize;
        let ly = ((py - origin_y) * inv_local + 0.5).floor() as isize;
        if lx >= 0 && ly >= 0 && (lx as usize) < LOCAL_W && (ly as usize) < LOCAL_H {
            let idx = local_idx(lch, ly as usize, lx as usize);
            out.local_grid[idx] = (out.local_grid[idx] + 0.35).min(1.0);
        }
        let gx = ((px * inv_gw) as usize).min(GLOBAL_W - 1);
        let gy = ((py * inv_gh) as usize).min(GLOBAL_H - 1);
        let gidx = global_idx(gch, gy, gx);
        out.global_grid[gidx] = (out.global_grid[gidx] + 0.25).min(1.0);
    }

    // Scatter active enemy projectiles, zones, gravity wells (Ch3) & boulders (Ch4) into LocalGrid
    for p in &sim.projectiles {
        if p.owner == mage_id {
            continue;
        }
        let lx = ((p.x - origin_x) * inv_local + 0.5).floor() as isize;
        let ly = ((p.y - origin_y) * inv_local + 0.5).floor() as isize;
        if lx >= 0 && ly >= 0 && (lx as usize) < LOCAL_W && (ly as usize) < LOCAL_H {
            let idx = local_idx(3, ly as usize, lx as usize);
            out.local_grid[idx] = 1.0;
        }
    }
    for g in &sim.gravity_wells {
        let lx = ((g.x - origin_x) * inv_local + 0.5).floor() as isize;
        let ly = ((g.y - origin_y) * inv_local + 0.5).floor() as isize;
        if lx >= 0 && ly >= 0 && (lx as usize) < LOCAL_W && (ly as usize) < LOCAL_H {
            out.local_grid[local_idx(3, ly as usize, lx as usize)] = 1.0;
        }
    }
    for b in &sim.boulders {
        let lx = ((b.x - origin_x) * inv_local + 0.5).floor() as isize;
        let ly = ((b.y - origin_y) * inv_local + 0.5).floor() as isize;
        if lx >= 0 && ly >= 0 && (lx as usize) < LOCAL_W && (ly as usize) < LOCAL_H {
            out.local_grid[local_idx(4, ly as usize, lx as usize)] = 1.0;
        }
    }

    // Scatter all living mages into LocalGrid (Ch5) & GlobalGrid (Ch3)
    for m in &sim.mages {
        if !m.alive {
            continue;
        }
        let sign = if m.id == mage_id || (sim.mode == ArenaMode::Team2v2 && m.team == me.team) {
            1.0
        } else {
            -1.0
        };
        let gx = ((m.x * inv_gw) as usize).min(GLOBAL_W - 1);
        let gy = ((m.y * inv_gh) as usize).min(GLOBAL_H - 1);
        out.global_grid[global_idx(3, gy, gx)] = sign;
        if m.id != mage_id {
            let lx = ((m.x - origin_x) * inv_local + 0.5).floor() as isize;
            let ly = ((m.y - origin_y) * inv_local + 0.5).floor() as isize;
            if lx >= 0 && ly >= 0 && (lx as usize) < LOCAL_W && (ly as usize) < LOCAL_H {
                out.local_grid[local_idx(5, ly as usize, lx as usize)] = sign;
            }
        }
    }

    // 3. Scalar Proprioception [0..22]
    let s = &mut out.scalar;
    s[0] = (me.x / WORLD_W) * 2.0 - 1.0;
    s[1] = (me.y / WORLD_H) * 2.0 - 1.0;
    s[2] = (me.vx / 500.0).clamp(-2.0, 2.0);
    s[3] = (me.vy / 600.0).clamp(-2.0, 2.0);
    s[4] = me.aim_angle.cos();
    s[5] = me.aim_angle.sin();
    s[6] = (me.aim_dist / 400.0).clamp(0.0, 2.0);
    s[7] = me.hp / MAGE_MAX_HP;
    s[8] = me.mana / MAGE_MAX_MANA;
    s[9] = if me.grounded { 1.0 } else { 0.0 };
    s[10] = if me.on_ice { 1.0 } else { 0.0 };
    s[11] = me.jumps_left as f32 * 0.5;
    s[12] = (me.statuses.burning / 4.0).min(1.0);
    s[13] = (me.statuses.wet / 4.0).min(1.0);
    s[14] = (me.statuses.frozen / 2.0).min(1.0);
    s[15] = (me.statuses.corroded / 4.0).min(1.0);
    s[16] = (me.statuses.shield_hp / 100.0).min(1.5);
    s[17] = (me.statuses.reflect_timer / 1.0).min(1.5);
    s[18] = ((SUDDEN_DEATH_START - sim.time) / SUDDEN_DEATH_START).clamp(-1.0, 1.0);
    s[19] = if round_boundary { 1.0 } else { 0.0 };
    s[20] = (my_series_wins as f32) * 0.5;
    s[21] = (opp_series_wins as f32) * 0.5;

    // 4. Own Live Rune Buffers [22..46] (Main 12 + Off 12)
    let mt = me.main_buf.telegraph_vec();
    s[22..30].copy_from_slice(&mt);
    s[30] = me.main_buf.channel_cd as f32 / 4.0;
    s[31] = (me.main_buf.global_cd / 2.0).min(1.0);
    s[32] = (me.main_buf.estimated_mana() / MAGE_MAX_MANA).min(1.5);
    s[33] = me.main_hand_glow;

    let ot = me.off_buf.telegraph_vec();
    s[34..42].copy_from_slice(&ot);
    s[42] = me.off_buf.channel_cd as f32 / 4.0;
    s[43] = (me.off_buf.global_cd / 2.0).min(1.0);
    s[44] = (me.off_buf.estimated_mana() / MAGE_MAX_MANA).min(1.5);
    s[45] = me.off_hand_glow;

    // 5. 8 Exact DDA Radial Terrain Rays [46..54]
    const RAY_DIST: f32 = 336.0;
    for r in 0..8 {
        let ang = (r as f32) * std::f32::consts::FRAC_PI_4;
        let ex = me.x + ang.cos() * RAY_DIST;
        let ey = me.y + ang.sin() * RAY_DIST;
        s[46 + r] = match sim.terrain.raycast_dda(me.x, me.y, ex, ey) {
            Some(d) => (d / RAY_DIST).clamp(0.0, 1.0),
            None => 1.0,
        };
    }

    // 6. Opponent Perception [54..192] (up to 3 nearest mages x 46 floats each)
    let mut others: [(f32, usize); 4] = [(f32::MAX, 0); 4];
    let mut oc = 0usize;
    for m in &sim.mages {
        if m.id == mage_id || !m.alive {
            continue;
        }
        let d2 = (m.x - me.x).powi(2) + (m.y - me.y).powi(2);
        if oc < 4 {
            others[oc] = (d2, m.id);
            oc += 1;
        }
    }
    others[..oc].sort_by(|a, b| a.0.total_cmp(&b.0));

    for (slot, &(_, oid)) in others[..oc.min(3)].iter().enumerate() {
        let o = &sim.mages[oid];
        let base = OPP_BASE + slot * OPP_STRIDE;
        // Core state + LOS [0..16]
        s[base] = ((o.x - me.x) / 1000.0).clamp(-2.0, 2.0);
        s[base + 1] = ((o.y - me.y) / 800.0).clamp(-2.0, 2.0);
        s[base + 2] = (o.vx / 500.0).clamp(-2.0, 2.0);
        s[base + 3] = (o.vy / 600.0).clamp(-2.0, 2.0);
        s[base + 4] = o.aim_angle.cos();
        s[base + 5] = o.aim_angle.sin();
        s[base + 6] = o.hp / MAGE_MAX_HP;
        s[base + 7] = o.mana / MAGE_MAX_MANA;
        s[base + 8] = if o.grounded { 1.0 } else { 0.0 };
        s[base + 9] = if sim.mode == ArenaMode::Team2v2 && o.team == me.team {
            1.0
        } else {
            -1.0
        };
        s[base + 10] = if o.statuses.wet > 0.0 { 1.0 } else { 0.0 };
        s[base + 11] = if o.statuses.burning > 0.0 { 1.0 } else { 0.0 };
        s[base + 12] = if o.statuses.frozen > 0.0 { 1.0 } else { 0.0 };
        s[base + 13] = if o.statuses.shield_hp > 0.0 { 1.0 } else { 0.0 };
        s[base + 14] = if o.statuses.reflect_timer > 0.0 { 1.0 } else { 0.0 };
        s[base + 15] = if sim.terrain.has_line_of_sight(me.x, me.y, o.x, o.y) {
            1.0
        } else {
            0.0
        };

        // Live Opponent Telegraph: what this opponent is weaving RIGHT NOW [16..32]
        let om_tel = o.main_buf.telegraph_vec();
        let oo_tel = o.off_buf.telegraph_vec();
        s[base + 16..base + 24].copy_from_slice(&om_tel);
        s[base + 24..base + 32].copy_from_slice(&oo_tel);

        // Opponent Last-4 Cast History summary [32..36] (compressed energy/offense/sustain/mana)
        for k in 0..4 {
            let emb = &o.cast_history_embeds[k];
            // Weighted element/delivery signature of each of the last 4 spells
            s[base + 32 + k] = (emb[4] + emb[5] * 2.0 + emb[6] * 3.0 + emb[7] * 4.0 + emb[10] * 5.0 + emb[11] * 6.0) * 0.1;
        }

        // Opponent Behavioral Style Profile [36..46]
        let style = o.style_counters.to_feature_vec();
        s[base + 36..base + 46].copy_from_slice(&style);
    }
}

/// Fast strided spatial pooling of LocalGrid (6x15x11 -> 6x5x4 = 120) and GlobalGrid (4x16x8 -> 4x4x2 = 32)
/// into a 152-float feature vector for the SpatialEncoder linear projection.
pub fn pool_spatial_features(obs: &SpatialObservation, out: &mut [f32; SPATIAL_POOL_DIM]) {
    let mut cursor = 0usize;
    // LocalGrid: 6 channels x 5 (x stride 3) x 4 (y stride 3, covering 11 rows) = 120
    for ch in 0..LOCAL_CH {
        let ch_off = ch * LOCAL_H * LOCAL_W;
        for py in 0..4 {
            let y0 = py * 3;
            let y1 = (y0 + 3).min(LOCAL_H);
            for px in 0..5 {
                let x0 = px * 3;
                let x1 = x0 + 3;
                let mut acc = 0.0_f32;
                let mut max_abs = 0.0_f32;
                let mut max_val = 0.0_f32;
                for y in y0..y1 {
                    let row = ch_off + y * LOCAL_W;
                    for x in x0..x1 {
                        let v = obs.local_grid[row + x];
                        acc += v;
                        if v.abs() > max_abs {
                            max_abs = v.abs();
                            max_val = v;
                        }
                    }
                }
                // Preserve sharp signals (projectiles/enemies) via max-abs while keeping average density
                out[cursor] = if ch >= 3 { max_val } else { acc / ((y1 - y0) * 3) as f32 };
                cursor += 1;
            }
        }
    }
    // GlobalGrid: 4 channels x 4 (x stride 4) x 2 (y stride 4) = 32
    for ch in 0..GLOBAL_CH {
        let ch_off = ch * GLOBAL_H * GLOBAL_W;
        for py in 0..2 {
            let y0 = py * 4;
            for px in 0..4 {
                let x0 = px * 4;
                let mut acc = 0.0_f32;
                let mut max_abs = 0.0_f32;
                let mut max_val = 0.0_f32;
                for y in y0..(y0 + 4) {
                    let row = ch_off + y * GLOBAL_W;
                    for x in x0..(x0 + 4) {
                        let v = obs.global_grid[row + x];
                        acc += v;
                        if v.abs() > max_abs {
                            max_abs = v.abs();
                            max_val = v;
                        }
                    }
                }
                out[cursor] = if ch == 3 { max_val } else { acc * 0.0625 };
                cursor += 1;
            }
        }
    }
}
