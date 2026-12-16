//! Frozen v50 (RuneForge v4.4.0–v4.4.1) observation builder, checkpoint decoder,
//! and bit-exact inference evaluator for cross-version `--arena` PvP sparring (`v51` vs `v50` / `v49`).

use crate::rl::obs::SingleHandAction;
use crate::rl::ppo::{fast_tanh, sigmoid, softmax2, softmax3, LinearLayer};
use crate::rl::ppo_v2::{silu, softmax_fixed, softmax_masked_47};
use crate::rl::spatial::{
    is_smoke_occluded, LiveActionMask, EGO_DIST_FRACS, FIELD_KIND_PORTAL, N_DIST_BINS,
    N_EGO_ANG_BINS, N_REL_ANG_BINS, REL_ANG_BINS_DEG, REL_DIST_MULTS, RUNE_BUF_SLOTS,
    RUNE_STATE_DIM, RUNE_VOCAB_SIZE,
};
use crate::runes::RUNE_ACTION_COUNT;
use crate::sim::{
    ElementalFields, Material, ParticleKind, SimState, CURSOR_MAX_RADIUS, FIELD_CELL, FIELD_H,
    FIELD_W, GRID_H, GRID_W, MAGE_MAX_MANA, SUDDEN_DEATH_START, WORLD_H, WORLD_W,
};
use rand::Rng;
use serde::Deserialize;

pub const V50_LOCAL_W: usize = 16;
pub const V50_LOCAL_H: usize = 12;
pub const V50_LOCAL_CH: usize = 9;
pub const V50_LOCAL_CELL_WORLD: f32 = 48.0;
pub const V50_LOCAL_FLAT: usize = V50_LOCAL_CH * V50_LOCAL_H * V50_LOCAL_W; // 1728

pub const V50_GLOBAL_W: usize = 16;
pub const V50_GLOBAL_H: usize = 8;
pub const V50_GLOBAL_CH: usize = 6;
pub const V50_GLOBAL_FLAT: usize = V50_GLOBAL_CH * V50_GLOBAL_H * V50_GLOBAL_W; // 768

pub const V50_LOCAL_POOL_H: usize = 6;
pub const V50_LOCAL_POOL_W: usize = 8;
pub const V50_LOCAL_POOL_POS: usize = V50_LOCAL_POOL_H * V50_LOCAL_POOL_W; // 48
pub const V50_GLOBAL_POOL_H: usize = 4;
pub const V50_GLOBAL_POOL_W: usize = 8;
pub const V50_GLOBAL_POOL_POS: usize = V50_GLOBAL_POOL_H * V50_GLOBAL_POOL_W; // 32
pub const V50_SPATIAL_POOL_DIM: usize =
    V50_LOCAL_CH * V50_LOCAL_POOL_POS + V50_GLOBAL_CH * V50_GLOBAL_POOL_POS; // 624

pub const V50_MAX_OBS_PROJ: usize = 8;
pub const V50_PROJ_STRIDE: usize = 8;
pub const V50_MAX_OBS_FIELD_ENT: usize = 10;
pub const V50_FIELD_ENT_STRIDE: usize = 10;
pub const V50_OPP_STRIDE: usize = 40;

pub const V50_SCALAR_OBS_DIM: usize = 360;
pub const V50_CURSOR_BASE: usize = 42;
pub const V50_MATTER_BASE: usize = 54;
pub const V50_SELF_MYTHIC_BASE: usize = 60;
pub const V50_SELF_V38_BASE: usize = 72;
pub const V50_PROJ_BASE: usize = 76;
pub const V50_FIELD_ENT_BASE: usize = 140;
pub const V50_OPP_BASE: usize = 240;

pub const V50_LOCAL_CONV_OUT: usize = 16;
pub const V50_GLOBAL_CONV_OUT: usize = 8;
pub const V50_PROJ_ENC_DIM: usize = 16;
pub const V50_FIELD_ENC_DIM: usize = 12;
pub const V50_OPP_ENC_DIM: usize = 24;
pub const V50_CORE_SCALAR_DIM: usize = 76;
pub const V50_TARGET0_RAW_DIM: usize = 40;
pub const V50_BUF_TOKEN_DIM: usize = 8;
pub const V50_BUF_TAIL_SLOTS: usize = 4;
pub const V50_BUF_TAIL_DIM: usize = V50_BUF_TAIL_SLOTS * V50_BUF_TOKEN_DIM; // 32
pub const V50_BUF_POOL_DIM: usize = 16;
pub const V50_BUF_EMBED_DIM: usize = V50_BUF_TAIL_DIM + 2 * V50_BUF_POOL_DIM; // 64
pub const V50_BUF_RES_TIERS: usize = 4;
pub const V50_RUNE_STATE_ENC_DIM: usize = 32;
pub const V50_ATTN_HEADS: usize = 4;
pub const V50_ATTN_HEAD_DIM: usize = 8;
pub const V50_ATTN_DIM: usize = V50_ATTN_HEADS * V50_ATTN_HEAD_DIM; // 32
pub const V50_MAX_ATTN_ENT: usize = V50_MAX_OBS_PROJ + V50_MAX_OBS_FIELD_ENT + 3; // 21
pub const V50_FUSED_IN_DIM: usize = 468;
pub const V50_MLP_DIM: usize = 128;
pub const V50_SWIGLU_DIM: usize = 192;
pub const V50_ACTOR_GRU_DIM: usize = 128;
pub const V50_GRU_DIM: usize = 256;
pub const V50_AIM_HIDDEN_DIM: usize = 64;

#[derive(Debug, Clone)]
pub struct V50SpatialObservation {
    pub local_grid: [f32; V50_LOCAL_FLAT],
    pub global_grid: [f32; V50_GLOBAL_FLAT],
    pub scalar: [f32; V50_SCALAR_OBS_DIM],
    pub rune_buf_ids: [u8; RUNE_BUF_SLOTS],
    pub rune_state: [f32; RUNE_STATE_DIM],
}

impl Default for V50SpatialObservation {
    fn default() -> Self {
        Self {
            local_grid: [0.0; V50_LOCAL_FLAT],
            global_grid: [0.0; V50_GLOBAL_FLAT],
            scalar: [0.0; V50_SCALAR_OBS_DIM],
            rune_buf_ids: [0; RUNE_BUF_SLOTS],
            rune_state: [0.0; RUNE_STATE_DIM],
        }
    }
}

#[inline]
fn v50_local_idx(ch: usize, y: usize, x: usize) -> usize {
    (ch * V50_LOCAL_H + y) * V50_LOCAL_W + x
}

#[inline]
fn v50_global_idx(ch: usize, y: usize, x: usize) -> usize {
    (ch * V50_GLOBAL_H + y) * V50_GLOBAL_W + x
}

#[inline(always)]
fn v50_local_cell_xy(
    wx: f32,
    wy: f32,
    origin_x: f32,
    origin_y: f32,
    inv_local: f32,
) -> Option<(usize, usize)> {
    let rx = (wx - origin_x) * inv_local + 0.5;
    let ry = (wy - origin_y) * inv_local + 0.5;
    if rx >= 0.0 && ry >= 0.0 && rx < V50_LOCAL_W as f32 && ry < V50_LOCAL_H as f32 {
        Some((rx as usize, ry as usize))
    } else {
        None
    }
}

pub fn build_v50_spatial_observation_into(
    sim: &SimState,
    mage_id: usize,
    round_boundary: bool,
    my_series_wins: u8,
    opp_series_wins: u8,
    out: &mut V50SpatialObservation,
) {
    out.local_grid.fill(0.0);
    out.scalar.fill(0.0);
    out.rune_buf_ids.fill(0);
    out.rune_state.fill(0.0);

    let Some(me) = sim.mages.get(mage_id) else {
        out.global_grid.fill(0.0);
        return;
    };
    for r_idx in 0..RUNE_STATE_DIM {
        out.rune_state[r_idx] = if sim.round_banned_mask[r_idx] {
            -1.0
        } else if r_idx == crate::runes::Rune::Heal as usize {
            (me.heal_cd / 2.55).clamp(0.0, 1.0)
        } else if r_idx == crate::runes::Rune::Shield as usize {
            (me.statuses.shield_cd / 3.7).clamp(0.0, 1.0)
        } else if me.rune_cooldowns[r_idx] > 0.0 {
            (me.rune_cooldowns[r_idx] / 3.5).clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    out.global_grid.fill(0.0);

    // 1. 8-Channel Local Egocentric Grid (8 x 16 x 12, cell = 48px)
    let half_w = (V50_LOCAL_W as f32) * 0.5 - 0.5;
    let half_h = (V50_LOCAL_H as f32) * 0.5 - 0.5;
    let origin_x = me.x - half_w * V50_LOCAL_CELL_WORLD;
    let origin_y = me.y - half_h * V50_LOCAL_CELL_WORLD;
    let plane = V50_LOCAL_H * V50_LOCAL_W;

    let cells = &sim.terrain.cells;
    let wind_x = &sim.fields.wind_x;
    let wind_y = &sim.fields.wind_y;
    const INV_FIELD_CELL: f32 = 1.0 / FIELD_CELL;
    for ly in 0..V50_LOCAL_H {
        let wy = origin_y + (ly as f32) * V50_LOCAL_CELL_WORLD;
        let row_base = ly * V50_LOCAL_W;
        if wy < 0.0 || wy >= WORLD_H || wy >= sim.void_level_y {
            out.local_grid[row_base..row_base + V50_LOCAL_W].fill(1.0);
            continue;
        }
        let gcy = (wy * 0.25) as isize;
        let gy_a = (gcy - 3).clamp(0, (GRID_H - 1) as isize) as usize * GRID_W;
        let gy_b = (gcy + 3).clamp(0, (GRID_H - 1) as isize) as usize * GRID_W;
        let fy = ((wy * INV_FIELD_CELL) as usize).min(FIELD_H - 1);
        let wind_row = fy * FIELD_W;

        for lx in 0..V50_LOCAL_W {
            let wx = origin_x + (lx as f32) * V50_LOCAL_CELL_WORLD;
            if wx < 0.0 || wx >= WORLD_W {
                out.local_grid[row_base + lx] = 1.0;
                continue;
            }
            let gcx = (wx * 0.25) as isize;
            let gx_a = (gcx - 3).clamp(0, (GRID_W - 1) as isize) as usize;
            let gx_b = (gcx + 3).clamp(0, (GRID_W - 1) as isize) as usize;

            let m0 = cells[gy_a + gx_a];
            let m1 = cells[gy_a + gx_b];
            let m2 = cells[gy_b + gx_a];
            let m3 = cells[gy_b + gx_b];

            let solid_cnt = (m0 != Material::Empty) as u32
                + (m1 != Material::Empty) as u32
                + (m2 != Material::Empty) as u32
                + (m3 != Material::Empty) as u32;
            let cell_off = row_base + lx;
            if solid_cnt > 0 {
                out.local_grid[cell_off] = (solid_cnt as f32) * 0.25;
                let metal_cnt = (m0 == Material::Metal) as u32
                    + (m1 == Material::Metal) as u32
                    + (m2 == Material::Metal) as u32
                    + (m3 == Material::Metal) as u32;
                if metal_cnt > 0 {
                    out.local_grid[plane + cell_off] = (metal_cnt as f32) * 0.25;
                }
            }
            let fx = ((wx * INV_FIELD_CELL) as usize).min(FIELD_W - 1);
            let f_wx = wind_x[wind_row + fx];
            let f_wy = wind_y[wind_row + fx];
            let w2 = f_wx * f_wx + f_wy * f_wy;
            if w2 > 1.0 {
                out.local_grid[6 * plane + cell_off] = (w2.sqrt() * (1.0 / 600.0)).min(1.0);
            }
        }
    }

    // 2. Global Arena Overview Map (4 x 16 x 8)
    const GW_STEP: f32 = WORLD_W / V50_GLOBAL_W as f32;
    const GH_STEP: f32 = WORLD_H / V50_GLOBAL_H as f32;
    let has_global_cache = false;
    if !has_global_cache {
        let g_plane = V50_GLOBAL_H * V50_GLOBAL_W;
        out.global_grid[0..g_plane].copy_from_slice(&sim.terrain.global_solid);
        out.global_grid[g_plane..2 * g_plane].copy_from_slice(&sim.terrain.global_metal);
        for gy in 0..V50_GLOBAL_H {
            if ((gy + 1) as f32) * GH_STEP > sim.void_level_y {
                let row = 5 * g_plane + gy * V50_GLOBAL_W;
                out.global_grid[row..row + V50_GLOBAL_W].fill(1.0);
            }
        }
    }

    // Scatter particles into separate LocalGrid channels: Ch1=Water, Ch2=Fire/BlueFire, Ch3=Acid/Lava
    // AND simultaneously count nearby manipulable matter around self & cursor!
    let p_step = if sim.fields.particle_count() > 1600 { 2 } else { 1 };
    let inv_local = 1.0 / V50_LOCAL_CELL_WORLD;
    let inv_gw = 1.0 / GW_STEP;
    let inv_gh = 1.0 / GH_STEP;

    let mut near_water = 0u32;
    let mut near_fire = 0u32;
    let mut near_acid = 0u32;
    let mut near_lava = 0u32;
    let mut near_ice_deb = 0u32;
    let mut cursor_matter = 0u32;
    let mut c_water = false;
    let mut c_acid = false;
    let mut c_lava = false;
    let mut c_fire = false;

    for i in (0..sim.fields.particle_count()).step_by(p_step) {
        let px = sim.fields.px[i];
        let py = sim.fields.py[i];
        let kind = sim.fields.pkind[i];

        // Local matter probe around mage (190px) & cursor (90px)
        let dm2 = (px - me.x).powi(2) + (py - me.y).powi(2);
        if dm2 <= 190.0 * 190.0 {
            match kind {
                ParticleKind::Water => near_water += 1,
                ParticleKind::Fire | ParticleKind::BlueFire => near_fire += 1,
                ParticleKind::Acid | ParticleKind::Oil => near_acid += 1,
                ParticleKind::Lava => near_lava += 1,
                ParticleKind::IceShard | ParticleKind::Debris => near_ice_deb += 1,
                _ => {}
            }
        }
        let dc2 = (px - me.aim_x).powi(2) + (py - me.aim_y).powi(2);
        if dc2 <= 90.0 * 90.0 {
            if matches!(
                kind,
                ParticleKind::Water
                    | ParticleKind::Acid
                    | ParticleKind::Lava
                    | ParticleKind::Oil
                    | ParticleKind::Fire
                    | ParticleKind::BlueFire
                    | ParticleKind::IceShard
                    | ParticleKind::Debris
            ) {
                cursor_matter += 1;
            }
            if dc2 <= 42.0 * 42.0 {
                match kind {
                    ParticleKind::Water => c_water = true,
                    ParticleKind::Acid | ParticleKind::Oil => c_acid = true,
                    ParticleKind::Lava => c_lava = true,
                    ParticleKind::Fire | ParticleKind::BlueFire => c_fire = true,
                    _ => {}
                }
            }
        }

        let (lch, gch) = match kind {
            ParticleKind::Water => (8, 4),
            ParticleKind::Fire | ParticleKind::BlueFire => (2, 2),
            ParticleKind::Acid | ParticleKind::Lava | ParticleKind::Oil => (3, 2),
            _ => continue,
        };
        if let Some((lx, ly)) = v50_local_cell_xy(px, py, origin_x, origin_y, inv_local) {
            let idx = v50_local_idx(lch, ly, lx);
            out.local_grid[idx] = (out.local_grid[idx] + 0.35).min(1.0);
        }
        if !has_global_cache {
            let gx = ((px * inv_gw) as usize).min(V50_GLOBAL_W - 1);
            let gy = ((py * inv_gh) as usize).min(V50_GLOBAL_H - 1);
            let gidx = v50_global_idx(gch, gy, gx);
            out.global_grid[gidx] = (out.global_grid[gidx] + 0.25).min(1.0);
        }
    }

    // Ch4: enemy projectiles, traps, SpellZones, BeamEvents, Stasis, Levitator, Nova
    for p in &sim.projectiles {
        if p.owner == mage_id {
            continue;
        }
        if let Some((lx, ly)) = v50_local_cell_xy(p.x, p.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(4, ly, lx)] = 1.0;
        }
    }
    for z in &sim.zones {
        if z.owner == mage_id {
            continue;
        }
        if let Some((lx, ly)) = v50_local_cell_xy(z.x, z.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(4, ly, lx)] = 1.0;
        }
    }
    for sf in &sim.stasis_fields {
        if let Some((lx, ly)) = v50_local_cell_xy(sf.x, sf.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(4, ly, lx)] = if sf.owner == mage_id { -0.6 } else { 0.85 };
        }
    }
    for lv in &sim.levitators {
        if lv.owner == mage_id {
            continue;
        }
        if let Some((lx, ly)) = v50_local_cell_xy(lv.x, lv.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(4, ly, lx)] = 0.85;
        }
    }
    for b in &sim.beams {
        if b.owner == mage_id {
            continue;
        }
        for step in 0..=4 {
            let t = step as f32 * 0.25;
            let bx = b.x0 + (b.x1 - b.x0) * t;
            let by = b.y0 + (b.y1 - b.y0) * t;
            if let Some((lx, ly)) = v50_local_cell_xy(bx, by, origin_x, origin_y, inv_local) {
                out.local_grid[v50_local_idx(4, ly, lx)] = 1.0;
            }
        }
    }
    for b in &sim.active_beams {
        if b.owner == mage_id {
            continue;
        }
        let val = if b.is_telegraph() { 0.72 } else { 1.0 };
        for step in 0..=6 {
            let t = step as f32 / 6.0;
            let bx = b.x0 + (b.x1 - b.x0) * t;
            let by = b.y0 + (b.y1 - b.y0) * t;
            if let Some((lx, ly)) = v50_local_cell_xy(bx, by, origin_x, origin_y, inv_local) {
                let idx = v50_local_idx(4, ly, lx);
                if val > out.local_grid[idx] {
                    out.local_grid[idx] = val;
                }
            }
        }
    }

    // Ch5: GravityWells, Boulders, Prisms, Magnets, Tethers
    for g in &sim.gravity_wells {
        if let Some((lx, ly)) = v50_local_cell_xy(g.x, g.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(5, ly, lx)] = 1.0;
        }
    }
    for b in &sim.boulders {
        if let Some((lx, ly)) = v50_local_cell_xy(b.x, b.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(5, ly, lx)] = 1.0;
        }
    }
    for pr in &sim.prisms {
        if let Some((lx, ly)) = v50_local_cell_xy(pr.x, pr.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(5, ly, lx)] = 0.75;
        }
    }
    for mp in &sim.magnets {
        if let Some((lx, ly)) = v50_local_cell_xy(mp.x, mp.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(5, ly, lx)] = 0.75;
        }
    }
    for bh in &sim.black_holes {
        if let Some((lx, ly)) = v50_local_cell_xy(bh.x, bh.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(5, ly, lx)] = 1.0;
        }
    }
    for ms in &sim.maelstroms {
        if let Some((lx, ly)) = v50_local_cell_xy(ms.x, ms.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(5, ly, lx)] = 0.95;
        }
    }
    for pp in &sim.portals {
        if let Some((lx, ly)) = v50_local_cell_xy(pp.ax, pp.ay, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(5, ly, lx)] = 0.90;
        }
        if let Some((lx, ly)) = v50_local_cell_xy(pp.bx, pp.by, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(5, ly, lx)] = 0.90;
        }
    }
    for g in &sim.golems {
        if g.hp > 0.0 {
            if let Some((lx, ly)) = v50_local_cell_xy(g.x, g.y, origin_x, origin_y, inv_local) {
                out.local_grid[v50_local_idx(5, ly, lx)] = 0.90;
            }
        }
    }
    for ob in &sim.obelisks {
        if ob.hp > 0.0 {
            if let Some((lx, ly)) = v50_local_cell_xy(ob.x, ob.y, origin_x, origin_y, inv_local) {
                out.local_grid[v50_local_idx(5, ly, lx)] = 0.85;
            }
        }
    }
    for dm in &sim.domains {
        if let Some((lx, ly)) = v50_local_cell_xy(dm.x, dm.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(5, ly, lx)] = 0.80;
        }
    }
    for ws in &sim.world_slashes {
        for step in 0..=4 {
            let t = step as f32 * 0.25;
            let wx = ws.x0 + (ws.x1 - ws.x0) * t;
            let wy = ws.y0 + (ws.y1 - ws.y0) * t;
            if let Some((lx, ly)) = v50_local_cell_xy(wx, wy, origin_x, origin_y, inv_local) {
                out.local_grid[v50_local_idx(5, ly, lx)] = 1.0;
            }
        }
    }
    for ae in &sim.astral_echoes {
        if let Some((lx, ly)) = v50_local_cell_xy(ae.x, ae.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(5, ly, lx)] = 0.70;
        }
    }
    // v4.0.0 New Runes & Interactive Biome Objects in LocalGrid (exact Left <-> Right mirrorable)
    for nf in &sim.null_fields {
        if let Some((lx, ly)) = v50_local_cell_xy(nf.x, nf.y, origin_x, origin_y, inv_local) {
            let is_ally = nf.owner == mage_id
                || (sim.mode.is_team_mode() && sim.mages.get(nf.owner).map(|o| o.team) == Some(me.team));
            out.local_grid[v50_local_idx(4, ly, lx)] = if is_ally { -0.75 } else { 0.92 };
        }
    }
    for bp in &sim.briar_patches {
        if let Some((lx, ly)) = v50_local_cell_xy(bp.x, bp.y, origin_x, origin_y, inv_local) {
            if bp.burning_timer > 0.0 {
                out.local_grid[v50_local_idx(2, ly, lx)] = 1.0;
            } else {
                out.local_grid[v50_local_idx(5, ly, lx)] = 0.78;
            }
        }
    }
    for sc in &sim.storm_clouds {
        if let Some((lx, ly)) = v50_local_cell_xy(sc.x, sc.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(4, ly, lx)] = 0.95;
        }
    }
    for st in &sim.stalactites {
        if st.intact {
            if let Some((lx, ly)) = v50_local_cell_xy(st.x, st.y, origin_x, origin_y, inv_local) {
                out.local_grid[v50_local_idx(5, ly, lx)] = 0.72;
            }
        }
    }
    for tc in &sim.tesla_coils {
        if let Some((lx, ly)) = v50_local_cell_xy(tc.x, tc.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(1, ly, lx)] = 1.0;
            if tc.charge_timer > 0.0 {
                out.local_grid[v50_local_idx(4, ly, lx)] = 0.90;
            }
        }
    }
    for bv in &sim.biome_vents {
        if bv.is_telegraphing() || bv.is_erupting() {
            if let Some((lx, ly)) = v50_local_cell_xy(bv.x, bv.y, origin_x, origin_y, inv_local) {
                let ch = if bv.kind == 0 { 3 } else { 8 };
                out.local_grid[v50_local_idx(ch, ly, lx)] = if bv.is_erupting() { 1.0 } else { 0.55 };
            }
        }
    }
    for py in &sim.relay_pylons {
        if py.intact {
            if let Some((lx, ly)) = v50_local_cell_xy(py.x, py.y, origin_x, origin_y, inv_local) {
                out.local_grid[v50_local_idx(5, ly, lx)] = 0.82;
            }
        }
    }

    // Ch7: Living mages & active Decoys (masked for enemies behind dense Smoke!) + GlobalGrid Ch3
    for m in &sim.mages {
        if !m.alive {
            continue;
        }
        let is_ally = m.id == mage_id || (sim.mode.is_team_mode() && m.team == me.team);
        let sign = if is_ally { 1.0 } else { -1.0 };
        let occluded = !is_ally && !sim.has_arcane_domain_reveal(me.team, m.x, m.y) && is_smoke_occluded(&sim.fields, me.x, me.y, m.x, m.y);
        if occluded {
            continue;
        }
        let gx = ((m.x * inv_gw) as usize).min(V50_GLOBAL_W - 1);
        let gy = ((m.y * inv_gh) as usize).min(V50_GLOBAL_H - 1);
        out.global_grid[v50_global_idx(3, gy, gx)] = sign;
        if m.id != mage_id {
            if let Some((lx, ly)) = v50_local_cell_xy(m.x, m.y, origin_x, origin_y, inv_local) {
                out.local_grid[v50_local_idx(7, ly, lx)] = sign;
            }
        }
    }
    for dc in &sim.decoys {
        if dc.hp <= 0.0 || dc.owner == mage_id {
            continue;
        }
        let is_ally = sim.mode.is_team_mode() && dc.team == me.team;
        let sign = if is_ally { 1.0 } else { -1.0 };
        if !is_ally && is_smoke_occluded(&sim.fields, me.x, me.y, dc.x, dc.y) {
            continue;
        }
        let gx = ((dc.x * inv_gw) as usize).min(V50_GLOBAL_W - 1);
        let gy = ((dc.y * inv_gh) as usize).min(V50_GLOBAL_H - 1);
        out.global_grid[v50_global_idx(3, gy, gx)] = sign;
        if let Some((lx, ly)) = v50_local_cell_xy(dc.x, dc.y, origin_x, origin_y, inv_local) {
            out.local_grid[v50_local_idx(7, ly, lx)] = sign;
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
    s[6] = (me.aim_dist / 640.0).clamp(0.0, 1.5);
    s[7] = me.hp / me.max_hp();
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

    // 4. Own Single-Hand Live Rune Buffer [22..34]
    let rt = me.rune_buf.telegraph_vec();
    s[22..30].copy_from_slice(&rt);
    s[30] = me.rune_buf.channel_cd as f32 / 4.0;
    s[31] = (me.rune_buf.global_cd / 2.0).min(1.0);
    s[32] = (me.rune_buf.estimated_mana() / MAGE_MAX_MANA).min(2.0);
    s[33] = if me.statuses.overcharge_timer > 0.0 {
        (me.statuses.overcharge_timer / 8.0).min(1.5)
    } else {
        (me.statuses.leyline_max_bonus / 100.0).min(1.0)
    };
    for (slot, &r) in me.rune_buf.runes.iter().take(RUNE_BUF_SLOTS).enumerate() {
        out.rune_buf_ids[slot] = (r as u8) + 1;
    }

    // 5. 8 Exact DDA Radial Terrain Rays [34..42]
    const RAY_DIST: f32 = 336.0;
    const INV_RAY_DIST: f32 = 1.0 / RAY_DIST;
    const D45: f32 = std::f32::consts::FRAC_1_SQRT_2 * RAY_DIST;
    const RAY8: [(f32, f32); 8] = [
        (RAY_DIST, 0.0),
        (D45, D45),
        (0.0, RAY_DIST),
        (-D45, D45),
        (-RAY_DIST, 0.0),
        (-D45, -D45),
        (0.0, -RAY_DIST),
        (D45, -D45),
    ];
    for (r, &(dx, dy)) in RAY8.iter().enumerate() {
        s[34 + r] = match sim.terrain.raycast_dda(me.x, me.y, me.x + dx, me.y + dy) {
            Some(d) => (d * INV_RAY_DIST).clamp(0.0, 1.0),
            None => 1.0,
        };
    }

    // 6. Own Cursor Coordinates & Exact Probe Under Cursor [42..54]
    let cur_dx = me.aim_x - me.x;
    let cur_dy = me.aim_y - me.y;
    let cur_dist = (cur_dx * cur_dx + cur_dy * cur_dy).sqrt();
    let (cfx, cfy) = ElementalFields::field_coords(me.aim_x, me.aim_y);
    let cfidx = cfy * FIELD_W + cfx;
    let cur_in_solid = sim.terrain.is_solid_world(me.aim_x, me.aim_y);
    let cur_over_void = me.aim_y > sim.void_level_y
        || sim.terrain.raycast_dda(me.aim_x, me.aim_y, me.aim_x, WORLD_H - 4.0).is_none();
    let cur_los = sim.terrain.has_line_of_sight(me.x, me.y, me.aim_x, me.aim_y);
    let mut cur_enemy_d2 = f32::MAX;
    for m in &sim.mages {
        if m.alive && m.id != mage_id {
            let d2 = (m.x - me.aim_x).powi(2) + (m.y - me.aim_y).powi(2);
            if d2 < cur_enemy_d2 {
                cur_enemy_d2 = d2;
            }
        }
    }
    let cur_enemy_dist = if cur_enemy_d2 < f32::MAX {
        (cur_enemy_d2.sqrt() / 800.0).min(2.0)
    } else {
        2.0
    };
    s[V50_CURSOR_BASE + 0] = (cur_dx / 640.0).clamp(-1.5, 1.5);
    s[V50_CURSOR_BASE + 1] = (cur_dy / 640.0).clamp(-1.5, 1.5);
    s[V50_CURSOR_BASE + 2] = (cur_dist / 640.0).clamp(0.0, 1.5);
    s[V50_CURSOR_BASE + 3] = if cur_in_solid { 1.0 } else { 0.0 };
    s[V50_CURSOR_BASE + 4] = if c_water || sim.fields.water_density[cfidx] > 0 { 1.0 } else { 0.0 };
    s[V50_CURSOR_BASE + 5] = if c_acid || sim.fields.acid_density[cfidx] > 0 { 1.0 } else { 0.0 };
    s[V50_CURSOR_BASE + 6] = if c_lava || sim.fields.lava_density[cfidx] > 0 { 1.0 } else { 0.0 };
    s[V50_CURSOR_BASE + 7] = if c_fire || sim.fields.fire_density[cfidx] > 0 || sim.fields.blue_fire_density[cfidx] > 0 { 1.0 } else { 0.0 };
    s[V50_CURSOR_BASE + 8] = if cur_over_void { 1.0 } else { 0.0 };
    s[V50_CURSOR_BASE + 9] = if cur_los { 1.0 } else { 0.0 };
    s[V50_CURSOR_BASE + 10] = cur_enemy_dist;
    s[V50_CURSOR_BASE + 11] = (cursor_matter as f32 / 16.0).min(1.0);

    // 7. Manipulable Matter Probe Around Self [54..60]
    let near_boulders = sim
        .boulders
        .iter()
        .filter(|b| (b.x - me.x).powi(2) + (b.y - me.y).powi(2) <= 220.0 * 220.0)
        .count();
    s[V50_MATTER_BASE + 0] = (near_water as f32 / 16.0).min(1.0);
    s[V50_MATTER_BASE + 1] = (near_fire as f32 / 16.0).min(1.0);
    s[V50_MATTER_BASE + 2] = (near_acid as f32 / 16.0).min(1.0);
    s[V50_MATTER_BASE + 3] = (near_lava as f32 / 16.0).min(1.0);
    s[V50_MATTER_BASE + 4] = (near_ice_deb as f32 / 16.0).min(1.0);
    s[V50_MATTER_BASE + 5] = (near_boulders as f32 / 4.0).min(1.0);

    // 7b. Mythic Self-Awareness Scalars [60..72] (v3.7.0 / v46)
    let rs = me.rewind_sample_ago(149);
    let rw_dx = ((rs.x - me.x) / 800.0).clamp(-2.0, 2.0);
    let rw_dy = ((rs.y - me.y) / 800.0).clamp(-2.0, 2.0);
    let rw_hp_gain = ((rs.hp - me.hp).max(0.0) * 0.65 / me.max_hp()).clamp(0.0, 1.0);
    let in_domain_code = if let Some((dom_owner, _dom_team, dom_elem)) = sim.domain_at(me.x, me.y) {
        let dom_ally = dom_owner == mage_id
            || (sim.mode.is_team_mode()
                && sim.mages.get(dom_owner).map(|o| o.team == me.team).unwrap_or(false));
        let sign = if dom_ally { 1.0 } else { -1.0 };
        sign * ((dom_elem as f32) + 1.0) * 0.2
    } else {
        0.0
    };
    s[V50_SELF_MYTHIC_BASE + 0] = (me.statuses.spirit_walk_timer / 1.8).clamp(0.0, 1.0);
    s[V50_SELF_MYTHIC_BASE + 1] = (me.statuses.chrono_haste_timer / 3.5).clamp(0.0, 1.0);
    s[V50_SELF_MYTHIC_BASE + 2] = (me.statuses.devour_timer / 1.1).clamp(0.0, 1.0);
    s[V50_SELF_MYTHIC_BASE + 3] = (me.statuses.devour_stored_dmg / 50.0).clamp(0.0, 1.0);
    s[V50_SELF_MYTHIC_BASE + 4] = rw_dx;
    s[V50_SELF_MYTHIC_BASE + 5] = rw_dy;
    s[V50_SELF_MYTHIC_BASE + 6] = rw_hp_gain;
    s[V50_SELF_MYTHIC_BASE + 7] = if sim.has_enemy_mimic_spell(mage_id) && me.statuses.mimic_cd <= 0.0 { 1.0 } else { 0.0 };
    s[V50_SELF_MYTHIC_BASE + 8] = if sim.portals.iter().any(|p| p.owner == mage_id) { 1.0 } else { 0.0 };
    s[V50_SELF_MYTHIC_BASE + 9] = if sim.golems.iter().any(|g| g.owner == mage_id && g.hp > 0.0) { 1.0 } else { 0.0 };
    s[V50_SELF_MYTHIC_BASE + 10] = if sim.obelisks.iter().any(|o| o.owner == mage_id && o.hp > 0.0) { 1.0 } else { 0.0 };
    s[V50_SELF_MYTHIC_BASE + 11] = in_domain_code;

    // v3.8.0 (+4 self-awareness channels: 72=buf_over_max_mana, 73=pop_ready, 74=abyss_left, 75=abyss_right)
    let est_cost = me.rune_buf.estimated_mana();
    let max_m = me.max_mana();
    let over_max = !me.rune_buf.runes.is_empty() && est_cost > max_m;
    s[V50_SELF_V38_BASE + 0] = if over_max {
        ((est_cost - max_m) / 100.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let pop_ok = me.alive
        && !me.rune_buf.runes.is_empty()
        && me.statuses.jinx_timer <= 0.0
        && (over_max || (me.pop_cd <= 0.0 && me.pops_since_cast < 4));
    s[V50_SELF_V38_BASE + 1] = if pop_ok {
        if over_max {
            1.0
        } else {
            ((4u8.saturating_sub(me.pops_since_cast)) as f32 * 0.25).clamp(0.25, 1.0)
        }
    } else {
        0.0
    };
    // v4.4.1 2-stage symmetric abyss lookahead (1.0 at 36px immediate edge, 0.5 at 72px early warning)
    s[V50_SELF_V38_BASE + 2] = if sim.terrain.has_abyss_below(me.x - 36.0, me.y) {
        1.0
    } else if sim.terrain.has_abyss_below(me.x - 72.0, me.y) {
        0.5
    } else {
        0.0
    };
    s[V50_SELF_V38_BASE + 3] = if sim.terrain.has_abyss_below(me.x + 36.0, me.y) {
        1.0
    } else if sim.terrain.has_abyss_below(me.x + 72.0, me.y) {
        0.5
    } else {
        0.0
    };

    // 8. Explicit 8 Nearest Projectiles / Traps / Orbs [60..124]
    let mut proj_list: [(f32, usize); 32] = [(f32::MAX, 0); 32];
    let mut pc = 0usize;
    for (pi, p) in sim.projectiles.iter().enumerate() {
        let d2 = (p.x - me.x).powi(2) + (p.y - me.y).powi(2);
        if pc < 32 {
            proj_list[pc] = (d2, pi);
            pc += 1;
        }
    }
    if pc > 1 {
        proj_list[..pc].sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    for (slot, &(_, pi)) in proj_list[..pc.min(V50_MAX_OBS_PROJ)].iter().enumerate() {
        let p = &sim.projectiles[pi];
        let b = V50_PROJ_BASE + slot * V50_PROJ_STRIDE;
        let elem = p
            .segment
            .effects
            .first()
            .map(|r| *r as u8 as f32 / crate::runes::Rune::COUNT as f32)
            .unwrap_or(0.5);
        s[b + 0] = ((p.x - me.x) / 800.0).clamp(-2.0, 2.0);
        s[b + 1] = ((p.y - me.y) / 800.0).clamp(-2.0, 2.0);
        s[b + 2] = (p.vx / 900.0).clamp(-2.0, 2.0);
        s[b + 3] = (p.vy / 900.0).clamp(-2.0, 2.0);
        s[b + 4] = (p.radius / 40.0).clamp(0.0, 2.0);
        s[b + 5] = if p.owner == mage_id { -1.0 } else { 1.0 };
        s[b + 6] = elem;
        s[b + 7] = match p.kind {
            crate::sim::ProjectileKind::RuneTrap => 1.0,
            crate::sim::ProjectileKind::Orb => 0.5,
            _ => 0.0,
        };
    }

    // 9. Explicit 10 Priority-Filled Field Entities [136..236] (v3.7.0 / v46: 10 slots x 10 floats)
    // Layout: [rel_x/800, rel_y/800, dir_or_vx, dir_or_vy, radius_or_len, kind_code, team_sign (-1=own/ally, +1=enemy, 0=neutral), aux_a, aux_b, life_frac]
    let team_sign_of = |owner: usize| -> f32 {
        if owner == mage_id
            || (sim.mode.is_team_mode()
                && sim.mages.get(owner).map(|o| o.team == me.team).unwrap_or(false))
        {
            -1.0
        } else {
            1.0
        }
    };
    let mut ents: [(u8, f32, [f32; V50_FIELD_ENT_STRIDE]); 80] = [(255, f32::MAX, [0.0; V50_FIELD_ENT_STRIDE]); 80];
    let mut ec = 0usize;
    let mut push_ent = |prio: u8, d2: f32, feat: [f32; V50_FIELD_ENT_STRIDE]| {
        if ec < 80 {
            ents[ec] = (prio, d2, feat);
            ec += 1;
        }
    };

    // Priority 0: High-threat & Mythic entities (never evicted by TerrainChunks!)
    for bh in &sim.black_holes {
        let d2 = (bh.x - me.x).powi(2) + (bh.y - me.y).powi(2);
        push_ent(0, d2, [
            ((bh.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((bh.y - me.y) / 800.0).clamp(-2.0, 2.0),
            (bh.vx / 400.0).clamp(-2.0, 2.0),
            (bh.vy / 400.0).clamp(-2.0, 2.0),
            (bh.radius / 200.0).clamp(0.0, 2.0),
            0.96, // BlackHole
            team_sign_of(bh.owner),
            (bh.absorbed_mass / 100.0).clamp(0.0, 1.0),
            (bh.life / bh.max_life.max(0.1)).clamp(0.0, 1.0),
            (bh.life / 2.5).clamp(0.0, 1.0),
        ]);
    }
    for ws in &sim.world_slashes {
        let mx = (ws.x0 + ws.x1) * 0.5;
        let my = (ws.y0 + ws.y1) * 0.5;
        let d2 = (mx - me.x).powi(2) + (my - me.y).powi(2);
        let dx = ws.x1 - ws.x0;
        let dy = ws.y1 - ws.y0;
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        push_ent(0, d2, [
            ((mx - me.x) / 800.0).clamp(-2.0, 2.0),
            ((my - me.y) / 800.0).clamp(-2.0, 2.0),
            dx / len,
            dy / len,
            (len / 420.0).clamp(0.0, 2.0),
            -0.92, // WorldSlash telegraph / rift
            team_sign_of(ws.owner),
            (ws.telegraph / 0.35).clamp(0.0, 1.0),
            if ws.triggered { 1.0 } else { 0.0 },
            ((ws.telegraph + ws.fade) / 0.55).clamp(0.0, 1.0),
        ]);
    }
    for g in &sim.golems {
        if g.hp <= 0.0 { continue; }
        let d2 = (g.x - me.x).powi(2) + (g.y - me.y).powi(2);
        let mat_code = match g.material {
            Material::Ice => 0.5,
            Material::Metal => 0.75,
            _ => 0.25,
        };
        push_ent(0, d2, [
            ((g.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((g.y - me.y) / 800.0).clamp(-2.0, 2.0),
            (g.vx / 500.0).clamp(-2.0, 2.0),
            (g.vy / 600.0).clamp(-2.0, 2.0),
            (g.radius / 200.0).clamp(0.0, 2.0),
            0.88, // Golem
            team_sign_of(g.owner),
            (g.hp / g.max_hp.max(1.0)).clamp(0.0, 1.0),
            mat_code,
            (g.life / 10.0).clamp(0.0, 1.0),
        ]);
    }
    for ob in &sim.obelisks {
        if ob.hp <= 0.0 { continue; }
        let d2 = (ob.x - me.x).powi(2) + (ob.y - me.y).powi(2);
        push_ent(0, d2, [
            ((ob.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((ob.y - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            (ob.radius / 200.0).clamp(0.0, 2.0),
            -0.84, // Obelisk
            team_sign_of(ob.owner),
            (ob.hp / ob.max_hp.max(1.0)).clamp(0.0, 1.0),
            (ob.shots_left as f32 / 5.0).clamp(0.0, 1.0),
            (ob.life / 6.0).clamp(0.0, 1.0),
        ]);
    }
    for ms in &sim.maelstroms {
        let d2 = (ms.x - me.x).powi(2) + (ms.y - me.y).powi(2);
        push_ent(0, d2, [
            ((ms.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((ms.y - me.y) / 800.0).clamp(-2.0, 2.0),
            (ms.dir * 0.35).clamp(-2.0, 2.0),
            0.0,
            (ms.radius / 200.0).clamp(0.0, 2.0),
            0.80, // Maelstrom
            team_sign_of(ms.owner),
            (ms.element as f32) * 0.33,
            (ms.life / 4.2).clamp(0.0, 1.0),
            (ms.life / 4.2).clamp(0.0, 1.0),
        ]);
    }
    for pp in &sim.portals {
        let ts = team_sign_of(pp.owner);
        let lf = (pp.life / pp.max_life.max(0.1)).clamp(0.0, 1.0);
        // Push Portal A (with exit B coords in aux_a, aux_b) and Portal B (with exit A coords)
        let d2a = (pp.ax - me.x).powi(2) + (pp.ay - me.y).powi(2);
        push_ent(0, d2a, [
            ((pp.ax - me.x) / 800.0).clamp(-2.0, 2.0),
            ((pp.ay - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            (pp.radius / 200.0).clamp(0.0, 2.0),
            FIELD_KIND_PORTAL,
            ts,
            ((pp.bx - me.x) / 800.0).clamp(-2.0, 2.0),
            ((pp.by - me.y) / 800.0).clamp(-2.0, 2.0),
            lf,
        ]);
        let d2b = (pp.bx - me.x).powi(2) + (pp.by - me.y).powi(2);
        push_ent(0, d2b, [
            ((pp.bx - me.x) / 800.0).clamp(-2.0, 2.0),
            ((pp.by - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            (pp.radius / 200.0).clamp(0.0, 2.0),
            FIELD_KIND_PORTAL,
            ts,
            ((pp.ax - me.x) / 800.0).clamp(-2.0, 2.0),
            ((pp.ay - me.y) / 800.0).clamp(-2.0, 2.0),
            lf,
        ]);
    }
    for dm in &sim.domains {
        let d2 = (dm.x - me.x).powi(2) + (dm.y - me.y).powi(2);
        push_ent(0, d2, [
            ((dm.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((dm.y - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            (dm.radius / 200.0).clamp(0.0, 2.0),
            -0.76, // Domain
            team_sign_of(dm.owner),
            (dm.elem as f32) * 0.25,
            (dm.life / dm.max_life.max(0.1)).clamp(0.0, 1.0),
            (dm.life / 5.0).clamp(0.0, 1.0),
        ]);
    }
    for ae in &sim.astral_echoes {
        let d2 = (ae.x - me.x).powi(2) + (ae.y - me.y).powi(2);
        push_ent(0, d2, [
            ((ae.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((ae.y - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            0.20,
            -0.70, // AstralEcho
            team_sign_of(ae.owner),
            (ae.delay / 1.1).clamp(0.0, 1.0),
            0.0,
            (ae.delay / 1.1).clamp(0.0, 1.0),
        ]);
    }
    // v4.0.0 New Runes & Interactive Biomes in FieldEnc 10x10 (with team_sign)
    for nf in &sim.null_fields {
        let d2 = (nf.x - me.x).powi(2) + (nf.y - me.y).powi(2);
        push_ent(0, d2, [
            ((nf.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((nf.y - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            (nf.radius / 200.0).clamp(0.0, 2.0),
            -0.64, // NullField
            team_sign_of(nf.owner),
            (nf.tier as f32) * 0.25,
            0.0,
            (nf.life / nf.max_life.max(0.1)).clamp(0.0, 1.0),
        ]);
    }
    for bp in &sim.briar_patches {
        let d2 = (bp.x - me.x).powi(2) + (bp.y - me.y).powi(2);
        push_ent(1, d2, [
            ((bp.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((bp.y - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            (bp.radius / 200.0).clamp(0.0, 2.0),
            -0.52, // BriarPatch
            team_sign_of(bp.owner),
            if bp.burning_timer > 0.0 { 1.0 } else { 0.0 },
            (bp.tier as f32) * 0.25,
            (bp.life / bp.max_life.max(0.1)).clamp(0.0, 1.0),
        ]);
    }
    for sc in &sim.storm_clouds {
        let d2 = (sc.x - me.x).powi(2) + (sc.y - me.y).powi(2);
        push_ent(0, d2, [
            ((sc.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((sc.y - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            (sc.radius / 200.0).clamp(0.0, 2.0),
            -0.46, // StormCloud
            team_sign_of(sc.owner),
            1.0,
            0.0,
            (sc.life / sc.max_life.max(0.1)).clamp(0.0, 1.0),
        ]);
    }
    for py in &sim.relay_pylons {
        if !py.intact { continue; }
        let d2 = (py.x - me.x).powi(2) + (py.y - me.y).powi(2);
        push_ent(1, d2, [
            ((py.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((py.y - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            0.18,
            0.30, // RelayPylon
            0.0,
            (py.hp / py.max_hp.max(1.0)).clamp(0.0, 1.0),
            0.0,
            1.0,
        ]);
    }

    // Priority 1: Tactical & Objective entities
    if let Some(ref cr) = sim.arcane_crystal {
        if cr.active {
            let d2 = (cr.x - me.x).powi(2) + (cr.y - me.y).powi(2);
            push_ent(1, d2, [
                ((cr.x - me.x) / 800.0).clamp(-2.0, 2.0),
                ((cr.y - me.y) / 800.0).clamp(-2.0, 2.0),
                0.0,
                0.0,
                (cr.hp / cr.max_hp).clamp(0.0, 1.0),
                0.25, // ArcaneCrystal
                0.0,  // Neutral objective
                (cr.hp / cr.max_hp).clamp(0.0, 1.0),
                0.0,
                1.0,
            ]);
        }
    }
    for z in &sim.zones {
        let d2 = (z.x - me.x).powi(2) + (z.y - me.y).powi(2);
        let kind = if z.is_barrier {
            0.42
        } else if z.is_leyline {
            0.15
        } else {
            0.25
        };
        push_ent(1, d2, [
            ((z.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((z.y - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            (z.radius / 200.0).clamp(0.0, 2.0),
            kind,
            team_sign_of(z.owner),
            if z.is_barrier { (z.barrier_hp / 160.0).clamp(0.0, 1.0) } else { 0.0 },
            0.0,
            (z.life / 6.0).clamp(0.0, 1.0),
        ]);
    }
    for sf in &sim.stasis_fields {
        let d2 = (sf.x - me.x).powi(2) + (sf.y - me.y).powi(2);
        push_ent(1, d2, [
            ((sf.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((sf.y - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            (sf.radius / 200.0).clamp(0.0, 2.0),
            0.35, // StasisField
            team_sign_of(sf.owner),
            0.0,
            0.0,
            (sf.life / 4.0).clamp(0.0, 1.0),
        ]);
    }
    for pr in &sim.prisms {
        let d2 = (pr.x - me.x).powi(2) + (pr.y - me.y).powi(2);
        push_ent(1, d2, [
            ((pr.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((pr.y - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            22.0 / 200.0,
            0.60, // PrismNode
            team_sign_of(pr.owner),
            0.0,
            0.0,
            (pr.life / 8.0).clamp(0.0, 1.0),
        ]);
    }
    for lv in &sim.levitators {
        let d2 = (lv.x - me.x).powi(2) + (lv.y - me.y).powi(2);
        push_ent(1, d2, [
            ((lv.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((lv.y - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            (lv.radius / 200.0).clamp(0.0, 2.0),
            0.85, // LevitatorZone
            team_sign_of(lv.owner),
            0.0,
            0.0,
            (lv.life / 4.0).clamp(0.0, 1.0),
        ]);
    }
    for tl in &sim.tethers {
        let (ax, ay) = sim.tether_end_a(tl);
        let (bx, by) = sim.tether_end_b(tl);
        let mx = (ax + bx) * 0.5;
        let my = (ay + by) * 0.5;
        let d2 = (mx - me.x).powi(2) + (my - me.y).powi(2);
        let dx = bx - ax;
        let dy = by - ay;
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        push_ent(1, d2, [
            ((mx - me.x) / 800.0).clamp(-2.0, 2.0),
            ((my - me.y) / 800.0).clamp(-2.0, 2.0),
            dx / len,
            dy / len,
            (len / 400.0).clamp(0.0, 2.5),
            -0.35, // TetherLink
            team_sign_of(tl.owner),
            0.0,
            0.0,
            (tl.life / 5.0).clamp(0.0, 1.0),
        ]);
    }
    for an in &sim.anchors {
        let d2 = (an.x - me.x).powi(2) + (an.y - me.y).powi(2);
        push_ent(1, d2, [
            ((an.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((an.y - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            0.25,
            -0.60, // AnchorMark
            team_sign_of(an.owner),
            0.0,
            0.0,
            (an.life / 8.0).clamp(0.0, 1.0),
        ]);
    }
    for bm in &sim.beams {
        let mx = (bm.x0 + bm.x1) * 0.5;
        let my = (bm.y0 + bm.y1) * 0.5;
        let d2 = (mx - me.x).powi(2) + (my - me.y).powi(2);
        let dx = bm.x1 - bm.x0;
        let dy = bm.y1 - bm.y0;
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        push_ent(1, d2, [
            ((mx - me.x) / 800.0).clamp(-2.0, 2.0),
            ((my - me.y) / 800.0).clamp(-2.0, 2.0),
            dx / len,
            dy / len,
            (len / 400.0).clamp(0.0, 2.5),
            0.50, // Beam
            team_sign_of(bm.owner),
            0.0,
            0.0,
            (bm.life / 0.35).clamp(0.0, 1.0),
        ]);
    }
    for bm in &sim.active_beams {
        let mx = (bm.x0 + bm.x1) * 0.5;
        let my = (bm.y0 + bm.y1) * 0.5;
        let d2 = (mx - me.x).powi(2) + (my - me.y).powi(2);
        let dx = bm.x1 - bm.x0;
        let dy = bm.y1 - bm.y0;
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        let life_norm = if bm.is_telegraph() {
            (bm.telegraph_left / 0.12).clamp(0.0, 1.0)
        } else {
            (bm.active_left / 0.22).clamp(0.0, 1.0)
        };
        push_ent(1, d2, [
            ((mx - me.x) / 800.0).clamp(-2.0, 2.0),
            ((my - me.y) / 800.0).clamp(-2.0, 2.0),
            dx / len,
            dy / len,
            (len / 400.0).clamp(0.0, 2.5),
            0.50, // Beam (telegraph & active)
            team_sign_of(bm.owner),
            if bm.is_telegraph() { 0.5 } else { 1.0 },
            0.0,
            life_norm,
        ]);
    }
    for gw in &sim.gravity_wells {
        let d2 = (gw.x - me.x).powi(2) + (gw.y - me.y).powi(2);
        push_ent(1, d2, [
            ((gw.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((gw.y - me.y) / 800.0).clamp(-2.0, 2.0),
            0.0,
            0.0,
            (gw.radius / 200.0).clamp(0.0, 2.0),
            1.0, // GravityWell
            team_sign_of(gw.owner),
            0.0,
            0.0,
            (gw.life / 4.0).clamp(0.0, 1.0),
        ]);
    }

    // Priority 2: TerrainChunks / Boulders (fill remaining slots after critical entities)
    for bl in &sim.boulders {
        let d2 = (bl.x - me.x).powi(2) + (bl.y - me.y).powi(2);
        push_ent(2, d2, [
            ((bl.x - me.x) / 800.0).clamp(-2.0, 2.0),
            ((bl.y - me.y) / 800.0).clamp(-2.0, 2.0),
            (bl.vx / 700.0).clamp(-2.0, 2.0),
            (bl.vy / 700.0).clamp(-2.0, 2.0),
            (bl.radius / 200.0).clamp(0.0, 2.0),
            0.75, // Boulder
            if bl.owner != mage_id || bl.vy > 80.0 { 1.0 } else { -1.0 },
            0.0,
            0.0,
            (bl.life / 10.0).clamp(0.0, 1.0),
        ]);
    }

    if ec > 1 {
        ents[..ec].sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    }
    for (slot, &(_, _, feat)) in ents[..ec.min(V50_MAX_OBS_FIELD_ENT)].iter().enumerate() {
        let b = V50_FIELD_ENT_BASE + slot * V50_FIELD_ENT_STRIDE;
        s[b..b + V50_FIELD_ENT_STRIDE].copy_from_slice(&feat);
    }

    // 10. Opponent Perception [152..272] (up to 3 nearest mages/decoys x 40 floats each; enemies ALWAYS precede allies!)
    #[derive(Clone, Copy)]
    enum OppRef {
        None,
        Mage(usize),
        Decoy(usize),
    }
    let mut others: [(u8, f32, OppRef); 8] = [(2, f32::MAX, OppRef::None); 8];
    let mut oc = 0usize;
    for m in &sim.mages {
        if m.id == mage_id || !m.alive {
            continue;
        }
        let d2 = (m.x - me.x).powi(2) + (m.y - me.y).powi(2);
        let is_ally = u8::from(sim.mode.is_team_mode() && m.team == me.team);
        if oc < 8 {
            others[oc] = (is_ally, d2, OppRef::Mage(m.id));
            oc += 1;
        }
    }
    for (di, dc) in sim.decoys.iter().enumerate() {
        if dc.hp <= 0.0 || dc.owner == mage_id {
            continue;
        }
        let is_ally = u8::from(sim.mode.is_team_mode() && dc.team == me.team);
        if is_ally != 0 {
            continue;
        }
        let d2 = (dc.x - me.x).powi(2) + (dc.y - me.y).powi(2);
        if oc < 8 {
            others[oc] = (0, d2, OppRef::Decoy(di));
            oc += 1;
        }
    }
    if oc > 1 {
        others[..oc].sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    }

    for (slot, &(_, _, oref)) in others[..oc.min(3)].iter().enumerate() {
        let base = V50_OPP_BASE + slot * V50_OPP_STRIDE;
        match oref {
            OppRef::Mage(oid) => {
                let o = &sim.mages[oid];
                let is_ally = sim.mode.is_team_mode() && o.team == me.team;
                let occluded = !is_ally && !sim.has_arcane_domain_reveal(me.team, o.x, o.y) && is_smoke_occluded(&sim.fields, me.x, me.y, o.x, o.y);
                let has_los = !occluded && sim.terrain.has_line_of_sight(me.x, me.y, o.x, o.y);

                s[base + 6] = o.hp / o.max_hp();
                s[base + 7] = o.mana / MAGE_MAX_MANA;
                s[base + 8] = if o.grounded { 1.0 } else { 0.0 };
                s[base + 9] = if is_ally { 1.0 } else { -1.0 };
                s[base + 10] = if o.statuses.wet > 0.0 { 1.0 } else { 0.0 };
                s[base + 11] = if o.statuses.burning > 0.0 { 1.0 } else { 0.0 };
                s[base + 12] = if o.statuses.frozen > 0.0 { 1.0 } else { 0.0 };
                s[base + 13] = if o.statuses.shield_hp > 0.0 { 1.0 } else { 0.0 };
                s[base + 14] = if o.statuses.reflect_timer > 0.0 { 1.0 } else { 0.0 };
                s[base + 15] = if has_los { 1.0 } else { 0.0 };

                if !occluded {
                    s[base] = ((o.x - me.x) / 1000.0).clamp(-2.0, 2.0);
                    s[base + 1] = ((o.y - me.y) / 800.0).clamp(-2.0, 2.0);
                    s[base + 2] = (o.vx / 500.0).clamp(-2.0, 2.0);
                    s[base + 3] = (o.vy / 600.0).clamp(-2.0, 2.0);
                    s[base + 4] = o.aim_angle.cos();
                    s[base + 5] = o.aim_angle.sin();

                    let o_tel = o.rune_buf.telegraph_vec();
                    s[base + 16..base + 24].copy_from_slice(&o_tel);

                    let odx = o.x - me.x;
                    let ody = o.y - me.y;
                    let odist = (odx * odx + ody * ody).sqrt().max(1.0);
                    s[base + 24] = odx / odist;
                    s[base + 25] = ody / odist;
                    s[base + 26] = ((o.aim_x - me.x) / 640.0).clamp(-2.0, 2.0);
                    s[base + 27] = ((o.aim_y - me.y) / 640.0).clamp(-2.0, 2.0);
                }

                // Cast history [28..30]
                for k in 0..2 {
                    let emb = &o.cast_history_embeds[2 + k];
                    s[base + 28 + k] = (emb[4] + emb[5] * 2.0 + emb[6] * 3.0 + emb[7] * 4.0 + emb[10] * 5.0 + emb[11] * 6.0) * 0.1;
                }

                // Behavioral Style Profile [30..40]
                let style = o.style_counters.to_feature_vec();
                s[base + 30..base + 40].copy_from_slice(&style);
            }
            OppRef::Decoy(di) => {
                let dc = &sim.decoys[di];
                let occluded = is_smoke_occluded(&sim.fields, me.x, me.y, dc.x, dc.y);
                let has_los = !occluded && sim.terrain.has_line_of_sight(me.x, me.y, dc.x, dc.y);
                let owner_hp = sim.mages.get(dc.owner).map(|m| m.hp / m.max_hp()).unwrap_or(0.6);
                let owner_mana = sim.mages.get(dc.owner).map(|m| m.mana / MAGE_MAX_MANA).unwrap_or(0.6);

                s[base + 6] = owner_hp;
                s[base + 7] = owner_mana;
                s[base + 8] = if dc.grounded { 1.0 } else { 0.0 };
                s[base + 9] = -1.0;
                s[base + 15] = if has_los { 1.0 } else { 0.0 };
                if !occluded {
                    s[base] = ((dc.x - me.x) / 1000.0).clamp(-2.0, 2.0);
                    s[base + 1] = ((dc.y - me.y) / 800.0).clamp(-2.0, 2.0);
                    s[base + 2] = (dc.vx / 500.0).clamp(-2.0, 2.0);
                    s[base + 3] = (dc.vy / 600.0).clamp(-2.0, 2.0);
                    s[base + 4] = dc.facing;
                    s[base + 5] = 0.0;
                    let odx = dc.x - me.x;
                    let ody = dc.y - me.y;
                    let odist = (odx * odx + ody * ody).sqrt().max(1.0);
                    s[base + 24] = odx / odist;
                    s[base + 25] = ody / odist;
                }
            }
            OppRef::None => {}
        }
    }
}



#[inline(always)]
fn v50_pool_2x2_avg(plane: &[f32], h: usize, w: usize, dst: &mut [f32]) {
    let pw = w / 2;
    let ph = h / 2;
    for py in 0..ph {
        let r0 = &plane[(py * 2) * w..(py * 2 + 1) * w];
        let r1 = &plane[(py * 2 + 1) * w..(py * 2 + 2) * w];
        let out_row = &mut dst[py * pw..(py + 1) * pw];
        for px in 0..pw {
            let x0 = px * 2;
            out_row[px] = (r0[x0] + r0[x0 + 1] + r1[x0] + r1[x0 + 1]) * 0.25;
        }
    }
}

#[inline(always)]
fn v50_pool_2x2_signed_max(plane: &[f32], h: usize, w: usize, dst: &mut [f32]) {
    let pw = w / 2;
    let ph = h / 2;
    for py in 0..ph {
        let r0 = &plane[(py * 2) * w..(py * 2 + 1) * w];
        let r1 = &plane[(py * 2 + 1) * w..(py * 2 + 2) * w];
        let out_row = &mut dst[py * pw..(py + 1) * pw];
        for px in 0..pw {
            let x0 = px * 2;
            let vals = [r0[x0], r0[x0 + 1], r1[x0], r1[x0 + 1]];
            let mut max_abs = 0.0_f32;
            let mut max_val = 0.0_f32;
            for v in vals {
                let va = v.abs();
                if va > max_abs {
                    max_abs = va;
                    max_val = v;
                }
            }
            out_row[px] = max_val;
        }
    }
}

pub fn pool_v50_spatial_features(obs: &V50SpatialObservation, out: &mut [f32; V50_SPATIAL_POOL_DIM]) {
    const LOCAL_PLANE: usize = V50_LOCAL_H * V50_LOCAL_W;
    const LOCAL_OUT_PLANE: usize = V50_LOCAL_POOL_H * V50_LOCAL_POOL_W;
    const GLOBAL_PLANE: usize = V50_GLOBAL_H * V50_GLOBAL_W;
    const GLOBAL_OUT_PLANE: usize = V50_GLOBAL_POOL_H * V50_GLOBAL_POOL_W;

    let mut cursor = 0usize;
    for ch in 0..V50_LOCAL_CH {
        let plane = &obs.local_grid[ch * LOCAL_PLANE..(ch + 1) * LOCAL_PLANE];
        let dst = &mut out[cursor..cursor + LOCAL_OUT_PLANE];
        if matches!(ch, 0 | 1 | 3 | 4 | 5 | 7) {
            v50_pool_2x2_signed_max(plane, V50_LOCAL_H, V50_LOCAL_W, dst);
        } else {
            v50_pool_2x2_avg(plane, V50_LOCAL_H, V50_LOCAL_W, dst);
        }
        cursor += LOCAL_OUT_PLANE;
    }
    for ch in 0..V50_GLOBAL_CH {
        let plane = &obs.global_grid[ch * GLOBAL_PLANE..(ch + 1) * GLOBAL_PLANE];
        let dst = &mut out[cursor..cursor + GLOBAL_OUT_PLANE];
        if matches!(ch, 0 | 3 | 5) {
            v50_pool_2x2_signed_max(plane, V50_GLOBAL_H, V50_GLOBAL_W, dst);
        } else {
            v50_pool_2x2_avg(plane, V50_GLOBAL_H, V50_GLOBAL_W, dst);
        }
        cursor += GLOBAL_OUT_PLANE;
    }
}

#[inline]
pub fn decode_v50_discrete_polar_aim(
    scalar: &[f32; V50_SCALAR_OBS_DIM],
    mode: u8,
    ang_bin: u8,
    dist_bin: u8,
) -> (f32, f32) {
    let d_idx = (dist_bin as usize).min(N_DIST_BINS - 1);
    if mode == 0 {
        let mut ex = 0.0_f32;
        let mut ey = 0.0_f32;
        let mut has_enemy = false;
        for slot in 0..3 {
            let base = V50_OPP_BASE + slot * V50_OPP_STRIDE;
            if scalar[base + 9] < -0.5 {
                ex = scalar[base] * 1000.0;
                ey = scalar[base + 1] * 800.0;
                has_enemy = true;
                break;
            }
        }
        if has_enemy {
            let a_idx = (ang_bin as usize).min(N_REL_ANG_BINS - 1);
            let r_enemy = (ex * ex + ey * ey).sqrt().clamp(36.0, CURSOR_MAX_RADIUS);
            let base_theta = if ex.abs() + ey.abs() > 1e-4 { ey.atan2(ex) } else { 0.0 };
            let theta = base_theta + REL_ANG_BINS_DEG[a_idx].to_radians();
            let r = (r_enemy * REL_DIST_MULTS[d_idx]).clamp(36.0, CURSOR_MAX_RADIUS);
            return (
                (r * theta.cos() / CURSOR_MAX_RADIUS).clamp(-1.0, 1.0),
                (r * theta.sin() / CURSOR_MAX_RADIUS).clamp(-1.0, 1.0),
            );
        }
    }
    let e_idx = (ang_bin as usize) % N_EGO_ANG_BINS;
    let theta = (e_idx as f32) * (std::f32::consts::TAU / (N_EGO_ANG_BINS as f32));
    let frac = EGO_DIST_FRACS[d_idx];
    ((frac * theta.cos()).clamp(-1.0, 1.0), (frac * theta.sin()).clamp(-1.0, 1.0))
}

#[derive(Debug, Clone, Deserialize)]
pub struct V50MinGruCell {
    pub w_z: LinearLayer,
    pub w_n: LinearLayer,
}

#[derive(Debug, Clone, Deserialize)]
pub struct V50StructuredEncoder {
    pub local_conv: LinearLayer,
    pub global_conv: LinearLayer,
    pub proj_enc: LinearLayer,
    pub field_enc: LinearLayer,
    pub opp_enc: LinearLayer,
    pub buf_emb: Vec<f32>,
    pub buf_pool_emb: Vec<f32>,
    pub buf_pos_emb: Vec<f32>,
    pub buf_res_emb: Vec<f32>,
    pub buf_pool_res_emb: Vec<f32>,
    pub buf_conv_w: Vec<f32>,
    pub buf_conv_b: Vec<f32>,
    pub rune_state_enc: LinearLayer,
    pub attn_q: LinearLayer,
    pub proj_kv: LinearLayer,
    pub field_kv: LinearLayer,
    pub opp_kv: LinearLayer,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct V50CriticNet {
    pub enc: V50StructuredEncoder,
    pub fc_fused: LinearLayer,
    pub gru: V50MinGruCell,
    pub res_fc1: LinearLayer,
    pub res_fc2: LinearLayer,
    pub head_value: LinearLayer,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct V50BcActorAnchor {
    pub enc: V50StructuredEncoder,
    pub fc_fused: LinearLayer,
    pub swi_gate: LinearLayer,
    pub swi_up: LinearLayer,
    pub swi_down: LinearLayer,
    pub gru1: V50MinGruCell,
    pub gru2: V50MinGruCell,
    pub head_move: LinearLayer,
    pub head_jump: LinearLayer,
    pub head_rune: LinearLayer,
    pub aim_ctx: LinearLayer,
    pub aim_rune_emb: Vec<f32>,
    pub head_aim_mode: LinearLayer,
    pub head_aim_ang: LinearLayer,
    pub head_aim_ego_ang: LinearLayer,
    pub head_aim_dist: LinearLayer,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct V50SpatialGRUActorCritic {
    pub version: u32,
    pub enc: V50StructuredEncoder,
    pub fc_fused: LinearLayer,
    pub swi_gate: LinearLayer,
    pub swi_up: LinearLayer,
    pub swi_down: LinearLayer,
    pub gru1: V50MinGruCell,
    pub gru2: V50MinGruCell,
    pub head_move: LinearLayer,
    pub head_jump: LinearLayer,
    pub head_rune: LinearLayer,
    pub aim_ctx: LinearLayer,
    pub aim_rune_emb: Vec<f32>,
    pub head_aim_mode: LinearLayer,
    pub head_aim_ang: LinearLayer,
    pub head_aim_ego_ang: LinearLayer,
    pub head_aim_dist: LinearLayer,
    pub head_aux: LinearLayer,
    pub critic: V50CriticNet,
    #[serde(default)]
    pub kl_anchor: Option<Box<V50BcActorAnchor>>,
    #[serde(default)]
    pub ppo_step_count: u64,
}

#[inline]
fn linear_1row(x: &[f32], layer: &LinearLayer, y: &mut [f32]) {
    let in_d = layer.in_dim;
    let out_d = layer.out_dim;
    for o in 0..out_d {
        let w = &layer.w[o * in_d..(o + 1) * in_d];
        let mut s = layer.b[o];
        for i in 0..in_d {
            s += w[i] * x[i];
        }
        y[o] = s;
    }
}

#[inline]
fn rms_norm_1row(src: &[f32], dst: &mut [f32]) {
    let mut ss = 0.0_f32;
    for &x in src {
        ss += x * x;
    }
    let inv = 1.0 / (ss / (src.len() as f32) + 1e-5).sqrt();
    for (d, &x) in dst.iter_mut().zip(src.iter()) {
        *d = x * inv;
    }
}

fn conv2x2_dir_pool_1row(
    pools: &[f32],
    grid_offset: usize,
    ch: usize,
    h: usize,
    w: usize,
    out_ch: usize,
    layer: &LinearLayer,
    out: &mut [f32],
) {
    let pos_cnt = h * w;
    let th = h / 2;
    let tw = w / 2;
    let tile_cnt = th * tw;
    let k_dim = ch * 4;
    let mut patch = [0.0_f32; 64];
    let mut pre = [0.0_f32; 32];
    out[..4 * out_ch].fill(f32::NEG_INFINITY);
    out[4 * out_ch..5 * out_ch].fill(0.0);
    let top_limit = (th + 1) / 2;
    let bot_start = th / 2;
    let left_limit = tw / 2;

    for ty in 0..th {
        let y0 = ty * 2;
        let in_top = ty < top_limit;
        let in_bot = ty >= bot_start;
        for tx in 0..tw {
            let x0 = tx * 2;
            for c in 0..ch {
                let cb = grid_offset + c * pos_cnt;
                patch[c * 4] = pools[cb + y0 * w + x0];
                patch[c * 4 + 1] = pools[cb + y0 * w + x0 + 1];
                patch[c * 4 + 2] = pools[cb + (y0 + 1) * w + x0];
                patch[c * 4 + 3] = pools[cb + (y0 + 1) * w + x0 + 1];
            }
            linear_1row(&patch[..k_dim], layer, &mut pre[..out_ch]);
            let in_regs = [in_top, in_bot, tx < left_limit, tx >= left_limit];
            for o in 0..out_ch {
                let a = silu(pre[o]);
                out[4 * out_ch + o] += a;
                for (reg, &active) in in_regs.iter().enumerate() {
                    if active && a > out[reg * out_ch + o] {
                        out[reg * out_ch + o] = a;
                    }
                }
            }
        }
    }
    let inv_t = 1.0 / (tile_cnt as f32);
    for o in 0..out_ch {
        out[4 * out_ch + o] *= inv_t;
    }
}

fn entity_pool_and_collect_1row(
    scalar: &[f32],
    base: usize,
    max_slots: usize,
    stride: usize,
    active_col: usize,
    active_thresh: f32,
    out_dim: usize,
    layer: &LinearLayer,
    out: &mut [f32],
    ent_act_out: &mut [f32],
) -> usize {
    out[..2 * out_dim].fill(0.0);
    let mut pre = [0.0_f32; 32];
    let mut cnt = 0usize;
    for slot in 0..max_slots {
        let off = base + slot * stride;
        if scalar[off + active_col].abs() > active_thresh {
            if cnt == 0 {
                out[..out_dim].fill(f32::NEG_INFINITY);
            }
            linear_1row(&scalar[off..off + stride], layer, &mut pre[..out_dim]);
            let dst_e = &mut ent_act_out[cnt * out_dim..(cnt + 1) * out_dim];
            for e in 0..out_dim {
                let a = silu(pre[e]);
                dst_e[e] = a;
                out[out_dim + e] += a;
                if a > out[e] {
                    out[e] = a;
                }
            }
            cnt += 1;
        }
    }
    if cnt > 0 {
        let inv = 1.0 / (cnt as f32);
        for e in 0..out_dim {
            out[out_dim + e] *= inv;
        }
    }
    cnt
}

fn encode_buf_v50(enc: &V50StructuredEncoder, ids: &[u8; RUNE_BUF_SLOTS], out: &mut [f32]) {
    let mut active = [0u8; RUNE_BUF_SLOTS];
    let mut n_act = 0usize;
    for (slot, &id) in ids.iter().enumerate() {
        if id != 0 {
            active[n_act] = slot as u8;
            n_act += 1;
        }
    }
    let mut tiers = [0u8; RUNE_BUF_SLOTS];
    let mut run_len = 0usize;
    let mut prev_id = 0u8;
    for &slot_u8 in &active[..n_act] {
        let slot = slot_u8 as usize;
        let id = ids[slot];
        if id == prev_id {
            run_len = (run_len + 1).min(V50_BUF_RES_TIERS);
        } else {
            run_len = 1;
            prev_id = id;
        }
        tiers[slot] = (run_len - 1) as u8;
    }

    let tail_start = n_act.saturating_sub(V50_BUF_TAIL_SLOTS);
    let pad = V50_BUF_TAIL_SLOTS.saturating_sub(n_act);
    for k in 0..V50_BUF_TAIL_SLOTS {
        let dst = &mut out[k * V50_BUF_TOKEN_DIM..(k + 1) * V50_BUF_TOKEN_DIM];
        if k < pad {
            dst.copy_from_slice(&enc.buf_emb[..V50_BUF_TOKEN_DIM]);
        } else {
            let slot = active[tail_start + (k - pad)] as usize;
            let tok = (ids[slot] as usize).min(RUNE_VOCAB_SIZE - 1);
            let tier = (tiers[slot] as usize).min(V50_BUF_RES_TIERS - 1);
            let src = &enc.buf_emb[tok * V50_BUF_TOKEN_DIM..(tok + 1) * V50_BUF_TOKEN_DIM];
            let rsrc = &enc.buf_res_emb[tier * V50_BUF_TOKEN_DIM..(tier + 1) * V50_BUF_TOKEN_DIM];
            for i in 0..V50_BUF_TOKEN_DIM {
                dst[i] = src[i] + rsrc[i];
            }
        }
    }

    let (max_dst, mean_dst) = out[V50_BUF_TAIL_DIM..V50_BUF_EMBED_DIM].split_at_mut(V50_BUF_POOL_DIM);
    if n_act == 0 {
        max_dst.fill(0.0);
        mean_dst.fill(0.0);
        return;
    }
    let mut e_seq = [0.0_f32; RUNE_BUF_SLOTS * V50_BUF_POOL_DIM];
    for t in 0..n_act {
        let slot = active[t] as usize;
        let tok = (ids[slot] as usize).min(RUNE_VOCAB_SIZE - 1);
        let tier = (tiers[slot] as usize).min(V50_BUF_RES_TIERS - 1);
        let te = &enc.buf_pool_emb[tok * V50_BUF_POOL_DIM..(tok + 1) * V50_BUF_POOL_DIM];
        let pe = &enc.buf_pos_emb[slot * V50_BUF_POOL_DIM..(slot + 1) * V50_BUF_POOL_DIM];
        let re = &enc.buf_pool_res_emb[tier * V50_BUF_POOL_DIM..(tier + 1) * V50_BUF_POOL_DIM];
        let dst = &mut e_seq[t * V50_BUF_POOL_DIM..(t + 1) * V50_BUF_POOL_DIM];
        for c in 0..V50_BUF_POOL_DIM {
            dst[c] = te[c] + pe[c] + re[c];
        }
    }
    let w0 = &enc.buf_conv_w[0..V50_BUF_POOL_DIM];
    let w1 = &enc.buf_conv_w[V50_BUF_POOL_DIM..2 * V50_BUF_POOL_DIM];
    let w2 = &enc.buf_conv_w[2 * V50_BUF_POOL_DIM..3 * V50_BUF_POOL_DIM];

    max_dst.fill(f32::NEG_INFINITY);
    mean_dst.fill(0.0);
    for t in 0..n_act {
        let e_cur = &e_seq[t * V50_BUF_POOL_DIM..(t + 1) * V50_BUF_POOL_DIM];
        for c in 0..V50_BUF_POOL_DIM {
            let mut z = enc.buf_conv_b[c] + w2[c] * e_cur[c];
            if t >= 1 {
                z += w1[c] * e_seq[(t - 1) * V50_BUF_POOL_DIM + c];
            }
            if t >= 2 {
                z += w0[c] * e_seq[(t - 2) * V50_BUF_POOL_DIM + c];
            }
            let y = e_cur[c] + silu(z);
            mean_dst[c] += y;
            if y > max_dst[c] {
                max_dst[c] = y;
            }
        }
    }
    let inv_n = 1.0 / (n_act as f32);
    for c in 0..V50_BUF_POOL_DIM {
        mean_dst[c] *= inv_n;
    }
}

#[inline]
fn sample_cat_v50<R: Rng>(probs: &[f32], rng: &mut R) -> usize {
    let mut u: f32 = rng.gen();
    for (i, &p) in probs.iter().enumerate() {
        u -= p;
        if u <= 0.0 {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

#[inline]
fn argmax_v50(probs: &[f32]) -> usize {
    probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

impl V50SpatialGRUActorCritic {
    pub fn act_eval_from_sim<R: Rng>(
        &self,
        sim: &SimState,
        mage_id: usize,
        h_prev: &[f32],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (SingleHandAction, Vec<f32>) {
        let mut obs = V50SpatialObservation::default();
        build_v50_spatial_observation_into(sim, mage_id, false, 0, 0, &mut obs);
        self.act_eval(&obs, h_prev, mask, rng)
    }

    pub fn act_eval<R: Rng>(
        &self,
        obs: &V50SpatialObservation,
        h_prev: &[f32],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (SingleHandAction, Vec<f32>) {
        let mut pool = [0.0_f32; V50_SPATIAL_POOL_DIM];
        pool_v50_spatial_features(obs, &mut pool);

        let mut fused = [0.0_f32; V50_FUSED_IN_DIM];
        let mut off = 0usize;
        fused[off..off + V50_CORE_SCALAR_DIM].copy_from_slice(&obs.scalar[..V50_CORE_SCALAR_DIM]);
        off += V50_CORE_SCALAR_DIM;
        fused[off..off + V50_TARGET0_RAW_DIM]
            .copy_from_slice(&obs.scalar[V50_OPP_BASE..V50_OPP_BASE + V50_TARGET0_RAW_DIM]);
        off += V50_TARGET0_RAW_DIM;

        let l_dim = 5 * V50_LOCAL_CONV_OUT;
        conv2x2_dir_pool_1row(
            &pool,
            0,
            V50_LOCAL_CH,
            V50_LOCAL_POOL_H,
            V50_LOCAL_POOL_W,
            V50_LOCAL_CONV_OUT,
            &self.enc.local_conv,
            &mut fused[off..off + l_dim],
        );
        off += l_dim;

        let g_dim = 5 * V50_GLOBAL_CONV_OUT;
        conv2x2_dir_pool_1row(
            &pool,
            V50_LOCAL_CH * V50_LOCAL_POOL_POS,
            V50_GLOBAL_CH,
            V50_GLOBAL_POOL_H,
            V50_GLOBAL_POOL_W,
            V50_GLOBAL_CONV_OUT,
            &self.enc.global_conv,
            &mut fused[off..off + g_dim],
        );
        off += g_dim;

        let p_dim = 2 * V50_PROJ_ENC_DIM;
        let mut proj_act = [0.0_f32; V50_MAX_OBS_PROJ * V50_PROJ_ENC_DIM];
        let pc = entity_pool_and_collect_1row(
            &obs.scalar,
            V50_PROJ_BASE,
            V50_MAX_OBS_PROJ,
            V50_PROJ_STRIDE,
            5,
            0.5,
            V50_PROJ_ENC_DIM,
            &self.enc.proj_enc,
            &mut fused[off..off + p_dim],
            &mut proj_act,
        );
        off += p_dim;

        let f_dim = 2 * V50_FIELD_ENC_DIM;
        let mut field_act = [0.0_f32; V50_MAX_OBS_FIELD_ENT * V50_FIELD_ENC_DIM];
        let fc = entity_pool_and_collect_1row(
            &obs.scalar,
            V50_FIELD_ENT_BASE,
            V50_MAX_OBS_FIELD_ENT,
            V50_FIELD_ENT_STRIDE,
            5,
            0.05,
            V50_FIELD_ENC_DIM,
            &self.enc.field_enc,
            &mut fused[off..off + f_dim],
            &mut field_act,
        );
        off += f_dim;

        let o_dim = 2 * V50_OPP_ENC_DIM;
        let mut opp_act = [0.0_f32; 3 * V50_OPP_ENC_DIM];
        let oc = entity_pool_and_collect_1row(
            &obs.scalar,
            V50_OPP_BASE,
            3,
            V50_OPP_STRIDE,
            9,
            0.5,
            V50_OPP_ENC_DIM,
            &self.enc.opp_enc,
            &mut fused[off..off + o_dim],
            &mut opp_act,
        );
        off += o_dim;

        encode_buf_v50(&self.enc, &obs.rune_buf_ids, &mut fused[off..off + V50_BUF_EMBED_DIM]);
        off += V50_BUF_EMBED_DIM;

        let mut rs_pre = [0.0_f32; V50_RUNE_STATE_ENC_DIM];
        linear_1row(&obs.rune_state, &self.enc.rune_state_enc, &mut rs_pre);
        for i in 0..V50_RUNE_STATE_ENC_DIM {
            fused[off + i] = silu(rs_pre[i]);
        }
        off += V50_RUNE_STATE_ENC_DIM;

        // 4-Head Relational Cross-Entity Attention over up to 21 active entities
        let mut attn_out = [0.0_f32; V50_ATTN_DIM];
        let total_e = pc + fc + oc;
        if total_e > 0 {
            let mut q = [0.0_f32; V50_ATTN_DIM];
            linear_1row(&obs.scalar[..V50_CORE_SCALAR_DIM], &self.enc.attn_q, &mut q);
            let mut kvs = [[0.0_f32; 2 * V50_ATTN_DIM]; V50_MAX_ATTN_ENT];
            let mut idx = 0usize;
            for i in 0..pc {
                linear_1row(
                    &proj_act[i * V50_PROJ_ENC_DIM..(i + 1) * V50_PROJ_ENC_DIM],
                    &self.enc.proj_kv,
                    &mut kvs[idx],
                );
                idx += 1;
            }
            for i in 0..fc {
                linear_1row(
                    &field_act[i * V50_FIELD_ENC_DIM..(i + 1) * V50_FIELD_ENC_DIM],
                    &self.enc.field_kv,
                    &mut kvs[idx],
                );
                idx += 1;
            }
            for i in 0..oc {
                linear_1row(
                    &opp_act[i * V50_OPP_ENC_DIM..(i + 1) * V50_OPP_ENC_DIM],
                    &self.enc.opp_kv,
                    &mut kvs[idx],
                );
                idx += 1;
            }
            let scale = 1.0_f32 / (V50_ATTN_HEAD_DIM as f32).sqrt();
            let mut scores = [0.0_f32; V50_MAX_ATTN_ENT];
            for h in 0..V50_ATTN_HEADS {
                let hd = h * V50_ATTN_HEAD_DIM;
                let mut max_sc = f32::NEG_INFINITY;
                for e in 0..total_e {
                    let mut dot = 0.0_f32;
                    for d in 0..V50_ATTN_HEAD_DIM {
                        dot += q[hd + d] * kvs[e][hd + d];
                    }
                    let sc = dot * scale;
                    scores[e] = sc;
                    if sc > max_sc {
                        max_sc = sc;
                    }
                }
                let mut sum_exp = 0.0_f32;
                for e in 0..total_e {
                    let ex = (scores[e] - max_sc).exp();
                    scores[e] = ex;
                    sum_exp += ex;
                }
                let inv = 1.0 / sum_exp.max(1e-12);
                for e in 0..total_e {
                    let al = scores[e] * inv;
                    for d in 0..V50_ATTN_HEAD_DIM {
                        attn_out[hd + d] += al * kvs[e][V50_ATTN_DIM + hd + d];
                    }
                }
            }
        }
        fused[off..off + V50_ATTN_DIM].copy_from_slice(&attn_out);

        let mut x0_pre = [0.0_f32; V50_MLP_DIM];
        linear_1row(&fused, &self.fc_fused, &mut x0_pre);
        let mut x0_norm = [0.0_f32; V50_MLP_DIM];
        rms_norm_1row(&x0_pre, &mut x0_norm);
        let mut x0 = [0.0_f32; V50_MLP_DIM];
        for i in 0..V50_MLP_DIM {
            x0[i] = silu(x0_norm[i]);
        }
        let mut xn0 = [0.0_f32; V50_MLP_DIM];
        rms_norm_1row(&x0, &mut xn0);

        let mut swi_g = [0.0_f32; V50_SWIGLU_DIM];
        let mut swi_u = [0.0_f32; V50_SWIGLU_DIM];
        linear_1row(&xn0, &self.swi_gate, &mut swi_g);
        linear_1row(&xn0, &self.swi_up, &mut swi_u);
        let mut swi_hid = [0.0_f32; V50_SWIGLU_DIM];
        for i in 0..V50_SWIGLU_DIM {
            swi_hid[i] = silu(swi_g[i]) * swi_u[i];
        }
        let mut swi_delta = [0.0_f32; V50_MLP_DIM];
        linear_1row(&swi_hid, &self.swi_down, &mut swi_delta);
        let mut x1 = [0.0_f32; V50_MLP_DIM];
        for i in 0..V50_MLP_DIM {
            x1[i] = x0[i] + swi_delta[i];
        }

        let mut in1 = [0.0_f32; V50_ACTOR_GRU_DIM];
        rms_norm_1row(&x1, &mut in1);
        let mut wz1 = [0.0_f32; V50_ACTOR_GRU_DIM];
        let mut wn1 = [0.0_f32; V50_ACTOR_GRU_DIM];
        linear_1row(&in1, &self.gru1.w_z, &mut wz1);
        linear_1row(&in1, &self.gru1.w_n, &mut wn1);
        let mut h_out = vec![0.0_f32; V50_GRU_DIM];
        let mut r1 = [0.0_f32; V50_ACTOR_GRU_DIM];
        for i in 0..V50_ACTOR_GRU_DIM {
            let hp = if i < h_prev.len() { h_prev[i] } else { 0.0 };
            let z = sigmoid(wz1[i]);
            let n = fast_tanh(wn1[i]);
            let hn = (1.0 - z) * hp + z * n;
            h_out[i] = hn;
            r1[i] = x1[i] + hn;
        }

        let mut in2 = [0.0_f32; V50_ACTOR_GRU_DIM];
        rms_norm_1row(&r1, &mut in2);
        let mut wz2 = [0.0_f32; V50_ACTOR_GRU_DIM];
        let mut wn2 = [0.0_f32; V50_ACTOR_GRU_DIM];
        linear_1row(&in2, &self.gru2.w_z, &mut wz2);
        linear_1row(&in2, &self.gru2.w_n, &mut wn2);
        let mut r2 = [0.0_f32; V50_ACTOR_GRU_DIM];
        for i in 0..V50_ACTOR_GRU_DIM {
            let hp = if V50_ACTOR_GRU_DIM + i < h_prev.len() {
                h_prev[V50_ACTOR_GRU_DIM + i]
            } else {
                0.0
            };
            let z = sigmoid(wz2[i]);
            let n = fast_tanh(wn2[i]);
            let hn = (1.0 - z) * hp + z * n;
            h_out[V50_ACTOR_GRU_DIM + i] = hn;
            r2[i] = r1[i] + hn;
        }

        let mut feat = [0.0_f32; V50_ACTOR_GRU_DIM];
        rms_norm_1row(&r2, &mut feat);

        let mut l_move = [0.0_f32; 3];
        let mut l_jump = [0.0_f32; 2];
        let mut l_rune = [0.0_f32; RUNE_ACTION_COUNT];
        let mut aim_ctx_pre = [0.0_f32; V50_AIM_HIDDEN_DIM];
        linear_1row(&feat, &self.head_move, &mut l_move);
        linear_1row(&feat, &self.head_jump, &mut l_jump);
        linear_1row(&feat, &self.head_rune, &mut l_rune);
        linear_1row(&feat, &self.aim_ctx, &mut aim_ctx_pre);

        let inv_t_mov = 1.0 / 0.45;
        let p_move = softmax3(
            [l_move[0] * inv_t_mov, l_move[1] * inv_t_mov, l_move[2] * inv_t_mov],
            &[true, true, true],
        );
        let p_jump = softmax2([l_jump[0] * inv_t_mov, l_jump[1] * inv_t_mov]);
        let inv_t_ctrl = 1.0 / 0.54;
        let inv_t_rune = 1.0 / 0.64;
        let over_max_mana = obs.scalar[V50_SELF_V38_BASE] > 1e-4;
        let pop_idx = crate::runes::RUNE_ACTION_POP as usize;
        let mut adj_logits = l_rune;
        if !over_max_mana {
            adj_logits[2] -= 1.25;
            adj_logits[pop_idx] -= 1.10;
        }
        let mut max_rl = -1e9_f32;
        for i in 0..RUNE_ACTION_COUNT {
            if mask.rune[i] && adj_logits[i] > max_rl {
                max_rl = adj_logits[i];
            }
        }
        let inv_t_clear = if over_max_mana { inv_t_ctrl } else { 1.0 / 0.12 };
        let inv_t_pop = if over_max_mana { inv_t_ctrl } else { 1.0 / 0.25 };
        let mut lr_scaled = [0.0_f32; RUNE_ACTION_COUNT];
        for i in 0..RUNE_ACTION_COUNT {
            let gap = adj_logits[i] - max_rl;
            let inv_t_i = if i == 0 || i == 1 {
                inv_t_ctrl
            } else if i == 2 {
                inv_t_clear
            } else if i == pop_idx {
                inv_t_pop
            } else {
                inv_t_rune
            };
            lr_scaled[i] = gap * inv_t_i;
        }
        let p_rune = softmax_masked_47(&lr_scaled, &mask.rune);

        let move_dir = sample_cat_v50(&p_move, rng) as u8;
        let jump = sample_cat_v50(&p_jump, rng) as u8;
        let rune_act = sample_cat_v50(&p_rune, rng) as u8;

        let ra = (rune_act as usize).min(RUNE_ACTION_COUNT - 1);
        let emb = &self.aim_rune_emb[ra * V50_AIM_HIDDEN_DIM..(ra + 1) * V50_AIM_HIDDEN_DIM];
        let mut aim_hid = [0.0_f32; V50_AIM_HIDDEN_DIM];
        for k in 0..V50_AIM_HIDDEN_DIM {
            aim_hid[k] = silu(aim_ctx_pre[k] + emb[k]);
        }
        let mut mode_l = [0.0_f32; 2];
        let mut rel_l = [0.0_f32; N_REL_ANG_BINS];
        let mut ego_l = [0.0_f32; N_EGO_ANG_BINS];
        let mut dist_l = [0.0_f32; N_DIST_BINS];
        linear_1row(&aim_hid, &self.head_aim_mode, &mut mode_l);
        linear_1row(&aim_hid, &self.head_aim_ang, &mut rel_l);
        linear_1row(&aim_hid, &self.head_aim_ego_ang, &mut ego_l);
        linear_1row(&aim_hid, &self.head_aim_dist, &mut dist_l);

        let aim_mode = u8::from(mode_l[1] > mode_l[0]);
        let ang_bin = if aim_mode == 0 {
            argmax_v50(&softmax_fixed::<N_REL_ANG_BINS>(&rel_l)) as u8
        } else {
            argmax_v50(&softmax_fixed::<N_EGO_ANG_BINS>(&ego_l)) as u8
        };
        let dist_bin = argmax_v50(&softmax_fixed::<N_DIST_BINS>(&dist_l)) as u8;
        let (aim_dx, aim_dy) = decode_v50_discrete_polar_aim(&obs.scalar, aim_mode, ang_bin, dist_bin);

        let act = SingleHandAction {
            aim_dx,
            aim_dy,
            move_dir,
            jump,
            rune_act,
            is_live_rune_act: true,
        };
        (act, h_out)
    }
}
