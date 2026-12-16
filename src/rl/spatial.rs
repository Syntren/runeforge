use crate::rl::obs::SingleHandAction;
use crate::runes::{valid_rune_mask, RUNE_ACTION_COUNT};
use crate::sim::{
    ElementalFields, Material, ParticleKind, SimState, CURSOR_MAX_RADIUS, FIELD_CELL,
    FIELD_H, FIELD_W, GRID_H, GRID_W, MAGE_MAX_MANA, SUDDEN_DEATH_START, WORLD_H,
    WORLD_W,
};
use wide::{f32x8, CmpGt};

pub const LOCAL_W: usize = 16;
pub const LOCAL_H: usize = 12;
pub const LOCAL_CH: usize = 14; // 0=Solid, 1=Metal, 2=Ice, 3=Briar, 4=Fire, 5=Lava, 6=Acid, 7=Oil, 8=Water, 9=Smoke, 10=EnemyProj/Zone/Beam, 11=Grav/Chunk/Biome, 12=Wind, 13=Mage
pub const LOCAL_CELL_WORLD: f32 = 48.0; // 768 x 576 px window around mage
pub const LOCAL_FLAT: usize = LOCAL_CH * LOCAL_H * LOCAL_W; // 2688

pub const GLOBAL_W: usize = 16;
pub const GLOBAL_H: usize = 8;
pub const GLOBAL_CH: usize = 8; // 0=Solid/Ice, 1=Metal/Briar, 2=Fire/Lava, 3=Acid/Oil, 4=Water, 5=Mages, 6=Interactive/Crystal/Hazards, 7=VoidLevel
pub const GLOBAL_FLAT: usize = GLOBAL_CH * GLOBAL_H * GLOBAL_W; // 1024

// 2x2 Max+Avg pooling: Local (14 x 6 x 8 = 672) + Global (8 x 4 x 8 = 256) = 928
pub const SPATIAL_POOL_DIM: usize =
    LOCAL_CH * (LOCAL_H / 2) * (LOCAL_W / 2) + GLOBAL_CH * (GLOBAL_H / 2) * (GLOBAL_W / 2);

pub const RUNE_BUF_SLOTS: usize = 16;
pub const RUNE_VOCAB_SIZE: usize = 89; // 0 = Empty, 1..88 = Rune as u8 + 1
pub const RUNE_STATE_DIM: usize = crate::runes::Rune::COUNT; // 88

pub const MAX_OBS_PROJ: usize = 12;
pub const PROJ_STRIDE: usize = 8;
pub const MAX_OBS_FIELD_ENT: usize = 17;
pub const FIELD_ENT_STRIDE: usize = 10;
pub const MAX_OBS_OPP: usize = 3;
pub const OPP_STRIDE: usize = 48;

pub const CURSOR_BASE: usize = 42;
pub const MATTER_BASE: usize = 54;
pub const SELF_MYTHIC_BASE: usize = 60;
pub const SELF_V38_BASE: usize = 72; // 72=buf_over_max_mana, 73=pop_ready, 74=abyss_left, 75=abyss_right
pub const SELF_V51_BASE: usize = 76; // 76..100: abyss_far(2), wall_dists(4), sd_prog(1), biome_1hot(7), cds/warp(3), statuses(7)
pub const CORE_SCALAR_DIM: usize = SELF_V51_BASE + 24; // 100
pub const PROJ_BASE: usize = CORE_SCALAR_DIM; // 100
pub const FIELD_ENT_BASE: usize = PROJ_BASE + MAX_OBS_PROJ * PROJ_STRIDE; // 196
pub const OPP_BASE: usize = FIELD_ENT_BASE + MAX_OBS_FIELD_ENT * FIELD_ENT_STRIDE; // 366
pub const SCALAR_OBS_DIM: usize = OPP_BASE + MAX_OBS_OPP * OPP_STRIDE; // 510

pub const FIELD_KIND_PORTAL: f32 = 0.92;

#[derive(Debug, Clone)]
pub struct SpatialObservation {
    pub local_grid: [f32; LOCAL_FLAT],
    pub global_grid: [f32; GLOBAL_FLAT],
    pub scalar: [f32; SCALAR_OBS_DIM],
    pub rune_buf_ids: [u8; RUNE_BUF_SLOTS],
    pub rune_state: [f32; RUNE_STATE_DIM],
}

impl Default for SpatialObservation {
    fn default() -> Self {
        Self {
            local_grid: [0.0; LOCAL_FLAT],
            global_grid: [0.0; GLOBAL_FLAT],
            scalar: [0.0; SCALAR_OBS_DIM],
            rune_buf_ids: [0; RUNE_BUF_SLOTS],
            rune_state: [0.0; RUNE_STATE_DIM],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LiveActionMask {
    pub rune: [bool; RUNE_ACTION_COUNT],
}

impl Default for LiveActionMask {
    fn default() -> Self {
        let mut m = [false; RUNE_ACTION_COUNT];
        m[0] = true;
        Self { rune: m }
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
    use crate::runes::Rune;
    let Some(m) = sim.mages.get(mage_id) else {
        return LiveActionMask::default();
    };
    let silenced = !m.alive
        || m.statuses.silenced > 0.0
        || m.statuses.frozen > 0.0
        || m.statuses.jinx_timer > 0.0;
    let mut rune = valid_rune_mask(
        &m.rune_buf,
        m.mana,
        m.max_mana(),
        silenced,
        sim.max_live_buffer_len,
    );
    let max_hp = m.max_hp();
    let next_sac_hp_cost =
        crate::runes::estimate_sacrifice_hp_cost(&m.rune_buf.runes, Some(Rune::Sacrifice), max_hp);
    if m.hp <= next_sac_hp_cost + max_hp * 0.12 {
        rune[3 + Rune::Sacrifice as usize] = false;
    }
    if m.rune_buf.runes.contains(&Rune::Sacrifice) {
        let cur_sac_hp_cost =
            crate::runes::estimate_sacrifice_hp_cost(&m.rune_buf.runes, None, max_hp);
        if m.hp <= cur_sac_hp_cost + max_hp * 0.12 {
            rune[1] = false;
        }
    }
    let mut buf_mask: u128 = 0;
    for &rb in &m.rune_buf.runes {
        buf_mask |= 1u128 << (rb as u32);
    }
    let mut block_rune = |r: Rune| {
        rune[3 + r as usize] = false;
        if ((buf_mask >> (r as u32)) & 1) != 0 {
            rune[1] = false;
        }
    };
    if m.statuses.reflect_timer > 0.0 || m.statuses.reflect_cd > 0.0 {
        block_rune(Rune::Reflect);
    }
    if m.statuses.shield_cd > 0.0 || m.statuses.shield_lockout > 0.0 || m.statuses.shield_hp > 10.0 {
        block_rune(Rune::Shield);
    }
    let has_wounded_ally = sim.mode.is_team_mode()
        && sim
            .mages
            .iter()
            .any(|o| o.alive && o.id != mage_id && o.team == m.team && o.hp < o.max_hp() - 10.0);
    let block_heal = m.heal_cd > 0.0 || (m.hp >= m.max_hp() - 10.0 && !has_wounded_ally);
    if m.statuses.cleanse_cd > 0.0 || !m.statuses.has_any_debuff() {
        block_rune(Rune::Cleanse);
    }
    if m.statuses.mana_font_cd > 0.0 || m.statuses.overcharge_timer > 0.0 {
        block_rune(Rune::ManaFont);
    }
    if m.statuses.dispel_cd > 0.0 {
        block_rune(Rune::Dispel);
    }
    if m.statuses.stasis_cd > 0.0 {
        block_rune(Rune::Stasis);
    }
    if m.statuses.jinx_cd > 0.0 {
        block_rune(Rune::Jinx);
    }
    if m.statuses.decoy_cd > 0.0 {
        block_rune(Rune::Decoy);
    }
    if m.statuses.anchor_cd > 0.0 {
        block_rune(Rune::Anchor);
    }
    if m.statuses.levitator_cd > 0.0 {
        block_rune(Rune::Levitator);
    }
    if m.statuses.multiply_cd > 0.0 {
        block_rune(Rune::Multiply);
    }
    if m.statuses.obelisk_cd > 0.0 || sim.obelisks.iter().any(|o| o.owner == mage_id) {
        block_rune(Rune::Obelisk);
    }
    if m.statuses.astral_echo_cd > 0.0 || sim.astral_echoes.iter().any(|e| e.owner == mage_id) {
        block_rune(Rune::AstralEcho);
    }
    if m.statuses.black_hole_cd > 0.0 || sim.black_holes.iter().any(|b| b.owner == mage_id) {
        block_rune(Rune::BlackHole);
    }
    if m.statuses.maelstrom_cd > 0.0 || sim.maelstroms.iter().any(|ms| ms.owner == mage_id) {
        block_rune(Rune::Maelstrom);
    }
    if m.statuses.world_slash_cd > 0.0 {
        block_rune(Rune::WorldSlash);
    }
    if m.statuses.portal_cd > 0.0 || sim.portals.iter().any(|p| p.owner == mage_id) {
        block_rune(Rune::Portal);
    }
    if m.statuses.rewind_cd > 0.0 {
        block_rune(Rune::Rewind);
    }
    if m.statuses.mimic_cd > 0.0 || !sim.has_enemy_mimic_spell(mage_id) {
        block_rune(Rune::Mimic);
    }
    if m.statuses.spirit_walk_cd > 0.0 || m.statuses.spirit_walk_timer > 0.0 {
        block_rune(Rune::SpiritWalk);
    }
    if m.statuses.domain_cd > 0.0 || sim.domains.iter().any(|d| d.owner == mage_id) {
        block_rune(Rune::Domain);
    }
    if m.statuses.devour_cd > 0.0 || m.statuses.devour_timer > 0.0 {
        block_rune(Rune::Devour);
    }
    if m.statuses.chrono_haste_cd > 0.0 || m.statuses.chrono_haste_timer > 0.0 {
        block_rune(Rune::ChronoHaste);
    }
    if m.statuses.golem_cd > 0.0 || sim.golems.iter().any(|g| g.owner == mage_id) {
        block_rune(Rune::Golem);
    }
    if m.statuses.architect_cd > 0.0 {
        block_rune(Rune::Architect);
    }
    if m.statuses.solidify_cd > 0.0 {
        block_rune(Rune::Solidify);
    }
    if m.statuses.briar_cd > 0.0 {
        block_rune(Rune::Briar);
    }
    if m.statuses.soul_link_cd > 0.0 {
        block_rune(Rune::SoulLink);
    }
    if m.statuses.null_field_cd > 0.0 || sim.null_fields.iter().any(|nf| nf.owner == mage_id) {
        block_rune(Rune::NullField);
    }
    if sim.enemy_null_field_tier(mage_id, m.x, m.y) >= 3 {
        block_rune(Rune::Shield);
    }
    // v4.3.0 Symmetric Arena-Draft bans & Per-Rune Rotational Cooldowns (Self/Bolt always exempt from CD)
    for (r_idx, &r) in Rune::ALL.iter().enumerate() {
        if sim.round_banned_mask[r_idx] {
            block_rune(r);
        } else if !matches!(r, Rune::SelfCast | Rune::Bolt | Rune::Heal | Rune::Shield) && m.rune_cooldowns[r_idx] > 0.0 {
            block_rune(r);
        }
    }
    drop(block_rune);
    if block_heal {
        rune[3 + Rune::Heal as usize] = false;
        // Only block CAST if Rune::Heal is the sole effect in the buffer (allow mixed casts!)
        if crate::runes::is_pure_heal_spell(&m.rune_buf.runes) {
            rune[1] = false;
        }
    }
    if m.statuses.clear_cd > 0.0 || m.statuses.jinx_timer > 0.0 {
        rune[2] = false;
    }
    let est_cost = m.rune_buf.estimated_mana();
    let over_max_mana = !m.rune_buf.runes.is_empty() && est_cost > m.max_mana();
    rune[crate::runes::RUNE_ACTION_POP as usize] = m.alive
        && !m.rune_buf.runes.is_empty()
        && m.statuses.jinx_timer <= 0.0
        && (over_max_mana || (m.pop_cd <= 0.0 && m.pops_since_cast < 4));
    LiveActionMask { rune }
}

/// Checks if a segment `(x0, y0) -> (x1, y1)` intersects or terminates inside dense physical `Smoke` (`smoke_density >= 2`).
#[inline]
pub fn is_smoke_occluded(fields: &ElementalFields, x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
    if !fields.has_dense_smoke {
        return false;
    }
    let (fx1, fy1) = ElementalFields::field_coords(x1, y1);
    if fields.smoke_density[fy1 * FIELD_W + fx1] >= 2 {
        return true;
    }
    let dx = x1 - x0;
    let dy = y1 - y0;
    let dist = (dx * dx + dy * dy).sqrt();
    let steps = (dist / 15.0).ceil() as usize;
    if steps == 0 {
        return false;
    }
    let inv_steps = 1.0 / (steps as f32);
    for s in 1..steps {
        let t = (s as f32) * inv_steps;
        let (fx, fy) = ElementalFields::field_coords(x0 + dx * t, y0 + dy * t);
        if fields.smoke_density[fy * FIELD_W + fx] >= 2 {
            return true;
        }
    }
    false
}

#[inline(always)]
fn local_cell_xy(
    wx: f32,
    wy: f32,
    origin_x: f32,
    origin_y: f32,
    inv_local: f32,
) -> Option<(usize, usize)> {
    let rx = (wx - origin_x) * inv_local + 0.5;
    let ry = (wy - origin_y) * inv_local + 0.5;
    if rx >= 0.0 && ry >= 0.0 && rx < LOCAL_W as f32 && ry < LOCAL_H as f32 {
        Some((rx as usize, ry as usize))
    } else {
        None
    }
}

#[inline]
fn mark_global_interactive(out: &mut [f32; GLOBAL_FLAT], wx: f32, wy: f32, inv_gw: f32, inv_gh: f32, val: f32) {
    let gx = ((wx * inv_gw) as usize).min(GLOBAL_W - 1);
    let gy = ((wy * inv_gh) as usize).min(GLOBAL_H - 1);
    let gidx = global_idx(6, gy, gx);
    if val > out[gidx] {
        out[gidx] = val;
    }
}

fn fill_global_interactives(sim: &SimState, out: &mut [f32; GLOBAL_FLAT], inv_gw: f32, inv_gh: f32) {
    if let Some(ref cr) = sim.arcane_crystal {
        if cr.active {
            mark_global_interactive(out, cr.x, cr.y, inv_gw, inv_gh, 1.0);
        }
    }
    for st in &sim.stalactites {
        if st.intact {
            mark_global_interactive(out, st.x, st.y, inv_gw, inv_gh, 0.72);
        }
    }
    for tc in &sim.tesla_coils {
        let v = if tc.charge_timer > 0.0 { 0.95 } else { 0.70 };
        mark_global_interactive(out, tc.x, tc.y, inv_gw, inv_gh, v);
    }
    for bv in &sim.biome_vents {
        let v = if bv.is_erupting() { 1.0 } else if bv.is_telegraphing() { 0.80 } else { 0.55 };
        mark_global_interactive(out, bv.x, bv.y, inv_gw, inv_gh, v);
    }
    for sb in &sim.support_beams {
        if sb.intact {
            mark_global_interactive(out, sb.x, sb.y, inv_gw, inv_gh, 0.65);
        }
    }
    for up in &sim.updrafts {
        mark_global_interactive(out, up.x, (up.y_top + up.y_bot) * 0.5, inv_gw, inv_gh, 0.65);
    }
    for py in &sim.relay_pylons {
        if py.intact {
            mark_global_interactive(out, py.x, py.y, inv_gw, inv_gh, 0.85);
        }
    }
    for bh in &sim.black_holes {
        mark_global_interactive(out, bh.x, bh.y, inv_gw, inv_gh, 1.0);
    }
    for ms in &sim.maelstroms {
        mark_global_interactive(out, ms.x, ms.y, inv_gw, inv_gh, 0.95);
    }
    for pp in &sim.portals {
        mark_global_interactive(out, pp.ax, pp.ay, inv_gw, inv_gh, 0.90);
        mark_global_interactive(out, pp.bx, pp.by, inv_gw, inv_gh, 0.90);
    }
    for nf in &sim.null_fields {
        mark_global_interactive(out, nf.x, nf.y, inv_gw, inv_gh, 0.90);
    }
    for bp in &sim.briar_patches {
        mark_global_interactive(out, bp.x, bp.y, inv_gw, inv_gh, 0.78);
    }
    for sc in &sim.storm_clouds {
        mark_global_interactive(out, sc.x, sc.y, inv_gw, inv_gh, 0.95);
    }
}

pub fn fill_arena_global_grid(sim: &SimState, out: &mut [f32; GLOBAL_FLAT]) {
    out.fill(0.0);
    let g_plane = GLOBAL_H * GLOBAL_W;
    out[0..g_plane].copy_from_slice(&sim.terrain.global_solid);
    out[g_plane..2 * g_plane].copy_from_slice(&sim.terrain.global_metal_briar);
    const GW_STEP: f32 = WORLD_W / GLOBAL_W as f32;
    const GH_STEP: f32 = WORLD_H / GLOBAL_H as f32;
    for gy in 0..GLOBAL_H {
        if ((gy + 1) as f32) * GH_STEP > sim.void_level_y {
            let row = 7 * g_plane + gy * GLOBAL_W;
            out[row..row + GLOBAL_W].fill(1.0);
        }
    }
    let p_step = if sim.fields.particle_count() > 1600 { 2 } else { 1 };
    let inv_gw = 1.0 / GW_STEP;
    let inv_gh = 1.0 / GH_STEP;
    for i in (0..sim.fields.particle_count()).step_by(p_step) {
        let gch = match sim.fields.pkind[i] {
            ParticleKind::Fire | ParticleKind::BlueFire | ParticleKind::Lava => 2,
            ParticleKind::Acid | ParticleKind::Oil => 3,
            ParticleKind::Water => 4,
            _ => continue,
        };
        let gx = ((sim.fields.px[i] * inv_gw) as usize).min(GLOBAL_W - 1);
        let gy = ((sim.fields.py[i] * inv_gh) as usize).min(GLOBAL_H - 1);
        let gidx = global_idx(gch, gy, gx);
        out[gidx] = (out[gidx] + 0.25).min(1.0);
    }
    fill_global_interactives(sim, out, inv_gw, inv_gh);
}

pub fn build_spatial_observation_cached(
    sim: &SimState,
    mage_id: usize,
    round_boundary: bool,
    my_series_wins: u8,
    opp_series_wins: u8,
    cached_global: &[f32; GLOBAL_FLAT],
    out: &mut SpatialObservation,
) {
    build_spatial_observation_inner(
        sim,
        mage_id,
        round_boundary,
        my_series_wins,
        opp_series_wins,
        Some(cached_global),
        out,
    );
}

/// Zero-allocation builder for v3.0 All-Seeing Spatial Vision:
/// - 8-channel 16x12 LocalGrid (48px cells, Max-pooled to 8x6)
/// - 4-channel 16x8 GlobalGrid (200px cells, Max-pooled to 8x4)
/// - 272-dim Scalar: self(22) + rune_buf(12) + 8 DDA rays(8) + cursor probe(12) + nearby matter(6)
///   + 8 nearest projectiles/traps(64) + 4 nearest zones/beams/boulders/wells(28) + 3 opponents(120).
pub fn build_spatial_observation_into(
    sim: &SimState,
    mage_id: usize,
    round_boundary: bool,
    my_series_wins: u8,
    opp_series_wins: u8,
    out: &mut SpatialObservation,
) {
    build_spatial_observation_inner(
        sim,
        mage_id,
        round_boundary,
        my_series_wins,
        opp_series_wins,
        None,
        out,
    );
}

fn build_spatial_observation_inner(
    sim: &SimState,
    mage_id: usize,
    round_boundary: bool,
    my_series_wins: u8,
    opp_series_wins: u8,
    cached_global: Option<&[f32; GLOBAL_FLAT]>,
    out: &mut SpatialObservation,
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

    if let Some(cache) = cached_global {
        out.global_grid.copy_from_slice(cache);
    } else {
        out.global_grid.fill(0.0);
    }

    // 1. 8-Channel Local Egocentric Grid (8 x 16 x 12, cell = 48px)
    let half_w = (LOCAL_W as f32) * 0.5 - 0.5;
    let half_h = (LOCAL_H as f32) * 0.5 - 0.5;
    let origin_x = me.x - half_w * LOCAL_CELL_WORLD;
    let origin_y = me.y - half_h * LOCAL_CELL_WORLD;
    let plane = LOCAL_H * LOCAL_W;

    let cells = &sim.terrain.cells;
    let wind_x = &sim.fields.wind_x;
    let wind_y = &sim.fields.wind_y;
    let smoke_d = &sim.fields.smoke_density;
    const INV_FIELD_CELL: f32 = 1.0 / FIELD_CELL;
    for ly in 0..LOCAL_H {
        let wy = origin_y + (ly as f32) * LOCAL_CELL_WORLD;
        let row_base = ly * LOCAL_W;
        if wy < 0.0 || wy >= WORLD_H || wy >= sim.void_level_y {
            out.local_grid[row_base..row_base + LOCAL_W].fill(1.0);
            continue;
        }
        let gcy = (wy * 0.25) as isize;
        let gy_a = (gcy - 3).clamp(0, (GRID_H - 1) as isize) as usize * GRID_W;
        let gy_b = (gcy + 3).clamp(0, (GRID_H - 1) as isize) as usize * GRID_W;
        let fy = ((wy * INV_FIELD_CELL) as usize).min(FIELD_H - 1);
        let wind_row = fy * FIELD_W;

        for lx in 0..LOCAL_W {
            let wx = origin_x + (lx as f32) * LOCAL_CELL_WORLD;
            if wx < 0.0 || wx >= WORLD_W {
                out.local_grid[row_base + lx] = 1.0;
                continue;
            }
            let gcx = (wx * 0.25) as isize;
            let gx_a = (gcx - 3).clamp(0, (GRID_W - 1) as isize) as usize;
            let gx_b = (gcx + 3).clamp(0, (GRID_W - 1) as isize) as usize;

            let mats = [
                cells[gy_a + gx_a],
                cells[gy_a + gx_b],
                cells[gy_b + gx_a],
                cells[gy_b + gx_b],
            ];
            let mut solid_cnt = 0u32;
            let mut metal_cnt = 0u32;
            let mut ice_cnt = 0u32;
            let mut briar_cnt = 0u32;
            for m in mats {
                match m {
                    Material::Empty => {}
                    Material::Metal => metal_cnt += 1,
                    Material::Ice => ice_cnt += 1,
                    Material::Briar => briar_cnt += 1,
                    _ => solid_cnt += 1,
                }
            }
            let cell_off = row_base + lx;
            if solid_cnt > 0 {
                out.local_grid[cell_off] = (solid_cnt as f32) * 0.25;
            }
            if metal_cnt > 0 {
                out.local_grid[plane + cell_off] = (metal_cnt as f32) * 0.25;
            }
            if ice_cnt > 0 {
                out.local_grid[2 * plane + cell_off] = (ice_cnt as f32) * 0.25;
            }
            if briar_cnt > 0 {
                out.local_grid[3 * plane + cell_off] = (briar_cnt as f32) * 0.25;
            }
            let fx = ((wx * INV_FIELD_CELL) as usize).min(FIELD_W - 1);
            let fidx = wind_row + fx;
            let sd = smoke_d[fidx];
            if sd > 0 {
                out.local_grid[9 * plane + cell_off] = (sd as f32 * 0.25).min(1.0);
            }
            let f_wx = wind_x[fidx];
            let f_wy = wind_y[fidx];
            let w2 = f_wx * f_wx + f_wy * f_wy;
            if w2 > 1.0 {
                out.local_grid[12 * plane + cell_off] = (w2.sqrt() * (1.0 / 600.0)).min(1.0);
            }
        }
    }

    // 2. Global Arena Overview Map (8 x 16 x 8)
    const GW_STEP: f32 = WORLD_W / GLOBAL_W as f32;
    const GH_STEP: f32 = WORLD_H / GLOBAL_H as f32;
    let has_global_cache = cached_global.is_some();
    if !has_global_cache {
        let g_plane = GLOBAL_H * GLOBAL_W;
        out.global_grid[0..g_plane].copy_from_slice(&sim.terrain.global_solid);
        out.global_grid[g_plane..2 * g_plane].copy_from_slice(&sim.terrain.global_metal_briar);
        for gy in 0..GLOBAL_H {
            if ((gy + 1) as f32) * GH_STEP > sim.void_level_y {
                let row = 7 * g_plane + gy * GLOBAL_W;
                out.global_grid[row..row + GLOBAL_W].fill(1.0);
            }
        }
        fill_global_interactives(sim, &mut out.global_grid, 1.0 / GW_STEP, 1.0 / GH_STEP);
    }

    // Scatter particles into separate LocalGrid channels: Ch1=Water, Ch2=Fire/BlueFire, Ch3=Acid/Lava
    // AND simultaneously count nearby manipulable matter around self & cursor!
    let p_step = if sim.fields.particle_count() > 1600 { 2 } else { 1 };
    let inv_local = 1.0 / LOCAL_CELL_WORLD;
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
            ParticleKind::Fire | ParticleKind::BlueFire => (4, 2),
            ParticleKind::Lava => (5, 2),
            ParticleKind::Acid => (6, 3),
            ParticleKind::Oil => (7, 3),
            ParticleKind::Water => (8, 4),
            _ => continue,
        };
        if let Some((lx, ly)) = local_cell_xy(px, py, origin_x, origin_y, inv_local) {
            let idx = local_idx(lch, ly, lx);
            out.local_grid[idx] = (out.local_grid[idx] + 0.35).min(1.0);
        }
        if !has_global_cache {
            let gx = ((px * inv_gw) as usize).min(GLOBAL_W - 1);
            let gy = ((py * inv_gh) as usize).min(GLOBAL_H - 1);
            let gidx = global_idx(gch, gy, gx);
            out.global_grid[gidx] = (out.global_grid[gidx] + 0.25).min(1.0);
        }
    }

    // Ch10: enemy projectiles, traps, SpellZones, BeamEvents, Stasis, Levitator, Nova
    for p in &sim.projectiles {
        if p.owner == mage_id {
            continue;
        }
        if let Some((lx, ly)) = local_cell_xy(p.x, p.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(10, ly, lx)] = 1.0;
        }
    }
    for z in &sim.zones {
        if z.owner == mage_id {
            continue;
        }
        if let Some((lx, ly)) = local_cell_xy(z.x, z.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(10, ly, lx)] = 1.0;
        }
    }
    for sf in &sim.stasis_fields {
        if let Some((lx, ly)) = local_cell_xy(sf.x, sf.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(10, ly, lx)] = if sf.owner == mage_id { -0.6 } else { 0.85 };
        }
    }
    for lv in &sim.levitators {
        if lv.owner == mage_id {
            continue;
        }
        if let Some((lx, ly)) = local_cell_xy(lv.x, lv.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(10, ly, lx)] = 0.85;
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
            if let Some((lx, ly)) = local_cell_xy(bx, by, origin_x, origin_y, inv_local) {
                out.local_grid[local_idx(10, ly, lx)] = 1.0;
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
            if let Some((lx, ly)) = local_cell_xy(bx, by, origin_x, origin_y, inv_local) {
                let idx = local_idx(10, ly, lx);
                if val > out.local_grid[idx] {
                    out.local_grid[idx] = val;
                }
            }
        }
    }

    // Ch11: GravityWells, Boulders, Prisms, Magnets, Tethers
    for g in &sim.gravity_wells {
        if let Some((lx, ly)) = local_cell_xy(g.x, g.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(11, ly, lx)] = 1.0;
        }
    }
    for b in &sim.boulders {
        if let Some((lx, ly)) = local_cell_xy(b.x, b.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(11, ly, lx)] = 1.0;
        }
    }
    for pr in &sim.prisms {
        if let Some((lx, ly)) = local_cell_xy(pr.x, pr.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(11, ly, lx)] = 0.75;
        }
    }
    for mp in &sim.magnets {
        if let Some((lx, ly)) = local_cell_xy(mp.x, mp.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(11, ly, lx)] = 0.75;
        }
    }
    for bh in &sim.black_holes {
        if let Some((lx, ly)) = local_cell_xy(bh.x, bh.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(11, ly, lx)] = 1.0;
        }
    }
    for ms in &sim.maelstroms {
        if let Some((lx, ly)) = local_cell_xy(ms.x, ms.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(11, ly, lx)] = 0.95;
        }
    }
    for pp in &sim.portals {
        if let Some((lx, ly)) = local_cell_xy(pp.ax, pp.ay, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(11, ly, lx)] = 0.90;
        }
        if let Some((lx, ly)) = local_cell_xy(pp.bx, pp.by, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(11, ly, lx)] = 0.90;
        }
    }
    for g in &sim.golems {
        if g.hp > 0.0 {
            if let Some((lx, ly)) = local_cell_xy(g.x, g.y, origin_x, origin_y, inv_local) {
                out.local_grid[local_idx(11, ly, lx)] = 0.90;
            }
        }
    }
    for ob in &sim.obelisks {
        if ob.hp > 0.0 {
            if let Some((lx, ly)) = local_cell_xy(ob.x, ob.y, origin_x, origin_y, inv_local) {
                out.local_grid[local_idx(11, ly, lx)] = 0.85;
            }
        }
    }
    for dm in &sim.domains {
        if let Some((lx, ly)) = local_cell_xy(dm.x, dm.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(11, ly, lx)] = 0.80;
        }
    }
    for ws in &sim.world_slashes {
        for step in 0..=4 {
            let t = step as f32 * 0.25;
            let wx = ws.x0 + (ws.x1 - ws.x0) * t;
            let wy = ws.y0 + (ws.y1 - ws.y0) * t;
            if let Some((lx, ly)) = local_cell_xy(wx, wy, origin_x, origin_y, inv_local) {
                out.local_grid[local_idx(11, ly, lx)] = 1.0;
            }
        }
    }
    for ae in &sim.astral_echoes {
        if let Some((lx, ly)) = local_cell_xy(ae.x, ae.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(11, ly, lx)] = 0.70;
        }
    }
    // v4.0.0 New Runes & Interactive Biome Objects in LocalGrid (exact Left <-> Right mirrorable)
    for nf in &sim.null_fields {
        if let Some((lx, ly)) = local_cell_xy(nf.x, nf.y, origin_x, origin_y, inv_local) {
            let is_ally = nf.owner == mage_id
                || (sim.mode.is_team_mode() && sim.mages.get(nf.owner).map(|o| o.team) == Some(me.team));
            out.local_grid[local_idx(10, ly, lx)] = if is_ally { -0.75 } else { 0.92 };
        }
    }
    for bp in &sim.briar_patches {
        if let Some((lx, ly)) = local_cell_xy(bp.x, bp.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(3, ly, lx)] = 0.85;
            if bp.burning_timer > 0.0 {
                out.local_grid[local_idx(4, ly, lx)] = 1.0;
            }
        }
    }
    for sc in &sim.storm_clouds {
        if let Some((lx, ly)) = local_cell_xy(sc.x, sc.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(10, ly, lx)] = 0.95;
        }
    }
    for st in &sim.stalactites {
        if st.intact {
            if let Some((lx, ly)) = local_cell_xy(st.x, st.y, origin_x, origin_y, inv_local) {
                out.local_grid[local_idx(11, ly, lx)] = 0.72;
            }
        }
    }
    for tc in &sim.tesla_coils {
        if let Some((lx, ly)) = local_cell_xy(tc.x, tc.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(1, ly, lx)] = 1.0;
            if tc.charge_timer > 0.0 {
                out.local_grid[local_idx(10, ly, lx)] = 0.90;
            }
        }
    }
    for bv in &sim.biome_vents {
        if bv.is_telegraphing() || bv.is_erupting() {
            if let Some((lx, ly)) = local_cell_xy(bv.x, bv.y, origin_x, origin_y, inv_local) {
                let ch = if bv.kind == 0 { 5 } else { 8 };
                out.local_grid[local_idx(ch, ly, lx)] = if bv.is_erupting() { 1.0 } else { 0.55 };
            }
        }
    }
    for sb in &sim.support_beams {
        if sb.intact {
            if let Some((lx, ly)) = local_cell_xy(sb.x, sb.y, origin_x, origin_y, inv_local) {
                out.local_grid[local_idx(11, ly, lx)] = 0.65;
            }
        }
    }
    for up in &sim.updrafts {
        let my_up = (up.y_top + up.y_bot) * 0.5;
        if let Some((lx, ly)) = local_cell_xy(up.x, my_up, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(11, ly, lx)] = 0.68;
        }
    }
    for py in &sim.relay_pylons {
        if py.intact {
            if let Some((lx, ly)) = local_cell_xy(py.x, py.y, origin_x, origin_y, inv_local) {
                out.local_grid[local_idx(11, ly, lx)] = 0.82;
            }
        }
    }

    // Ch13: Living mages & active Decoys (masked for enemies behind dense Smoke!) + GlobalGrid Ch5
    let mut mage_occluded = [false; 8];
    let mut decoy_occluded = [false; 16];
    for m in &sim.mages {
        if !m.alive {
            continue;
        }
        let is_ally = m.id == mage_id || (sim.mode.is_team_mode() && m.team == me.team);
        let sign = if is_ally { 1.0 } else { -1.0 };
        let occluded = !is_ally && !sim.has_arcane_domain_reveal(me.team, m.x, m.y) && is_smoke_occluded(&sim.fields, me.x, me.y, m.x, m.y);
        if m.id < 8 {
            mage_occluded[m.id] = occluded;
        }
        if occluded {
            continue;
        }
        let gx = ((m.x * inv_gw) as usize).min(GLOBAL_W - 1);
        let gy = ((m.y * inv_gh) as usize).min(GLOBAL_H - 1);
        out.global_grid[global_idx(5, gy, gx)] = sign;
        if m.id != mage_id {
            if let Some((lx, ly)) = local_cell_xy(m.x, m.y, origin_x, origin_y, inv_local) {
                out.local_grid[local_idx(13, ly, lx)] = sign;
            }
        }
    }
    for (di, dc) in sim.decoys.iter().enumerate() {
        if dc.hp <= 0.0 || dc.owner == mage_id {
            continue;
        }
        let is_ally = sim.mode.is_team_mode() && dc.team == me.team;
        let sign = if is_ally { 1.0 } else { -1.0 };
        let occluded = !is_ally && is_smoke_occluded(&sim.fields, me.x, me.y, dc.x, dc.y);
        if di < 16 {
            decoy_occluded[di] = occluded;
        }
        if occluded {
            continue;
        }
        let gx = ((dc.x * inv_gw) as usize).min(GLOBAL_W - 1);
        let gy = ((dc.y * inv_gh) as usize).min(GLOBAL_H - 1);
        out.global_grid[global_idx(5, gy, gx)] = sign;
        if let Some((lx, ly)) = local_cell_xy(dc.x, dc.y, origin_x, origin_y, inv_local) {
            out.local_grid[local_idx(13, ly, lx)] = sign;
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
    s[CURSOR_BASE + 0] = (cur_dx / 640.0).clamp(-1.5, 1.5);
    s[CURSOR_BASE + 1] = (cur_dy / 640.0).clamp(-1.5, 1.5);
    s[CURSOR_BASE + 2] = (cur_dist / 640.0).clamp(0.0, 1.5);
    s[CURSOR_BASE + 3] = if cur_in_solid { 1.0 } else { 0.0 };
    s[CURSOR_BASE + 4] = if c_water || sim.fields.water_density[cfidx] > 0 { 1.0 } else { 0.0 };
    s[CURSOR_BASE + 5] = if c_acid || sim.fields.acid_density[cfidx] > 0 { 1.0 } else { 0.0 };
    s[CURSOR_BASE + 6] = if c_lava || sim.fields.lava_density[cfidx] > 0 { 1.0 } else { 0.0 };
    s[CURSOR_BASE + 7] = if c_fire || sim.fields.fire_density[cfidx] > 0 || sim.fields.blue_fire_density[cfidx] > 0 { 1.0 } else { 0.0 };
    s[CURSOR_BASE + 8] = if cur_over_void { 1.0 } else { 0.0 };
    s[CURSOR_BASE + 9] = if cur_los { 1.0 } else { 0.0 };
    s[CURSOR_BASE + 10] = cur_enemy_dist;
    s[CURSOR_BASE + 11] = (cursor_matter as f32 / 16.0).min(1.0);

    // 7. Manipulable Matter Probe Around Self [54..60]
    let near_boulders = sim
        .boulders
        .iter()
        .filter(|b| (b.x - me.x).powi(2) + (b.y - me.y).powi(2) <= 220.0 * 220.0)
        .count();
    s[MATTER_BASE + 0] = (near_water as f32 / 16.0).min(1.0);
    s[MATTER_BASE + 1] = (near_fire as f32 / 16.0).min(1.0);
    s[MATTER_BASE + 2] = (near_acid as f32 / 16.0).min(1.0);
    s[MATTER_BASE + 3] = (near_lava as f32 / 16.0).min(1.0);
    s[MATTER_BASE + 4] = (near_ice_deb as f32 / 16.0).min(1.0);
    s[MATTER_BASE + 5] = (near_boulders as f32 / 4.0).min(1.0);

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
    s[SELF_MYTHIC_BASE + 0] = (me.statuses.spirit_walk_timer / 1.8).clamp(0.0, 1.0);
    s[SELF_MYTHIC_BASE + 1] = (me.statuses.chrono_haste_timer / 3.5).clamp(0.0, 1.0);
    s[SELF_MYTHIC_BASE + 2] = (me.statuses.devour_timer / 1.1).clamp(0.0, 1.0);
    s[SELF_MYTHIC_BASE + 3] = (me.statuses.devour_stored_dmg / 50.0).clamp(0.0, 1.0);
    s[SELF_MYTHIC_BASE + 4] = rw_dx;
    s[SELF_MYTHIC_BASE + 5] = rw_dy;
    s[SELF_MYTHIC_BASE + 6] = rw_hp_gain;
    s[SELF_MYTHIC_BASE + 7] = if sim.has_enemy_mimic_spell(mage_id) && me.statuses.mimic_cd <= 0.0 { 1.0 } else { 0.0 };
    s[SELF_MYTHIC_BASE + 8] = if sim.portals.iter().any(|p| p.owner == mage_id) { 1.0 } else { 0.0 };
    s[SELF_MYTHIC_BASE + 9] = if sim.golems.iter().any(|g| g.owner == mage_id && g.hp > 0.0) { 1.0 } else { 0.0 };
    s[SELF_MYTHIC_BASE + 10] = if sim.obelisks.iter().any(|o| o.owner == mage_id && o.hp > 0.0) { 1.0 } else { 0.0 };
    s[SELF_MYTHIC_BASE + 11] = in_domain_code;

    // v3.8.0 (+4 self-awareness channels: 72=buf_over_max_mana, 73=pop_ready, 74=abyss_left, 75=abyss_right)
    let est_cost = me.rune_buf.estimated_mana();
    let max_m = me.max_mana();
    let over_max = !me.rune_buf.runes.is_empty() && est_cost > max_m;
    s[SELF_V38_BASE + 0] = if over_max {
        ((est_cost - max_m) / 100.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let pop_ok = me.alive
        && !me.rune_buf.runes.is_empty()
        && me.statuses.jinx_timer <= 0.0
        && (over_max || (me.pop_cd <= 0.0 && me.pops_since_cast < 4));
    s[SELF_V38_BASE + 1] = if pop_ok {
        if over_max {
            1.0
        } else {
            ((4u8.saturating_sub(me.pops_since_cast)) as f32 * 0.25).clamp(0.25, 1.0)
        }
    } else {
        0.0
    };
    // v4.4.1 2-stage symmetric abyss lookahead (1.0 at 36px immediate edge, 0.5 at 72px early warning)
    s[SELF_V38_BASE + 2] = if sim.terrain.has_abyss_below(me.x - 36.0, me.y) {
        1.0
    } else if sim.terrain.has_abyss_below(me.x - 72.0, me.y) {
        0.5
    } else {
        0.0
    };
    s[SELF_V38_BASE + 3] = if sim.terrain.has_abyss_below(me.x + 36.0, me.y) {
        1.0
    } else if sim.terrain.has_abyss_below(me.x + 72.0, me.y) {
        0.5
    } else {
        0.0
    };

    // v4.5.0 / v51 Omniscient Self Telemetry [76..100]
    // 76..78: 3rd-stage far abyss lookahead (x +- 110px, swaps L <-> R on mirror)
    s[SELF_V51_BASE + 0] = if sim.terrain.has_abyss_below(me.x - 110.0, me.y) { 1.0 } else { 0.0 };
    s[SELF_V51_BASE + 1] = if sim.terrain.has_abyss_below(me.x + 110.0, me.y) { 1.0 } else { 0.0 };
    // 78..82: Exact normalized distances to arena edges/obstacles (left <-> right swap on mirror)
    s[SELF_V51_BASE + 2] = match sim.terrain.raycast_dda(me.x, me.y, 0.0, me.y) {
        Some(d) => (d / WORLD_W).clamp(0.0, 1.0),
        None => (me.x / WORLD_W).clamp(0.0, 1.0),
    };
    s[SELF_V51_BASE + 3] = match sim.terrain.raycast_dda(me.x, me.y, WORLD_W, me.y) {
        Some(d) => (d / WORLD_W).clamp(0.0, 1.0),
        None => ((WORLD_W - me.x) / WORLD_W).clamp(0.0, 1.0),
    };
    s[SELF_V51_BASE + 4] = match sim.terrain.raycast_dda(me.x, me.y, me.x, 0.0) {
        Some(d) => (d / WORLD_H).clamp(0.0, 1.0),
        None => (me.y / WORLD_H).clamp(0.0, 1.0),
    };
    s[SELF_V51_BASE + 5] = match sim.terrain.raycast_dda(me.x, me.y, me.x, WORLD_H) {
        Some(d) => (d / WORLD_H).clamp(0.0, 1.0),
        None => ((WORLD_H - me.y) / WORLD_H).clamp(0.0, 1.0),
    };
    // 82: Sudden death progress in [0, 1]
    s[SELF_V51_BASE + 6] = ((sim.time - SUDDEN_DEATH_START)
        / (sim.round_duration - SUDDEN_DEATH_START).max(1.0))
    .clamp(0.0, 1.0);
    // 83..90: Active biome one-hot (7 channels, mirror-invariant)
    let b_idx = sim.biome.index().min(6);
    s[SELF_V51_BASE + 7 + b_idx] = 1.0;
    // 90..93: Key survival/mobility readiness: heal_cd, shield_cd, warp_ready
    s[SELF_V51_BASE + 14] = (me.heal_cd / 2.55).clamp(0.0, 1.0);
    s[SELF_V51_BASE + 15] = (me.statuses.shield_cd / 3.7).clamp(0.0, 1.0);
    let warp_idx = crate::runes::Rune::Warp as usize;
    let warp_ok = me.alive
        && !sim.round_banned_mask[warp_idx]
        && me.rune_cooldowns[warp_idx] <= 0.0
        && me.mana >= 18.0
        && me.statuses.rooted <= 0.0
        && me.statuses.silenced <= 0.0
        && me.statuses.frozen <= 0.0
        && me.statuses.jinx_timer <= 0.0;
    s[SELF_V51_BASE + 16] = if warp_ok { 1.0 } else { 0.0 };
    // 93..100: Complete self status coverage (oiled, chilled/slow, rooted, jinx, soul_link, shield_tier, overcharge)
    s[SELF_V51_BASE + 17] = (me.statuses.oiled / 4.0).clamp(0.0, 1.0);
    s[SELF_V51_BASE + 18] = (me.statuses.chilled / 4.0).clamp(0.0, 1.0);
    s[SELF_V51_BASE + 19] = (me.statuses.rooted / 2.5).clamp(0.0, 1.0);
    s[SELF_V51_BASE + 20] = (me.statuses.jinx_timer / 3.0).clamp(0.0, 1.0);
    let self_linked = sim
        .soul_links
        .iter()
        .any(|sl| sl.targets[..sl.target_count as usize].contains(&mage_id));
    s[SELF_V51_BASE + 21] = if self_linked { 1.0 } else { 0.0 };
    s[SELF_V51_BASE + 22] = (me.shield_tier as f32 / 4.0).clamp(0.0, 1.0);
    s[SELF_V51_BASE + 23] = (me.statuses.overcharge_timer / 8.0).clamp(0.0, 1.0);

    // 8. Explicit 12 Nearest Projectiles / Traps / Orbs
    let mut proj_list: [(f32, usize); 32] = [(f32::MAX, 0); 32];
    let mut pc = 0usize;
    for (pi, p) in sim.projectiles.iter().enumerate() {
        let d2 = (p.x - me.x).powi(2) + (p.y - me.y).powi(2);
        if pc < 32 {
            proj_list[pc] = (d2, pi);
            pc += 1;
        }
    }
    if pc > MAX_OBS_PROJ {
        proj_list[..pc].select_nth_unstable_by(MAX_OBS_PROJ - 1, |a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        });
        proj_list[..MAX_OBS_PROJ].sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        });
    } else if pc > 1 {
        proj_list[..pc].sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        });
    }
    for (slot, &(_, pi)) in proj_list[..pc.min(MAX_OBS_PROJ)].iter().enumerate() {
        let p = &sim.projectiles[pi];
        let b = PROJ_BASE + slot * PROJ_STRIDE;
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

    // 9. Explicit 17 Priority-Filled Field Entities [140..310] (select top-K lightweight refs before normalizing features)
    // Layout: [rel_x/800, rel_y/800, dir_or_vx, dir_or_vy, radius_or_len, kind_code, team_sign (-1=own/ally, +1=enemy, 0=neutral), aux_a, aux_b, life_frac]
    #[derive(Clone, Copy)]
    enum FieldEntKind {
        BlackHole,
        WorldSlash,
        Golem,
        Obelisk,
        Maelstrom,
        PortalA,
        PortalB,
        Domain,
        AstralEcho,
        NullField,
        Briar,
        StormCloud,
        RelayPylon,
        Stalactite,
        TeslaCoil,
        BiomeVent,
        SupportBeam,
        Updraft,
        Crystal,
        Zone,
        Stasis,
        Prism,
        Levitator,
        Tether,
        Anchor,
        Beam,
        ActiveBeam,
        GravWell,
        Boulder,
    }
    #[derive(Clone, Copy)]
    struct FieldCand {
        prio: u8,
        seq: u16,
        d2: f32,
        idx: u16,
        kind: FieldEntKind,
    }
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
    let mut cands: [FieldCand; 80] = [FieldCand {
        prio: 255,
        seq: 0,
        d2: f32::MAX,
        idx: 0,
        kind: FieldEntKind::Boulder,
    }; 80];
    let mut ec = 0usize;
    let mut push_cand = |prio: u8, d2: f32, idx: usize, kind: FieldEntKind| {
        if ec < 80 {
            cands[ec] = FieldCand {
                prio,
                seq: ec as u16,
                d2,
                idx: idx as u16,
                kind,
            };
            ec += 1;
        }
    };

    // Priority 0: High-threat & Mythic entities (never evicted by TerrainChunks!)
    for (idx, bh) in sim.black_holes.iter().enumerate() {
        push_cand(0, (bh.x - me.x).powi(2) + (bh.y - me.y).powi(2), idx, FieldEntKind::BlackHole);
    }
    for (idx, ws) in sim.world_slashes.iter().enumerate() {
        let mx = (ws.x0 + ws.x1) * 0.5;
        let my = (ws.y0 + ws.y1) * 0.5;
        push_cand(0, (mx - me.x).powi(2) + (my - me.y).powi(2), idx, FieldEntKind::WorldSlash);
    }
    for (idx, g) in sim.golems.iter().enumerate() {
        if g.hp > 0.0 {
            push_cand(0, (g.x - me.x).powi(2) + (g.y - me.y).powi(2), idx, FieldEntKind::Golem);
        }
    }
    for (idx, ob) in sim.obelisks.iter().enumerate() {
        if ob.hp > 0.0 {
            push_cand(0, (ob.x - me.x).powi(2) + (ob.y - me.y).powi(2), idx, FieldEntKind::Obelisk);
        }
    }
    for (idx, ms) in sim.maelstroms.iter().enumerate() {
        push_cand(0, (ms.x - me.x).powi(2) + (ms.y - me.y).powi(2), idx, FieldEntKind::Maelstrom);
    }
    for (idx, pp) in sim.portals.iter().enumerate() {
        push_cand(0, (pp.ax - me.x).powi(2) + (pp.ay - me.y).powi(2), idx, FieldEntKind::PortalA);
        push_cand(0, (pp.bx - me.x).powi(2) + (pp.by - me.y).powi(2), idx, FieldEntKind::PortalB);
    }
    for (idx, dm) in sim.domains.iter().enumerate() {
        push_cand(0, (dm.x - me.x).powi(2) + (dm.y - me.y).powi(2), idx, FieldEntKind::Domain);
    }
    for (idx, ae) in sim.astral_echoes.iter().enumerate() {
        push_cand(0, (ae.x - me.x).powi(2) + (ae.y - me.y).powi(2), idx, FieldEntKind::AstralEcho);
    }
    for (idx, nf) in sim.null_fields.iter().enumerate() {
        push_cand(0, (nf.x - me.x).powi(2) + (nf.y - me.y).powi(2), idx, FieldEntKind::NullField);
    }
    for (idx, bp) in sim.briar_patches.iter().enumerate() {
        push_cand(1, (bp.x - me.x).powi(2) + (bp.y - me.y).powi(2), idx, FieldEntKind::Briar);
    }
    for (idx, sc) in sim.storm_clouds.iter().enumerate() {
        push_cand(0, (sc.x - me.x).powi(2) + (sc.y - me.y).powi(2), idx, FieldEntKind::StormCloud);
    }
    for (idx, py) in sim.relay_pylons.iter().enumerate() {
        if py.intact {
            push_cand(1, (py.x - me.x).powi(2) + (py.y - me.y).powi(2), idx, FieldEntKind::RelayPylon);
        }
    }
    for (idx, st) in sim.stalactites.iter().enumerate() {
        if st.intact {
            push_cand(1, (st.x - me.x).powi(2) + (st.y - me.y).powi(2), idx, FieldEntKind::Stalactite);
        }
    }
    for (idx, tc) in sim.tesla_coils.iter().enumerate() {
        push_cand(1, (tc.x - me.x).powi(2) + (tc.y - me.y).powi(2), idx, FieldEntKind::TeslaCoil);
    }
    for (idx, bv) in sim.biome_vents.iter().enumerate() {
        let prio = if bv.is_telegraphing() || bv.is_erupting() { 0 } else { 1 };
        push_cand(prio, (bv.x - me.x).powi(2) + (bv.y - me.y).powi(2), idx, FieldEntKind::BiomeVent);
    }
    for (idx, sb) in sim.support_beams.iter().enumerate() {
        if sb.intact {
            push_cand(1, (sb.x - me.x).powi(2) + (sb.y - me.y).powi(2), idx, FieldEntKind::SupportBeam);
        }
    }
    for (idx, up) in sim.updrafts.iter().enumerate() {
        let my_up = (up.y_top + up.y_bot) * 0.5;
        push_cand(1, (up.x - me.x).powi(2) + (my_up - me.y).powi(2), idx, FieldEntKind::Updraft);
    }

    // Priority 1: Tactical & Objective entities
    if let Some(ref cr) = sim.arcane_crystal {
        if cr.active {
            push_cand(1, (cr.x - me.x).powi(2) + (cr.y - me.y).powi(2), 0, FieldEntKind::Crystal);
        }
    }
    for (idx, z) in sim.zones.iter().enumerate() {
        push_cand(1, (z.x - me.x).powi(2) + (z.y - me.y).powi(2), idx, FieldEntKind::Zone);
    }
    for (idx, sf) in sim.stasis_fields.iter().enumerate() {
        push_cand(1, (sf.x - me.x).powi(2) + (sf.y - me.y).powi(2), idx, FieldEntKind::Stasis);
    }
    for (idx, pr) in sim.prisms.iter().enumerate() {
        push_cand(1, (pr.x - me.x).powi(2) + (pr.y - me.y).powi(2), idx, FieldEntKind::Prism);
    }
    for (idx, lv) in sim.levitators.iter().enumerate() {
        push_cand(1, (lv.x - me.x).powi(2) + (lv.y - me.y).powi(2), idx, FieldEntKind::Levitator);
    }
    for (idx, tl) in sim.tethers.iter().enumerate() {
        let (ax, ay) = sim.tether_end_a(tl);
        let (bx, by) = sim.tether_end_b(tl);
        let mx = (ax + bx) * 0.5;
        let my = (ay + by) * 0.5;
        push_cand(1, (mx - me.x).powi(2) + (my - me.y).powi(2), idx, FieldEntKind::Tether);
    }
    for (idx, an) in sim.anchors.iter().enumerate() {
        push_cand(1, (an.x - me.x).powi(2) + (an.y - me.y).powi(2), idx, FieldEntKind::Anchor);
    }
    for (idx, bm) in sim.beams.iter().enumerate() {
        let mx = (bm.x0 + bm.x1) * 0.5;
        let my = (bm.y0 + bm.y1) * 0.5;
        push_cand(1, (mx - me.x).powi(2) + (my - me.y).powi(2), idx, FieldEntKind::Beam);
    }
    for (idx, bm) in sim.active_beams.iter().enumerate() {
        let mx = (bm.x0 + bm.x1) * 0.5;
        let my = (bm.y0 + bm.y1) * 0.5;
        push_cand(1, (mx - me.x).powi(2) + (my - me.y).powi(2), idx, FieldEntKind::ActiveBeam);
    }
    for (idx, gw) in sim.gravity_wells.iter().enumerate() {
        push_cand(1, (gw.x - me.x).powi(2) + (gw.y - me.y).powi(2), idx, FieldEntKind::GravWell);
    }

    // Priority 2: TerrainChunks / Boulders (fill remaining slots after critical entities)
    for (idx, bl) in sim.boulders.iter().enumerate() {
        push_cand(2, (bl.x - me.x).powi(2) + (bl.y - me.y).powi(2), idx, FieldEntKind::Boulder);
    }

    let cmp_cand = |a: &FieldCand, b: &FieldCand| {
        a.prio
            .cmp(&b.prio)
            .then_with(|| a.d2.total_cmp(&b.d2))
            .then_with(|| a.seq.cmp(&b.seq))
    };
    let n_sel = ec.min(MAX_OBS_FIELD_ENT);
    if ec > MAX_OBS_FIELD_ENT {
        cands[..ec].select_nth_unstable_by(MAX_OBS_FIELD_ENT - 1, cmp_cand);
        cands[..MAX_OBS_FIELD_ENT].sort_unstable_by(cmp_cand);
    } else if ec > 1 {
        cands[..ec].sort_unstable_by(cmp_cand);
    }
    for (slot, cand) in cands[..n_sel].iter().enumerate() {
        let i = cand.idx as usize;
        let feat: [f32; FIELD_ENT_STRIDE] = match cand.kind {
            FieldEntKind::BlackHole => {
                let bh = &sim.black_holes[i];
                [
                    ((bh.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((bh.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    (bh.vx / 400.0).clamp(-2.0, 2.0),
                    (bh.vy / 400.0).clamp(-2.0, 2.0),
                    (bh.radius / 200.0).clamp(0.0, 2.0),
                    0.96,
                    team_sign_of(bh.owner),
                    (bh.absorbed_mass / 100.0).clamp(0.0, 1.0),
                    (bh.life / bh.max_life.max(0.1)).clamp(0.0, 1.0),
                    (bh.life / 2.5).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::WorldSlash => {
                let ws = &sim.world_slashes[i];
                let mx = (ws.x0 + ws.x1) * 0.5;
                let my = (ws.y0 + ws.y1) * 0.5;
                let dx = ws.x1 - ws.x0;
                let dy = ws.y1 - ws.y0;
                let len = (dx * dx + dy * dy).sqrt().max(1.0);
                [
                    ((mx - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((my - me.y) / 800.0).clamp(-2.0, 2.0),
                    dx / len,
                    dy / len,
                    (len / 420.0).clamp(0.0, 2.0),
                    -0.92,
                    team_sign_of(ws.owner),
                    (ws.telegraph / 0.35).clamp(0.0, 1.0),
                    if ws.triggered { 1.0 } else { 0.0 },
                    ((ws.telegraph + ws.fade) / 0.55).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::Golem => {
                let g = &sim.golems[i];
                let mat_code = match g.material {
                    Material::Ice => 0.5,
                    Material::Metal => 0.75,
                    _ => 0.25,
                };
                [
                    ((g.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((g.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    (g.vx / 500.0).clamp(-2.0, 2.0),
                    (g.vy / 600.0).clamp(-2.0, 2.0),
                    (g.radius / 200.0).clamp(0.0, 2.0),
                    0.88,
                    team_sign_of(g.owner),
                    (g.hp / g.max_hp.max(1.0)).clamp(0.0, 1.0),
                    mat_code,
                    (g.life / 10.0).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::Obelisk => {
                let ob = &sim.obelisks[i];
                [
                    ((ob.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((ob.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    (ob.radius / 200.0).clamp(0.0, 2.0),
                    -0.84,
                    team_sign_of(ob.owner),
                    (ob.hp / ob.max_hp.max(1.0)).clamp(0.0, 1.0),
                    (ob.shots_left as f32 / 5.0).clamp(0.0, 1.0),
                    (ob.life / 6.0).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::Maelstrom => {
                let ms = &sim.maelstroms[i];
                [
                    ((ms.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((ms.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    (ms.dir * 0.35).clamp(-2.0, 2.0),
                    0.0,
                    (ms.radius / 200.0).clamp(0.0, 2.0),
                    0.80,
                    team_sign_of(ms.owner),
                    (ms.element as f32) * 0.33,
                    (ms.life / 4.2).clamp(0.0, 1.0),
                    (ms.life / 4.2).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::PortalA => {
                let pp = &sim.portals[i];
                let lf = (pp.life / pp.max_life.max(0.1)).clamp(0.0, 1.0);
                [
                    ((pp.ax - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((pp.ay - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    (pp.radius / 200.0).clamp(0.0, 2.0),
                    FIELD_KIND_PORTAL,
                    team_sign_of(pp.owner),
                    ((pp.bx - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((pp.by - me.y) / 800.0).clamp(-2.0, 2.0),
                    lf,
                ]
            }
            FieldEntKind::PortalB => {
                let pp = &sim.portals[i];
                let lf = (pp.life / pp.max_life.max(0.1)).clamp(0.0, 1.0);
                [
                    ((pp.bx - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((pp.by - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    (pp.radius / 200.0).clamp(0.0, 2.0),
                    FIELD_KIND_PORTAL,
                    team_sign_of(pp.owner),
                    ((pp.ax - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((pp.ay - me.y) / 800.0).clamp(-2.0, 2.0),
                    lf,
                ]
            }
            FieldEntKind::Domain => {
                let dm = &sim.domains[i];
                [
                    ((dm.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((dm.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    (dm.radius / 200.0).clamp(0.0, 2.0),
                    -0.76,
                    team_sign_of(dm.owner),
                    (dm.elem as f32) * 0.25,
                    (dm.life / dm.max_life.max(0.1)).clamp(0.0, 1.0),
                    (dm.life / 5.0).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::AstralEcho => {
                let ae = &sim.astral_echoes[i];
                [
                    ((ae.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((ae.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    0.20,
                    -0.70,
                    team_sign_of(ae.owner),
                    (ae.delay / 1.1).clamp(0.0, 1.0),
                    0.0,
                    (ae.delay / 1.1).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::NullField => {
                let nf = &sim.null_fields[i];
                [
                    ((nf.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((nf.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    (nf.radius / 200.0).clamp(0.0, 2.0),
                    -0.64,
                    team_sign_of(nf.owner),
                    (nf.tier as f32) * 0.25,
                    0.0,
                    (nf.life / nf.max_life.max(0.1)).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::Briar => {
                let bp = &sim.briar_patches[i];
                [
                    ((bp.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((bp.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    (bp.radius / 200.0).clamp(0.0, 2.0),
                    -0.52,
                    team_sign_of(bp.owner),
                    if bp.burning_timer > 0.0 { 1.0 } else { 0.0 },
                    (bp.tier as f32) * 0.25,
                    (bp.life / bp.max_life.max(0.1)).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::StormCloud => {
                let sc = &sim.storm_clouds[i];
                [
                    ((sc.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((sc.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    (sc.radius / 200.0).clamp(0.0, 2.0),
                    -0.46,
                    team_sign_of(sc.owner),
                    1.0,
                    0.0,
                    (sc.life / sc.max_life.max(0.1)).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::RelayPylon => {
                let py = &sim.relay_pylons[i];
                [
                    ((py.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((py.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    0.18,
                    0.30,
                    0.0,
                    (py.hp / py.max_hp.max(1.0)).clamp(0.0, 1.0),
                    0.0,
                    1.0,
                ]
            }
            FieldEntKind::Stalactite => {
                let st = &sim.stalactites[i];
                [
                    ((st.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((st.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    0.16,
                    0.34,
                    0.0,
                    (st.hp / 20.0).clamp(0.0, 1.0),
                    1.0,
                    1.0,
                ]
            }
            FieldEntKind::TeslaCoil => {
                let tc = &sim.tesla_coils[i];
                let ts = if tc.owner >= 0 { team_sign_of(tc.owner as usize) } else { 0.0 };
                [
                    ((tc.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((tc.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    0.18,
                    0.38,
                    ts,
                    (tc.charge_timer / 4.0).clamp(0.0, 1.0),
                    if tc.arc_cd > 0.0 { 1.0 } else { 0.0 },
                    1.0,
                ]
            }
            FieldEntKind::BiomeVent => {
                let bv = &sim.biome_vents[i];
                let phase_state = if bv.is_erupting() { 1.0 } else if bv.is_telegraphing() { 0.5 } else { 0.0 };
                let kind_code = if bv.kind == 0 { -0.38 } else { 0.46 };
                [
                    ((bv.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((bv.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    0.22,
                    kind_code,
                    0.0,
                    phase_state,
                    ((bv.phase % bv.period.max(0.1)) / bv.period.max(0.1)).clamp(0.0, 1.0),
                    1.0,
                ]
            }
            FieldEntKind::SupportBeam => {
                let sb = &sim.support_beams[i];
                [
                    ((sb.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((sb.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    0.20,
                    -0.42,
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                ]
            }
            FieldEntKind::Updraft => {
                let up = &sim.updrafts[i];
                let my_up = (up.y_top + up.y_bot) * 0.5;
                [
                    ((up.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((my_up - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    (up.half_w / 200.0).clamp(0.0, 2.0),
                    0.54,
                    0.0,
                    (up.strength / 600.0).clamp(0.0, 1.5),
                    ((up.y_bot - up.y_top) / WORLD_H).clamp(0.0, 1.0),
                    1.0,
                ]
            }
            FieldEntKind::Crystal => {
                let cr = sim.arcane_crystal.as_ref().unwrap();
                [
                    ((cr.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((cr.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    (cr.hp / cr.max_hp).clamp(0.0, 1.0),
                    0.25,
                    0.0,
                    (cr.hp / cr.max_hp).clamp(0.0, 1.0),
                    0.0,
                    1.0,
                ]
            }
            FieldEntKind::Zone => {
                let z = &sim.zones[i];
                let kind = if z.is_barrier {
                    0.42
                } else if z.is_leyline {
                    0.15
                } else {
                    0.25
                };
                [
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
                ]
            }
            FieldEntKind::Stasis => {
                let sf = &sim.stasis_fields[i];
                [
                    ((sf.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((sf.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    (sf.radius / 200.0).clamp(0.0, 2.0),
                    0.35,
                    team_sign_of(sf.owner),
                    0.0,
                    0.0,
                    (sf.life / 4.0).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::Prism => {
                let pr = &sim.prisms[i];
                [
                    ((pr.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((pr.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    22.0 / 200.0,
                    0.60,
                    team_sign_of(pr.owner),
                    0.0,
                    0.0,
                    (pr.life / 8.0).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::Levitator => {
                let lv = &sim.levitators[i];
                [
                    ((lv.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((lv.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    (lv.radius / 200.0).clamp(0.0, 2.0),
                    0.85,
                    team_sign_of(lv.owner),
                    0.0,
                    0.0,
                    (lv.life / 4.0).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::Tether => {
                let tl = &sim.tethers[i];
                let (ax, ay) = sim.tether_end_a(tl);
                let (bx, by) = sim.tether_end_b(tl);
                let mx = (ax + bx) * 0.5;
                let my = (ay + by) * 0.5;
                let dx = bx - ax;
                let dy = by - ay;
                let len = (dx * dx + dy * dy).sqrt().max(1.0);
                [
                    ((mx - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((my - me.y) / 800.0).clamp(-2.0, 2.0),
                    dx / len,
                    dy / len,
                    (len / 400.0).clamp(0.0, 2.5),
                    -0.35,
                    team_sign_of(tl.owner),
                    0.0,
                    0.0,
                    (tl.life / 5.0).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::Anchor => {
                let an = &sim.anchors[i];
                [
                    ((an.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((an.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    0.25,
                    -0.60,
                    team_sign_of(an.owner),
                    0.0,
                    0.0,
                    (an.life / 8.0).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::Beam => {
                let bm = &sim.beams[i];
                let mx = (bm.x0 + bm.x1) * 0.5;
                let my = (bm.y0 + bm.y1) * 0.5;
                let dx = bm.x1 - bm.x0;
                let dy = bm.y1 - bm.y0;
                let len = (dx * dx + dy * dy).sqrt().max(1.0);
                [
                    ((mx - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((my - me.y) / 800.0).clamp(-2.0, 2.0),
                    dx / len,
                    dy / len,
                    (len / 400.0).clamp(0.0, 2.5),
                    0.50,
                    team_sign_of(bm.owner),
                    0.0,
                    0.0,
                    (bm.life / 0.35).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::ActiveBeam => {
                let bm = &sim.active_beams[i];
                let mx = (bm.x0 + bm.x1) * 0.5;
                let my = (bm.y0 + bm.y1) * 0.5;
                let dx = bm.x1 - bm.x0;
                let dy = bm.y1 - bm.y0;
                let len = (dx * dx + dy * dy).sqrt().max(1.0);
                let life_norm = if bm.is_telegraph() {
                    (bm.telegraph_left / 0.12).clamp(0.0, 1.0)
                } else {
                    (bm.active_left / 0.22).clamp(0.0, 1.0)
                };
                [
                    ((mx - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((my - me.y) / 800.0).clamp(-2.0, 2.0),
                    dx / len,
                    dy / len,
                    (len / 400.0).clamp(0.0, 2.5),
                    0.50,
                    team_sign_of(bm.owner),
                    if bm.is_telegraph() { 0.5 } else { 1.0 },
                    0.0,
                    life_norm,
                ]
            }
            FieldEntKind::GravWell => {
                let gw = &sim.gravity_wells[i];
                [
                    ((gw.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((gw.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    0.0,
                    0.0,
                    (gw.radius / 200.0).clamp(0.0, 2.0),
                    1.0,
                    team_sign_of(gw.owner),
                    0.0,
                    0.0,
                    (gw.life / 4.0).clamp(0.0, 1.0),
                ]
            }
            FieldEntKind::Boulder => {
                let bl = &sim.boulders[i];
                [
                    ((bl.x - me.x) / 800.0).clamp(-2.0, 2.0),
                    ((bl.y - me.y) / 800.0).clamp(-2.0, 2.0),
                    (bl.vx / 700.0).clamp(-2.0, 2.0),
                    (bl.vy / 700.0).clamp(-2.0, 2.0),
                    (bl.radius / 200.0).clamp(0.0, 2.0),
                    0.75,
                    if bl.owner != mage_id || bl.vy > 80.0 { 1.0 } else { -1.0 },
                    0.0,
                    0.0,
                    (bl.life / 10.0).clamp(0.0, 1.0),
                ]
            }
        };
        let b = FIELD_ENT_BASE + slot * FIELD_ENT_STRIDE;
        s[b..b + FIELD_ENT_STRIDE].copy_from_slice(&feat);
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
        let base = OPP_BASE + slot * OPP_STRIDE;
        match oref {
            OppRef::Mage(oid) => {
                let o = &sim.mages[oid];
                let is_ally = sim.mode.is_team_mode() && o.team == me.team;
                let occluded = if oid < 8 {
                    mage_occluded[oid]
                } else {
                    !is_ally && !sim.has_arcane_domain_reveal(me.team, o.x, o.y) && is_smoke_occluded(&sim.fields, me.x, me.y, o.x, o.y)
                };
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

                // v4.5.0 / v51 Extended Opponent Telemetry [40..48]
                s[base + 40] = (o.statuses.oiled / 4.0).clamp(0.0, 1.0);
                s[base + 41] = (o.statuses.corroded / 4.0).clamp(0.0, 1.0);
                s[base + 42] = ((o.statuses.rooted / 2.5).max(o.statuses.jinx_timer / 3.0)).clamp(0.0, 1.0);
                let opp_linked = sim
                    .soul_links
                    .iter()
                    .any(|sl| sl.targets[..sl.target_count as usize].contains(&oid));
                s[base + 43] = if opp_linked { 1.0 } else { 0.0 };
                s[base + 44] = (o.shield_tier as f32 / 4.0).clamp(0.0, 1.0);
                s[base + 45] = ((o.statuses.overcharge_timer / 8.0)
                    .max(o.statuses.chrono_haste_timer / 3.5)
                    .max(o.statuses.spirit_walk_timer / 1.8))
                .clamp(0.0, 1.0);
                if !occluded {
                    s[base + 46] = if sim.terrain.has_abyss_below(o.x - 36.0, o.y) {
                        1.0
                    } else if sim.terrain.has_abyss_below(o.x - 72.0, o.y) {
                        0.5
                    } else {
                        0.0
                    };
                    s[base + 47] = if sim.terrain.has_abyss_below(o.x + 36.0, o.y) {
                        1.0
                    } else if sim.terrain.has_abyss_below(o.x + 72.0, o.y) {
                        0.5
                    } else {
                        0.0
                    };
                }
            }
            OppRef::Decoy(di) => {
                let dc = &sim.decoys[di];
                let occluded = if di < 16 {
                    decoy_occluded[di]
                } else {
                    is_smoke_occluded(&sim.fields, me.x, me.y, dc.x, dc.y)
                };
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
fn pool_2x2_plane_avg(plane: &[f32], h: usize, w: usize, dst: &mut [f32]) {
    let pw = w / 2;
    let ph = h / 2;
    if w == 16 {
        let quarter = f32x8::splat(0.25);
        for py in 0..ph {
            let r0 = &plane[(py * 2) * 16..(py * 2 + 1) * 16];
            let r1 = &plane[(py * 2 + 1) * 16..(py * 2 + 2) * 16];
            let e0 = f32x8::new([r0[0], r0[2], r0[4], r0[6], r0[8], r0[10], r0[12], r0[14]]);
            let o0 = f32x8::new([r0[1], r0[3], r0[5], r0[7], r0[9], r0[11], r0[13], r0[15]]);
            let e1 = f32x8::new([r1[0], r1[2], r1[4], r1[6], r1[8], r1[10], r1[12], r1[14]]);
            let o1 = f32x8::new([r1[1], r1[3], r1[5], r1[7], r1[9], r1[11], r1[13], r1[15]]);
            let avg = ((e0 + o0) + e1 + o1) * quarter;
            let out_off = py * 8;
            dst[out_off..out_off + 8].copy_from_slice(&avg.to_array());
        }
        return;
    }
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
fn pool_2x2_plane_signed_max(plane: &[f32], h: usize, w: usize, dst: &mut [f32]) {
    let pw = w / 2;
    let ph = h / 2;
    if w == 16 {
        let zero = f32x8::ZERO;
        for py in 0..ph {
            let r0 = &plane[(py * 2) * 16..(py * 2 + 1) * 16];
            let r1 = &plane[(py * 2 + 1) * 16..(py * 2 + 2) * 16];
            let e0 = f32x8::new([r0[0], r0[2], r0[4], r0[6], r0[8], r0[10], r0[12], r0[14]]);
            let o0 = f32x8::new([r0[1], r0[3], r0[5], r0[7], r0[9], r0[11], r0[13], r0[15]]);
            let e1 = f32x8::new([r1[0], r1[2], r1[4], r1[6], r1[8], r1[10], r1[12], r1[14]]);
            let o1 = f32x8::new([r1[1], r1[3], r1[5], r1[7], r1[9], r1[11], r1[13], r1[15]]);
            let m0 = o0.abs().cmp_gt(e0.abs()).blend(o0, e0);
            let m1 = o1.abs().cmp_gt(e1.abs()).blend(o1, e1);
            let best = m1.abs().cmp_gt(m0.abs()).blend(m1, m0);
            let clean = best.abs().cmp_gt(zero).blend(best, zero);
            let out_off = py * 8;
            dst[out_off..out_off + 8].copy_from_slice(&clean.to_array());
        }
        return;
    }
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

/// Crisp 2x2 Max+Avg spatial pooling:
/// - LocalGrid (9 x 12 x 16) -> 2x2 pool -> 9 x 6 x 8 = 432 (MaxPool on walls/hazards/projectiles/beams/wells/mages!)
/// - GlobalGrid (6 x 8 x 16) -> 2x2 pool -> 6 x 4 x 8 = 192 (MaxPool on mages & solid/metal!)
pub fn pool_spatial_features(obs: &SpatialObservation, out: &mut [f32; SPATIAL_POOL_DIM]) {
    const LOCAL_PLANE: usize = LOCAL_H * LOCAL_W;
    const LOCAL_OUT_PLANE: usize = (LOCAL_H / 2) * (LOCAL_W / 2);
    const GLOBAL_PLANE: usize = GLOBAL_H * GLOBAL_W;
    const GLOBAL_OUT_PLANE: usize = (GLOBAL_H / 2) * (GLOBAL_W / 2);

    let mut cursor = 0usize;
    for ch in 0..LOCAL_CH {
        let plane = &obs.local_grid[ch * LOCAL_PLANE..(ch + 1) * LOCAL_PLANE];
        let dst = &mut out[cursor..cursor + LOCAL_OUT_PLANE];
        if matches!(ch, 0 | 1 | 2 | 3 | 4 | 5 | 6 | 10 | 11 | 13) {
            pool_2x2_plane_signed_max(plane, LOCAL_H, LOCAL_W, dst);
        } else {
            pool_2x2_plane_avg(plane, LOCAL_H, LOCAL_W, dst);
        }
        cursor += LOCAL_OUT_PLANE;
    }
    for ch in 0..GLOBAL_CH {
        let plane = &obs.global_grid[ch * GLOBAL_PLANE..(ch + 1) * GLOBAL_PLANE];
        let dst = &mut out[cursor..cursor + GLOBAL_OUT_PLANE];
        if matches!(ch, 0 | 1 | 5 | 6 | 7) {
            pool_2x2_plane_signed_max(plane, GLOBAL_H, GLOBAL_W, dst);
        } else {
            pool_2x2_plane_avg(plane, GLOBAL_H, GLOBAL_W, dst);
        }
        cursor += GLOBAL_OUT_PLANE;
    }
}

/// Exact horizontal (Left <-> Right) mirror of a SpatialObservation.
pub fn mirror_spatial_obs(obs: &SpatialObservation) -> SpatialObservation {
    let mut out = SpatialObservation::default();
    out.rune_buf_ids = obs.rune_buf_ids;
    out.rune_state = obs.rune_state;
    for ch in 0..LOCAL_CH {
        for y in 0..LOCAL_H {
            let row = (ch * LOCAL_H + y) * LOCAL_W;
            for x in 0..LOCAL_W {
                out.local_grid[row + (LOCAL_W - 1 - x)] = obs.local_grid[row + x];
            }
        }
    }
    for ch in 0..GLOBAL_CH {
        for y in 0..GLOBAL_H {
            let row = (ch * GLOBAL_H + y) * GLOBAL_W;
            for x in 0..GLOBAL_W {
                out.global_grid[row + (GLOBAL_W - 1 - x)] = obs.global_grid[row + x];
            }
        }
    }
    out.scalar = obs.scalar;
    let s = &mut out.scalar;
    s[0] = -s[0]; // x_norm
    s[2] = -s[2]; // vx
    s[4] = -s[4]; // cos(aim_angle)

    // 8 DDA rays [34..42]: 0(E)<->4(W), 1(SE)<->3(SW), 5(NW)<->7(NE)
    s.swap(34 + 0, 34 + 4);
    s.swap(34 + 1, 34 + 3);
    s.swap(34 + 5, 34 + 7);

    // Own cursor rel_x
    s[CURSOR_BASE + 0] = -s[CURSOR_BASE + 0];

    // 8 Projectiles rel_x, vx
    for slot in 0..MAX_OBS_PROJ {
        let b = PROJ_BASE + slot * PROJ_STRIDE;
        s[b + 0] = -s[b + 0];
        s[b + 2] = -s[b + 2];
    }

    // Mythic self-awareness rewind_dx
    s[SELF_MYTHIC_BASE + 4] = -s[SELF_MYTHIC_BASE + 4];
    // v3.8.0: channels 72 (buf_over_max_mana) and 73 (pop_ready) invariant; 74 (abyss_left) <-> 75 (abyss_right) swap!
    s.swap(SELF_V38_BASE + 2, SELF_V38_BASE + 3);
    // v4.5.0 / v51: 76 (abyss_left_far) <-> 77 (abyss_right_far), 78 (dist_left_wall) <-> 79 (dist_right_wall)
    s.swap(SELF_V51_BASE + 0, SELF_V51_BASE + 1);
    s.swap(SELF_V51_BASE + 2, SELF_V51_BASE + 3);

    // 10 Field entities rel_x, dir_or_vx (+ exit_rel_x in aux_a for Portal)
    for slot in 0..MAX_OBS_FIELD_ENT {
        let b = FIELD_ENT_BASE + slot * FIELD_ENT_STRIDE;
        s[b + 0] = -s[b + 0];
        s[b + 2] = -s[b + 2];
        if (s[b + 5] - FIELD_KIND_PORTAL).abs() < 1e-4 {
            s[b + 7] = -s[b + 7];
        }
    }

    // 3 Opponents rel_x, opp_vx, cos(aim), unit_dx, enemy_cursor_rel_x, opp_abyss L <-> R
    for slot in 0..MAX_OBS_OPP {
        let base = OPP_BASE + slot * OPP_STRIDE;
        s[base + 0] = -s[base + 0];
        s[base + 2] = -s[base + 2];
        s[base + 4] = -s[base + 4];
        s[base + 24] = -s[base + 24];
        s[base + 26] = -s[base + 26];
        s.swap(base + 46, base + 47);
    }
    out
}

/// Exact horizontal (Left <-> Right) mirror of a SingleHandAction.
#[inline]
pub fn mirror_action(mut act: SingleHandAction) -> SingleHandAction {
    act.aim_dx = -act.aim_dx;
    act.move_dir = match act.move_dir {
        0 => 2,
        2 => 0,
        other => other,
    };
    act
}

pub const MAX_REL_AIM_RAD: f32 = std::f32::consts::FRAC_PI_4; // ±45 deg relative aim offset around enemy bearing
pub const AIM_RADIAL_REL_SPAN: f32 = 0.65_f32;

/// Extracts `(rel_x_px, rel_y_px, has_enemy)` of the nearest alive opponent directly from `obs.scalar`
/// (honest agent-egocentric observation; zero privileged sim access).
#[inline]
pub fn extract_nearest_enemy_rel(scalar: &[f32; SCALAR_OBS_DIM]) -> (f32, f32, bool) {
    for slot in 0..3 {
        let base = OPP_BASE + slot * OPP_STRIDE;
        if scalar[base + 9] < -0.5 {
            return (scalar[base] * 1000.0, scalar[base + 1] * 800.0, true);
        }
    }
    (0.0, 0.0, false)
}

#[inline]
fn wrap_angle_pi(mut a: f32) -> f32 {
    while a > std::f32::consts::PI {
        a -= std::f32::consts::TAU;
    }
    while a < -std::f32::consts::PI {
        a += std::f32::consts::TAU;
    }
    a
}

/// Decodes Hybrid Target-Relative Polar (`mode=0`) or Free-Ego (`mode=1`) action `(u0, u1) in [-1, 1]^2`
/// into world-normalized cursor offset `(aim_dx, aim_dy)` (`[-1, 1]` of `CURSOR_MAX_RADIUS`).
/// Both modes preserve exact horizontal mirror symmetry: `mirror_spatial_obs(&obs)` + `(mode, -u0, u1)` -> `(-aim_dx, aim_dy)`.
#[inline]
pub fn decode_hybrid_aim(
    scalar: &[f32; SCALAR_OBS_DIM],
    mode: u8,
    u0: f32,
    u1: f32,
) -> (f32, f32) {
    let cu0 = u0.clamp(-1.0, 1.0);
    let cu1 = u1.clamp(-1.0, 1.0);
    if mode == 0 {
        let (ex, ey, has_enemy) = extract_nearest_enemy_rel(scalar);
        if has_enemy {
            let r_enemy = (ex * ex + ey * ey).sqrt().clamp(36.0, CURSOR_MAX_RADIUS);
            let base_theta = if ex.abs() + ey.abs() > 1e-4 {
                ey.atan2(ex)
            } else {
                0.0
            };
            let theta = base_theta + cu0 * MAX_REL_AIM_RAD;
            let r = (r_enemy * (1.0 + cu1 * AIM_RADIAL_REL_SPAN)).clamp(36.0, CURSOR_MAX_RADIUS);
            let dx = (r * theta.cos()) / CURSOR_MAX_RADIUS;
            let dy = (r * theta.sin()) / CURSOR_MAX_RADIUS;
            return (dx.clamp(-1.0, 1.0), dy.clamp(-1.0, 1.0));
        }
    }
    let norm2 = cu0 * cu0 + cu1 * cu1;
    if norm2 > 1.0 {
        let s = norm2.sqrt().recip();
        (cu0 * s, cu1 * s)
    } else {
        (cu0, cu1)
    }
}

/// Converts a Sensei world-ego cursor vector `(aim_dx, aim_dy)` into supervised Hybrid Polar BC targets `(mode, u0, u1)`.
#[inline]
pub fn encode_hybrid_aim_target(
    scalar: &[f32; SCALAR_OBS_DIM],
    aim_dx: f32,
    aim_dy: f32,
) -> (u8, f32, f32) {
    let tx = aim_dx.clamp(-1.0, 1.0) * CURSOR_MAX_RADIUS;
    let ty = aim_dy.clamp(-1.0, 1.0) * CURSOR_MAX_RADIUS;
    let rt = (tx * tx + ty * ty).sqrt();
    let (ex, ey, has_enemy) = extract_nearest_enemy_rel(scalar);
    if has_enemy && rt >= 32.0 {
        let r_enemy = (ex * ex + ey * ey).sqrt().clamp(36.0, CURSOR_MAX_RADIUS);
        let base_theta = if ex.abs() + ey.abs() > 1e-4 {
            ey.atan2(ex)
        } else {
            0.0
        };
        let t_theta = ty.atan2(tx);
        let dtheta = wrap_angle_pi(t_theta - base_theta);
        if dtheta.abs() <= MAX_REL_AIM_RAD * 0.98 {
            let u0 = (dtheta / MAX_REL_AIM_RAD).clamp(-1.0, 1.0);
            let u1 = (((rt / r_enemy) - 1.0) / AIM_RADIAL_REL_SPAN).clamp(-1.0, 1.0);
            return (0, u0, u1);
        }
    }
    (1, aim_dx.clamp(-1.0, 1.0), aim_dy.clamp(-1.0, 1.0))
}

pub const N_REL_ANG_BINS: usize = 21;
pub const N_DIST_BINS: usize = 5;
pub const N_EGO_ANG_BINS: usize = 16;

pub const REL_ANG_BINS_DEG: [f32; N_REL_ANG_BINS] = [
    -52.0, -40.0, -30.0, -22.0, -16.0, -11.0, -7.5, -4.5, -2.5, -1.0, 0.0,
    1.0, 2.5, 4.5, 7.5, 11.0, 16.0, 22.0, 30.0, 40.0, 52.0,
];
pub const REL_DIST_MULTS: [f32; N_DIST_BINS] = [0.45, 0.72, 1.00, 1.32, 1.65];
pub const EGO_DIST_FRACS: [f32; N_DIST_BINS] = [0.25, 0.45, 0.65, 0.85, 1.00];

#[inline]
pub fn decode_discrete_polar_aim(
    scalar: &[f32; SCALAR_OBS_DIM],
    mode: u8,
    ang_bin: u8,
    dist_bin: u8,
) -> (f32, f32) {
    let d_idx = (dist_bin as usize).min(N_DIST_BINS - 1);
    if mode == 0 {
        let (ex, ey, has_enemy) = extract_nearest_enemy_rel(scalar);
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

#[inline]
pub fn encode_discrete_polar_aim_target(
    scalar: &[f32; SCALAR_OBS_DIM],
    aim_dx: f32,
    aim_dy: f32,
) -> (u8, u8, u8) {
    let tx = aim_dx.clamp(-1.0, 1.0) * CURSOR_MAX_RADIUS;
    let ty = aim_dy.clamp(-1.0, 1.0) * CURSOR_MAX_RADIUS;
    let rt = (tx * tx + ty * ty).sqrt();
    let t_theta = if tx.abs() + ty.abs() > 1e-4 { ty.atan2(tx) } else { 0.0 };
    let (ex, ey, has_enemy) = extract_nearest_enemy_rel(scalar);
    if has_enemy && rt >= 32.0 {
        let r_enemy = (ex * ex + ey * ey).sqrt().clamp(36.0, CURSOR_MAX_RADIUS);
        let base_theta = if ex.abs() + ey.abs() > 1e-4 { ey.atan2(ex) } else { 0.0 };
        let dtheta_deg = wrap_angle_pi(t_theta - base_theta).to_degrees();
        if dtheta_deg.abs() <= 54.0 {
            let mut best_a = N_REL_ANG_BINS / 2;
            let mut best_a_err = f32::MAX;
            for (i, &deg) in REL_ANG_BINS_DEG.iter().enumerate() {
                let err = (dtheta_deg - deg).abs();
                if err < best_a_err {
                    best_a_err = err;
                    best_a = i;
                }
            }
            let mult = rt / r_enemy;
            let mut best_d = 2usize;
            let mut best_d_err = f32::MAX;
            for (i, &m) in REL_DIST_MULTS.iter().enumerate() {
                let err = (mult - m).abs();
                if err < best_d_err {
                    best_d_err = err;
                    best_d = i;
                }
            }
            return (0, best_a as u8, best_d as u8);
        }
    }
    let norm_t = if t_theta < 0.0 {
        t_theta + std::f32::consts::TAU
    } else {
        t_theta
    };
    let e_bin = ((norm_t / std::f32::consts::TAU) * (N_EGO_ANG_BINS as f32)).round() as usize % N_EGO_ANG_BINS;
    let r_frac = (rt / CURSOR_MAX_RADIUS).clamp(0.0, 1.0);
    let mut best_d = 2usize;
    let mut best_d_err = f32::MAX;
    for (i, &f) in EGO_DIST_FRACS.iter().enumerate() {
        let err = (r_frac - f).abs();
        if err < best_d_err {
            best_d_err = err;
            best_d = i;
        }
    }
    (1, e_bin as u8, best_d as u8)
}

#[inline]
pub fn mirror_discrete_polar_bin(mode: u8, ang_bin: u8) -> u8 {
    if mode == 0 {
        ((N_REL_ANG_BINS - 1) - (ang_bin as usize).min(N_REL_ANG_BINS - 1)) as u8
    } else {
        ((N_EGO_ANG_BINS + N_EGO_ANG_BINS / 2 - (ang_bin as usize % N_EGO_ANG_BINS)) % N_EGO_ANG_BINS) as u8
    }
}
