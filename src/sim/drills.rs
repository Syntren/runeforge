//! v4.5.0 3-Tier Combat Drills (Movement / Sustain / AbyssRescue).
//!
//! Zero fake observation flags: all drills operate purely through real `SimState`
//! entities (`MageState`, `ActiveBeam`, `Boulder`, `Projectile`, `StatusEffects`,
//! `TerrainGrid`) so 100% of Movement, Shield, Heal, Cleanse, and Warp skills
//! transfer directly to live 1v1/2v2/FFA/3v1 combat with 0% headless overhead.

use crate::rl::obs::SingleHandAction;
use crate::runes::Rune;
use crate::sim::{
    ArenaMode, Biome, Boulder, MageInput, Material, SimState, SpellZone,
    BEAM_TELEGRAPH_TIME, CELL_SIZE, FIXED_DT, GRID_H, GRID_W,
    MAGE_MAX_HP, MAGE_RADIUS, WORLD_W,
};
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DrillKind {
    Movement,
    Sustain,
    AbyssRescue,
}

impl DrillKind {
    pub const ALL: [DrillKind; 3] = [
        DrillKind::Movement,
        DrillKind::Sustain,
        DrillKind::AbyssRescue,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        match self {
            DrillKind::Movement => 0,
            DrillKind::Sustain => 1,
            DrillKind::AbyssRescue => 2,
        }
    }

    #[inline]
    pub const fn short_name(self) -> &'static str {
        match self {
            DrillKind::Movement => "Move",
            DrillKind::Sustain => "Sustain",
            DrillKind::AbyssRescue => "Abyss",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrillConfig {
    pub kind: DrillKind,
    pub tier: u8,          // 1..=3
    pub mirror_right: bool, // false = Left spawn, true = Right spawn (exact L <-> R symmetry)
}

impl DrillConfig {
    pub fn label(self) -> String {
        format!("{} T{}", self.kind.short_name(), self.tier.clamp(1, 3))
    }

    /// Selects Drill Tier `1..=3` from current league `sensei_tier` (`1..=10`) with 20% anti-forgetting floor.
    pub fn pick_tier_for_sensei<R: Rng>(sensei_tier: u8, rng: &mut R) -> u8 {
        let base = if sensei_tier <= 3 {
            1
        } else if sensei_tier <= 6 {
            2
        } else {
            3
        };
        if base > 1 && rng.gen_bool(0.20) {
            rng.gen_range(1..base)
        } else {
            base
        }
    }

    /// Preferred biome for a drill: AbyssRescue uses ShatteredSkyIslands / FrozenGlacierCitadel;
    /// Movement and Sustain span all 7 biomes.
    pub fn pick_biome<R: Rng>(kind: DrillKind, rng: &mut R) -> Biome {
        match kind {
            DrillKind::AbyssRescue => {
                if rng.gen_bool(0.55) {
                    Biome::ShatteredSkyIslands
                } else {
                    Biome::FrozenGlacierCitadel
                }
            }
            DrillKind::Movement | DrillKind::Sustain => Biome::ALL[rng.gen_range(0..Biome::ALL.len())],
        }
    }
}

#[derive(Debug, Clone)]
pub struct DrillState {
    pub cfg: DrillConfig,
    pub phase: u8,
    pub points_reached: u8,
    pub prev_dist: f32,
    pub timer: f32,
    pub phase_timer: f32,
    pub next_event_time: f32,
    pub enemy_aegis_timer: f32,
    pub target_close_only: bool,
    pub drill_reward_acc: f32,
    pub prev_shield_absorbed_enemy: f32,
    pub was_over_abyss: bool,
    pub rescue_bonus_awarded: bool,
    pub initial_push_done: bool,
    pub geo_field: Option<Vec<u16>>,
    pub geo_tx: f32,
    pub geo_ty: f32,
}

const DRILL_GEO_W: usize = 100;
const DRILL_GEO_H: usize = 56;
const DRILL_GEO_CELL: f32 = 32.0;

/// v4.7.3 Gravity-Safe Weighted Geodesic BFS (32px coarse grid):
/// - Grounded / jump-height cells (solid floor within <= 6 cells below): step cost 1.
/// - High air above solid ground: step cost 2 (prefers grounded platform paths).
/// - Interior jumpable island gap (solid ground within <= 5 cells on BOTH Left and Right, above void cutoff): step cost 3.
/// - Outer cliffs / open void / deep pits below `void_level_y - 160px`: IMPASSABLE (`u16::MAX`), never pulling mages into the abyss!
pub(crate) fn compute_drill_geo_field(sim: &SimState, tx: f32, ty: f32) -> Vec<u16> {
    let n = DRILL_GEO_W * DRILL_GEO_H;
    let mut is_solid = vec![false; n];
    for cy in 0..DRILL_GEO_H {
        let gy0 = cy * 8;
        let gy1 = (gy0 + 8).min(crate::sim::GRID_H);
        for cx in 0..DRILL_GEO_W {
            let gx0 = cx * 8;
            let gx1 = (gx0 + 8).min(crate::sim::GRID_W);
            let mut solid_cnt = 0u32;
            for gy in gy0..gy1 {
                let row = gy * crate::sim::GRID_W;
                for gx in gx0..gx1 {
                    let mat = sim.terrain.cells[row + gx];
                    if mat != crate::sim::Material::Empty && mat != crate::sim::Material::Briar {
                        solid_cnt += 1;
                    }
                }
            }
            // Threshold 28/64 (44%) avoids falsely sealing narrow doorways (e.g. AlchemicalVault) while blocking real walls/ceilings
            if solid_cnt >= 28 {
                is_solid[cy * DRILL_GEO_W + cx] = true;
            }
        }
    }
    // Vertical distance (in 32px cells) to nearest solid floor directly below each cell (`u8::MAX` = open abyss below!)
    let mut dist_to_floor = vec![u8::MAX; n];
    for cx in 0..DRILL_GEO_W {
        let mut d = u8::MAX;
        for cy in (0..DRILL_GEO_H).rev() {
            let idx = cy * DRILL_GEO_W + cx;
            if is_solid[idx] {
                d = 0;
            } else if d < u8::MAX {
                d = d.saturating_add(1);
            }
            dist_to_floor[idx] = d;
        }
    }

    // Per-cell traversal cost: 0 = impassable, 1 = grounded/jump-height, 2 = high air over floor, 3 = interior bridgeable gap
    let void_cutoff_cy = (((sim.void_level_y - 160.0).max(0.0)) / DRILL_GEO_CELL) as usize;
    let mut cell_cost = vec![0u8; n];
    for cy in 0..DRILL_GEO_H {
        if cy >= void_cutoff_cy {
            continue;
        }
        for cx in 0..DRILL_GEO_W {
            let idx = cy * DRILL_GEO_W + cx;
            if is_solid[idx] {
                continue;
            }
            let df = dist_to_floor[idx];
            if df <= 6 {
                cell_cost[idx] = 1;
            } else if df < u8::MAX {
                cell_cost[idx] = 2;
            } else {
                // Over open abyss: allow ONLY interior jumpable gaps (solid floor within <= 5 cells on BOTH Left and Right)
                let y_hi = (cy + 6).min(DRILL_GEO_H - 1);
                let mut left_ok = false;
                for dx in 1..=5usize {
                    if cx >= dx {
                        let lx = cx - dx;
                        for ny in cy..=y_hi {
                            if dist_to_floor[ny * DRILL_GEO_W + lx] <= 2 {
                                left_ok = true;
                                break;
                            }
                        }
                        if left_ok {
                            break;
                        }
                    }
                }
                if left_ok {
                    let mut right_ok = false;
                    for dx in 1..=5usize {
                        if cx + dx < DRILL_GEO_W {
                            let rx = cx + dx;
                            for ny in cy..=y_hi {
                                if dist_to_floor[ny * DRILL_GEO_W + rx] <= 2 {
                                    right_ok = true;
                                    break;
                                }
                            }
                            if right_ok {
                                break;
                            }
                        }
                    }
                    if right_ok {
                        cell_cost[idx] = 3;
                    }
                }
            }
        }
    }

    let tcx = ((tx / DRILL_GEO_CELL) as usize).min(DRILL_GEO_W - 1);
    let tcy = ((ty / DRILL_GEO_CELL) as usize).min(DRILL_GEO_H - 1);
    let mut dist = vec![u16::MAX; n];
    let start_idx = tcy * DRILL_GEO_W + tcx;
    cell_cost[start_idx] = 1;
    dist[start_idx] = 0;

    // O(W*H) 4-bucket Dial's algorithm for integer edge weights {1, 2, 3}
    let mut buckets: [Vec<(u8, u8)>; 4] = [
        Vec::with_capacity(256),
        Vec::with_capacity(256),
        Vec::with_capacity(256),
        Vec::with_capacity(256),
    ];
    buckets[0].push((tcx as u8, tcy as u8));
    let mut cur_d = 0usize;
    let mut remaining = 1usize;
    while remaining > 0 {
        while buckets[cur_d & 3].is_empty() {
            cur_d += 1;
        }
        let (x, y) = buckets[cur_d & 3].pop().unwrap();
        remaining -= 1;
        let xu = x as usize;
        let yu = y as usize;
        let idx = yu * DRILL_GEO_W + xu;
        if dist[idx] as usize != cur_d {
            continue;
        }
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = xu as isize + dx;
            let ny = yu as isize + dy;
            if nx >= 0 && nx < DRILL_GEO_W as isize && ny >= 0 && ny < DRILL_GEO_H as isize {
                let nidx = (ny as usize) * DRILL_GEO_W + (nx as usize);
                let step_c = cell_cost[nidx];
                if step_c == 0 {
                    continue;
                }
                let nd = (cur_d + step_c as usize).min(u16::MAX as usize - 1) as u16;
                if nd < dist[nidx] {
                    dist[nidx] = nd;
                    buckets[(nd as usize) & 3].push((nx as u8, ny as u8));
                    remaining += 1;
                }
            }
        }
    }
    dist
}

fn sample_drill_geo_px(field: &[u16], x: f32, y: f32, fallback_dist: f32) -> f32 {
    let cx = ((x / DRILL_GEO_CELL) as usize).min(DRILL_GEO_W - 1);
    let cy = ((y / DRILL_GEO_CELL) as usize).min(DRILL_GEO_H - 1);
    let mut best = field[cy * DRILL_GEO_W + cx];
    if best == u16::MAX {
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx >= 0 && nx < DRILL_GEO_W as isize && ny >= 0 && ny < DRILL_GEO_H as isize {
                let v = field[(ny as usize) * DRILL_GEO_W + (nx as usize)];
                if v < best {
                    best = v;
                }
            }
        }
    }
    if best == u16::MAX {
        fallback_dist
    } else {
        // Strictly telescopic geodesic distance + 15% smooth sub-cell Euclidean tie-breaker
        (best as f32) * DRILL_GEO_CELL * 0.85 + fallback_dist * 0.15
    }
}

/// Finds a standable `(x, y)` near `target_x` above solid ground (never inside solid, never over void).
/// Searches outward symmetrically so `find_valid_stand_pos(terrain, WORLD_W - x, prefer_high)`
/// mirrors `find_valid_stand_pos(terrain, x, prefer_high)` accurately on symmetric biomes.
pub fn find_valid_stand_pos(sim: &SimState, target_x: f32, prefer_high: bool) -> (f32, f32) {
    let base_x = target_x.clamp(120.0, WORLD_W - 120.0);
    let right_half = base_x > WORLD_W * 0.5;
    for dx_step in 0..=28 {
        let offsets: &[f32] = if dx_step == 0 {
            &[0.0]
        } else if right_half {
            &[(dx_step as f32) * 24.0, -(dx_step as f32) * 24.0]
        } else {
            &[-(dx_step as f32) * 24.0, (dx_step as f32) * 24.0]
        };
        for &ox in offsets {
            let wx = (base_x + ox).clamp(100.0, WORLD_W - 100.0);
            let gx = ((wx / CELL_SIZE) as usize).min(GRID_W - 1);
            let y_range: Box<dyn Iterator<Item = usize>> = if prefer_high {
                Box::new(55..(GRID_H - 20))
            } else {
                Box::new((55..(GRID_H - 20)).rev())
            };
            for gy in y_range {
                let mat = sim.terrain.cells[gy * GRID_W + gx];
                if mat != Material::Empty && mat != Material::Briar {
                    // Check 12 cells (48px) of open headroom above (gx, gy)
                    let mut clear = gy >= 14;
                    if clear {
                        for h in 1..=12 {
                            let cy = gy - h;
                            if sim.terrain.cells[cy * GRID_W + gx] != Material::Empty {
                                clear = false;
                                break;
                            }
                        }
                    }
                    if clear {
                        let stand_y = (gy as f32) * CELL_SIZE - MAGE_RADIUS - 2.0;
                        if stand_y > 140.0 && stand_y < sim.void_level_y - 60.0 {
                            return (wx, stand_y);
                        }
                    }
                }
            }
        }
    }
    (base_x, 760.0)
}

#[inline]
fn mirror_x(x: f32, mirror_right: bool) -> f32 {
    if mirror_right {
        WORLD_W - x
    } else {
        x
    }
}

fn spawn_movement_barrier_dome(sim: &mut SimState, x: f32, y: f32) {
    sim.zones.retain(|z| !(z.is_barrier && z.owner == 1));
    if let Ok(comp) = crate::runes::compile_spell(&[Rune::Zone, Rune::Shield]) {
        if let Some(seg) = comp.segments.first() {
            sim.zones.push(SpellZone {
                owner: 1,
                x,
                y,
                radius: 110.0,
                life: 45.0,
                max_life: 45.0,
                tick_timer: 0.45,
                segment: seg.clone(),
                tail_segments: Vec::new(),
                color: [0.35, 0.88, 1.0],
                cast_seq: 0,
                is_leyline: false,
                is_barrier: true,
                barrier_hp: 900.0,
                barrier_max_hp: 900.0,
                tier: 4,
                dispel_resist: true,
            });
        }
    }
}

fn place_mage_clean(sim: &mut SimState, mage_id: usize, x: f32, y: f32, facing_right: bool) {
    if let Some(m) = sim.mages.get_mut(mage_id) {
        m.x = x;
        m.y = y;
        m.vx = 0.0;
        m.vy = 0.0;
        m.alive = true;
        m.grounded = true;
        m.jumps_left = 2;
        m.aim_angle = if facing_right { 0.0 } else { std::f32::consts::PI };
        m.aim_x = x + if facing_right { 180.0 } else { -180.0 };
        m.aim_y = y;
        m.last_x = x;
        for pt in &mut m.cape {
            *pt = [x, y];
        }
        for pt in &mut m.cape_prev {
            *pt = [x, y];
        }
    }
}

/// Initializes a real `SimState` configured for the requested 3-Tier Combat Drill.
pub fn setup_drill_sim(seed: u64, biome: Biome, cfg: DrillConfig) -> SimState {
    let tier = cfg.tier.clamp(1, 3);
    let cfg = DrillConfig { tier, ..cfg };
    let actual_biome = match cfg.kind {
        DrillKind::AbyssRescue => {
            if matches!(biome, Biome::ShatteredSkyIslands | Biome::FrozenGlacierCitadel) {
                biome
            } else if seed % 2 == 0 {
                Biome::ShatteredSkyIslands
            } else {
                Biome::FrozenGlacierCitadel
            }
        }
        _ if tier == 3 => {
            // Exp 11 Hybrid Gauntlet T3: combine pursuit/sustain with hazard arenas (Sky/Glacier/Magma)
            if matches!(
                biome,
                Biome::ShatteredSkyIslands | Biome::FrozenGlacierCitadel | Biome::ObsidianMagmaRift
            ) {
                biome
            } else {
                match seed % 3 {
                    0 => Biome::ShatteredSkyIslands,
                    1 => Biome::FrozenGlacierCitadel,
                    _ => Biome::ObsidianMagmaRift,
                }
            }
        }
        _ => biome,
    };
    let mut sim = SimState::new(seed, ArenaMode::Duel1v1, actual_biome);
    sim.draft_mode = false;
    sim.round_banned_mask = [false; Rune::COUNT];
    sim.draft_active_count = Rune::COUNT as u8;

    let mut drill = DrillState {
        cfg,
        phase: 0,
        points_reached: 0,
        prev_dist: 0.0,
        timer: 0.0,
        phase_timer: 0.0,
        next_event_time: 0.8,
        enemy_aegis_timer: 0.0,
        target_close_only: false,
        drill_reward_acc: 0.0,
        prev_shield_absorbed_enemy: 0.0,
        was_over_abyss: false,
        rescue_bonus_awarded: false,
        initial_push_done: false,
        geo_field: None,
        geo_tx: 0.0,
        geo_ty: 0.0,
    };

    match cfg.kind {
        DrillKind::Movement => {
            let (ax, ay) = find_valid_stand_pos(&sim, mirror_x(520.0, cfg.mirror_right), false);
            let (tx, ty) = match tier {
                1 => find_valid_stand_pos(&sim, mirror_x(2520.0, cfg.mirror_right), true),
                2 => find_valid_stand_pos(&sim, mirror_x(2380.0, cfg.mirror_right), true),
                _ => find_valid_stand_pos(&sim, mirror_x(2460.0, cfg.mirror_right), false),
            };
            place_mage_clean(&mut sim, 0, ax, ay, !cfg.mirror_right);
            place_mage_clean(&mut sim, 1, tx, ty, cfg.mirror_right);
            match tier {
                1 => {
                    sim.round_duration = 30.0;
                    sim.mages[1].hp = 1.0;
                    sim.mages[1].max_hp_mult = 1.0 / MAGE_MAX_HP;
                    sim.mages[1].name = "Target Dummy".to_string();
                    drill.target_close_only = true;
                    spawn_movement_barrier_dome(&mut sim, tx, ty);
                }
                2 => {
                    sim.round_duration = 40.0;
                    sim.mages[1].hp = 1.0;
                    sim.mages[1].max_hp_mult = 1.0 / MAGE_MAX_HP;
                    sim.mages[1].name = "Relay Target".to_string();
                    drill.target_close_only = true;
                    spawn_movement_barrier_dome(&mut sim, tx, ty);
                }
                _ => {
                    sim.round_duration = 45.0;
                    sim.mages[1].max_hp_mult = 260.0 / MAGE_MAX_HP;
                    sim.mages[1].hp = 260.0;
                    sim.mages[1].name = "Gauntlet Kiter Sensei".to_string();
                    drill.target_close_only = false;
                    drill.next_event_time = 2.6;
                }
            }
        }
        DrillKind::Sustain => {
            let (ax, ay) = find_valid_stand_pos(&sim, mirror_x(1020.0, cfg.mirror_right), false);
            let (tx, ty) = find_valid_stand_pos(&sim, mirror_x(2180.0, cfg.mirror_right), false);
            place_mage_clean(&mut sim, 0, ax, ay, !cfg.mirror_right);
            place_mage_clean(&mut sim, 1, tx, ty, cfg.mirror_right);
            sim.mages[0].mana = 120.0;
            match tier {
                1 => {
                    sim.round_duration = 12.0;
                    drill.enemy_aegis_timer = 8.0;
                    drill.next_event_time = 0.75;
                    sim.mages[1].name = "Artillery Turret".to_string();
                }
                2 => {
                    sim.round_duration = 45.0;
                    let mhp = sim.mages[0].max_hp();
                    sim.mages[0].hp = mhp * 0.45;
                    sim.mages[0].statuses.burning = 3.5;
                    if seed % 2 == 0 {
                        sim.mages[0].statuses.corroded = 3.5;
                    } else {
                        sim.mages[0].statuses.wet = 3.5;
                    }
                    sim.mages[1].name = "Attrition Sensei".to_string();
                }
                _ => {
                    sim.round_duration = 50.0;
                    // Exp 11: Replace invisible 5s immunity with visible physical 4x Shield + gauntlets
                    sim.mages[1].statuses.shield_hp = 220.0;
                    sim.mages[1].statuses.shield_timer = 5.5;
                    sim.mages[1].shield_tier = 4;
                    drill.next_event_time = 2.6;
                    sim.mages[1].name = "Gauntlet Aegis Sensei".to_string();
                }
            }
        }
        DrillKind::AbyssRescue => {
            // Place agent right near an abyss edge (symmetric L <-> R)
            let (edge_x, opp_x) = match actual_biome {
                Biome::ShatteredSkyIslands => (840.0_f32, 1320.0_f32),
                _ => (780.0_f32, 1280.0_f32),
            };
            let (ax, ay) = find_valid_stand_pos(&sim, mirror_x(edge_x, cfg.mirror_right), false);
            let (tx, ty) = find_valid_stand_pos(&sim, mirror_x(opp_x, cfg.mirror_right), false);
            place_mage_clean(&mut sim, 0, ax, ay, !cfg.mirror_right);
            place_mage_clean(&mut sim, 1, tx, ty, cfg.mirror_right);
            sim.mages[0].mana = 125.0;
            match tier {
                1 => {
                    sim.round_duration = 12.0;
                    drill.next_event_time = 0.25;
                    sim.mages[1].name = "Gust Caster".to_string();
                }
                2 => {
                    sim.round_duration = 40.0;
                    drill.next_event_time = 2.0;
                    sim.mages[1].name = "Abyss Duelist".to_string();
                }
                _ => {
                    sim.round_duration = 45.0;
                    drill.next_event_time = 1.6;
                    sim.mages[1].name = "Void Master".to_string();
                }
            }
        }
    }

    let dx = sim.mages[1].x - sim.mages[0].x;
    let dy = sim.mages[1].y - sim.mages[0].y;
    drill.prev_dist = (dx * dx + dy * dy).sqrt();
    if cfg.kind == DrillKind::Movement && sim.mages.len() >= 2 {
        let tx = sim.mages[1].x;
        let ty = sim.mages[1].y;
        let gf = compute_drill_geo_field(&sim, tx, ty);
        let init_geo = sample_drill_geo_px(&gf, sim.mages[0].x, sim.mages[0].y, drill.prev_dist);
        drill.prev_dist = init_geo;
        drill.geo_field = Some(gf);
        drill.geo_tx = tx;
        drill.geo_ty = ty;
    }
    sim.drill = Some(drill);
    sim
}

/// Spawns alternating telegraphed `ActiveBeam` or falling volcanic `Boulder` pressure toward `mages[0]`.
fn spawn_telegraphed_drill_pressure(sim: &mut SimState, phase: u8) {
    let m0x = sim.mages[0].x;
    let m0y = sim.mages[0].y;
    let m1x = sim.mages[1].x;
    let m1y = sim.mages[1].y;
    if phase % 2 == 0 {
        let dx = m0x - m1x;
        let dy = m0y - m1y;
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        if let Ok(compiled) = crate::runes::compile_spell(&[Rune::Beam, Rune::Fire]) {
            if let Some(seg) = compiled.segments.first() {
                sim.spawn_active_beam(
                    1,
                    seg,
                    &compiled.segments[1..],
                    m1x,
                    m1y,
                    dx / len,
                    dy / len,
                    1.15,
                    [1.0, 0.45, 0.2],
                    0,
                    BEAM_TELEGRAPH_TIME * 2.5,
                );
            }
        }
    } else {
        sim.boulders.push(Boulder {
            x: m0x.clamp(80.0, WORLD_W - 80.0),
            y: (m0y - 340.0).max(60.0),
            vx: (sim.mages[0].vx * 0.25).clamp(-140.0, 140.0),
            vy: 140.0,
            half_w: 24.0,
            half_h: 24.0,
            radius: 26.0,
            mass: 3.5,
            material: Material::Stone,
            angle: 0.0,
            ang_vel: 1.5,
            hp: 90.0,
            max_hp: 90.0,
            life: 4.5,
            on_ground_time: 0.0,
            owner: 1,
            is_magma: true,
            is_ice: false,
            is_hurled: true,
            portal_tp_cd: 0.0,
            tier: 2,
        });
    }
}

/// Called once per physics tick (`FIXED_DT`) inside `SimState::step_with_inputs` when `sim.drill.is_some()`.
pub fn tick_drill_state(sim: &mut SimState) {
    if sim.round_over || sim.mages.len() < 2 {
        return;
    }
    let Some(mut d) = sim.drill.take() else {
        return;
    };
    d.timer += FIXED_DT;
    d.phase_timer += FIXED_DT;
    if d.enemy_aegis_timer > 0.0 {
        d.enemy_aegis_timer = (d.enemy_aegis_timer - FIXED_DT).max(0.0);
    }

    // Track enemy-only shield absorption bonus in Sustain and T3 Hybrid Gauntlet (strictly 0.0 for self-damage!)
    if d.cfg.kind == DrillKind::Sustain || d.cfg.tier == 3 {
        let cur_abs = sim.mages[0].shield_absorbed_enemy;
        let d_abs = (cur_abs - d.prev_shield_absorbed_enemy).max(0.0);
        if d_abs > 0.0 {
            d.drill_reward_acc += d_abs * 0.015;
        }
        d.prev_shield_absorbed_enemy = cur_abs;
    }

    match d.cfg.kind {
        DrillKind::Movement => {
            if d.target_close_only && sim.mages[1].alive {
                // Keep visible 110px BarrierDome synced to mannequin so NN perceives the close-range boundary
                if let Some(z) = sim.zones.iter_mut().find(|z| z.is_barrier && z.owner == 1) {
                    z.x = sim.mages[1].x;
                    z.y = sim.mages[1].y;
                    z.life = 45.0;
                    z.barrier_hp = z.barrier_hp.max(700.0);
                } else {
                    spawn_movement_barrier_dome(sim, sim.mages[1].x, sim.mages[1].y);
                }
            }
            if sim.mages[0].alive && d.cfg.tier == 3 {
                if sim.terrain.has_abyss_below(sim.mages[0].x, sim.mages[0].y) {
                    d.was_over_abyss = true;
                } else if d.was_over_abyss && sim.mages[0].grounded && !d.rescue_bonus_awarded {
                    d.rescue_bonus_awarded = true;
                    d.drill_reward_acc += 1.5;
                }
                if sim.mages[1].alive && d.timer >= d.next_event_time {
                    spawn_telegraphed_drill_pressure(sim, d.phase);
                    d.phase = d.phase.wrapping_add(1);
                    d.next_event_time = d.timer + 4.6;
                }
            }
            if sim.mages[0].alive && sim.mages[1].alive {
                let tx = sim.mages[1].x;
                let ty = sim.mages[1].y;
                let dx = tx - sim.mages[0].x;
                let dy = ty - sim.mages[0].y;
                let cur_dist = (dx * dx + dy * dy).sqrt();
                let need_geo = d.geo_field.is_none()
                    || (tx - d.geo_tx).abs() > 64.0
                    || (ty - d.geo_ty).abs() > 64.0;
                if need_geo {
                    let gf = compute_drill_geo_field(sim, tx, ty);
                    let init_geo = sample_drill_geo_px(&gf, sim.mages[0].x, sim.mages[0].y, cur_dist);
                    d.prev_dist = init_geo;
                    d.geo_field = Some(gf);
                    d.geo_tx = tx;
                    d.geo_ty = ty;
                }
                let cur_geo = d
                    .geo_field
                    .as_deref()
                    .map(|gf| sample_drill_geo_px(gf, sim.mages[0].x, sim.mages[0].y, cur_dist))
                    .unwrap_or(cur_dist);
                // Strictly telescopic gravity-safe geodesic potential shaping (never rewards stepping out over open abyss!)
                let mut shaped = ((d.prev_dist - cur_geo) * 0.008).clamp(-0.15, 0.15);
                if shaped > 0.0 && sim.terrain.has_abyss_below(sim.mages[0].x, sim.mages[0].y) {
                    let cx = ((sim.mages[0].x / DRILL_GEO_CELL) as usize).min(DRILL_GEO_W - 1);
                    let cy = ((sim.mages[0].y / DRILL_GEO_CELL) as usize).min(DRILL_GEO_H - 1);
                    if d.geo_field.as_deref().map(|gf| gf[cy * DRILL_GEO_W + cx] == u16::MAX).unwrap_or(false) {
                        shaped = 0.0;
                    }
                }
                d.drill_reward_acc += shaped;
                d.prev_dist = cur_geo;

                // Instant contact capture (<= 55 px) for Movement T1 and T2 waypoints
                if d.target_close_only && cur_dist <= 55.0 {
                    let speed_bonus = ((12.0 - d.phase_timer).max(0.0) * 0.12).min(1.2);
                    if d.cfg.tier == 1 {
                        sim.mages[1].hp = 0.0;
                        sim.mages[1].alive = false;
                        sim.mages[0].kills += 1;
                        d.points_reached += 1;
                        d.drill_reward_acc += 4.0 + speed_bonus;
                        sim.zones.retain(|z| !(z.is_barrier && z.owner == 1));
                        sim.round_over = true;
                        sim.winner_team = Some(sim.mages[0].team);
                    } else if d.cfg.tier == 2 {
                        d.points_reached += 1;
                        d.phase += 1;
                        d.drill_reward_acc += 2.2 + speed_bonus;
                        d.phase_timer = 0.0;
                        if d.phase == 1 {
                            // 2nd distant relay waypoint (opposite side)
                            let (nx, ny) = find_valid_stand_pos(
                                sim,
                                mirror_x(760.0, d.cfg.mirror_right),
                                true,
                            );
                            place_mage_clean(sim, 1, nx, ny, !d.cfg.mirror_right);
                            sim.mages[1].hp = 1.0;
                            spawn_movement_barrier_dome(sim, nx, ny);
                        } else {
                            // 3rd waypoint: live 180 HP combat target!
                            let (nx, ny) = find_valid_stand_pos(
                                sim,
                                mirror_x(2260.0, d.cfg.mirror_right),
                                false,
                            );
                            place_mage_clean(sim, 1, nx, ny, d.cfg.mirror_right);
                            sim.mages[1].max_hp_mult = 180.0 / MAGE_MAX_HP;
                            sim.mages[1].hp = 180.0;
                            sim.mages[1].name = "Relay Fighter".to_string();
                            d.target_close_only = false;
                            sim.zones.retain(|z| !(z.is_barrier && z.owner == 1));
                        }
                        let ndx = sim.mages[1].x - sim.mages[0].x;
                        let ndy = sim.mages[1].y - sim.mages[0].y;
                        d.prev_dist = (ndx * ndx + ndy * ndy).sqrt();
                    }
                }
            } else if d.cfg.tier == 2 && d.target_close_only && sim.mages[0].alive && !sim.mages[1].alive {
                // Close-range kill (<= 110px) on T2 relay waypoint: advance relay instead of ending early!
                let speed_bonus = ((12.0 - d.phase_timer).max(0.0) * 0.12).min(1.2);
                d.points_reached += 1;
                d.phase += 1;
                d.drill_reward_acc += 2.2 + speed_bonus;
                d.phase_timer = 0.0;
                sim.round_over = false;
                sim.winner_team = None;
                if d.phase == 1 {
                    let (nx, ny) = find_valid_stand_pos(sim, mirror_x(760.0, d.cfg.mirror_right), true);
                    place_mage_clean(sim, 1, nx, ny, !d.cfg.mirror_right);
                    sim.mages[1].hp = 1.0;
                    spawn_movement_barrier_dome(sim, nx, ny);
                } else {
                    let (nx, ny) = find_valid_stand_pos(sim, mirror_x(2260.0, d.cfg.mirror_right), false);
                    place_mage_clean(sim, 1, nx, ny, d.cfg.mirror_right);
                    sim.mages[1].max_hp_mult = 180.0 / MAGE_MAX_HP;
                    sim.mages[1].hp = 180.0;
                    sim.mages[1].name = "Relay Fighter".to_string();
                    d.target_close_only = false;
                    sim.zones.retain(|z| !(z.is_barrier && z.owner == 1));
                }
                let ndx = sim.mages[1].x - sim.mages[0].x;
                let ndy = sim.mages[1].y - sim.mages[0].y;
                d.prev_dist = (ndx * ndx + ndy * ndy).sqrt();
            }
        }
        DrillKind::Sustain => {
            if d.cfg.tier == 1 && sim.mages[0].alive {
                d.drill_reward_acc += 0.004;
                if d.timer >= 8.0 {
                    // Survived the 8-second artillery barrage!
                    d.drill_reward_acc += 3.5;
                    sim.round_over = true;
                    sim.winner_team = Some(sim.mages[0].team);
                } else if d.timer >= d.next_event_time {
                    // Launch telegraphed Beam or falling Meteor/Boulder toward agent
                    spawn_telegraphed_drill_pressure(sim, d.phase);
                    d.phase = d.phase.wrapping_add(1);
                    d.next_event_time = d.timer + 1.35;
                }
            } else if d.cfg.tier == 3 && sim.mages[0].alive && sim.mages[1].alive && d.timer >= d.next_event_time {
                spawn_telegraphed_drill_pressure(sim, d.phase);
                d.phase = d.phase.wrapping_add(1);
                d.next_event_time = d.timer + 4.6;
            }
        }
        DrillKind::AbyssRescue => {
            if sim.mages[0].alive {
                let over_abyss = sim.terrain.has_abyss_below(sim.mages[0].x, sim.mages[0].y);
                if over_abyss {
                    d.was_over_abyss = true;
                } else if d.was_over_abyss && sim.mages[0].grounded && !d.rescue_bonus_awarded {
                    d.rescue_bonus_awarded = true;
                    d.drill_reward_acc += 2.0;
                }

                // Trigger outward knockback push toward nearest abyss
                if d.timer >= d.next_event_time {
                    // Determine outward push direction (toward the nearer abyss side)
                    let left_abyss = sim.terrain.has_abyss_below(sim.mages[0].x - 160.0, sim.mages[0].y);
                    let right_abyss = sim.terrain.has_abyss_below(sim.mages[0].x + 160.0, sim.mages[0].y);
                    let push_dir = if left_abyss && !right_abyss {
                        -1.0_f32
                    } else if right_abyss && !left_abyss {
                        1.0_f32
                    } else if d.cfg.mirror_right {
                        1.0_f32
                    } else {
                        -1.0_f32
                    };
                    if d.cfg.tier == 1 && !d.initial_push_done {
                        d.initial_push_done = true;
                        sim.mages[0].vx += push_dir * 460.0;
                        sim.mages[0].vy -= 170.0;
                        sim.mages[0].grounded = false;
                        sim.mages[0].last_enemy_hit_time = sim.time;
                        sim.mages[0].last_enemy_hit_by = 1;
                        d.next_event_time = 999.0;
                    } else if d.cfg.tier >= 2 {
                        let str_x = if d.cfg.tier == 2 { 380.0 } else { 440.0 };
                        sim.mages[0].vx += push_dir * str_x;
                        sim.mages[0].vy -= 140.0;
                        sim.mages[0].grounded = false;
                        sim.mages[0].last_enemy_hit_time = sim.time;
                        sim.mages[0].last_enemy_hit_by = 1;
                        d.next_event_time = d.timer + if d.cfg.tier == 2 { 5.5 } else { 4.2 };
                    }
                }

                // Tier 1 win condition: survive 10 seconds without falling into abyss
                if d.cfg.tier == 1 && d.timer >= 10.0 {
                    d.drill_reward_acc += 2.5;
                    sim.round_over = true;
                    sim.winner_team = Some(sim.mages[0].team);
                }
            }
        }
    }

    sim.drill = Some(d);
}

/// Computes the opponent's action (`mage_id = 1`) for an active drill.
/// Returns `None` if standard Sensei should act (e.g. Sustain T2/T3, Abyss T2/T3, Movement T2 Phase 2).
pub fn drill_opponent_action(sim: &SimState, mage_id: usize) -> Option<SingleHandAction> {
    let d = sim.drill.as_ref()?;
    if mage_id != 1 || sim.mages.len() < 2 || !sim.mages[1].alive {
        return None;
    }
    let m0 = &sim.mages[0];
    let m1 = &sim.mages[1];
    let dx = m0.x - m1.x;
    let dy = m0.y - m1.y;
    let dist = (dx * dx + dy * dy).sqrt().max(1.0);
    let aim_dx = (dx / dist).clamp(-1.0, 1.0);
    let aim_dy = (dy / dist).clamp(-1.0, 1.0);

    match d.cfg.kind {
        DrillKind::Movement => {
            if d.target_close_only {
                // Stationary target dummy (T1 & T2 phases 0..1)
                return Some(SingleHandAction {
                    aim_dx,
                    aim_dy,
                    move_dir: 1,
                    jump: 0,
                    rune_act: 0,
                    is_live_rune_act: true,
                });
            }
            if d.cfg.tier == 3 {
                // Tier 3 Smart Kiter-Runner: flees away across platforms/gaps, keeps dist > 340 px,
                // occasionally weaves Briar/Architect obstacles
                let want_dir: u8 = if dist < 440.0 {
                    let away_right = dx < 0.0;
                    let edge_l = m1.x < 240.0 || sim.terrain.has_abyss_below(m1.x - 64.0, m1.y);
                    let edge_r = m1.x > WORLD_W - 240.0 || sim.terrain.has_abyss_below(m1.x + 64.0, m1.y);
                    if away_right && !edge_r {
                        2
                    } else if !away_right && !edge_l {
                        0
                    } else if !edge_r {
                        2
                    } else {
                        0
                    }
                } else {
                    1
                };
                let step_x = if want_dir == 2 { 44.0 } else if want_dir == 0 { -44.0 } else { 0.0 };
                let wall_ahead = step_x != 0.0 && sim.terrain.is_solid_world(m1.x + step_x, m1.y);
                let gap_ahead = step_x != 0.0 && sim.terrain.has_abyss_below(m1.x + step_x * 1.4, m1.y);
                let jump = u8::from(wall_ahead || gap_ahead || (dist < 240.0 && m1.grounded));

                // Periodically place Briar or Architect obstacle between self and pursuer
                let rune_act = if dist < 360.0 && m1.mana >= 30.0 {
                    if m1.rune_buf.runes.is_empty() {
                        3 + Rune::SelfCast as usize as u8
                    } else if m1.rune_buf.runes.len() == 1 {
                        if sim.tick % 2 == 0 && m1.statuses.briar_cd <= 0.0 {
                            3 + Rune::Briar as usize as u8
                        } else if m1.statuses.architect_cd <= 0.0 {
                            3 + Rune::Architect as usize as u8
                        } else {
                            3 + Rune::ForcePush as usize as u8
                        }
                    } else {
                        1 // CAST
                    }
                } else {
                    0
                };
                return Some(SingleHandAction {
                    aim_dx,
                    aim_dy,
                    move_dir: want_dir,
                    jump,
                    rune_act,
                    is_live_rune_act: true,
                });
            }
            None // T2 Phase 2 uses gentle Sensei
        }
        DrillKind::Sustain => {
            if d.cfg.tier == 1 {
                // Stationary artillery turret (barrage projectiles spawned in tick_drill_state)
                return Some(SingleHandAction {
                    aim_dx,
                    aim_dy,
                    move_dir: 1,
                    jump: 0,
                    rune_act: 0,
                    is_live_rune_act: true,
                });
            }
            None // T2 uses T3-T5 Sensei, T3 uses T8-T10 Sensei
        }
        DrillKind::AbyssRescue => {
            if d.cfg.tier == 1 {
                // Stationary gust caster in T1
                return Some(SingleHandAction {
                    aim_dx,
                    aim_dy,
                    move_dir: 1,
                    jump: 0,
                    rune_act: 0,
                    is_live_rune_act: true,
                });
            }
            None // T2-T3 use Sensei duelist
        }
    }
}

/// Teacher policy for BC demonstrations (`--bc-steps`) during drill episodes:
/// demonstrates clean `Self -> Warp` abyss rescue, `Shield`/`Heal`/`Cleanse` sustain,
/// and cross-biome pursuit. Returns `None` when standard Sensei T8-T10 should take over.
pub fn drill_bc_teacher_action(sim: &SimState, mage_id: usize) -> Option<SingleHandAction> {
    let d = sim.drill.as_ref()?;
    let me = sim.mages.get(mage_id)?;
    if !me.alive {
        return None;
    }

    match d.cfg.kind {
        DrillKind::AbyssRescue => {
            let over_abyss = sim.terrain.has_abyss_below(me.x, me.y);
            let near_abyss_l = sim.terrain.has_abyss_below(me.x - 72.0, me.y);
            let near_abyss_r = sim.terrain.has_abyss_below(me.x + 72.0, me.y);
            if over_abyss || near_abyss_l || near_abyss_r {
                // Aim back toward arena center & slightly upward for Self -> Warp rescue!
                let to_center_x = WORLD_W * 0.5 - me.x;
                let dir_x = if to_center_x >= 0.0 { 0.85_f32 } else { -0.85_f32 };
                let dir_y = -0.52_f32;
                let move_dir = if to_center_x >= 0.0 { 2u8 } else { 0u8 };
                let jump = u8::from(!me.grounded && me.jumps_left > 0 && me.vy > 40.0);
                let warp_cd = me.rune_cooldowns[Rune::Warp as usize];
                let rune_act = if warp_cd <= 0.0 && me.mana >= 20.0 {
                    if me.rune_buf.runes.is_empty() {
                        3 + Rune::SelfCast as u8
                    } else if me.rune_buf.runes.len() == 1 && me.rune_buf.runes[0] == Rune::SelfCast {
                        3 + Rune::Warp as u8
                    } else if me.rune_buf.runes.contains(&Rune::Warp) {
                        1 // CAST Self -> Warp!
                    } else {
                        2 // CLEAR to weave rescue cleanly
                    }
                } else {
                    0
                };
                return Some(SingleHandAction {
                    aim_dx: dir_x,
                    aim_dy: dir_y,
                    move_dir,
                    jump,
                    rune_act,
                    is_live_rune_act: true,
                });
            }
            None
        }
        DrillKind::Sustain => {
            // Demonstrate Cleanse when debuffed, Heal when HP < 72%, Shield when barrage active
            let needs_cleanse = me.statuses.has_any_debuff() && me.statuses.cleanse_cd <= 0.0 && me.mana >= 18.0;
            let needs_heal = me.hp < me.max_hp() * 0.72 && me.heal_cd <= 0.0 && me.mana >= 24.0;
            let incoming_threat = !sim.active_beams.is_empty()
                || sim.boulders.iter().any(|b| b.owner != mage_id)
                || d.enemy_aegis_timer > 0.0;
            let needs_shield = incoming_threat
                && me.statuses.shield_hp <= 10.0
                && me.statuses.shield_cd <= 0.0
                && me.mana >= 22.0;

            let desired_rune = if needs_cleanse {
                Some(Rune::Cleanse)
            } else if needs_shield {
                Some(Rune::Shield)
            } else if needs_heal {
                Some(Rune::Heal)
            } else {
                None
            };
            if let Some(r) = desired_rune {
                let rune_act = if me.rune_buf.runes.is_empty() {
                    3 + Rune::SelfCast as u8
                } else if me.rune_buf.runes[0] == Rune::SelfCast && !me.rune_buf.runes.contains(&r) {
                    3 + r as u8
                } else if me.rune_buf.runes.contains(&r) {
                    1 // CAST
                } else {
                    2 // CLEAR
                };
                let dodge_dir = if (sim.tick / 30) % 2 == 0 { 2 } else { 0 };
                return Some(SingleHandAction {
                    aim_dx: if me.x < WORLD_W * 0.5 { 0.8 } else { -0.8 },
                    aim_dy: 0.0,
                    move_dir: dodge_dir,
                    jump: u8::from(sim.tick % 45 == 0),
                    rune_act,
                    is_live_rune_act: true,
                });
            }
            None
        }
        DrillKind::Movement => {
            let opp = sim.mages.get(1 - mage_id)?;
            let dx = opp.x - me.x;
            let dy = opp.y - me.y;
            let dist = (dx * dx + dy * dy).sqrt().max(1.0);
            if d.target_close_only || dist > 260.0 {
                let move_dir = if dx > 20.0 { 2 } else if dx < -20.0 { 0 } else { 1 };
                let step_x = if move_dir == 2 { 44.0 } else if move_dir == 0 { -44.0 } else { 0.0 };
                let wall_ahead = step_x != 0.0 && sim.terrain.is_solid_world(me.x + step_x, me.y);
                let gap_ahead = step_x != 0.0 && sim.terrain.has_abyss_below(me.x + step_x * 1.4, me.y);
                let jump = u8::from(wall_ahead || gap_ahead || dy < -80.0);
                // Use Self -> Warp to close large gaps (> 300px)
                let warp_cd = me.rune_cooldowns[Rune::Warp as usize];
                let rune_act = if dist > 300.0 && warp_cd <= 0.0 && me.mana >= 24.0 {
                    if me.rune_buf.runes.is_empty() {
                        3 + Rune::SelfCast as u8
                    } else if me.rune_buf.runes.len() == 1 && me.rune_buf.runes[0] == Rune::SelfCast {
                        3 + Rune::Warp as u8
                    } else if me.rune_buf.runes.contains(&Rune::Warp) {
                        1
                    } else {
                        2
                    }
                } else {
                    0
                };
                return Some(SingleHandAction {
                    aim_dx: (dx / dist).clamp(-1.0, 1.0),
                    aim_dy: ((dy - 40.0) / dist).clamp(-1.0, 1.0),
                    move_dir,
                    jump,
                    rune_act,
                    is_live_rune_act: true,
                });
            }
            None
        }
    }
}

/// Helper to convert a `SingleHandAction` into `MageInput` for GUI drill opponent control.
#[inline]
pub fn drill_opponent_input(sim: &SimState, mage_id: usize) -> Option<MageInput> {
    let act = drill_opponent_action(sim, mage_id)?;
    let m = sim.mages.get(mage_id)?;
    Some(act.to_mage_input(m.x, m.y))
}
