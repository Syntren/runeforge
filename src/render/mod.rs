pub mod audio;
use crate::rl::{
    build_spatial_observation_into, compute_live_action_mask, find_best_checkpoint_in_dir,
    load_playable_snapshot, resolve_model_path, scan_checkpoints_dir, sensei_action, sensei_action_tier,
    CheckpointKind, FighterController, LeagueManager, LiveTournament, SpatialObservation,
    GRU_DIM_V2, LEAGUE_SIZE,
};
use crate::runes::{Rune, RuneCategory};

/// Shifts an entity's RGB color across Resonance Tiers 1..=4 (GUI-only, 0% headless overhead).
#[inline]
fn resonance_shift_color(base: [f32; 3], primary: Option<Rune>, tier: u8) -> [f32; 3] {
    if tier <= 1 {
        return base;
    }
    match (primary, tier) {
        (Some(Rune::Fire), 2) => [1.0, 0.56, 0.14],
        (Some(Rune::Fire), 3) => [0.28, 0.76, 1.0],
        (Some(Rune::Fire), _) => [0.92, 0.96, 1.0],
        (Some(Rune::Ice | Rune::FrostSpike), 3) => [0.68, 0.95, 1.0],
        (Some(Rune::Ice | Rune::FrostSpike), 4..) => [0.88, 0.99, 1.0],
        (Some(Rune::Lightning), 3) => [0.78, 0.54, 1.0],
        (Some(Rune::Lightning), 4..) => [1.0, 0.42, 0.62],
        (Some(Rune::Water), 3..) => [0.18, 0.58, 1.0],
        (Some(Rune::Acid), 3..) => [0.58, 1.0, 0.34],
        (Some(Rune::Warp | Rune::Portal | Rune::AstralEcho), 3) => [0.46, 0.96, 0.84],
        (Some(Rune::Warp | Rune::Portal | Rune::AstralEcho), 4..) => [1.0, 0.84, 0.42],
        (Some(Rune::Golem), 3..) => [0.98, 0.82, 0.42],
        (_, 2) => [(base[0] * 1.12).min(1.0), (base[1] * 1.12).min(1.0), (base[2] * 1.15).min(1.0)],
        (_, 3) => [(base[0] * 0.72 + 0.28).min(1.0), (base[1] * 0.62 + 0.18).min(1.0), (base[2] * 0.75 + 0.35).min(1.0)],
        _ => [(base[0] * 0.55 + 0.45).min(1.0), (base[1] * 0.52 + 0.40).min(1.0), (base[2] * 0.45 + 0.25).min(1.0)],
    }
}

#[inline]
fn resonance_ring_color(tier: u8) -> [f32; 3] {
    match tier {
        2 => [0.32, 0.74, 1.0],   // Sapphire
        3 => [0.78, 0.42, 1.0],   // Amethyst
        4.. => [1.0, 0.84, 0.32], // Ascended Gold
        _ => [0.8, 0.8, 0.9],
    }
}

fn rune_glyph_id(r: Rune) -> u32 {
    match r {
        Rune::Fire => 0,
        Rune::Water => 1,
        Rune::Ice => 2,
        Rune::Lightning => 3,
        Rune::Earth | Rune::Shatter => 4,
        Rune::Wind | Rune::ForcePush => 5,
        Rune::GravityWell => 6,
        Rune::Acid | Rune::ManaDrain => 7,
        Rune::Warp | Rune::Swap => 8,
        Rune::Gather | Rune::Hurl | Rune::Transmute | Rune::Redirect => 9,
        Rune::Shield | Rune::Reflect => 10,
        Rune::Heal | Rune::Siphon | Rune::Cleanse | Rune::ManaFont => 11,
        Rune::Meteor => 15,
        Rune::Tether => 16,
        Rune::Nova => 17,
        Rune::Boomerang => 18,
        Rune::Prism => 19,
        Rune::Sticky => 20,
        Rune::Proximity => 21,
        Rune::Phase => 22,
        Rune::Cluster => 23,
        Rune::Sacrifice => 24,
        Rune::OnShieldBreak => 25,
        Rune::Oil => 26,
        Rune::Smoke => 27,
        Rune::Magnet => 28,
        Rune::Quake => 29,
        Rune::FrostSpike => 30,
        Rune::Dispel => 31,
        Rune::Stasis => 32,
        Rune::Jinx => 33,
        Rune::Decoy => 34,
        Rune::Anchor => 35,
        Rune::Levitator => 36,
        Rune::Pulverize => 37,
        Rune::Multiply => 38,
        Rune::Obelisk => 39,
        Rune::AstralEcho => 40,
        Rune::BlackHole => 41,
        Rune::Maelstrom => 42,
        Rune::WorldSlash => 43,
        Rune::Portal => 44,
        Rune::Rewind => 45,
        Rune::Mimic => 46,
        Rune::SpiritWalk => 47,
        Rune::Domain => 48,
        Rune::Devour => 49,
        Rune::ChronoHaste => 50,
        Rune::Golem => 51,
        Rune::Architect => 52,
        Rune::Solidify => 53,
        Rune::Briar => 54,
        Rune::SoulLink => 55,
        Rune::NullField => 56,
        Rune::Catalyst => 57,
        _ => match r.category() {
            RuneCategory::Delivery => 12,
            RuneCategory::Trigger => 13,
            _ => 14,
        },
    }
}
use crate::sim::{
    ArenaMode, Biome, MageInput, Material, ParticleKind, ProjectileKind, SimState, TerrainGrid,
    TimeOfDay, VisualEvent, Weather, GRID_H, GRID_W, MAGE_MAX_MANA, WORLD_H, WORLD_W,
};
use crate::ui::{draw_ui, ComboRecord, SimSpeed, UiState, UiTab};
use bytemuck::{Pod, Zeroable};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const MAX_LIGHTS: usize = 48;
const ACTIVE_LIGHT_CAP: usize = 32;
const MAX_TERRAIN_DECALS: usize = 128;
const MAX_COMBAT_NUMBERS: usize = 48;
const AMBIENT_PARTICLE_COUNT: usize = 96;

#[derive(Clone, Copy)]
struct TerrainDecal {
    x: f32,
    y: f32,
    radius: f32,
    kind: u8, // 0=Scorch, 1=Frost, 2=Acid, 3=ArcaneBurn
    life: f32,
    max_life: f32,
}

#[derive(Clone, Copy, Default)]
struct DotBucket {
    dmg: f32,
    timer: f32,
    x: f32,
    y: f32,
}

#[derive(Clone, Copy)]
struct AmbientParticle {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    size: f32,
    phase: f32,
}

struct RenderVfxState {
    terrain_decals: std::collections::VecDeque<TerrainDecal>,
    dot_buckets: [DotBucket; 4],
    ambient_particles: Vec<AmbientParticle>,
    ambient_biome: Option<Biome>,
    cast_recoil: [f32; 4],
    weave_pop: [(f32, usize); 4], // (remaining_timer 0.14s..0, slot_count_at_weave)
    num_spread_seq: u32,
    last_sim_tick: u64,
}

impl RenderVfxState {
    fn new() -> Self {
        Self {
            terrain_decals: std::collections::VecDeque::with_capacity(MAX_TERRAIN_DECALS),
            dot_buckets: [DotBucket::default(); 4],
            ambient_particles: Vec::with_capacity(AMBIENT_PARTICLE_COUNT),
            ambient_biome: None,
            cast_recoil: [0.0; 4],
            weave_pop: [(0.0, 0); 4],
            num_spread_seq: 0,
            last_sim_tick: 0,
        }
    }

    fn reset_round(&mut self, combat_numbers: &mut Vec<crate::ui::FloatingNumber>) {
        self.terrain_decals.clear();
        self.dot_buckets = [DotBucket::default(); 4];
        self.cast_recoil = [0.0; 4];
        self.weave_pop = [(0.0, 0); 4];
        combat_numbers.clear();
    }

    fn push_decal(&mut self, x: f32, y: f32, radius: f32, kind: u8) {
        if self.terrain_decals.len() >= MAX_TERRAIN_DECALS {
            self.terrain_decals.pop_front();
        }
        let h = ((x * 13.7 + y * 7.3).sin().abs() * 6.0).clamp(0.0, 6.0);
        let max_life = 16.0 + h; // 16..22s smooth fade
        self.terrain_decals.push_back(TerrainDecal {
            x,
            y,
            radius,
            kind,
            life: max_life,
            max_life,
        });
    }

    fn spawn_floating_number(
        &mut self,
        combat_numbers: &mut Vec<crate::ui::FloatingNumber>,
        x: f32,
        y: f32,
        amount: f32,
        kind: u8,
        big: bool,
    ) {
        if combat_numbers.len() >= MAX_COMBAT_NUMBERS {
            combat_numbers.remove(0);
        }
        self.num_spread_seq = self.num_spread_seq.wrapping_add(1);
        const SPREAD: [f32; 7] = [-16.0, 14.0, -7.0, 20.0, -20.0, 8.0, 0.0];
        let sx = SPREAD[(self.num_spread_seq as usize) % SPREAD.len()];
        let (text, color, scale) = match kind {
            1 => (
                format!("+{:.0}", amount.round().max(1.0)),
                [0.24, 0.98, 0.56],
                if big { 1.24 } else { 1.05 },
            ),
            2 => (
                format!("[{:.0}]", amount.round().max(1.0)),
                [0.36, 0.86, 1.0],
                0.96,
            ),
            _ => {
                if big {
                    (
                        format!("-{:.0}!", amount.round().max(1.0)),
                        [1.0, 0.80, 0.24],
                        1.38,
                    )
                } else {
                    (
                        format!("-{:.0}", amount.round().max(1.0)),
                        [1.0, 0.90, 0.72],
                        1.02,
                    )
                }
            }
        };
        combat_numbers.push(crate::ui::FloatingNumber {
            x: x + sx * 0.55,
            y,
            vx: sx * 0.95,
            vy: -42.0 - if big { 12.0 } else { 0.0 },
            text,
            color,
            scale,
            life: 0.85,
            max_life: 0.85,
        });
    }

    fn record_combat_number(
        &mut self,
        combat_numbers: &mut Vec<crate::ui::FloatingNumber>,
        mage_id: usize,
        x: f32,
        y: f32,
        amount: f32,
        kind: u8,
        big: bool,
    ) {
        if kind == 0 && !big && amount < 4.0 && mage_id < 4 {
            let b = &mut self.dot_buckets[mage_id];
            if b.dmg <= 0.0 {
                b.timer = 0.20;
            }
            b.dmg += amount;
            b.x = x;
            b.y = y;
            return;
        }
        self.spawn_floating_number(combat_numbers, x, y, amount, kind, big);
    }

    fn ensure_ambient(&mut self, biome: Biome) {
        if self.ambient_biome == Some(biome) && self.ambient_particles.len() == AMBIENT_PARTICLE_COUNT {
            return;
        }
        self.ambient_biome = Some(biome);
        self.ambient_particles.clear();
        for i in 0..AMBIENT_PARTICLE_COUNT {
            let fi = i as f32;
            let hx = ((fi * 127.1 + 31.7).sin() * 43758.545).fract().abs();
            let hy = ((fi * 269.5 + 17.3).sin() * 43758.545).fract().abs();
            let hs = ((fi * 71.3 + 9.1).sin() * 43758.545).fract().abs();
            let (vx, vy, size) = match biome {
                Biome::ObsidianMagmaRift => (hx * 18.0 - 9.0, -28.0 - hs * 38.0, 4.5 + hs * 4.0),
                Biome::FrozenGlacierCitadel => (10.0 + hx * 18.0, 22.0 + hs * 26.0, 4.5 + hs * 3.5),
                Biome::ShatteredSkyIslands => (78.0 + hs * 64.0, (hx - 0.5) * 14.0, 14.0 + hs * 14.0),
                Biome::SunkenFloodedTemple => (hx * 10.0 - 5.0, 28.0 + hs * 34.0, 4.0 + hs * 3.5),
                Biome::ObsidianPrismSanctum | Biome::AlchemicalVault => (
                    (hx - 0.5) * 16.0,
                    -8.0 - hs * 14.0,
                    5.0 + hs * 3.5,
                ),
                Biome::GrandMageSpire => ((hx - 0.5) * 20.0, -6.0 - hs * 12.0, 5.5 + hs * 3.5),
            };
            self.ambient_particles.push(AmbientParticle {
                x: hx * WORLD_W,
                y: hy * WORLD_H,
                vx,
                vy,
                size,
                phase: fi * 0.73,
            });
        }
    }

    fn tick(
        &mut self,
        dt: f32,
        sim: &SimState,
        combat_numbers: &mut Vec<crate::ui::FloatingNumber>,
    ) {
        if sim.tick < self.last_sim_tick || (sim.tick <= 1 && self.last_sim_tick > 1) {
            self.reset_round(combat_numbers);
        }
        self.last_sim_tick = sim.tick;

        self.terrain_decals.retain_mut(|d| {
            d.life -= dt;
            d.life > 0.0
        });
        for r in &mut self.cast_recoil {
            *r = (*r - dt * 4.5).max(0.0);
        }
        for wp in &mut self.weave_pop {
            wp.0 = (wp.0 - dt).max(0.0);
        }
        for i in 0..4 {
            if self.dot_buckets[i].dmg > 0.0 {
                self.dot_buckets[i].timer -= dt;
                if self.dot_buckets[i].timer <= 0.0 {
                    let b = self.dot_buckets[i];
                    self.dot_buckets[i] = DotBucket::default();
                    if b.dmg >= 1.0 {
                        self.spawn_floating_number(combat_numbers, b.x, b.y, b.dmg, 0, false);
                    }
                }
            }
        }
        combat_numbers.retain_mut(|n| {
            n.life -= dt;
            n.x += n.vx * dt;
            n.y += n.vy * dt;
            n.vx *= (1.0 - dt * 2.5).max(0.0);
            n.vy *= (1.0 - dt * 1.1).max(0.0);
            n.life > 0.0
        });
        self.ensure_ambient(sim.biome);
        for p in &mut self.ambient_particles {
            p.x += p.vx * dt + (sim.time * 1.3 + p.phase).sin() * 6.0 * dt;
            p.y += p.vy * dt;
            if p.x < -20.0 {
                p.x += WORLD_W + 40.0;
            } else if p.x > WORLD_W + 20.0 {
                p.x -= WORLD_W + 40.0;
            }
            if p.y < -20.0 {
                p.y += WORLD_H + 40.0;
            } else if p.y > WORLD_H + 20.0 {
                p.y -= WORLD_H + 40.0;
            }
        }
    }
}
const MAX_INSTANCES: usize = 16_384;
const MAX_FLUID_SPLATS: usize = crate::sim::MAX_PARTICLES;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FluidSplatGpu {
    pos: [f32; 2],
    radius: f32,
    kind: u32,
    speed: f32,
    weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LightGpu {
    pos_rad: [f32; 4],
    color_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    cam_pos: [f32; 2],
    cam_size: [f32; 2],
    world_size: [f32; 2],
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
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceGpu {
    pos: [f32; 2],
    size: [f32; 2],
    color_a: [f32; 4],
    color_b: [f32; 4],
    rot: f32,
    kind: u32,
    aux: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BloomUniform {
    texel_size: [f32; 2],
    threshold: f32,
    offset: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeUniform {
    wells: [[f32; 4]; 8],
    well_count: u32,
    bloom_intensity: f32,
    time: f32,
    _pad: f32,
}

pub struct Camera2D {
    pub x: f32,
    pub y: f32,
    pub zoom: f32,
    pub vx: f32,
    pub vy: f32,
    pub vzoom: f32,
    pub dragging: bool,
    pub last_cursor: [f32; 2],
    pub shake: f32,
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            x: WORLD_W * 0.5,
            y: WORLD_H * 0.5,
            zoom: 1.05,
            vx: 0.0,
            vy: 0.0,
            vzoom: 0.0,
            dragging: false,
            last_cursor: [0.0, 0.0],
            shake: 0.0,
        }
    }
}

impl Camera2D {
    pub fn view_size(&self, aspect: f32) -> [f32; 2] {
        let aspect = aspect.max(0.25);
        let max_view_h = WORLD_H;
        let max_view_w = (max_view_h * aspect).min(WORLD_W);
        let view_w = (max_view_w / self.zoom.clamp(1.0, 3.0)).clamp(520.0, WORLD_W);
        let view_h = (view_w / aspect).min(WORLD_H);
        [view_w, view_h]
    }

    pub fn clamp_to_world(&mut self, aspect: f32) {
        let [vw, vh] = self.view_size(aspect);
        let hw = (vw * 0.5).min(WORLD_W * 0.5);
        let hh = (vh * 0.5).min(WORLD_H * 0.5);
        self.x = self.x.clamp(hw, (WORLD_W - hw).max(hw));
        self.y = self.y.clamp(hh, (WORLD_H - hh).max(hh));
    }

    pub fn update_auto(
        &mut self,
        sim: &SimState,
        aspect: f32,
        dt: f32,
        p1_mode: bool,
        cursor_world: [f32; 2],
    ) {
        let dt_c = dt.clamp(0.001, 0.05);
        let mut min_x = WORLD_W;
        let mut max_x = 0.0_f32;
        let mut min_y = WORLD_H;
        let mut max_y = 0.0_f32;
        let mut alive_count = 0usize;
        let mut max_weave_len = 0usize;
        let mut max_speed = 0.0_f32;
        let mut alive_pos: Vec<[f32; 2]> = Vec::with_capacity(4);
        for m in &sim.mages {
            if m.alive {
                let mx = m.x.clamp(0.0, WORLD_W);
                let my = m.y.clamp(0.0, WORLD_H);
                min_x = min_x.min(mx);
                max_x = max_x.max(mx);
                min_y = min_y.min(my);
                max_y = max_y.max(my);
                alive_count += 1;
                max_weave_len = max_weave_len.max(m.rune_buf.runes.len());
                max_speed = max_speed.max((m.vx * m.vx + m.vy * m.vy).sqrt());
                alive_pos.push([mx, my]);
            }
        }
        if alive_count == 0 {
            return;
        }

        let (mut target_x, mut target_y, mut target_zoom);
        if p1_mode && sim.mages.first().map(|m| m.alive).unwrap_or(false) {
            let p1 = &sim.mages[0];
            // Softly frame between Player 1 and nearest enemy (with slight cursor lead)
            let mut nearest = [cursor_world[0], cursor_world[1]];
            let mut best_d2 = f32::MAX;
            for m in sim.mages.iter().skip(1) {
                if m.alive {
                    let d2 = (m.x - p1.x).powi(2) + (m.y - p1.y).powi(2);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        nearest = [m.x, m.y];
                    }
                }
            }
            let lead_x = nearest[0] * 0.65 + cursor_world[0] * 0.35;
            let lead_y = nearest[1] * 0.65 + cursor_world[1] * 0.35;
            target_x = p1.x * 0.62 + lead_x * 0.38;
            target_y = p1.y * 0.62 + lead_y * 0.38;
            let span = ((p1.x - lead_x).abs() + 860.0).max(((p1.y - lead_y).abs() + 520.0) * aspect);
            target_zoom = (WORLD_W / span).clamp(1.05, 1.95);
        } else {
            target_x = (min_x + max_x) * 0.5;
            target_y = (min_y + max_y) * 0.5;
            let span = (max_x - min_x + 760.0).max((max_y - min_y + 460.0) * aspect);
            target_zoom = (WORLD_W / span).clamp(1.0, 2.25);

            // Auto-Director close-duel zoom-in (< 380 px between 2 living mages)
            if alive_count == 2 {
                let d = ((alive_pos[0][0] - alive_pos[1][0]).powi(2)
                    + (alive_pos[0][1] - alive_pos[1][1]).powi(2))
                .sqrt();
                if d < 380.0 {
                    let close_t = (1.0 - d / 380.0).clamp(0.0, 1.0);
                    target_zoom = (target_zoom + 0.28 * close_t).min(2.35);
                }
            }
            // High-tier 10..16 rune weave drama zoom-in
            if max_weave_len >= 10 {
                target_zoom = (target_zoom + 0.16).min(2.35);
            }
            // Central Arcane Crystal pull & slight focus
            if let Some(ref c) = sim.arcane_crystal {
                if c.active {
                    target_x = target_x * 0.82 + c.x * 0.18;
                    target_y = target_y * 0.82 + c.y * 0.18;
                    target_zoom = (target_zoom + 0.08).min(2.25);
                }
            }
            // Smooth zoom-out during rapid leaps, knockbacks, or terrain collapses
            if max_speed > 560.0 || !sim.boulders.is_empty() {
                target_zoom = (target_zoom - 0.16).max(1.0);
            }
            // Guarantee all alive mages stay inside the camera frame within [0..WORLD_W, 0..WORLD_H]
            let max_view_h = WORLD_H;
            let max_view_w = (max_view_h * aspect.max(0.25)).min(WORLD_W);
            let fit_w = (max_x - min_x + 340.0).max(520.0);
            let fit_h = (max_y - min_y + 260.0).max(320.0);
            let max_fit_zoom = (max_view_w / fit_w).min(max_view_h / fit_h).clamp(1.0, 2.35);
            target_zoom = target_zoom.min(max_fit_zoom);
            let view_w = (max_view_w / target_zoom).clamp(520.0, WORLD_W);
            let view_h = (view_w / aspect.max(0.25)).min(WORLD_H);
            let hw = (view_w * 0.5).min(WORLD_W * 0.5);
            let hh = (view_h * 0.5).min(WORLD_H * 0.5);
            let min_cx = (max_x - hw + 90.0).max(hw);
            let max_cx = (min_x + hw - 90.0).min(WORLD_W - hw);
            if min_cx <= max_cx {
                target_x = target_x.clamp(min_cx, max_cx);
            } else {
                target_x = ((min_x + max_x) * 0.5).clamp(hw, (WORLD_W - hw).max(hw));
            }
            let min_cy = (max_y - hh + 80.0).max(hh);
            let max_cy = (min_y + hh - 80.0).min(WORLD_H - hh);
            if min_cy <= max_cy {
                target_y = target_y.clamp(min_cy, max_cy);
            } else {
                target_y = ((min_y + max_y) * 0.5).clamp(hh, (WORLD_H - hh).max(hh));
            }
        }

        // Critically-damped spring integration (smooth, zero jitter!)
        let k_pos = 28.0_f32;
        let c_pos = 10.6_f32;
        let ax = (target_x - self.x) * k_pos - self.vx * c_pos;
        let ay = (target_y - self.y) * k_pos - self.vy * c_pos;
        self.vx += ax * dt_c;
        self.vy += ay * dt_c;
        self.x += self.vx * dt_c;
        self.y += self.vy * dt_c;

        let k_z = 22.0_f32;
        let c_z = 9.4_f32;
        let az = (target_zoom - self.zoom) * k_z - self.vzoom * c_z;
        self.vzoom += az * dt_c;
        self.zoom = (self.zoom + self.vzoom * dt_c).clamp(1.0, 2.45);
        self.clamp_to_world(aspect);
    }
}

struct PostTargets {
    bg_scene_view: wgpu::TextureView,
    fluid_a_view: wgpu::TextureView,
    fluid_b_view: wgpu::TextureView,
    scene_view: wgpu::TextureView,
    bloom_a_view: wgpu::TextureView,
    bloom_b_view: wgpu::TextureView,
    fluid_resolve_bg: wgpu::BindGroup,
    bloom_down_bg: wgpu::BindGroup,
    bloom_up_bg: wgpu::BindGroup,
    composite_bg: wgpu::BindGroup,
}

struct GpuState {
    egui_winit: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    egui_ctx: egui::Context,
    targets: PostTargets,
    arena_pipeline: wgpu::RenderPipeline,
    effects_pipeline: wgpu::RenderPipeline,
    fluid_splat_pipeline: wgpu::RenderPipeline,
    fluid_resolve_pipeline: wgpu::RenderPipeline,
    bloom_down_pipeline: wgpu::RenderPipeline,
    bloom_up_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    camera_buf: wgpu::Buffer,
    lights_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    fluid_splat_buf: wgpu::Buffer,
    bloom_down_buf: wgpu::Buffer,
    bloom_up_buf: wgpu::Buffer,
    composite_buf: wgpu::Buffer,
    terrain_tex: wgpu::Texture,
    terrain_view: wgpu::TextureView,
    arena_bind_group: wgpu::BindGroup,
    effects_bind_group: wgpu::BindGroup,
    fluid_splat_bg: wgpu::BindGroup,
    fluid_resolve_bgl: wgpu::BindGroupLayout,
    bloom_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,
    lin_sampler: wgpu::Sampler,
    near_sampler: wgpu::Sampler,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    terrain_rgba: Vec<u8>,
    instances: Vec<InstanceGpu>,
    world_instance_count: u32,
    fluid_splats: Vec<FluidSplatGpu>,
    lights: Vec<LightGpu>,
    window: Arc<Window>,
}


/// Encodes the 800x400 terrain grid into Rgba8Unorm GPU metadata:
/// R = material_id (0..7), G = hp_ratio (0..255 for damage cracks),
/// B = neighbor air bitmask (bit0=top, bit1=bottom, bit2=left, bit3=right),
/// A = cell variation (0 = Empty, 1..=255 = Solid).
pub fn encode_terrain_rgba(terrain: &TerrainGrid, out: &mut [u8]) {
    let cells = &terrain.cells;
    let hps = &terrain.hp;
    for y in 0..GRID_H {
        let row = y * GRID_W;
        for x in 0..GRID_W {
            let i = row + x;
            let off = i * 4;
            let mat = cells[i];
            if mat == Material::Empty {
                out[off] = 0;
                out[off + 1] = 0;
                out[off + 2] = 0;
                out[off + 3] = 0;
                continue;
            }
            let r = mat as u8;
            let base = mat.base_hp().max(1) as u32;
            let g = if mat == Material::Bedrock {
                255u8
            } else {
                ((hps[i] as u32 * 255) / base).min(255) as u8
            };
            let mut air_mask = 0u8;
            if y == 0 || cells[(y - 1) * GRID_W + x] == Material::Empty {
                air_mask |= 1;
            }
            if y + 1 >= GRID_H || cells[(y + 1) * GRID_W + x] == Material::Empty {
                air_mask |= 2;
            }
            if x == 0 || cells[row + x - 1] == Material::Empty {
                air_mask |= 4;
            }
            if x + 1 >= GRID_W || cells[row + x + 1] == Material::Empty {
                air_mask |= 8;
            }
            let hash = ((x as u32).wrapping_mul(374_761_393) ^ (y as u32).wrapping_mul(668_265_263)) >> 24;
            let a = (hash as u8).max(1);
            out[off] = r;
            out[off + 1] = g;
            out[off + 2] = air_mask;
            out[off + 3] = a;
        }
    }
}

impl GpuState {
    #[allow(clippy::too_many_arguments)]
    fn create_targets(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        fluid_resolve_bgl: &wgpu::BindGroupLayout,
        bloom_bgl: &wgpu::BindGroupLayout,
        composite_bgl: &wgpu::BindGroupLayout,
        camera_buf: &wgpu::Buffer,
        terrain_view: &wgpu::TextureView,
        bloom_down_buf: &wgpu::Buffer,
        bloom_up_buf: &wgpu::Buffer,
        composite_buf: &wgpu::Buffer,
        lin_sampler: &wgpu::Sampler,
        near_sampler: &wgpu::Sampler,
    ) -> PostTargets {
        let mk_tex = |label: &str, w: u32, h: u32| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w.max(1),
                    height: h.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            tex.create_view(&wgpu::TextureViewDescriptor::default())
        };

        let bg_scene_view = mk_tex("hdr_bg_scene", width, height);
        let fluid_a_view = mk_tex("fluid_density_a", (width / 2).max(1), (height / 2).max(1));
        let fluid_b_view = mk_tex("fluid_density_b", (width / 2).max(1), (height / 2).max(1));
        let scene_view = mk_tex("hdr_scene", width, height);
        let bloom_a_view = mk_tex("bloom_a", (width / 2).max(1), (height / 2).max(1));
        let bloom_b_view = mk_tex("bloom_b", (width / 4).max(1), (height / 4).max(1));

        let fluid_resolve_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_resolve_bg"),
            layout: fluid_resolve_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bg_scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&fluid_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&fluid_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(terrain_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(lin_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(near_sampler),
                },
            ],
        });

        let bloom_down_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom_down_bg"),
            layout: bloom_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bloom_down_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(lin_sampler),
                },
            ],
        });

        let bloom_up_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom_up_bg"),
            layout: bloom_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bloom_up_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bloom_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(lin_sampler),
                },
            ],
        });

        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite_bg"),
            layout: composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: composite_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&bloom_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(lin_sampler),
                },
            ],
        });

        PostTargets {
            bg_scene_view,
            fluid_a_view,
            fluid_b_view,
            scene_view,
            bloom_a_view,
            bloom_b_view,
            fluid_resolve_bg,
            bloom_down_bg,
            bloom_up_bg,
            composite_bg,
        }
    }

    fn new(window: Arc<Window>) -> Result<Self, String> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL | wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("create_surface failed: {e}"))?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "No compatible wgpu adapter found".to_string())?;

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("runeforge-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("request_device failed: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let hdr_format = wgpu::TextureFormat::Rgba16Float;

        let camera_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera_uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let lights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lights_uniform"),
            size: (std::mem::size_of::<LightGpu>() * MAX_LIGHTS) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances_vb"),
            size: (std::mem::size_of::<InstanceGpu>() * MAX_INSTANCES) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let fluid_splat_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_splats_vb"),
            size: (std::mem::size_of::<FluidSplatGpu>() * MAX_FLUID_SPLATS) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bloom_down_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom_down_u"),
            size: std::mem::size_of::<BloomUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bloom_up_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bloom_up_u"),
            size: std::mem::size_of::<BloomUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let composite_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("composite_u"),
            size: std::mem::size_of::<CompositeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let terrain_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("terrain_tex"),
            size: wgpu::Extent3d {
                width: GRID_W as u32,
                height: GRID_H as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let terrain_view = terrain_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let terrain_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("terrain_sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let lin_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lin_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let near_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("near_sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let arena_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("arena_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("arena.wgsl").into()),
        });
        let arena_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("arena_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let arena_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("arena_bg"),
            layout: &arena_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&terrain_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&terrain_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lights_buf.as_entire_binding(),
                },
            ],
        });
        let arena_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("arena_pl"),
            bind_group_layouts: &[&arena_bgl],
            push_constant_ranges: &[],
        });
        let arena_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("arena_pipeline"),
            layout: Some(&arena_pl),
            vertex: wgpu::VertexState {
                module: &arena_shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &arena_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let effects_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("effects_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("effects.wgsl").into()),
        });
        let effects_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("effects_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let effects_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("effects_bg"),
            layout: &effects_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lights_buf.as_entire_binding(),
                },
            ],
        });
        let effects_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("effects_pl"),
            bind_group_layouts: &[&effects_bgl],
            push_constant_ranges: &[],
        });
        let inst_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 8,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 48,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32,
                },
                wgpu::VertexAttribute {
                    offset: 52,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Uint32,
                },
                wgpu::VertexAttribute {
                    offset: 56,
                    shader_location: 6,
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        };
        let effects_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("effects_pipeline"),
            layout: Some(&effects_pl),
            vertex: wgpu::VertexState {
                module: &effects_shader,
                entry_point: "vs_main",
                buffers: &[inst_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &effects_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bloom_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("bloom_kawase.wgsl").into()),
        });
        let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bloom_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom_pl"),
            bind_group_layouts: &[&bloom_bgl],
            push_constant_ranges: &[],
        });
        let mk_bloom_pipe = |entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&bloom_pl),
                vertex: wgpu::VertexState {
                    module: &bloom_shader,
                    entry_point: "vs_main",
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &bloom_shader,
                    entry_point: entry,
                    targets: &[Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let bloom_down_pipeline = mk_bloom_pipe("fs_downsample");
        let bloom_up_pipeline = mk_bloom_pipe("fs_upsample");

        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("composite.wgsl").into()),
        });
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("comp_pl"),
            bind_group_layouts: &[&composite_bgl],
            push_constant_ranges: &[],
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("composite_pipeline"),
            layout: Some(&comp_pl),
            vertex: wgpu::VertexState {
                module: &comp_shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &comp_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let fluid_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_resolve_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("fluid_resolve.wgsl").into()),
        });
        let fluid_splat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_splat_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let fluid_splat_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_splat_bg"),
            layout: &fluid_splat_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buf.as_entire_binding(),
            }],
        });
        let fluid_splat_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_splat_pl"),
            bind_group_layouts: &[&fluid_splat_bgl],
            push_constant_ranges: &[],
        });
        let splat_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<FluidSplatGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 8,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Uint32,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32,
                },
                wgpu::VertexAttribute {
                    offset: 20,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        };
        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let fluid_splat_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fluid_splat_pipeline"),
            layout: Some(&fluid_splat_pl),
            vertex: wgpu::VertexState {
                module: &fluid_shader,
                entry_point: "vs_splat",
                buffers: &[splat_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &fluid_shader,
                entry_point: "fs_splat",
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        blend: Some(additive_blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        blend: Some(additive_blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let fluid_resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_resolve_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let fluid_resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_resolve_pl"),
            bind_group_layouts: &[&fluid_resolve_bgl],
            push_constant_ranges: &[],
        });
        let fluid_resolve_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fluid_resolve_pipeline"),
            layout: Some(&fluid_resolve_pl),
            vertex: wgpu::VertexState {
                module: &fluid_shader,
                entry_point: "vs_resolve",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &fluid_shader,
                entry_point: "fs_resolve",
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let targets = Self::create_targets(
            &device,
            config.width,
            config.height,
            &fluid_resolve_bgl,
            &bloom_bgl,
            &composite_bgl,
            &camera_buf,
            &terrain_view,
            &bloom_down_buf,
            &bloom_up_buf,
            &composite_buf,
            &lin_sampler,
            &near_sampler,
        );

        let egui_ctx = egui::Context::default();
        let egui_winit = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        Ok(Self {
            egui_winit,
            egui_renderer,
            egui_ctx,
            targets,
            arena_pipeline,
            effects_pipeline,
            fluid_splat_pipeline,
            fluid_resolve_pipeline,
            bloom_down_pipeline,
            bloom_up_pipeline,
            composite_pipeline,
            camera_buf,
            lights_buf,
            instance_buf,
            fluid_splat_buf,
            bloom_down_buf,
            bloom_up_buf,
            composite_buf,
            terrain_tex,
            terrain_view,
            arena_bind_group,
            effects_bind_group,
            fluid_splat_bg,
            fluid_resolve_bgl,
            bloom_bgl,
            composite_bgl,
            lin_sampler,
            near_sampler,
            surface,
            device,
            queue,
            config,
            terrain_rgba: vec![0u8; GRID_W * GRID_H * 4],
            instances: Vec::with_capacity(MAX_INSTANCES),
            world_instance_count: 0,
            fluid_splats: Vec::with_capacity(MAX_FLUID_SPLATS),
            lights: Vec::with_capacity(MAX_LIGHTS),
            window,
        })
    }

    fn upload_terrain(&mut self, sim: &mut SimState) {
        if !sim.terrain.visual_dirty {
            return;
        }
        sim.terrain.visual_dirty = false;
        encode_terrain_rgba(&sim.terrain, &mut self.terrain_rgba);
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.terrain_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.terrain_rgba,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some((GRID_W * 4) as u32),
                rows_per_image: Some(GRID_H as u32),
            },
            wgpu::Extent3d {
                width: GRID_W as u32,
                height: GRID_H as u32,
                depth_or_array_layers: 1,
            },
        );
    }

    fn build_scene_instances_and_lights(
        &mut self,
        sim: &SimState,
        focused_mage: Option<usize>,
        lights_enabled: bool,
        vfx: &RenderVfxState,
    ) {
        self.instances.clear();
        self.fluid_splats.clear();
        self.lights.clear();

        let mut push_light = |x: f32, y: f32, rad: f32, intensity: f32, col: [f32; 3]| {
            if lights_enabled && self.lights.len() < ACTIVE_LIGHT_CAP {
                self.lights.push(LightGpu {
                    pos_rad: [x, y, rad, intensity],
                    color_pad: [col[0], col[1], col[2], 1.0],
                });
            }
        };

        // v4.6.0 Subtle Living Ambient Biome Particles (GUI-only pool of 96, 0 physics impact)
        for ap in &vfx.ambient_particles {
            let tw = 0.55 + 0.45 * (sim.time * 2.6 + ap.phase).sin();
            match sim.biome {
                Biome::ObsidianMagmaRift => {
                    self.instances.push(InstanceGpu {
                        pos: [ap.x, ap.y],
                        size: [ap.size, ap.size],
                        color_a: [1.0, 0.42, 0.10, 0.36 * tw],
                        color_b: [1.0, 0.86, 0.36, 0.45 * tw],
                        rot: 0.0,
                        kind: 0,
                        aux: 1.2,
                        _pad: 0.0,
                    });
                }
                Biome::FrozenGlacierCitadel => {
                    self.instances.push(InstanceGpu {
                        pos: [ap.x, ap.y],
                        size: [ap.size, ap.size],
                        color_a: [0.80, 0.94, 1.0, 0.34 * tw],
                        color_b: [1.0, 1.0, 1.0, 0.42 * tw],
                        rot: 0.0,
                        kind: 0,
                        aux: 0.6,
                        _pad: 0.0,
                    });
                }
                Biome::ShatteredSkyIslands => {
                    self.instances.push(InstanceGpu {
                        pos: [ap.x, ap.y],
                        size: [ap.size * 1.9, 2.2],
                        color_a: [0.76, 0.92, 1.0, 0.20 * tw],
                        color_b: [1.0, 1.0, 1.0, 0.25 * tw],
                        rot: 0.08,
                        kind: 3,
                        aux: 0.5,
                        _pad: 0.0,
                    });
                }
                Biome::SunkenFloodedTemple => {
                    self.instances.push(InstanceGpu {
                        pos: [ap.x, ap.y],
                        size: [ap.size * 0.7, ap.size * 1.9],
                        color_a: [0.36, 0.84, 0.96, 0.24 * tw],
                        color_b: [0.82, 0.98, 1.0, 0.30 * tw],
                        rot: 0.0,
                        kind: 0,
                        aux: 0.5,
                        _pad: 0.0,
                    });
                }
                Biome::ObsidianPrismSanctum | Biome::AlchemicalVault => {
                    self.instances.push(InstanceGpu {
                        pos: [ap.x, ap.y],
                        size: [ap.size, ap.size],
                        color_a: [0.70, 0.54, 1.0, 0.32 * tw],
                        color_b: [0.46, 0.92, 1.0, 0.40 * tw],
                        rot: 0.0,
                        kind: 0,
                        aux: 1.0,
                        _pad: 0.0,
                    });
                }
                Biome::GrandMageSpire => {
                    self.instances.push(InstanceGpu {
                        pos: [ap.x, ap.y],
                        size: [ap.size, ap.size],
                        color_a: [0.96, 0.78, 0.42, 0.28 * tw],
                        color_b: [0.78, 0.62, 1.0, 0.36 * tw],
                        rot: 0.0,
                        kind: 0,
                        aux: 0.9,
                        _pad: 0.0,
                    });
                }
            }
        }

        // v4.6.0 Terrain Combat Decals (GUI-only ring buffer, max 128, strictly masked to solid terrain)
        for d in &vfx.terrain_decals {
            if !sim.terrain.is_solid_world(d.x, d.y) {
                continue;
            }
            let alpha = (d.life / d.max_life.max(0.01)).clamp(0.0, 1.0);
            self.instances.push(InstanceGpu {
                pos: [d.x, d.y],
                size: [d.radius * 2.0, d.radius * 2.0],
                color_a: [1.0, 1.0, 1.0, alpha],
                color_b: [1.0, 1.0, 1.0, d.kind as f32],
                rot: (d.x * 0.13 + d.y * 0.07) % std::f32::consts::TAU,
                kind: 14,
                aux: 22.0,
                _pad: 0.0,
            });
        }

        for z in &sim.zones {
            if z.is_barrier {
                let hp_frac = (z.barrier_hp / z.barrier_max_hp.max(1.0)).clamp(0.0, 1.0);
                let alpha = 0.18 + 0.72 * hp_frac;
                self.instances.push(InstanceGpu {
                    pos: [z.x, z.y],
                    size: [z.radius * 2.0, z.radius * 2.0],
                    color_a: [z.color[0], z.color[1], z.color[2], alpha],
                    color_b: [0.85, 0.97, 1.0, 1.0],
                    rot: 0.0,
                    kind: 14,
                    aux: 9.0,
                    _pad: 0.0,
                });
                push_light(z.x, z.y, z.radius * 1.85, 0.35 + 0.65 * hp_frac, z.color);
                continue;
            }
            let zc = resonance_shift_color(z.color, z.segment.effects.first().copied(), z.tier);
            self.instances.push(InstanceGpu {
                pos: [z.x, z.y],
                size: [z.radius * 2.0, z.radius * 2.0],
                color_a: [zc[0], zc[1], zc[2], if z.is_leyline { 0.56 } else { 0.44 }],
                color_b: [1.0; 4],
                rot: sim.time * (1.0 + 0.35 * ((z.tier.saturating_sub(1)) as f32)),
                kind: 4,
                aux: if z.is_leyline { 0.08 } else { 0.06 },
                _pad: 0.0,
            });
            if z.tier >= 2 {
                let rc = resonance_ring_color(z.tier);
                self.instances.push(InstanceGpu {
                    pos: [z.x, z.y],
                    size: [z.radius * 2.16, z.radius * 2.16],
                    color_a: [rc[0], rc[1], rc[2], 0.56],
                    color_b: [1.0, 0.96, 0.88, 0.88],
                    rot: -sim.time * 1.8,
                    kind: 19,
                    aux: z.tier as f32,
                    _pad: 0.0,
                });
            }
            if z.is_leyline {
                self.instances.push(InstanceGpu {
                    pos: [z.x, z.y],
                    size: [z.radius * 1.45, z.radius * 1.45],
                    color_a: [0.45, 0.92, 1.0, 0.55],
                    color_b: [1.0, 0.88, 0.35, 0.72],
                    rot: -sim.time * 1.5,
                    kind: 2,
                    aux: 1.0,
                    _pad: 0.0,
                });
                self.instances.push(InstanceGpu {
                    pos: [z.x, z.y],
                    size: [28.0, 28.0],
                    color_a: [0.45, 0.95, 1.0, 0.92],
                    color_b: [1.0, 0.90, 0.42, 1.0],
                    rot: 0.0,
                    kind: 17,
                    aux: rune_glyph_id(Rune::ManaFont) as f32,
                    _pad: 0.0,
                });
            }
            push_light(z.x, z.y, z.radius * 2.0, if z.is_leyline { 1.05 } else { 0.75 }, z.color);
        }

        // GravityWells: dark singularity core + bright accretion ring (kind 13, aux = 1.0)
        for g in &sim.gravity_wells {
            self.instances.push(InstanceGpu {
                pos: [g.x, g.y],
                size: [g.radius * 1.18, g.radius * 1.18],
                color_a: [0.66, 0.30, 1.0, 0.62],
                color_b: [0.10, 0.0, 0.25, 0.4],
                rot: sim.time * 2.2,
                kind: 13,
                aux: 1.0,
                _pad: 0.0,
            });
            push_light(g.x, g.y, g.radius * 1.5, 0.95, [0.55, 0.22, 1.0]);
        }

        // Stasis Chrono-Domes (kind 14, sub = 10)
        for sf in &sim.stasis_fields {
            let fade = (sf.life / sf.max_life.max(0.01)).clamp(0.0, 1.0);
            self.instances.push(InstanceGpu {
                pos: [sf.x, sf.y],
                size: [sf.radius * 2.0, sf.radius * 2.0],
                color_a: [0.42, 0.86, 1.0, 0.68 * fade],
                color_b: [0.92, 0.98, 1.0, fade],
                rot: sim.time * 0.4,
                kind: 14,
                aux: 10.0,
                _pad: 0.0,
            });
            push_light(sf.x, sf.y, sf.radius * 1.35, 0.65 * fade, [0.42, 0.86, 1.0]);
        }

        // Levitator Anti-Gravity Fields (kind 14, sub = 11)
        for lv in &sim.levitators {
            let fade = (lv.life / lv.max_life.max(0.01)).clamp(0.0, 1.0);
            self.instances.push(InstanceGpu {
                pos: [lv.x, lv.y],
                size: [lv.radius * 2.0, lv.radius * 2.0],
                color_a: [0.76, 0.56, 1.0, 0.62 * fade],
                color_b: [0.95, 0.88, 1.0, fade],
                rot: 0.0,
                kind: 14,
                aux: 11.0,
                _pad: 0.0,
            });
            push_light(lv.x, lv.y, lv.radius * 1.3, 0.65 * fade, [0.72, 0.52, 1.0]);
        }

        // v3.7.0 Mythic Entities (GUI-only, 0% headless overhead):
        for dm in &sim.domains {
            let fade = (dm.life / dm.max_life.max(0.01)).clamp(0.15, 1.0);
            let (ca, cb) = match dm.elem {
                1 => ([0.55, 0.96, 0.85, 0.65 * fade], [0.85, 1.0, 0.96, fade]),
                2 => ([0.40, 0.84, 1.00, 0.65 * fade], [0.86, 0.97, 1.0, fade]),
                3 => ([1.00, 0.42, 0.16, 0.68 * fade], [1.00, 0.84, 0.38, fade]),
                4 => ([0.62, 0.72, 1.00, 0.68 * fade], [0.96, 0.98, 1.0, fade]),
                _ => ([0.72, 0.42, 1.00, 0.65 * fade], [0.96, 0.86, 1.0, fade]),
            };
            self.instances.push(InstanceGpu {
                pos: [dm.x, dm.y],
                size: [dm.radius * 2.0, dm.radius * 2.0],
                color_a: ca,
                color_b: cb,
                rot: sim.time * 0.25,
                kind: 14,
                aux: 17.0,
                _pad: 0.0,
            });
            push_light(dm.x, dm.y, dm.radius * 1.2, 0.55 * fade, [ca[0], ca[1], ca[2]]);
        }

        for bh in &sim.black_holes {
            let mass_scale = 1.0 + (bh.absorbed_mass / 100.0) * 0.65;
            let sz = (bh.radius * 2.1 * mass_scale).max(52.0);
            self.instances.push(InstanceGpu {
                pos: [bh.x, bh.y],
                size: [sz, sz],
                color_a: [0.58, 0.16, 0.96, 0.96],
                color_b: [1.00, 0.64, 0.22, 1.0],
                rot: sim.time * 3.5,
                kind: 14,
                aux: 15.0,
                _pad: 0.0,
            });
            push_light(bh.x, bh.y, sz * 1.4, 1.1, [0.68, 0.24, 1.0]);
        }

        for ms in &sim.maelstroms {
            let fade = (ms.life / ms.max_life.max(0.01)).clamp(0.2, 1.0);
            let (ca, cb) = match ms.element {
                1 => ([1.00, 0.36, 0.10, 0.88 * fade], [1.00, 0.82, 0.28, fade]),
                2 => ([0.34, 0.78, 1.00, 0.88 * fade], [0.92, 0.96, 1.00, fade]),
                3 => ([0.42, 0.96, 0.24, 0.88 * fade], [0.80, 1.00, 0.45, fade]),
                _ => ([0.68, 0.92, 0.98, 0.82 * fade], [0.94, 0.98, 1.00, fade]),
            };
            self.instances.push(InstanceGpu {
                pos: [ms.x, ms.y - ms.height * 0.38],
                size: [ms.radius * 1.7, ms.height],
                color_a: ca,
                color_b: cb,
                rot: 0.0,
                kind: 14,
                aux: 16.0,
                _pad: 0.0,
            });
            push_light(ms.x, ms.y - ms.height * 0.3, ms.radius * 1.6, 0.8 * fade, [ca[0], ca[1], ca[2]]);
        }

        for pp in &sim.portals {
            let fade = (pp.life / pp.max_life.max(0.01)).clamp(0.2, 1.0);
            let pa_col = resonance_shift_color([0.18, 0.92, 1.00], Some(Rune::Portal), pp.tier);
            let pb_col = if pp.tier >= 4 { [1.0, 0.84, 0.38] } else { [0.82, 0.32, 1.00] };
            let spin = 2.8 + 0.65 * ((pp.tier.saturating_sub(1)) as f32);
            self.instances.push(InstanceGpu {
                pos: [pp.ax, pp.ay],
                size: [pp.radius * 2.2, pp.radius * 2.6],
                color_a: [pa_col[0], pa_col[1], pa_col[2], 0.92 * fade],
                color_b: [0.88, 0.98, 1.00, fade],
                rot: sim.time * spin,
                kind: 14,
                aux: 14.0,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [pp.bx, pp.by],
                size: [pp.radius * 2.2, pp.radius * 2.6],
                color_a: [pb_col[0], pb_col[1], pb_col[2], 0.92 * fade],
                color_b: [1.00, 0.90, 0.96, fade],
                rot: -sim.time * spin,
                kind: 14,
                aux: 14.0,
                _pad: 0.0,
            });
            push_light(pp.ax, pp.ay, 130.0, 0.75 * fade, [0.22, 0.90, 1.0]);
            push_light(pp.bx, pp.by, 130.0, 0.75 * fade, [0.82, 0.32, 1.0]);
        }

        for ws in &sim.world_slashes {
            let dx = ws.x1 - ws.x0;
            let dy = ws.y1 - ws.y0;
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            let ang = dy.atan2(dx);
            let (thick, ca, cb) = if ws.triggered {
                let f = (ws.fade / 0.20).clamp(0.0, 1.0);
                (18.0 * f + 4.0, [1.0, 0.96, 1.0, f], [0.76, 0.24, 1.0, f])
            } else {
                let p = 1.0 - (ws.telegraph / ws.max_telegraph.max(0.01)).clamp(0.0, 1.0);
                (3.0 + p * 4.5, [1.0, 0.25, 0.45, 0.45 + p * 0.50], [1.0, 0.88, 0.95, 0.8])
            };
            self.instances.push(InstanceGpu {
                pos: [(ws.x0 + ws.x1) * 0.5, (ws.y0 + ws.y1) * 0.5],
                size: [len, thick],
                color_a: ca,
                color_b: cb,
                rot: ang,
                kind: 3,
                aux: 1.0,
                _pad: 0.0,
            });
        }

        for ob in &sim.obelisks {
            if ob.hp <= 0.0 { continue; }
            let hp_frac = (ob.hp / ob.max_hp.max(1.0)).clamp(0.1, 1.0);
            self.instances.push(InstanceGpu {
                pos: [ob.x, ob.y],
                size: [36.0, 52.0],
                color_a: [0.32, 0.86, 1.00, 0.94],
                color_b: [1.00, 0.94, 0.72, 1.0],
                rot: (sim.time * 1.4).sin() * 0.08,
                kind: 12,
                aux: hp_frac,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [ob.x, ob.y],
                size: [22.0, 22.0],
                color_a: [0.85, 0.98, 1.0, 0.92],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 17,
                aux: rune_glyph_id(Rune::Obelisk) as f32,
                _pad: 0.0,
            });
            push_light(ob.x, ob.y, 150.0, 0.8, [0.35, 0.88, 1.0]);
        }

        for ae in &sim.astral_echoes {
            let pulse = 0.55 + 0.45 * (sim.time * 12.0).sin();
            self.instances.push(InstanceGpu {
                pos: [ae.x, ae.y],
                size: [46.0, 54.0],
                color_a: [0.86, 0.72, 1.0, 0.62 * pulse],
                color_b: [1.00, 0.90, 0.48, 0.85],
                rot: 0.0,
                kind: 14,
                aux: 12.0,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [ae.x, ae.y],
                size: [22.0, 22.0],
                color_a: [1.0, 0.92, 0.52, 0.9],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 17,
                aux: rune_glyph_id(Rune::AstralEcho) as f32,
                _pad: 0.0,
            });
        }

        for g in &sim.golems {
            if g.hp <= 0.0 { continue; }
            let hp_frac = (g.hp / g.max_hp.max(1.0)).clamp(0.0, 1.0);
            let (ca, mut cb) = match g.material {
                Material::Ice => ([0.45, 0.86, 1.00, 0.95], [0.92, 0.99, 1.0, 1.0]),
                Material::Metal => ([0.62, 0.68, 0.78, 0.98], [1.00, 0.76, 0.28, 1.0]),
                _ => ([0.56, 0.52, 0.48, 0.98], [1.00, 0.62, 0.20, 1.0]),
            };
            if g.tier >= 3 {
                cb = [1.0, 0.86, 0.36, 1.0];
            }
            self.instances.push(InstanceGpu {
                pos: [g.x, g.y],
                size: [g.radius * 2.1, g.radius * 2.3],
                color_a: ca,
                color_b: cb,
                rot: (g.vx * 0.0005).clamp(-0.2, 0.2),
                kind: 14,
                aux: 19.0,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [g.x, g.y - g.radius - 10.0],
                size: [36.0 * hp_frac, 4.0],
                color_a: [0.35, 0.96, 0.55, 0.92],
                color_b: [0.35, 0.96, 0.55, 0.92],
                rot: 0.0,
                kind: 0,
                aux: 0.0,
                _pad: 0.0,
            });
        }

        for m in &sim.mages {
            if !m.alive { continue; }
            if m.statuses.devour_timer > 0.0 {
                self.instances.push(InstanceGpu {
                    pos: [m.x + m.aim_angle.cos() * 34.0, m.y + m.aim_angle.sin() * 34.0],
                    size: [136.0, 136.0],
                    color_a: [0.68, 0.24, 1.00, 0.78],
                    color_b: [0.32, 0.96, 0.92, 0.95],
                    rot: m.aim_angle,
                    kind: 14,
                    aux: 18.0,
                    _pad: 0.0,
                });
            }
            if m.statuses.spirit_walk_timer > 0.0 {
                self.instances.push(InstanceGpu {
                    pos: [m.x, m.y],
                    size: [54.0, 62.0],
                    color_a: [0.46, 0.96, 0.98, 0.52],
                    color_b: [0.92, 0.98, 1.00, 0.85],
                    rot: 0.0,
                    kind: 14,
                    aux: 11.0,
                    _pad: 0.0,
                });
            }
            if m.statuses.chrono_haste_timer > 0.0 {
                let rs = m.rewind_sample_ago(12);
                self.instances.push(InstanceGpu {
                    pos: [rs.x, rs.y],
                    size: [42.0, 48.0],
                    color_a: [1.00, 0.84, 0.28, 0.42],
                    color_b: [1.00, 0.96, 0.76, 0.65],
                    rot: 0.0,
                    kind: 14,
                    aux: 12.0,
                    _pad: 0.0,
                });
            }
        }

        // Refracting Crystal Prism Nodes (kind 12 crystal + glyph)
        for pr in &sim.prisms {
            let hp_frac = (pr.hp / pr.max_hp.max(1.0)).clamp(0.15, 1.0);
            self.instances.push(InstanceGpu {
                pos: [pr.x, pr.y],
                size: [46.0, 52.0],
                color_a: [0.48, 0.88, 1.0, 0.92 * hp_frac],
                color_b: [1.0, 0.96, 1.0, 1.0],
                rot: (sim.time * 0.6).sin() * 0.14,
                kind: 12,
                aux: hp_frac,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [pr.x, pr.y],
                size: [22.0, 22.0],
                color_a: [0.82, 0.96, 1.0, 0.88],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 17,
                aux: rune_glyph_id(Rune::Prism) as f32,
                _pad: 0.0,
            });
            push_light(pr.x, pr.y, 170.0, 0.85, [0.70, 0.94, 1.0]);
        }

        // Anchor Spatial Beacons (kind 14, sub = 12 + Anchor glyph)
        for an in &sim.anchors {
            let fade = (an.life / an.max_life.max(0.01)).clamp(0.25, 1.0);
            self.instances.push(InstanceGpu {
                pos: [an.x, an.y],
                size: [54.0, 54.0],
                color_a: [0.38, 0.96, 0.82, 0.72 * fade],
                color_b: [0.85, 1.0, 0.96, fade],
                rot: sim.time * 2.0,
                kind: 14,
                aux: 12.0,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [an.x, an.y],
                size: [24.0, 24.0],
                color_a: [0.38, 0.96, 0.82, 0.96],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 17,
                aux: rune_glyph_id(Rune::Anchor) as f32,
                _pad: 0.0,
            });
            push_light(an.x, an.y, 150.0, 0.75 * fade, [0.38, 0.96, 0.82]);
        }

        // --- v4.0.0: Briar Patches, SoulLink Tethers, NullField Domes & Interactive Biomes ---
        for bp in &sim.briar_patches {
            let fade = (bp.life / bp.max_life.max(0.01)).clamp(0.25, 1.0);
            let ignited = bp.burning_timer > 0.0;
            let col_a = if ignited {
                if bp.blue_hellfire || bp.tier >= 4 { [0.28, 0.72, 1.0, 0.88 * fade] } else { [1.0, 0.46, 0.12, 0.86 * fade] }
            } else {
                [0.24, 0.68, 0.24, 0.72 * fade]
            };
            self.instances.push(InstanceGpu {
                pos: [bp.x, bp.y],
                size: [bp.radius * 2.05, bp.radius * 2.05],
                color_a: col_a,
                color_b: [0.65, 0.92, 0.42, 0.65 * fade],
                rot: sim.time * 0.8,
                kind: 4,
                aux: 0.08,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [bp.x, bp.y],
                size: [22.0, 22.0],
                color_a: col_a,
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 17,
                aux: rune_glyph_id(Rune::Briar) as f32,
                _pad: 0.0,
            });
            if ignited {
                push_light(bp.x, bp.y, bp.radius * 2.4, 1.15 * fade, [col_a[0], col_a[1], col_a[2]]);
            }
        }

        for sl in &sim.soul_links {
            let n = (sl.target_count as usize).min(3);
            if n < 2 { continue; }
            let fade = (sl.life / sl.max_life.max(0.01)).clamp(0.25, 1.0);
            let col_a = if sl.tier >= 4 { [1.0, 0.76, 0.26, 0.92 * fade] } else { [0.92, 0.26, 0.56, 0.88 * fade] };
            let col_b = [1.0, 0.88, 0.95, 0.95 * fade];
            for k in 0..(n - 1) {
                let ia = sl.targets[k];
                let ib = sl.targets[k + 1];
                if ia >= sim.mages.len() || ib >= sim.mages.len() { continue; }
                let ma = &sim.mages[ia];
                let mb = &sim.mages[ib];
                if !ma.alive || !mb.alive { continue; }
                let dx = mb.x - ma.x;
                let dy = mb.y - ma.y;
                let len = dx.hypot(dy).max(1.0);
                let ang = dy.atan2(dx);
                self.instances.push(InstanceGpu {
                    pos: [(ma.x + mb.x) * 0.5, (ma.y + mb.y) * 0.5],
                    size: [len, 8.0 + sl.tier as f32 * 2.2],
                    color_a: col_a,
                    color_b: col_b,
                    rot: ang,
                    kind: 2,
                    aux: 0.55,
                    _pad: 0.0,
                });
                for ci in 1..=5 {
                    let frac = (ci as f32) / 6.0;
                    let pulse = 0.72 + 0.28 * (sim.time * 8.0 - ci as f32 * 0.9).sin();
                    self.instances.push(InstanceGpu {
                        pos: [ma.x + dx * frac, ma.y + dy * frac],
                        size: [9.0 * pulse, 9.0 * pulse],
                        color_a: [col_a[0], col_a[1], col_a[2], col_a[3] * pulse],
                        color_b: col_b,
                        rot: ang + sim.time * 3.0,
                        kind: 0,
                        aux: 1.4,
                        _pad: 0.0,
                    });
                }
                self.instances.push(InstanceGpu {
                    pos: [(ma.x + mb.x) * 0.5, (ma.y + mb.y) * 0.5],
                    size: [22.0, 22.0],
                    color_a: col_a,
                    color_b: col_b,
                    rot: 0.0,
                    kind: 17,
                    aux: rune_glyph_id(Rune::SoulLink) as f32,
                    _pad: 0.0,
                });
            }
        }

        for nf in &sim.null_fields {
            let fade = (nf.life / nf.max_life.max(0.01)).clamp(0.22, 1.0);
            let col_a = if nf.tier >= 4 { [0.76, 0.62, 1.0, 0.86 * fade] } else { [0.64, 0.72, 0.94, 0.78 * fade] };
            self.instances.push(InstanceGpu {
                pos: [nf.x, nf.y],
                size: [nf.radius * 2.0, nf.radius * 2.0],
                color_a: col_a,
                color_b: [0.92, 0.86, 1.0, 0.45 * fade],
                rot: -sim.time * 1.4,
                kind: 4,
                aux: 0.055,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [nf.x, nf.y],
                size: [26.0, 26.0],
                color_a: col_a,
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 17,
                aux: rune_glyph_id(Rune::NullField) as f32,
                _pad: 0.0,
            });
            push_light(nf.x, nf.y, nf.radius * 1.6, 0.65 * fade, [0.72, 0.64, 1.0]);
        }

        for st in &sim.stalactites {
            if !st.intact { continue; }
            let cracking = st.hp < 24.0;
            let jx = if cracking { (sim.time * 48.0 + st.x).sin() * 2.2 } else { 0.0 };
            self.instances.push(InstanceGpu {
                pos: [st.x + jx, st.y],
                size: [22.0, 42.0],
                color_a: if cracking { [0.82, 0.96, 1.0, 0.98] } else { [0.68, 0.92, 1.0, 0.92] },
                color_b: [0.95, 0.99, 1.0, 0.95],
                rot: std::f32::consts::FRAC_PI_2,
                kind: 9,
                aux: 0.0,
                _pad: 0.0,
            });
            if cracking {
                for si in 0..3 {
                    let drop = (sim.time * 45.0 + si as f32 * 14.0) % 36.0;
                    self.instances.push(InstanceGpu {
                        pos: [st.x + (si as f32 - 1.0) * 6.0, st.y + 12.0 + drop],
                        size: [5.5, 5.5],
                        color_a: [0.80, 0.96, 1.0, 0.85 * (1.0 - drop / 36.0)],
                        color_b: [1.0; 4],
                        rot: 0.0,
                        kind: 0,
                        aux: 1.3,
                        _pad: 0.0,
                    });
                }
            }
        }

        for tc in &sim.tesla_coils {
            let charged = tc.charge_timer > 0.05;
            let col = if charged { [0.46, 0.94, 1.0, 0.96] } else { [0.44, 0.56, 0.74, 0.78] };
            self.instances.push(InstanceGpu {
                pos: [tc.x, tc.y],
                size: [36.0, 36.0],
                color_a: col,
                color_b: [0.92, 0.98, 1.0, 1.0],
                rot: sim.time * if charged { 5.0 } else { 1.2 },
                kind: 4,
                aux: 0.12,
                _pad: 0.0,
            });
            if charged {
                for ai in 0..4 {
                    let ang = sim.time * 6.5 + (ai as f32) * std::f32::consts::FRAC_PI_2;
                    let ax = tc.x + ang.cos() * 24.0;
                    let ay = tc.y + ang.sin() * 24.0;
                    self.instances.push(InstanceGpu {
                        pos: [(tc.x + ax) * 0.5, (tc.y + ay) * 0.5],
                        size: [26.0, 6.0],
                        color_a: [0.46, 0.94, 1.0, 0.88],
                        color_b: [1.0, 1.0, 1.0, 1.0],
                        rot: ang,
                        kind: 3,
                        aux: 2.3,
                        _pad: 0.0,
                    });
                }
                push_light(tc.x, tc.y, 185.0, 1.05, [0.46, 0.94, 1.0]);
            }
        }

        for v in &sim.biome_vents {
            let erupting = v.is_erupting();
            let tele = v.is_telegraphing();
            let active_a = if erupting { 0.92 } else if tele { 0.72 } else { 0.28 };
            let col = if v.kind == 0 { [1.0, 0.36, 0.08, active_a] } else { [0.22, 0.76, 1.0, active_a] };
            let h = if erupting { 160.0 } else if tele { 48.0 } else { 18.0 };
            self.instances.push(InstanceGpu {
                pos: [v.x, v.y - h * 0.45],
                size: [84.0, h],
                color_a: col,
                color_b: [1.0, 0.92, 0.80, active_a * 0.7],
                rot: 0.0,
                kind: 0,
                aux: 0.0,
                _pad: 0.0,
            });
            if tele {
                let pulse = 0.65 + 0.35 * (sim.time * 16.0).sin().abs();
                self.instances.push(InstanceGpu {
                    pos: [v.x, v.y - 10.0],
                    size: [76.0 * pulse, 28.0 * pulse],
                    color_a: [col[0], col[1], col[2], 0.85],
                    color_b: [1.0, 0.92, 0.60, 0.95],
                    rot: 0.0,
                    kind: 4,
                    aux: 0.14,
                    _pad: 0.0,
                });
                for bi in 0..5 {
                    let lift = (sim.time * 68.0 + bi as f32 * 13.0) % 44.0;
                    let bx = v.x + ((bi as f32 - 2.0) * 14.0) + (sim.time * 9.0 + bi as f32).sin() * 5.0;
                    self.instances.push(InstanceGpu {
                        pos: [bx, v.y - 6.0 - lift],
                        size: [8.5, 8.5],
                        color_a: [col[0], col[1], col[2], 0.88 * (1.0 - lift / 44.0)],
                        color_b: [1.0, 0.95, 0.72, 1.0],
                        rot: 0.0,
                        kind: 0,
                        aux: 1.5,
                        _pad: 0.0,
                    });
                }
            }
            if erupting || tele {
                push_light(v.x, v.y - 40.0, 190.0, active_a, [col[0], col[1], col[2]]);
            }
        }

        for up in &sim.updrafts {
            let pulse = 0.22 + 0.12 * (sim.time * 4.0 + up.x * 0.02).sin();
            let col_h = (up.y_bot - up.y_top).max(40.0);
            self.instances.push(InstanceGpu {
                pos: [up.x, (up.y_top + up.y_bot) * 0.5],
                size: [up.half_w * 1.8, col_h],
                color_a: [0.68, 0.94, 1.0, pulse],
                color_b: [0.92, 0.99, 1.0, pulse * 0.6],
                rot: 0.0,
                kind: 0,
                aux: 0.0,
                _pad: 0.0,
            });
            for ui in 0..4 {
                let frac = (sim.time * 0.85 + ui as f32 * 0.25) % 1.0;
                let ry = up.y_bot - frac * col_h;
                let rx = up.x + ((ui as f32 - 1.5) * up.half_w * 0.42) + (sim.time * 3.0 + ui as f32).sin() * 6.0;
                let fade = (frac * 3.5).min(1.0) * ((1.0 - frac) * 3.5).min(1.0);
                self.instances.push(InstanceGpu {
                    pos: [rx, ry],
                    size: [36.0, 3.2],
                    color_a: [0.76, 0.96, 1.0, 0.46 * fade],
                    color_b: [1.0; 4],
                    rot: -std::f32::consts::FRAC_PI_2,
                    kind: 3,
                    aux: 0.6,
                    _pad: 0.0,
                });
            }
        }

        for rp in &sim.relay_pylons {
            let col = if !rp.intact {
                [0.35, 0.38, 0.48, 0.38]
            } else {
                [0.86, 0.52, 1.0, 0.94]
            };
            self.instances.push(InstanceGpu {
                pos: [rp.x, rp.y],
                size: [34.0, 34.0],
                color_a: col,
                color_b: [1.0, 0.92, 1.0, 0.95],
                rot: sim.time * 1.8,
                kind: 18,
                aux: 0.0,
                _pad: 0.0,
            });
            if rp.intact {
                push_light(rp.x, rp.y, 165.0, 0.82, [0.86, 0.52, 1.0]);
            }
        }

        for sc in &sim.storm_clouds {
            let fade = (sc.life / sc.max_life.max(0.01)).clamp(0.25, 1.0);
            self.instances.push(InstanceGpu {
                pos: [sc.x, sc.y],
                size: [sc.radius * 2.1, sc.radius * 1.15],
                color_a: [0.36, 0.48, 0.72, 0.68 * fade],
                color_b: [0.68, 0.92, 1.0, 0.85 * fade],
                rot: 0.0,
                kind: 0,
                aux: 0.0,
                _pad: 0.0,
            });
            push_light(sc.x, sc.y, sc.radius * 1.9, 0.78 * fade, [0.52, 0.84, 1.0]);
        }

        // Active Magnet Nodes (rune glyph + pulse ring)
        for mp in &sim.magnets {
            let fade = (mp.life / mp.max_life.max(0.01)).clamp(0.2, 1.0);
            self.instances.push(InstanceGpu {
                pos: [mp.x, mp.y],
                size: [48.0, 48.0],
                color_a: [0.52, 0.78, 1.0, 0.65 * fade],
                color_b: [1.0; 4],
                rot: sim.time * 3.0,
                kind: 4,
                aux: 0.08,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [mp.x, mp.y],
                size: [24.0, 24.0],
                color_a: [0.52, 0.78, 1.0, 0.94],
                color_b: [0.95, 0.98, 1.0, 1.0],
                rot: 0.0,
                kind: 17,
                aux: rune_glyph_id(Rune::Magnet) as f32,
                _pad: 0.0,
            });
            push_light(mp.x, mp.y, 160.0, 0.7 * fade, [0.52, 0.78, 1.0]);
        }

        // Tether Harpoon Energy Wires
        for tl in &sim.tethers {
            let (ax, ay) = sim.tether_end_a(tl);
            let (bx, by) = sim.tether_end_b(tl);
            let dx = bx - ax;
            let dy = by - ay;
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            let wire_col = if tl.lightning_conduct > 0.0 {
                [0.95, 0.96, 0.42]
            } else if tl.fire_conduct > 0.0 {
                [1.0, 0.50, 0.14]
            } else {
                tl.color
            };
            self.instances.push(InstanceGpu {
                pos: [(ax + bx) * 0.5, (ay + by) * 0.5],
                size: [len, if tl.lightning_conduct > 0.0 || tl.fire_conduct > 0.0 { 11.0 } else { 7.0 }],
                color_a: [wire_col[0], wire_col[1], wire_col[2], 0.92],
                color_b: [1.0; 4],
                rot: dy.atan2(dx),
                kind: 3,
                aux: 1.4,
                _pad: 0.0,
            });
            for ci in 1..=3 {
                let frac = (ci as f32) / 4.0;
                let pulse = 0.75 + 0.25 * (sim.time * 9.0 + ci as f32).sin();
                self.instances.push(InstanceGpu {
                    pos: [ax + dx * frac, ay + dy * frac],
                    size: [7.5 * pulse, 7.5 * pulse],
                    color_a: [wire_col[0], wire_col[1], wire_col[2], 0.90],
                    color_b: [1.0; 4],
                    rot: 0.0,
                    kind: 0,
                    aux: 1.5,
                    _pad: 0.0,
                });
            }
            push_light((ax + bx) * 0.5, (ay + by) * 0.5, 160.0, 0.75, wire_col);
        }

        // Expanding Nova Shockwave Rings
        for nw in &sim.nova_waves {
            let fade = (nw.life / nw.max_life.max(0.01)).clamp(0.0, 1.0);
            self.instances.push(InstanceGpu {
                pos: [nw.x, nw.y],
                size: [nw.cur_r * 2.0, nw.cur_r * 2.0],
                color_a: [nw.color[0], nw.color[1], nw.color[2], 0.90 * fade],
                color_b: [1.0; 4],
                rot: sim.time * 4.0,
                kind: 14,
                aux: 13.0,
                _pad: 0.0,
            });
            push_light(nw.x, nw.y, nw.cur_r * 1.4, 1.2 * fade, nw.color);
        }

        // Quake Ground Tremor Pulses
        for q in &sim.quake_waves {
            self.instances.push(InstanceGpu {
                pos: [q.x, q.y],
                size: [46.0, 26.0],
                color_a: [0.88, 0.64, 0.34, 0.92],
                color_b: [1.0, 0.85, 0.55, 1.0],
                rot: 0.0,
                kind: 4,
                aux: 0.14,
                _pad: 0.0,
            });
            push_light(q.x, q.y, 120.0, 0.65, [0.90, 0.62, 0.30]);
        }

        // Decoy Illusions (translucent shimmering spectral mage silhouette)
        for dc in &sim.decoys {
            let flicker = 0.56 + 0.16 * (sim.time * 16.0).sin();
            self.instances.push(InstanceGpu {
                pos: [dc.x, dc.y - 4.0],
                size: [50.0, 60.0],
                color_a: [dc.color[0] * 0.75 + 0.25, dc.color[1] * 0.85 + 0.15, 1.0, flicker],
                color_b: [0.58, 0.92, 1.0, 0.0],
                rot: 0.0,
                kind: 6,
                aux: dc.facing,
                _pad: 0.0,
            });
        }

        // Continuous fluid & volumetric smoke splats (resolved in screen-space metaball pass) + flame/crystal/debris SDFs
        for pi in 0..sim.fields.particle_count() {
            let pkind = sim.fields.pkind[pi];
            let px = sim.fields.px[pi];
            let py = sim.fields.py[pi];
            match pkind {
                ParticleKind::Water => {
                    if self.fluid_splats.len() < MAX_FLUID_SPLATS {
                        let vx = sim.fields.pvx[pi];
                        let vy = sim.fields.pvy[pi];
                        let spd = ((vx * vx + vy * vy).sqrt() / 280.0).clamp(0.0, 1.4);
                        self.fluid_splats.push(FluidSplatGpu {
                            pos: [px, py],
                            radius: 28.0,
                            kind: 0,
                            speed: spd,
                            weight: 0.52,
                        });
                    }
                    continue;
                }
                ParticleKind::Acid => {
                    if self.fluid_splats.len() < MAX_FLUID_SPLATS {
                        self.fluid_splats.push(FluidSplatGpu {
                            pos: [px, py],
                            radius: 27.0,
                            kind: 1,
                            speed: 0.0,
                            weight: 0.54,
                        });
                    }
                    continue;
                }
                ParticleKind::Lava => {
                    if self.fluid_splats.len() < MAX_FLUID_SPLATS {
                        self.fluid_splats.push(FluidSplatGpu {
                            pos: [px, py],
                            radius: 29.0,
                            kind: 2,
                            speed: 0.0,
                            weight: 0.56,
                        });
                    }
                    push_light(px, py, 140.0, 0.55, [1.0, 0.24, 0.04]);
                    continue;
                }
                ParticleKind::Oil => {
                    if self.fluid_splats.len() < MAX_FLUID_SPLATS {
                        self.fluid_splats.push(FluidSplatGpu {
                            pos: [px, py],
                            radius: 28.0,
                            kind: 3,
                            speed: 0.0,
                            weight: 0.56,
                        });
                    }
                    continue;
                }
                ParticleKind::Smoke => {
                    if self.fluid_splats.len() < MAX_FLUID_SPLATS {
                        self.fluid_splats.push(FluidSplatGpu {
                            pos: [px, py],
                            radius: 56.0,
                            kind: 4,
                            speed: 0.0,
                            weight: 0.40,
                        });
                    }
                    continue;
                }
                ParticleKind::Steam => {
                    if self.fluid_splats.len() < MAX_FLUID_SPLATS {
                        self.fluid_splats.push(FluidSplatGpu {
                            pos: [px, py],
                            radius: 44.0,
                            kind: 5,
                            speed: 0.0,
                            weight: 0.30,
                        });
                    }
                    continue;
                }
                _ => {}
            }
            if self.instances.len() + 140 >= MAX_INSTANCES {
                continue;
            }
            let (sx, sy, ca, cb, kind, rot, glow) = match pkind {
                ParticleKind::Fire => {
                    if self.fluid_splats.len() < MAX_FLUID_SPLATS {
                        self.fluid_splats.push(FluidSplatGpu {
                            pos: [px, py],
                            radius: 34.0,
                            kind: 6,
                            speed: 0.0,
                            weight: 0.34,
                        });
                    }
                    (19.0, 32.0, [1.0, 0.38, 0.06, 0.88], [1.0, 0.94, 0.52, 1.0], 11u32, 0.0, 1.45)
                }
                ParticleKind::BlueFire => {
                    if self.fluid_splats.len() < MAX_FLUID_SPLATS {
                        self.fluid_splats.push(FluidSplatGpu {
                            pos: [px, py],
                            radius: 40.0,
                            kind: 6,
                            speed: 0.0,
                            weight: 0.42,
                        });
                    }
                    (22.0, 36.0, [0.08, 0.56, 1.0, 0.95], [0.76, 0.98, 1.0, 1.0], 11u32, 0.0, 2.35)
                }
                ParticleKind::IceShard => (16.0, 16.0, [0.46, 0.88, 1.0, 0.96], [0.96, 1.0, 1.0, 1.0], 9u32, sim.time * 4.0 + (pi as f32), 0.75),
                ParticleKind::Ember => (9.0, 9.0, [1.0, 0.52, 0.15, 0.85], [1.0, 0.90, 0.50, 1.0], 0u32, 0.0, 1.1),
                ParticleKind::Spark => (10.0, 10.0, [1.0, 0.96, 0.55, 0.95], [1.0, 1.0, 1.0, 1.0], 0u32, 0.0, 2.0),
                ParticleKind::Debris => (13.0, 13.0, [0.54, 0.50, 0.45, 0.96], [0.80, 0.76, 0.70, 1.0], 9u32, sim.time * 3.0 + (pi as f32) * 1.7, 0.10),
                _ => continue,
            };
            self.instances.push(InstanceGpu {
                pos: [px, py],
                size: [sx, sy],
                color_a: ca,
                color_b: cb,
                rot,
                kind,
                aux: glow,
                _pad: 0.0,
            });
            if pkind == ParticleKind::BlueFire {
                push_light(px, py, 140.0, 0.55, [ca[0], ca[1], ca[2]]);
            }
        }

        // Physical Fractured TerrainChunks with exact material textures & aspect ratios (kind 10)
        for b in &sim.boulders {
            let col = match b.material {
                Material::Soil => [0.46, 0.33, 0.22, 1.0],
                Material::Stone => [0.54, 0.57, 0.64, 1.0],
                Material::Ice => [0.54, 0.92, 1.0, 0.92],
                Material::Metal => [0.60, 0.66, 0.76, 1.0],
                Material::Wood => [0.56, 0.36, 0.18, 1.0],
                Material::CorrodedStone => [0.36, 0.48, 0.30, 1.0],
                Material::Briar => [0.22, 0.52, 0.20, 1.0],
                _ => [0.52, 0.52, 0.56, 1.0],
            };
            let mat_code = (b.material as u8 as f32) + if b.is_magma { 10.0 } else { 0.0 };
            self.instances.push(InstanceGpu {
                pos: [b.x, b.y],
                size: [b.half_w * 2.25, b.half_h * 2.25],
                color_a: col,
                color_b: [1.0, 0.85, 0.5, 1.0],
                rot: b.angle,
                kind: 10,
                aux: mat_code,
                _pad: 0.0,
            });
            if b.is_magma {
                push_light(b.x, b.y, 170.0, 1.1, [1.0, 0.40, 0.10]);
            }
        }

        // Projectiles: Bolt(7 comet), Orb(8 pulsing), RuneTrap(14 sub=6)
        for p in &sim.projectiles {
            match p.kind {
                ProjectileKind::RuneTrap => {
                    self.instances.push(InstanceGpu {
                        pos: [p.x, p.y],
                        size: [92.0, 92.0],
                        color_a: [p.color[0], p.color[1], p.color[2], 0.72],
                        color_b: [1.0; 4],
                        rot: 0.0,
                        kind: 14,
                        aux: 6.0,
                        _pad: 0.0,
                    });
                    if let Some(&prim_r) = p.segment.effects.first() {
                        self.instances.push(InstanceGpu {
                            pos: [p.x, p.y],
                            size: [26.0, 26.0],
                            color_a: [p.color[0], p.color[1], p.color[2], 0.94],
                            color_b: [0.98, 0.96, 1.0, 1.0],
                            rot: 0.0,
                            kind: 17,
                            aux: rune_glyph_id(prim_r) as f32,
                            _pad: 0.0,
                        });
                    }
                }
                ProjectileKind::Orb => {
                    let pc = resonance_shift_color(p.color, p.segment.effects.first().copied(), p.tier);
                    self.instances.push(InstanceGpu {
                        pos: [p.x, p.y],
                        size: [p.radius * 3.2, p.radius * 3.2],
                        color_a: [pc[0], pc[1], pc[2], 0.96],
                        color_b: [1.0, 1.0, 1.0, 1.0],
                        rot: sim.time * (2.0 + 0.8 * ((p.tier.saturating_sub(1)) as f32)),
                        kind: 8,
                        aux: 1.6 + 0.35 * ((p.tier.saturating_sub(1)) as f32),
                        _pad: 0.0,
                    });
                    if p.tier >= 2 {
                        let rc = resonance_ring_color(p.tier);
                        self.instances.push(InstanceGpu {
                            pos: [p.x, p.y],
                            size: [p.radius * 3.9, p.radius * 3.9],
                            color_a: [rc[0], rc[1], rc[2], 0.68],
                            color_b: [1.0; 4],
                            rot: -sim.time * 3.2,
                            kind: 19,
                            aux: p.tier as f32,
                            _pad: 0.0,
                        });
                    }
                }
                ProjectileKind::Boomerang => {
                    self.instances.push(InstanceGpu {
                        pos: [p.x, p.y],
                        size: [p.radius * 3.0, p.radius * 3.0],
                        color_a: [p.color[0], p.color[1], p.color[2], 0.98],
                        color_b: [1.0, 1.0, 1.0, 1.0],
                        rot: sim.time * 18.0,
                        kind: 17,
                        aux: rune_glyph_id(Rune::Boomerang) as f32,
                        _pad: 0.0,
                    });
                }
                ProjectileKind::Meteor => {
                    self.instances.push(InstanceGpu {
                        pos: [p.x, p.y],
                        size: [p.radius * 3.8, p.radius * 3.8],
                        color_a: [p.color[0], p.color[1], p.color[2], 0.98],
                        color_b: [1.0, 0.94, 0.62, 1.0],
                        rot: p.vy.atan2(p.vx),
                        kind: 7,
                        aux: 2.3,
                        _pad: 0.0,
                    });
                    let spd = p.vx.hypot(p.vy).max(1.0);
                    let dir_x = p.vx / spd;
                    let dir_y = p.vy / spd;
                    let mut hit_pt = None;
                    for step in 1..=40 {
                        let px = p.x + dir_x * (step as f32 * 20.0);
                        let py = p.y + dir_y * (step as f32 * 20.0);
                        if px < 0.0 || px > WORLD_W || py < 0.0 || py > WORLD_H {
                            break;
                        }
                        if sim.terrain.is_solid_world(px, py) {
                            hit_pt = Some((px, py));
                            break;
                        }
                    }
                    if let Some((hx, hy)) = hit_pt {
                        let pulse = 0.80 + 0.20 * (sim.time * 14.0).sin().abs();
                        self.instances.push(InstanceGpu {
                            pos: [hx, hy],
                            size: [74.0 * pulse, 74.0 * pulse],
                            color_a: [1.0, 0.34, 0.12, 0.85],
                            color_b: [1.0, 0.88, 0.36, 0.95],
                            rot: sim.time * 4.0,
                            kind: 14,
                            aux: 8.0,
                            _pad: 0.0,
                        });
                    }
                }
                ProjectileKind::Tether => {
                    self.instances.push(InstanceGpu {
                        pos: [p.x, p.y],
                        size: [p.radius * 3.6, p.radius * 1.9],
                        color_a: [0.42, 0.92, 1.0, 0.98],
                        color_b: [1.0; 4],
                        rot: p.vy.atan2(p.vx),
                        kind: 7,
                        aux: 2.0,
                        _pad: 0.0,
                    });
                }
                _ => {
                    let ang = p.vy.atan2(p.vx);
                    self.instances.push(InstanceGpu {
                        pos: [p.x, p.y],
                        size: [p.radius * 4.4, p.radius * 2.3],
                        color_a: [p.color[0], p.color[1], p.color[2], 0.98],
                        color_b: [1.0, 1.0, 1.0, 1.0],
                        rot: ang,
                        kind: 7,
                        aux: 1.9,
                        _pad: 0.0,
                    });
                }
            }
            push_light(p.x, p.y, 190.0, 1.0, p.color);
        }

        // Beams: wavy plasma core + impact flash at endpoint
        for b in &sim.beams {
            let dx = b.x1 - b.x0;
            let dy = b.y1 - b.y0;
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            let alpha = (b.life / b.max_life).clamp(0.0, 1.0);
            self.instances.push(InstanceGpu {
                pos: [(b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5],
                size: [len, 22.0 * alpha + 7.0],
                color_a: [b.color[0], b.color[1], b.color[2], alpha],
                color_b: [1.0; 4],
                rot: dy.atan2(dx),
                kind: 3,
                aux: 1.8,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [b.x1, b.y1],
                size: [34.0 * alpha + 12.0; 2],
                color_a: [b.color[0], b.color[1], b.color[2], alpha],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 0,
                aux: 2.5,
                _pad: 0.0,
            });
            push_light((b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5, 260.0, 1.2 * alpha, b.color);
        }

        // ActiveBeams: thin charging telegraph ray (0.12s) -> full wavy plasma beam (0.22s)
        for b in &sim.active_beams {
            let dx = b.x1 - b.x0;
            let dy = b.y1 - b.y0;
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            let rot = dy.atan2(dx);
            let bc = resonance_shift_color(b.color, b.segment.effects.first().copied(), b.tier);
            if b.is_telegraph() {
                let charge = (1.0 - b.telegraph_left / crate::sim::BEAM_TELEGRAPH_TIME).clamp(0.0, 1.0);
                let alpha = 0.45 + 0.45 * charge;
                self.instances.push(InstanceGpu {
                    pos: [(b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5],
                    size: [len, (4.5 + 3.5 * charge) * (1.0 + 0.18 * ((b.tier.saturating_sub(1)) as f32))],
                    color_a: [bc[0], bc[1], bc[2], alpha],
                    color_b: [1.0, 0.98, 0.90, alpha],
                    rot,
                    kind: 3,
                    aux: 1.2,
                    _pad: 0.0,
                });
                // Charging flare at caster staff tip
                self.instances.push(InstanceGpu {
                    pos: [b.x0, b.y0],
                    size: [14.0 + 14.0 * charge; 2],
                    color_a: [b.color[0], b.color[1], b.color[2], alpha],
                    color_b: [1.0; 4],
                    rot: 0.0,
                    kind: 0,
                    aux: 2.0,
                    _pad: 0.0,
                });
                push_light(b.x0, b.y0, 140.0, 0.75 * alpha, b.color);
            } else {
                let alpha = (b.active_left / crate::sim::BEAM_ACTIVE_TIME).clamp(0.0, 1.0);
                self.instances.push(InstanceGpu {
                    pos: [(b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5],
                    size: [len, 22.0 * alpha + 7.0],
                    color_a: [b.color[0], b.color[1], b.color[2], alpha],
                    color_b: [1.0; 4],
                    rot,
                    kind: 3,
                    aux: 1.8,
                    _pad: 0.0,
                });
                self.instances.push(InstanceGpu {
                    pos: [b.x1, b.y1],
                    size: [34.0 * alpha + 12.0; 2],
                    color_a: [b.color[0], b.color[1], b.color[2], alpha],
                    color_b: [1.0; 4],
                    rot: 0.0,
                    kind: 0,
                    aux: 2.5,
                    _pad: 0.0,
                });
                push_light((b.x0 + b.x1) * 0.5, (b.y0 + b.y1) * 0.5, 260.0, 1.2 * alpha, b.color);
            }
        }

        // Jagged Lightning Arcs (kind 3, aux = 2.5)
        for arc in &sim.fields.lightning_arcs {
            let dx = arc.x1 - arc.x0;
            let dy = arc.y1 - arc.y0;
            let len = (dx * dx + dy * dy).sqrt().max(1.0);
            let alpha = (arc.life / 0.24).clamp(0.0, 1.0);
            self.instances.push(InstanceGpu {
                pos: [(arc.x0 + arc.x1) * 0.5, (arc.y0 + arc.y1) * 0.5],
                size: [len, 14.0],
                color_a: [0.82, 0.94, 1.0, alpha],
                color_b: [1.0; 4],
                rot: dy.atan2(dx),
                kind: 3,
                aux: 2.5,
                _pad: 0.0,
            });
            push_light(arc.x1, arc.y1, 200.0, 1.1 * alpha, [0.8, 0.92, 1.0]);
        }

        for man in &sim.mandalas {
            let alpha = (man.life / man.max_life).clamp(0.0, 1.0);
            self.instances.push(InstanceGpu {
                pos: [man.x, man.y],
                size: [man.radius * 2.2, man.radius * 2.2],
                color_a: [man.color_a[0], man.color_a[1], man.color_a[2], alpha],
                color_b: [man.color_b[0], man.color_b[1], man.color_b[2], alpha],
                rot: 0.0,
                kind: if man.dual_weave { 2 } else { 1 },
                aux: 1.0,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [man.x, man.y],
                size: [man.radius * 0.95, man.radius * 0.95],
                color_a: [man.color_a[0], man.color_a[1], man.color_a[2], alpha * 0.95],
                color_b: [man.color_b[0], man.color_b[1], man.color_b[2], alpha],
                rot: 0.0,
                kind: 17,
                aux: rune_glyph_id(man.primary_rune) as f32,
                _pad: 0.0,
            });
            push_light(man.x, man.y, 240.0, 1.3 * alpha, man.color_b);
        }

        for fl in &sim.clash_flashes {
            let a = (fl.life / 0.35).clamp(0.0, 1.0);
            self.instances.push(InstanceGpu {
                pos: [fl.x, fl.y],
                size: [fl.radius * 2.5, fl.radius * 2.5],
                color_a: [fl.color[0], fl.color[1], fl.color[2], a],
                color_b: [1.0; 4],
                rot: 0.0,
                kind: 0,
                aux: 2.6,
                _pad: 0.0,
            });
            push_light(fl.x, fl.y, 300.0, 1.6 * a, fl.color);
        }

        // GUI-only visual events: Warp afterimages, spatial portals, 4 manipulator VFX
        for ev in &sim.visual_events {
            match ev {
                VisualEvent::WarpAfterimage { x, y, to_x, to_y, facing, color, life, max_life } => {
                    let frac = (*life / max_life.max(0.01)).clamp(0.0, 1.0);
                    self.instances.push(InstanceGpu {
                        pos: [*x, *y - 4.0],
                        size: [50.0, 60.0],
                        color_a: [color[0] * 0.55 + 0.45, color[1] * 0.45 + 0.35, 1.0, 0.65 * frac],
                        color_b: [0.88, 0.78, 1.0, 0.0],
                        rot: 0.0,
                        kind: 6,
                        aux: *facing,
                        _pad: 0.0,
                    });
                    let dx = *to_x - *x;
                    let dy = *to_y - *y;
                    let dist = dx.hypot(dy);
                    let ribbon_a = ((frac - 0.42) / 0.58).clamp(0.0, 1.0);
                    if dist >= 24.0 && ribbon_a > 0.01 {
                        self.instances.push(InstanceGpu {
                            pos: [(*x + *to_x) * 0.5, (*y + *to_y) * 0.5],
                            size: [dist, 12.0 * ribbon_a + 3.0],
                            color_a: [0.58, 0.44, 1.0, 0.88 * ribbon_a],
                            color_b: [0.95, 0.92, 1.0, ribbon_a],
                            rot: dy.atan2(dx),
                            kind: 3,
                            aux: 1.8,
                            _pad: 0.0,
                        });
                        let arr_sz = 26.0 + (1.0 - ribbon_a) * 44.0;
                        self.instances.push(InstanceGpu {
                            pos: [*to_x, *to_y - 2.0],
                            size: [arr_sz, arr_sz],
                            color_a: [0.68, 0.88, 1.0, 0.90 * ribbon_a],
                            color_b: [1.0, 0.96, 1.0, ribbon_a],
                            rot: sim.time * 5.0,
                            kind: 4,
                            aux: 0.12,
                            _pad: 0.0,
                        });
                    }
                }
                VisualEvent::PortalFlash { x, y, radius, color, life, max_life } => {
                    let frac = (*life / max_life.max(0.01)).clamp(0.0, 1.0);
                    let grow = 0.75 + (1.0 - frac) * 0.55;
                    self.instances.push(InstanceGpu {
                        pos: [*x, *y],
                        size: [radius * 2.0 * grow, radius * 2.0 * grow],
                        color_a: [color[0], color[1], color[2], frac],
                        color_b: [0.95, 0.98, 1.0, frac],
                        rot: sim.time * 4.0,
                        kind: 13,
                        aux: 0.0,
                        _pad: 0.0,
                    });
                    push_light(*x, *y, 200.0, 1.3 * frac, *color);
                }
                VisualEvent::ManipVfx { kind, x0, y0, x1, y1, radius, color, life, max_life } => {
                    let frac = (*life / max_life.max(0.01)).clamp(0.0, 1.0);
                    let rot = if *kind == 1 || *kind == 3 {
                        (y1 - y0).atan2(x1 - x0)
                    } else {
                        sim.time * 2.5
                    };
                    let grow = if *kind == 2 { 0.5 + (1.0 - frac) * 0.8 } else { 1.0 };
                    let sub_vfx = if *kind <= 3 { *kind as f32 } else { 13.0 };
                    self.instances.push(InstanceGpu {
                        pos: [*x0, *y0],
                        size: [radius * 2.0 * grow, radius * 2.0 * grow],
                        color_a: [color[0], color[1], color[2], frac * 0.92],
                        color_b: [1.0, 0.96, 0.85, frac],
                        rot,
                        kind: 14,
                        aux: sub_vfx,
                        _pad: 0.0,
                    });
                    push_light(*x0, *y0, radius * 1.4, 0.9 * frac, *color);
                }
                VisualEvent::RuneWeave { mage_id, x, y, rune, buf_len, color, life, max_life, tier } => {
                    let frac = (*life / max_life.max(0.01)).clamp(0.0, 1.0);
                    if *tier >= 2 {
                        let rc = resonance_ring_color(*tier);
                        let r_sz = (24.0 + 18.0 * (1.0 - frac)) * (1.0 + 0.16 * ((*tier - 1) as f32));
                        self.instances.push(InstanceGpu {
                            pos: [*x, *y],
                            size: [r_sz, r_sz],
                            color_a: [rc[0], rc[1], rc[2], 0.82 * frac],
                            color_b: [1.0, 0.96, 0.85, frac],
                            rot: sim.time * 4.5,
                            kind: 19,
                            aux: *tier as f32,
                            _pad: 0.0,
                        });
                    }
                    let (mx, my, aim_a) = sim
                        .mages
                        .get(*mage_id)
                        .map(|m| (m.x, m.y, m.aim_angle))
                        .unwrap_or((*x, *y, 0.0));
                    let is_mythic = (*rune as usize) >= 69;
                    let slot_idx = (*buf_len as usize).saturating_sub(1);
                    let orbit_ang = sim.time * 2.2 + (slot_idx as f32) * 0.62;
                    let orb_r = 34.0 + (slot_idx as f32).min(15.0) * 0.9;
                    let tx = mx + orbit_ang.cos() * orb_r;
                    let ty = my - 10.0 + orbit_ang.sin() * orb_r * 0.72;
                    let sx = mx + aim_a.cos() * 20.0;
                    let sy = my - 4.0 + aim_a.sin() * 20.0;
                    let col = if is_mythic { [0.92, 0.62, 1.0] } else { *color };
                    // Energy spark arc from staff crystal to orbital rune slot
                    for k in 0..4 {
                        let t = (k as f32 + 1.0) * 0.25;
                        let px = sx + (tx - sx) * t;
                        let py = sy + (ty - sy) * t - (t * (1.0 - t)) * 18.0;
                        self.instances.push(InstanceGpu {
                            pos: [px, py],
                            size: [7.5 * frac + 2.5, 7.5 * frac + 2.5],
                            color_a: [col[0], col[1], col[2], 0.85 * frac],
                            color_b: [1.0, 0.96, 0.82, frac],
                            rot: 0.0,
                            kind: 0,
                            aux: 1.5,
                            _pad: 0.0,
                        });
                    }
                    // Pop-in glyph flash + 5 category sparks
                    let flash_sz = (if is_mythic { 34.0 } else { 24.0 }) * (0.65 + (1.0 - frac) * 0.65);
                    self.instances.push(InstanceGpu {
                        pos: [tx, ty],
                        size: [flash_sz, flash_sz],
                        color_a: [col[0], col[1], col[2], 0.90 * frac],
                        color_b: [1.0, 0.94, 0.72, frac],
                        rot: sim.time * 3.5,
                        kind: 13,
                        aux: 0.0,
                        _pad: 0.0,
                    });
                    for si in 0..5 {
                        let a = (si as f32) * (std::f32::consts::TAU / 5.0) + (*buf_len as f32);
                        let d = (1.0 - frac) * 22.0 + 4.0;
                        self.instances.push(InstanceGpu {
                            pos: [tx + a.cos() * d, ty + a.sin() * d],
                            size: [5.5 * frac + 1.5, 5.5 * frac + 1.5],
                            color_a: [col[0], col[1], col[2], 0.88 * frac],
                            color_b: [1.0, 0.95, 0.85, frac],
                            rot: 0.0,
                            kind: 0,
                            aux: 1.3,
                            _pad: 0.0,
                        });
                    }
                    push_light(tx, ty, if is_mythic { 145.0 } else { 95.0 }, 0.75 * frac, col);
                }
                VisualEvent::RunePop { mage_id, x, y, rune, buf_len_after, color, life, max_life } => {
                    let frac = (*life / max_life.max(0.01)).clamp(0.0, 1.0);
                    let prog = 1.0 - frac;
                    let (mx, my) = sim.mages.get(*mage_id).map(|m| (m.x, m.y)).unwrap_or((*x, *y));
                    let rev_ang = sim.time * 2.2 + (*buf_len_after as f32) * 0.62 - prog * 1.35;
                    let orb_r = 32.0 + (*buf_len_after as f32).min(15.0) * 0.9 + prog * 22.0;
                    let tx = mx + rev_ang.cos() * orb_r;
                    let ty = my - 10.0 + rev_ang.sin() * orb_r * 0.72 - prog * 8.0;
                    let gsz = (18.0 * frac + 4.0).max(4.0);
                    self.instances.push(InstanceGpu {
                        pos: [tx, ty],
                        size: [gsz, gsz],
                        color_a: [color[0], color[1], color[2], 0.92 * frac],
                        color_b: [1.0, 0.96, 0.90, frac],
                        rot: -prog * 2.4,
                        kind: 17,
                        aux: rune_glyph_id(*rune) as f32,
                        _pad: 0.0,
                    });
                    let ring_sz = 14.0 + prog * 30.0;
                    self.instances.push(InstanceGpu {
                        pos: [tx, ty],
                        size: [ring_sz, ring_sz],
                        color_a: [color[0], color[1], color[2], 0.74 * frac],
                        color_b: [0.92, 0.96, 1.0, frac],
                        rot: -sim.time * 3.0,
                        kind: 4,
                        aux: 0.13,
                        _pad: 0.0,
                    });
                    for si in 0..5 {
                        let a = (si as f32) * (std::f32::consts::TAU / 5.0) + rev_ang;
                        let d = prog * 24.0 + 3.0;
                        self.instances.push(InstanceGpu {
                            pos: [tx + a.cos() * d, ty + a.sin() * d - prog * 6.0],
                            size: [5.0 * frac + 1.5, 5.0 * frac + 1.5],
                            color_a: [color[0] * 0.8 + 0.2, color[1] * 0.8 + 0.2, color[2] * 0.8 + 0.2, 0.85 * frac],
                            color_b: [1.0, 1.0, 1.0, frac],
                            rot: 0.0,
                            kind: 0,
                            aux: 1.3,
                            _pad: 0.0,
                        });
                    }
                }
                VisualEvent::SpellClear { mage_id, x, y, count, life, max_life } => {
                    let frac = (*life / max_life.max(0.01)).clamp(0.0, 1.0);
                    let prog = 1.0 - frac;
                    let (mx, my, aim_a) = sim
                        .mages
                        .get(*mage_id)
                        .map(|m| (m.x, m.y, m.aim_angle))
                        .unwrap_or((*x, *y, 0.0));
                    let scale_c = ((*count as f32).clamp(1.0, 16.0) / 8.0).clamp(0.5, 1.6);
                    let ring_sz = 34.0 + prog * (68.0 * scale_c);
                    self.instances.push(InstanceGpu {
                        pos: [mx, my - 8.0],
                        size: [ring_sz, ring_sz],
                        color_a: [0.64, 0.14, 0.44, 0.84 * frac],
                        color_b: [0.95, 0.30, 0.56, frac],
                        rot: -sim.time * 3.2,
                        kind: 4,
                        aux: 0.14,
                        _pad: 0.0,
                    });
                    let n_shards = ((*count as usize) * 2).clamp(5, 22);
                    for si in 0..n_shards {
                        let a = (si as f32) * (std::f32::consts::TAU / n_shards as f32) + 0.21;
                        let spd = 28.0 + ((si % 3) as f32) * 14.0;
                        let d = 18.0 + prog * spd * (0.75 + 0.35 * scale_c);
                        let sz = (8.5 + (si % 2) as f32 * 3.0) * (0.45 + 0.55 * frac);
                        self.instances.push(InstanceGpu {
                            pos: [mx + a.cos() * d, my - 8.0 + a.sin() * d * 0.82 + prog * 18.0],
                            size: [sz, sz * 1.25],
                            color_a: [0.76, 0.34, 0.82, 0.82 * frac],
                            color_b: [1.0, 0.62, 0.78, frac],
                            rot: a + prog * 5.2,
                            kind: 14,
                            aux: 21.0,
                            _pad: 0.0,
                        });
                    }
                    let sx = mx + aim_a.cos() * 38.0;
                    let sy = my - 4.0 + aim_a.sin() * 38.0;
                    for wi in 0..3 {
                        self.instances.push(InstanceGpu {
                            pos: [sx + (wi as f32 - 1.0) * 7.0, sy - prog * (16.0 + wi as f32 * 8.0)],
                            size: [10.0 + prog * 10.0, 10.0 + prog * 10.0],
                            color_a: [0.46, 0.24, 0.52, 0.48 * frac],
                            color_b: [0.85, 0.45, 0.62, 0.35 * frac],
                            rot: 0.0,
                            kind: 0,
                            aux: 0.4,
                            _pad: 0.0,
                        });
                    }
                }
                VisualEvent::SpellCast { mage_id, x, y, dir_x, dir_y, rune_count, max_tier, primary_rune, color, life, max_life } => {
                    let frac = (*life / max_life.max(0.01)).clamp(0.0, 1.0);
                    let prog = 1.0 - frac;
                    let (mx, my) = sim.mages.get(*mage_id).map(|m| (m.x, m.y)).unwrap_or((*x, *y));
                    let cx = mx + *dir_x * 32.0;
                    let cy = my - 4.0 + *dir_y * 32.0;
                    let aim_rot = dir_y.atan2(*dir_x);
                    let tier_lvl = if *rune_count >= 8 || *max_tier >= 3 {
                        3.0_f32
                    } else if *rune_count >= 4 || *max_tier >= 2 {
                        2.0_f32
                    } else {
                        1.0_f32
                    };
                    let col_b = if *max_tier >= 2 { resonance_ring_color(*max_tier) } else { [1.0, 0.95, 0.80] };
                    if prog < 0.32 {
                        let c_t = (1.0 - prog / 0.32).clamp(0.0, 1.0);
                        let n_dots = (*rune_count as usize).clamp(2, 10);
                        for di in 0..n_dots {
                            let a = (di as f32) * (std::f32::consts::TAU / n_dots as f32) + prog * 6.0;
                            let r_in = 30.0 * c_t;
                            self.instances.push(InstanceGpu {
                                pos: [cx + a.cos() * r_in, cy + a.sin() * r_in],
                                size: [8.0 * c_t + 3.0, 8.0 * c_t + 3.0],
                                color_a: [color[0], color[1], color[2], 0.92 * c_t],
                                color_b: [1.0; 4],
                                rot: 0.0,
                                kind: 0,
                                aux: 1.8,
                                _pad: 0.0,
                            });
                        }
                    }
                    let base_sz = match tier_lvl as u32 {
                        1 => 42.0,
                        2 => 64.0,
                        _ => 92.0 + (*rune_count as f32 - 4.0).max(0.0) * 2.8,
                    };
                    let grow = 0.72 + prog * 0.58;
                    self.instances.push(InstanceGpu {
                        pos: [cx, cy],
                        size: [base_sz * grow, base_sz * grow],
                        color_a: [color[0], color[1], color[2], 0.92 * frac],
                        color_b: [col_b[0], col_b[1], col_b[2], frac],
                        rot: aim_rot,
                        kind: 20,
                        aux: tier_lvl,
                        _pad: 0.0,
                    });
                    self.instances.push(InstanceGpu {
                        pos: [cx, cy],
                        size: [base_sz * 0.38 * grow, base_sz * 0.38 * grow],
                        color_a: [color[0], color[1], color[2], 0.88 * frac],
                        color_b: [1.0, 0.96, 0.88, frac],
                        rot: 0.0,
                        kind: 17,
                        aux: rune_glyph_id(*primary_rune) as f32,
                        _pad: 0.0,
                    });
                    if tier_lvl >= 2.0 {
                        self.instances.push(InstanceGpu {
                            pos: [cx + *dir_x * 16.0, cy + *dir_y * 16.0],
                            size: [base_sz * 0.95 * grow, base_sz * 0.72 * grow],
                            color_a: [col_b[0], col_b[1], col_b[2], 0.76 * frac],
                            color_b: [1.0; 4],
                            rot: aim_rot,
                            kind: 14,
                            aux: 1.0,
                            _pad: 0.0,
                        });
                    }
                    let light_rad = 150.0 + tier_lvl * 70.0;
                    let light_int = (0.75 + tier_lvl * 0.42) * frac;
                    push_light(cx, cy, light_rad, light_int, if tier_lvl >= 3.0 { col_b } else { *color });
                }
                VisualEvent::ShieldBreak { x, y, tier, color, life, max_life } => {
                    let frac = (*life / max_life.max(0.01)).clamp(0.0, 1.0);
                    let prog = 1.0 - frac;
                    let n_shards = 8usize + (*tier as usize).clamp(1, 4);
                    for si in 0..n_shards {
                        let a = (si as f32) * (std::f32::consts::TAU / n_shards as f32) + 0.18;
                        let spd = 52.0 + ((si % 3) as f32) * 18.0;
                        let d = 16.0 + prog * spd;
                        let sz = (11.0 + (*tier as f32) * 1.4) * (0.45 + 0.55 * frac);
                        self.instances.push(InstanceGpu {
                            pos: [*x + a.cos() * d, *y - 2.0 + a.sin() * d + prog * 22.0],
                            size: [sz, sz],
                            color_a: [color[0], color[1], color[2], 0.94 * frac],
                            color_b: [1.0, 0.96, 0.85, frac],
                            rot: a + prog * 6.0,
                            kind: 14,
                            aux: 21.0,
                            _pad: 0.0,
                        });
                    }
                    push_light(*x, *y, 210.0, 1.25 * frac, *color);
                }
                VisualEvent::SoulLinkPulse { x0, y0, x1, y1, color, life, max_life } => {
                    let frac = (*life / max_life.max(0.01)).clamp(0.0, 1.0);
                    let prog = 1.0 - frac;
                    let px = *x0 + (*x1 - *x0) * prog;
                    let py = *y0 + (*y1 - *y0) * prog;
                    self.instances.push(InstanceGpu {
                        pos: [px, py],
                        size: [22.0, 22.0],
                        color_a: [color[0], color[1], color[2], 0.96 * frac],
                        color_b: [1.0, 0.94, 1.0, frac],
                        rot: 0.0,
                        kind: 0,
                        aux: 2.2,
                        _pad: 0.0,
                    });
                    push_light(px, py, 120.0, 0.85 * frac, *color);
                }
                VisualEvent::ShieldRipple { x, y, tier, color, life, max_life } => {
                    let frac = (*life / max_life.max(0.01)).clamp(0.0, 1.0);
                    let expand = 1.0 - frac;
                    let base_sz = 72.0 + (*tier as f32) * 7.0;
                    let sz = base_sz + expand * 34.0;
                    self.instances.push(InstanceGpu {
                        pos: [*x, *y - 2.0],
                        size: [sz, sz],
                        color_a: [color[0], color[1], color[2], 0.92 * frac],
                        color_b: [1.0, 0.96, 0.85, frac],
                        rot: expand * 1.4,
                        kind: 4,
                        aux: 0.11,
                        _pad: 0.0,
                    });
                }
                VisualEvent::HealBurst { x, y, tier, life, max_life } => {
                    let frac = (*life / max_life.max(0.01)).clamp(0.0, 1.0);
                    let prog = 1.0 - frac;
                    let t_f = (*tier).clamp(1, 4) as f32;
                    let spark_cnt = 4usize + (*tier as usize).clamp(1, 4) * 4;
                    for si in 0..spark_cnt {
                        let a = (si as f32) * std::f32::consts::TAU / (spark_cnt as f32) + prog * 2.2;
                        let rad = 18.0 + t_f * 4.5 + prog * (16.0 + t_f * 5.0);
                        let rise = prog * (34.0 + t_f * 10.0) + ((si % 3) as f32) * 7.0;
                        let is_gold = (*tier >= 2) && (si % 2 == 1);
                        let col = if is_gold { [1.0, 0.88, 0.36, 0.95 * frac] } else { [0.24, 0.98, 0.56, 0.95 * frac] };
                        let ssz = 7.5 + t_f * 1.5;
                        self.instances.push(InstanceGpu {
                            pos: [*x + a.cos() * rad, *y + 10.0 - rise + a.sin() * 6.0],
                            size: [ssz, ssz],
                            color_a: col,
                            color_b: [0.95, 1.0, 0.86, frac],
                            rot: a,
                            kind: 0,
                            aux: 1.5,
                            _pad: 0.0,
                        });
                    }
                    // Rising renewal ring (and double emerald-gold wave for 3x-4x!)
                    let r1 = 44.0 + prog * (42.0 + t_f * 12.0);
                    self.instances.push(InstanceGpu {
                        pos: [*x, *y - 4.0],
                        size: [r1, r1],
                        color_a: [0.22, 0.98, 0.54, 0.80 * frac],
                        color_b: [0.98, 0.88, 0.38, frac],
                        rot: prog * 2.0,
                        kind: 4,
                        aux: 0.09,
                        _pad: 0.0,
                    });
                    if *tier >= 3 {
                        let r2 = 30.0 + prog * (68.0 + t_f * 14.0);
                        self.instances.push(InstanceGpu {
                            pos: [*x, *y - 4.0],
                            size: [r2, r2],
                            color_a: [1.0, 0.86, 0.32, 0.88 * frac],
                            color_b: [0.35, 1.0, 0.65, frac],
                            rot: -prog * 2.6,
                            kind: 4,
                            aux: 0.075,
                            _pad: 0.0,
                        });
                    }
                }
                VisualEvent::Popup { .. }
                | VisualEvent::CombatNumber { .. }
                | VisualEvent::TerrainImpact { .. } => {}
            }
        }

        // Central Arcane Crystal (v3.6.0): rotating faceted crystal + HDR glow + thin HP bar
        if let Some(ref c) = sim.arcane_crystal {
            if c.active {
                let hp_frac = (c.hp / c.max_hp.max(1.0)).clamp(0.0, 1.0);
                let pulse = 0.85 + 0.15 * (sim.time * 4.5).sin();
                // Rotating faceted crystal body (kind 18)
                self.instances.push(InstanceGpu {
                    pos: [c.x, c.y],
                    size: [c.radius * 3.1, c.radius * 3.1],
                    color_a: [0.34, 0.86, 1.0, 0.96],
                    color_b: [0.92, 0.58, 1.0, 1.0],
                    rot: 0.0,
                    kind: 18,
                    aux: 0.65 + 0.45 * pulse,
                    _pad: 0.0,
                });
                push_light(c.x, c.y, 260.0, 1.45 * pulse, [0.38, 0.86, 1.0]);

                // Thin HP bar above the crystal
                let bar_w = 54.0_f32;
                let bar_h = 5.5_f32;
                let bar_y = c.y - c.radius - 14.0;
                self.instances.push(InstanceGpu {
                    pos: [c.x, bar_y],
                    size: [bar_w + 2.0, bar_h + 2.0],
                    color_a: [0.05, 0.07, 0.12, 0.85],
                    color_b: [0.05, 0.07, 0.12, 0.85],
                    rot: 0.0,
                    kind: 5,
                    aux: 0.0,
                    _pad: 0.0,
                });
                let fill_w = (bar_w * hp_frac).max(1.0);
                self.instances.push(InstanceGpu {
                    pos: [c.x - (bar_w - fill_w) * 0.5, bar_y],
                    size: [fill_w, bar_h],
                    color_a: [0.38, 0.94, 1.0, 0.96],
                    color_b: [0.85, 0.55, 1.0, 0.96],
                    rot: 0.0,
                    kind: 5,
                    aux: 0.0,
                    _pad: 0.0,
                });
            }
        }

        // Detailed Animated Mages + Status Effects + Arcane Staff + Informative 2D Cursor
        for m in &sim.mages {
            if !m.alive {
                continue;
            }
            let (cape_col_a, cape_col_b) = if m.is_sensei {
                if m.sensei_tier >= 10 {
                    ([0.96, 0.94, 0.86, 0.98], [1.0, 0.90, 0.48, 1.0])
                } else {
                    ([0.89, 0.86, 0.77, 0.96], [1.0, 0.85, 0.36, 1.0])
                }
            } else {
                (
                    [m.color[0] * 0.65, m.color[1] * 0.65, m.color[2] * 0.65, 0.96],
                    [m.color[0] * 1.05, m.color[1] * 1.05, m.color[2] * 1.05, 1.0],
                )
            };
            for k in 1..m.cape.len() {
                let p0 = m.cape[k - 1];
                let p1 = m.cape[k];
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let len = (dx * dx + dy * dy).sqrt().max(1.0);
                self.instances.push(InstanceGpu {
                    pos: [(p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5],
                    size: [len + 6.0, 19.0 - (k as f32) * 1.7],
                    color_a: cape_col_a,
                    color_b: cape_col_b,
                    rot: dy.atan2(dx),
                    kind: 3,
                    aux: 0.0,
                    _pad: 0.0,
                });
            }

            let facing = if m.aim_angle.cos() >= 0.0 { 1.0 } else { -1.0 };
            let tilt = (m.vx / 480.0).clamp(-0.22, 0.22);
            let stretch_y = if !m.grounded {
                1.0 + (-m.vy / 850.0).clamp(-0.10, 0.14)
            } else {
                1.0
            };
            let stretch_x = 1.0 / stretch_y.sqrt();
            let run_bob = if m.grounded && m.vx.abs() > 25.0 {
                (sim.time * 14.0 + m.id as f32).sin().abs() * -3.5
            } else {
                (sim.time * 2.8 + m.id as f32).sin() * 1.0
            };

            let (body_col_a, body_col_b, body_aux) = if m.is_sensei {
                let st = m.sensei_tier.clamp(1, 10);
                let robe = if st >= 10 {
                    [1.0, 0.98, 0.92, 1.0]
                } else {
                    [0.96, 0.93, 0.85, 1.0]
                };
                let eyes = if st >= 10 {
                    [1.0, 0.98, 0.82, m.aim_angle.sin()]
                } else {
                    [1.0, 0.86, 0.30, m.aim_angle.sin()]
                };
                (robe, eyes, facing * (1.0 + st as f32))
            } else {
                (
                    [m.color[0], m.color[1], m.color[2], 1.0],
                    [1.0, 0.96, 0.65, m.aim_angle.sin()],
                    facing,
                )
            };

            self.instances.push(InstanceGpu {
                pos: [m.x, m.y - 4.0 + run_bob],
                size: [50.0 * stretch_x, 60.0 * stretch_y],
                color_a: body_col_a,
                color_b: body_col_b,
                rot: tilt,
                kind: 6,
                aux: body_aux,
                _pad: 0.0,
            });

            // Ceremonial Sensei Golden Runic Halo / Crown (scales T1 -> T10 Sovereign)
            if m.is_sensei {
                let st = m.sensei_tier.clamp(1, 10);
                let tf = (st as f32 - 1.0) / 9.0; // 0.0 at T1 .. 1.0 at T10
                let halo_x = m.x;
                let halo_y = m.y - 36.0 + run_bob;
                let ring_sz = 26.0 + tf * 14.0;
                let ring_alpha = 0.55 + tf * 0.40;
                let gold_core = if st >= 10 {
                    [1.0, 0.97, 0.76, ring_alpha]
                } else {
                    [1.0, 0.86, 0.34, ring_alpha]
                };
                self.instances.push(InstanceGpu {
                    pos: [halo_x, halo_y],
                    size: [ring_sz, ring_sz * 0.42],
                    color_a: gold_core,
                    color_b: [1.0, 0.96, 0.72, 0.95],
                    rot: sim.time * (1.2 + tf * 1.4),
                    kind: 4,
                    aux: 0.12 + tf * 0.06,
                    _pad: 0.0,
                });

                // Runic crown rays (3 at T1 -> 12 at T10)
                let rays = (2 + st as usize).min(12);
                let ray_r = 14.0 + tf * 8.0;
                for ri in 0..rays {
                    let frac = (ri as f32 + 0.5) / (rays as f32);
                    let ang = -std::f32::consts::PI * (0.12 + 0.76 * frac) + (sim.time * 1.8 + ri as f32).sin() * 0.05;
                    let rx = halo_x + ang.cos() * ray_r;
                    let ry = halo_y + ang.sin() * (ray_r * 0.72) - 2.0;
                    let r_len = 6.5 + tf * 5.5 + if ri == rays / 2 { 3.5 } else { 0.0 };
                    self.instances.push(InstanceGpu {
                        pos: [rx, ry],
                        size: [r_len, 2.8 + tf * 1.2],
                        color_a: if st >= 10 { [1.0, 0.98, 0.85, 0.96] } else { [1.0, 0.84, 0.30, 0.86] },
                        color_b: [1.0, 0.98, 0.90, 1.0],
                        rot: ang,
                        kind: 3,
                        aux: 0.0,
                        _pad: 0.0,
                    });
                }

                // T10 Sovereign: Radiant white-gold celestial aura & soft halo light
                if st >= 10 {
                    let pulse = 1.0 + 0.06 * (sim.time * 4.5).sin();
                    self.instances.push(InstanceGpu {
                        pos: [m.x, m.y - 6.0 + run_bob],
                        size: [84.0 * pulse, 84.0 * pulse],
                        color_a: [1.0, 0.96, 0.72, 0.52],
                        color_b: [1.0, 0.99, 0.92, 0.85],
                        rot: -sim.time * 1.6,
                        kind: 4,
                        aux: 0.06,
                        _pad: 0.0,
                    });
                    push_light(m.x, m.y - 10.0, 210.0, 1.10, [1.0, 0.93, 0.68]);
                } else if st >= 7 {
                    push_light(m.x, m.y - 10.0, 145.0, 0.55 + tf * 0.30, [1.0, 0.86, 0.42]);
                }
            }

            // Ornate Carved Arcane Staff with Gold Crown Clasp, Faceted Levitating Crystal & Runic Notches
            let ca = m.aim_angle.cos();
            let sa = m.aim_angle.sin();
            let cast_kick = vfx.cast_recoil.get(m.id).copied().unwrap_or(0.0) * 11.0;
            let recoil_kick = m.hand_glow * 7.0 + cast_kick;
            let staff_cx = m.x + ca * (22.0 - recoil_kick) - sa * 8.0;
            let staff_cy = m.y + sa * (22.0 - recoil_kick) + ca * 8.0 + run_bob * 0.6;
            let is_overcharged = m.statuses.overcharge_timer > 0.0 || m.statuses.leyline_max_bonus > 0.0;
            let tip_col = m
                .rune_buf
                .runes
                .last()
                .map(|r| r.color())
                .unwrap_or(if is_overcharged { [0.45, 0.94, 1.0] } else { [1.0, 0.78, 0.32] });

            self.instances.push(InstanceGpu {
                pos: [staff_cx, staff_cy],
                size: [48.0, 12.0],
                color_a: [0.30, 0.18, 0.10, 1.0],
                color_b: [tip_col[0], tip_col[1], tip_col[2], 1.0],
                rot: m.aim_angle,
                kind: 15,
                aux: m.hand_glow + if is_overcharged { 0.85 } else { 0.0 },
                _pad: 0.0,
            });

            let float_off = (sim.time * 4.5 + m.id as f32).sin() * 2.2;
            let staff_tip_x = m.x + ca * (47.0 - recoil_kick + float_off) - sa * 8.0;
            let staff_tip_y = m.y + sa * (47.0 - recoil_kick + float_off) + ca * 8.0 + run_bob * 0.6;
            let crystal_sz = 14.5 + m.hand_glow * 7.5 + (m.rune_buf.runes.len() as f32).min(16.0) * 0.35;
            self.instances.push(InstanceGpu {
                pos: [staff_tip_x, staff_tip_y],
                size: [crystal_sz * 1.15, crystal_sz * 0.95],
                color_a: [tip_col[0], tip_col[1], tip_col[2], 0.98],
                color_b: if is_overcharged { [1.0, 0.94, 0.52, 1.0] } else { [0.98, 0.98, 1.0, 1.0] },
                rot: m.aim_angle + (sim.time * 1.6).sin() * 0.18,
                kind: 16,
                aux: 1.2 + m.hand_glow * 1.8 + if is_overcharged { 0.7 } else { 0.0 },
                _pad: 0.0,
            });

            if is_overcharged {
                self.instances.push(InstanceGpu {
                    pos: [m.x, m.y - 2.0],
                    size: [74.0, 74.0],
                    color_a: [0.45, 0.94, 1.0, 0.45],
                    color_b: [1.0, 0.86, 0.38, 0.85],
                    rot: sim.time * 2.2,
                    kind: 4,
                    aux: 0.07,
                    _pad: 0.0,
                });
                push_light(m.x, m.y, 185.0, 0.90, [0.45, 0.92, 1.0]);
            }

            // Orbiting Unique Procedural Rune Glyphs + Energy Threads + Charge Escalation (4+, 8+, 12+)
            let n_r = m.rune_buf.runes.len();
            if n_r > 0 {
                let orbit_r = 18.0 + (n_r as f32).min(16.0) * 1.95;
                self.instances.push(InstanceGpu {
                    pos: [staff_tip_x, staff_tip_y],
                    size: [orbit_r * 2.15, orbit_r * 2.15],
                    color_a: [tip_col[0], tip_col[1], tip_col[2], 0.52],
                    color_b: [1.0; 4],
                    rot: 0.0,
                    kind: 1,
                    aux: 1.0,
                    _pad: 0.0,
                });
                if n_r >= 4 {
                    self.instances.push(InstanceGpu {
                        pos: [staff_tip_x, staff_tip_y],
                        size: [orbit_r * 2.65, orbit_r * 2.65],
                        color_a: [tip_col[0], tip_col[1], tip_col[2], 0.44],
                        color_b: [1.0, 0.88, 0.45, 0.65],
                        rot: -sim.time * 2.6,
                        kind: 1,
                        aux: 1.1,
                        _pad: 0.0,
                    });
                    if n_r < 12 {
                        let ch_int = 0.55 + ((n_r - 4) as f32 / 8.0) * 0.55;
                        push_light(staff_tip_x, staff_tip_y, 145.0 + (n_r as f32) * 5.0, ch_int, tip_col);
                    }
                }
                if n_r >= 8 {
                    self.instances.push(InstanceGpu {
                        pos: [staff_tip_x, staff_tip_y],
                        size: [orbit_r * 3.15, orbit_r * 3.15],
                        color_a: [tip_col[0], tip_col[1], tip_col[2], 0.58],
                        color_b: [0.45, 0.94, 1.0, 0.85],
                        rot: sim.time * 3.4,
                        kind: 2,
                        aux: 1.2,
                        _pad: 0.0,
                    });
                    for sp in 0..4 {
                        let sa2 = sim.time * 5.8 + (sp as f32) * std::f32::consts::FRAC_PI_2;
                        let sr = orbit_r * 1.38;
                        self.instances.push(InstanceGpu {
                            pos: [staff_tip_x + sa2.cos() * sr, staff_tip_y + sa2.sin() * sr],
                            size: [8.0, 8.0],
                            color_a: [tip_col[0], tip_col[1], tip_col[2], 0.90],
                            color_b: [1.0; 4],
                            rot: 0.0,
                            kind: 0,
                            aux: 2.0,
                            _pad: 0.0,
                        });
                    }
                }
                if n_r >= 12 {
                    self.instances.push(InstanceGpu {
                        pos: [staff_tip_x, staff_tip_y],
                        size: [orbit_r * 3.75, orbit_r * 3.75],
                        color_a: [1.0, 0.84, 0.32, 0.72],
                        color_b: [1.0, 0.98, 0.90, 0.90],
                        rot: -sim.time * 4.5,
                        kind: 2,
                        aux: 1.5,
                        _pad: 0.0,
                    });
                    for sp in 0..6 {
                        let sa3 = -sim.time * 7.2 + (sp as f32) * std::f32::consts::TAU / 6.0;
                        let sr = orbit_r * 1.68;
                        self.instances.push(InstanceGpu {
                            pos: [staff_tip_x + sa3.cos() * sr, staff_tip_y + sa3.sin() * sr],
                            size: [10.0, 10.0],
                            color_a: [1.0, 0.90, 0.42, 0.96],
                            color_b: [1.0; 4],
                            rot: 0.0,
                            kind: 0,
                            aux: 2.6,
                            _pad: 0.0,
                        });
                    }
                    push_light(staff_tip_x, staff_tip_y, 260.0, 1.45, [1.0, 0.86, 0.40]);
                }

                let orbit_collapsed = crate::runes::collapse_consecutive_runes(&m.rune_buf.runes);
                let n_orb = orbit_collapsed.len().max(1);
                for (k, &(rune, r_tier)) in orbit_collapsed.iter().enumerate() {
                    let ang = sim.time * 3.8 + (k as f32) * std::f32::consts::TAU / (n_orb as f32);
                    let rx = staff_tip_x + ang.cos() * orbit_r;
                    let ry = staff_tip_y + ang.sin() * orbit_r;
                    let rc = resonance_shift_color(rune.color(), Some(rune), r_tier);
                    let dx_t = rx - staff_tip_x;
                    let dy_t = ry - staff_tip_y;
                    let t_len = (dx_t * dx_t + dy_t * dy_t).sqrt().max(1.0);
                    self.instances.push(InstanceGpu {
                        pos: [(staff_tip_x + rx) * 0.5, (staff_tip_y + ry) * 0.5],
                        size: [t_len, 2.8 + 0.7 * ((r_tier - 1) as f32)],
                        color_a: [rc[0], rc[1], rc[2], 0.68],
                        color_b: [tip_col[0], tip_col[1], tip_col[2], 0.92],
                        rot: dy_t.atan2(dx_t),
                        kind: 3,
                        aux: 1.5,
                        _pad: 0.0,
                    });
                    let pulse = if r_tier >= 2 { 1.0 + 0.08 * (sim.time * 7.5 + k as f32).sin() } else { 1.0 };
                    let mut pop_scale = 1.0_f32;
                    if k + 1 == n_orb {
                        if let Some(&(rem, _)) = vfx.weave_pop.get(m.id) {
                            if rem > 0.0 {
                                let p = (1.0 - rem / 0.14).clamp(0.0, 1.0);
                                pop_scale = if p < 0.65 {
                                    0.20 + (p / 0.65) * 0.95
                                } else {
                                    1.15 - ((p - 0.65) / 0.35) * 0.15
                                };
                            }
                        }
                    }
                    let g_sz = (15.5 + 2.6 * ((r_tier - 1) as f32)) * pulse * pop_scale;
                    if r_tier >= 2 {
                        let ring_c = resonance_ring_color(r_tier);
                        self.instances.push(InstanceGpu {
                            pos: [rx, ry],
                            size: [g_sz * 1.65, g_sz * 1.65],
                            color_a: [ring_c[0], ring_c[1], ring_c[2], 0.82],
                            color_b: [1.0, 0.96, 0.86, 0.92],
                            rot: sim.time * (2.5 + r_tier as f32),
                            kind: 19,
                            aux: r_tier as f32,
                            _pad: 0.0,
                        });
                    }
                    self.instances.push(InstanceGpu {
                        pos: [rx, ry],
                        size: [g_sz, g_sz],
                        color_a: [rc[0], rc[1], rc[2], 0.98],
                        color_b: [0.96, 0.98, 1.0, 1.0],
                        rot: 0.0,
                        kind: 17,
                        aux: rune_glyph_id(rune) as f32,
                        _pad: 0.0,
                    });
                }
            }

            // Status effects directly on mage body
            if m.statuses.burning > 0.0 {
                for fi in 0..2 {
                    let ox = if fi == 0 { -10.0 } else { 10.0 };
                    let oy = -14.0 - ((sim.time * 7.0 + fi as f32 * 2.0).sin().abs() * 8.0);
                    self.instances.push(InstanceGpu {
                        pos: [m.x + ox, m.y + oy],
                        size: [18.0, 28.0],
                        color_a: [1.0, 0.36, 0.06, 0.88],
                        color_b: [1.0, 0.94, 0.48, 1.0],
                        rot: 0.0,
                        kind: 11,
                        aux: 1.6,
                        _pad: 0.0,
                    });
                }
            }
            if m.statuses.wet > 0.0 {
                self.instances.push(InstanceGpu {
                    pos: [m.x, m.y - 2.0],
                    size: [58.0, 66.0],
                    color_a: [0.22, 0.72, 1.0, 0.42],
                    color_b: [0.82, 0.98, 1.0, 0.9],
                    rot: 0.0,
                    kind: 4,
                    aux: 0.09,
                    _pad: 0.0,
                });
            }
            if m.statuses.corroded > 0.0 {
                let bx = (sim.time * 4.5 + m.id as f32).cos() * 14.0;
                let by = -8.0 - (sim.time * 18.0 + m.id as f32 * 7.0) % 24.0;
                self.instances.push(InstanceGpu {
                    pos: [m.x + bx, m.y + by],
                    size: [11.0, 11.0],
                    color_a: [0.36, 0.98, 0.22, 0.85],
                    color_b: [0.88, 1.0, 0.55, 1.0],
                    rot: 0.0,
                    kind: 0,
                    aux: 1.1,
                    _pad: 0.0,
                });
            }
            if m.statuses.oiled > 0.0 {
                self.instances.push(InstanceGpu {
                    pos: [m.x, m.y + 4.0],
                    size: [54.0, 56.0],
                    color_a: [0.34, 0.16, 0.52, 0.48],
                    color_b: [0.16, 0.45, 0.56, 0.70],
                    rot: sim.time * 1.4,
                    kind: 4,
                    aux: 0.10,
                    _pad: 0.0,
                });
            }
            if m.statuses.frozen > 0.0 {
                self.instances.push(InstanceGpu {
                    pos: [m.x, m.y - 3.0],
                    size: [62.0, 74.0],
                    color_a: [0.55, 0.92, 1.0, 0.88],
                    color_b: [1.0; 4],
                    rot: 0.0,
                    kind: 14,
                    aux: 7.0,
                    _pad: 0.0,
                });
            }
            if m.statuses.shield_hp > 0.0 {
                let tier = m.shield_tier.clamp(1, 4);
                let max_ref = match tier {
                    1 => 70.0,
                    2 => 115.0,
                    3 => 155.0,
                    _ => 200.0,
                };
                let sh_alpha = 0.32 + (m.statuses.shield_hp / max_ref).clamp(0.0, 1.0) * 0.58;
                let (sz, col_a, col_b) = match tier {
                    1 => (
                        76.0,
                        [0.36, 0.84, 1.0, sh_alpha],
                        [0.72, 0.96, 1.0, 1.0],
                    ),
                    2 => (
                        82.0,
                        [0.14, 0.78, 0.98, sh_alpha],
                        [0.24, 0.48, 1.0, 2.0],
                    ),
                    3 => (
                        88.0,
                        [0.44, 0.70, 1.0, sh_alpha],
                        [0.76, 0.40, 1.0, 3.0],
                    ),
                    _ => (
                        96.0,
                        [0.64, 0.34, 1.0, sh_alpha],
                        [1.0, 0.84, 0.30, 4.0],
                    ),
                };
                self.instances.push(InstanceGpu {
                    pos: [m.x, m.y - 2.0],
                    size: [sz, sz],
                    color_a: col_a,
                    color_b: col_b,
                    rot: 0.0,
                    kind: 14,
                    aux: 4.0,
                    _pad: 0.0,
                });
                if tier >= 3 {
                    let sh_rad = if tier >= 4 { 215.0 } else { 165.0 };
                    let sh_int = (if tier >= 4 { 1.05 } else { 0.72 }) * sh_alpha;
                    push_light(m.x, m.y - 2.0, sh_rad, sh_int, [col_b[0], col_b[1], col_b[2]]);
                }
                if tier >= 4 {
                    // Imperial Bastion orbiting contour sparks
                    for si in 0..6 {
                        let a = sim.time * 3.1 + (si as f32) * (std::f32::consts::TAU / 6.0);
                        let r_orb = sz * 0.49;
                        self.instances.push(InstanceGpu {
                            pos: [m.x + a.cos() * r_orb, m.y - 2.0 + a.sin() * r_orb],
                            size: [9.0, 9.0],
                            color_a: [1.0, 0.86, 0.32, 0.92 * sh_alpha],
                            color_b: [0.82, 0.55, 1.0, 1.0],
                            rot: a,
                            kind: 0,
                            aux: 1.7,
                            _pad: 0.0,
                        });
                    }
                }
            }
            if m.statuses.reflect_timer > 0.0 {
                self.instances.push(InstanceGpu {
                    pos: [m.x, m.y - 2.0],
                    size: [86.0, 86.0],
                    color_a: [0.96, 0.98, 1.0, 0.92],
                    color_b: [1.0; 4],
                    rot: m.aim_angle,
                    kind: 14,
                    aux: 5.0,
                    _pad: 0.0,
                });
            }
            // v3.8.0 Clean status auras: Overcharge (golden-cyan pulse), Jinx (violet-crimson sparks), Oiled droplets
            if m.statuses.overcharge_timer > 0.0 || m.statuses.leyline_max_bonus > 0.0 {
                let p = 0.85 + 0.15 * (sim.time * 6.5).sin();
                self.instances.push(InstanceGpu {
                    pos: [m.x, m.y - 2.0],
                    size: [72.0 * p, 72.0 * p],
                    color_a: [0.98, 0.84, 0.34, 0.48],
                    color_b: [0.35, 0.92, 1.0, 0.85],
                    rot: sim.time * 2.2,
                    kind: 4,
                    aux: 0.08,
                    _pad: 0.0,
                });
            }
            if m.statuses.jinx_timer > 0.0 {
                for ji in 0..3 {
                    let a = sim.time * 5.2 + (ji as f32) * (std::f32::consts::TAU / 3.0);
                    self.instances.push(InstanceGpu {
                        pos: [m.x + a.cos() * 18.0, m.y - 26.0 + a.sin() * 7.0],
                        size: [9.0, 9.0],
                        color_a: [0.92, 0.22, 0.58, 0.90],
                        color_b: [0.65, 0.18, 0.96, 1.0],
                        rot: a,
                        kind: 0,
                        aux: 1.4,
                        _pad: 0.0,
                    });
                }
            }
            if m.statuses.oiled > 0.0 {
                for oi in 0..2 {
                    let ox = if oi == 0 { -9.0 } else { 9.0 };
                    let oy = ((sim.time * 26.0 + oi as f32 * 13.0) % 24.0) - 4.0;
                    self.instances.push(InstanceGpu {
                        pos: [m.x + ox, m.y + oy],
                        size: [6.0, 8.5],
                        color_a: [0.12, 0.08, 0.18, 0.85],
                        color_b: [0.28, 0.14, 0.42, 0.9],
                        rot: 0.0,
                        kind: 0,
                        aux: 0.8,
                        _pad: 0.0,
                    });
                }
            }
            // Cast-buffer progress arc (len/16) & mana-readiness indicator around mage
            if !m.rune_buf.runes.is_empty() {
                let len = m.rune_buf.runes.len().min(crate::runes::MAX_SPELL_RUNES);
                let est_cost = m.rune_buf.estimated_mana();
                let ready = m.mana >= est_cost && m.rune_buf.global_cd <= 0.0 && crate::runes::compile_spell(&m.rune_buf.runes).is_ok();
                let over_max = est_cost > m.max_mana();
                let arc_col = if over_max {
                    [1.0, 0.34, 0.26, 0.88]
                } else if ready {
                    [0.36, 0.96, 1.0, 0.88]
                } else {
                    [0.95, 0.80, 0.38, 0.72]
                };
                for seg in 0..len {
                    let frac = (seg as f32 + 0.5) / (crate::runes::MAX_SPELL_RUNES as f32);
                    let ang = std::f32::consts::PI * (0.15 + 0.70 * frac);
                    let rx = m.x + ang.cos() * 34.0;
                    let ry = m.y + 8.0 + ang.sin() * 22.0;
                    self.instances.push(InstanceGpu {
                        pos: [rx, ry],
                        size: [4.8, 4.8],
                        color_a: arc_col,
                        color_b: [1.0, 1.0, 1.0, 0.9],
                        rot: 0.0,
                        kind: 0,
                        aux: 1.2,
                        _pad: 0.0,
                    });
                }
            }
            // Focus mode ring & soft aim line for focused_mage
            if focused_mage == Some(m.id) {
                let fp = 1.0 + 0.05 * (sim.time * 5.0).sin();
                self.instances.push(InstanceGpu {
                    pos: [m.x, m.y - 2.0],
                    size: [104.0 * fp, 104.0 * fp],
                    color_a: [1.0, 0.88, 0.38, 0.72],
                    color_b: [0.45, 0.95, 1.0, 0.88],
                    rot: -sim.time * 1.1,
                    kind: 4,
                    aux: 0.06,
                    _pad: 0.0,
                });
                let dx = m.aim_x - m.x;
                let dy = m.aim_y - m.y;
                for di in 1..=6 {
                    let t = (di as f32) / 7.0;
                    self.instances.push(InstanceGpu {
                        pos: [m.x + dx * t, m.y + dy * t],
                        size: [5.5, 5.5],
                        color_a: [1.0, 0.90, 0.45, 0.46],
                        color_b: [0.55, 0.96, 1.0, 0.65],
                        rot: 0.0,
                        kind: 0,
                        aux: 1.1,
                        _pad: 0.0,
                    });
                }
            }
        }
        // Soft highlight halo on active projectiles belonging to focused_mage
        if let Some(fid) = focused_mage {
            for p in &sim.projectiles {
                if p.owner == fid {
                    self.instances.push(InstanceGpu {
                        pos: [p.x, p.y],
                        size: [p.radius * 3.4 + 14.0, p.radius * 3.4 + 14.0],
                        color_a: [1.0, 0.90, 0.42, 0.42],
                        color_b: [0.50, 0.95, 1.0, 0.60],
                        rot: sim.time * 3.0,
                        kind: 4,
                        aux: 0.09,
                        _pad: 0.0,
                    });
                }
            }
        }

        // v3.9.1: 3v1 Solo Boss crimson-gold aura & crown halo (GUI-only, 0% headless overhead)
        if sim.mode == ArenaMode::Boss3v1 {
            if let Some(boss) = sim.mages.iter().find(|m| m.alive && m.team == 0) {
                let bp = 1.0 + 0.04 * (sim.time * 4.5).sin();
                self.instances.push(InstanceGpu {
                    pos: [boss.x, boss.y - 6.0],
                    size: [92.0 * bp, 92.0 * bp],
                    color_a: [0.95, 0.20, 0.24, 0.86],
                    color_b: [1.0, 0.84, 0.28, 0.96],
                    rot: 0.0,
                    kind: 14,
                    aux: 20.0,
                    _pad: 0.0,
                });
            }
        }

        // Everything pushed above is drawn BEFORE screen-space fluid/smoke resolve!
        // Cursors and HP/Mana/Shield bars are drawn AFTER fluid_resolve so HUD stays crisp.
        self.world_instance_count = self.instances.len() as u32;

        for m in &sim.mages {
            if !m.alive {
                continue;
            }
            // Informative 2D Runic Cursor: pulses purple when Warp is queued, gold when matter is under cursor!
            let has_warp = m.rune_buf.runes.contains(&Rune::Warp);
            let matter_under_cursor = !has_warp
                && (0..sim.fields.particle_count()).step_by(4).any(|pi| {
                    let dx = sim.fields.px[pi] - m.aim_x;
                    let dy = sim.fields.py[pi] - m.aim_y;
                    dx * dx + dy * dy <= 70.0 * 70.0
                });
            let (cur_col, cur_sz) = if has_warp {
                let p = 24.0 + (sim.time * 9.0).sin() * 4.0;
                ([0.74, 0.42, 1.0, 0.95], p)
            } else if matter_under_cursor {
                ([1.0, 0.84, 0.30, 0.92], 24.0)
            } else {
                ([m.color[0], m.color[1], m.color[2], 0.82], 20.0)
            };
            self.instances.push(InstanceGpu {
                pos: [m.aim_x, m.aim_y],
                size: [cur_sz, cur_sz],
                color_a: cur_col,
                color_b: [1.0; 4],
                rot: sim.time * 1.4,
                kind: 14,
                aux: 8.0,
                _pad: 0.0,
            });

            let hp_frac = (m.hp / m.max_hp()).clamp(0.0, 1.0);
            let max_mp = m.max_mana();
            let mana_frac = (m.mana / max_mp).clamp(0.0, 1.0);
            let mp_overcharged = m.statuses.overcharge_timer > 0.0 || m.statuses.leyline_max_bonus > 0.0;
            let bar_w = 54.0 + if max_mp > MAGE_MAX_MANA + 1.0 { 10.0 } else { 0.0 };
            let hp_col = if hp_frac > 0.6 {
                [0.22, 0.92, 0.36, 0.96]
            } else if hp_frac > 0.3 {
                [0.95, 0.82, 0.22, 0.96]
            } else {
                [0.95, 0.25, 0.22, 0.96]
            };
            self.instances.push(InstanceGpu {
                pos: [m.x, m.y - 46.0],
                size: [bar_w + 4.0, 14.0],
                color_a: [0.05, 0.06, 0.10, 0.90],
                color_b: [0.0; 4],
                rot: 0.0,
                kind: 5,
                aux: 0.0,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [m.x - bar_w * 0.5 * (1.0 - hp_frac), m.y - 48.5],
                size: [bar_w * hp_frac, 5.5],
                color_a: hp_col,
                color_b: [0.0; 4],
                rot: 0.0,
                kind: 5,
                aux: 0.0,
                _pad: 0.0,
            });
            self.instances.push(InstanceGpu {
                pos: [m.x - bar_w * 0.5 * (1.0 - mana_frac), m.y - 42.5],
                size: [bar_w * mana_frac, 4.0],
                color_a: if mp_overcharged {
                    [0.42, 0.96, 1.0, 0.98]
                } else {
                    [0.22, 0.65, 1.0, 0.96]
                },
                color_b: [0.0; 4],
                rot: 0.0,
                kind: 5,
                aux: 0.0,
                _pad: 0.0,
            });
            if m.statuses.shield_hp > 0.5 {
                let sh_f = (m.statuses.shield_hp / 130.0).clamp(0.0, 1.0);
                self.instances.push(InstanceGpu {
                    pos: [m.x - bar_w * 0.5 * (1.0 - sh_f), m.y - 53.0],
                    size: [bar_w * sh_f, 3.0],
                    color_a: [0.98, 0.90, 0.45, 0.96],
                    color_b: [0.0; 4],
                    rot: 0.0,
                    kind: 5,
                    aux: 0.0,
                    _pad: 0.0,
                });
            }
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
            self.targets = Self::create_targets(
                &self.device,
                width,
                height,
                &self.fluid_resolve_bgl,
                &self.bloom_bgl,
                &self.composite_bgl,
                &self.camera_buf,
                &self.terrain_view,
                &self.bloom_down_buf,
                &self.bloom_up_buf,
                &self.composite_buf,
                &self.lin_sampler,
                &self.near_sampler,
            );
        }
    }
}

#[derive(Default)]
struct InputState {
    left: bool,
    right: bool,
    up: bool,
    down: bool,
    jump: bool,
    lmb: bool,
    rmb: bool,
    clear_req: bool,
    pop_req: bool,
    cursor_px: [f32; 2],
}

struct RuneForgeApp {
    seed: u64,
    sim: SimState,
    league: LeagueManager,
    gru_h: [[f32; GRU_DIM_V2]; 4],
    cached_ai_inputs: [Option<MageInput>; 4],
    obs_scratch: SpatialObservation,
    nn_rng: Xoshiro256PlusPlus,
    cam: Camera2D,
    ui_state: UiState,
    input: InputState,
    gpu: Option<GpuState>,
    audio: audio::AudioEngine,
    cinema_slowmo_timer: f32,
    cinema_slowmo_cd: f32,
    last_cast_combo: [Option<(String, Vec<Rune>, f32, f32)>; 4],
    vfx: RenderVfxState,
    last_frame: Instant,
    fps_smooth: f32,
    accum: f32,
}

impl RuneForgeApp {
    fn refresh_single_champions(&mut self) {
        self.ui_state.checkpoint_metas = scan_checkpoints_dir("models");
        let mut singles = Vec::new();
        for meta in &self.ui_state.checkpoint_metas {
            if meta.kind == CheckpointKind::SingleModel {
                if let Some(ref p) = meta.file_path {
                    if let Ok(snap) = load_playable_snapshot(p) {
                        singles.push(snap);
                    }
                }
            }
        }
        self.ui_state.loaded_models = singles;
    }

    fn new(seed: u64) -> Self {
        let mut league = LeagueManager::new(LEAGUE_SIZE, seed);
        let mut ui_state = UiState::default();

        // Auto-scan models/ and auto-load best available checkpoint at GUI startup!
        if let Some(best) = find_best_checkpoint_in_dir("models") {
            if let Some(ref best_path) = best.file_path {
                if let Ok(meta) = league.load_and_resume_from_path(best_path, false) {
                    let order = league.sorted_agent_indices();
                    for slot in 0..4 {
                        ui_state.fighter_controllers[slot] =
                            FighterController::NeuralNet(order[slot % order.len()]);
                    }
                    ui_state.toast_msg = format!(
                        "Auto-loaded '{}' (Gen {}, Elo {:.0}) — Top-2 NN agents live on Arena!",
                        meta.name, meta.generation, meta.elo
                    );
                    ui_state.toast_timer = 6.0;
                }
            }
        } else {
            ui_state.toast_msg =
                "No saved models in models/ yet — watching Sensei v2 (Models & Train -> Start Fresh)".to_string();
            ui_state.toast_timer = 6.0;
        }

        let mut sim = SimState::new(seed, ui_state.selected_mode, ui_state.selected_biome);
        sim.record_visual_events = true;
        let mut app = Self {
            seed,
            sim,
            league,
            gru_h: [[0.0; GRU_DIM_V2]; 4],
            cached_ai_inputs: [None; 4],
            obs_scratch: SpatialObservation::default(),
            nn_rng: Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA5A5_5A5A),
            cam: Camera2D::default(),
            ui_state,
            input: InputState::default(),
            gpu: None,
            audio: audio::AudioEngine::try_new(),
            cinema_slowmo_timer: 0.0,
            cinema_slowmo_cd: 0.0,
            last_cast_combo: [None, None, None, None],
            vfx: RenderVfxState::new(),
            last_frame: Instant::now(),
            fps_smooth: 60.0,
            accum: 0.0,
        };
        app.refresh_single_champions();
        app.sync_sim_fighters();
        app
    }

    fn sync_sim_fighters(&mut self) {
        self.gru_h = [[0.0; GRU_DIM_V2]; 4];
        self.cached_ai_inputs = [None; 4];
        self.sim.max_live_buffer_len = self.league.curriculum_max_runes();
        for i in 0..self.sim.mages.len() {
            let ctrl = self.ui_state.fighter_controllers[i % 4].clone();
            let badge = ctrl.badge(&self.league, &self.ui_state.loaded_models);
            self.sim.mages[i].controller_label = badge;
            match ctrl {
                FighterController::NeuralNet(aid) => {
                    self.sim.mages[i].is_sensei = false;
                    self.sim.mages[i].sensei_tier = 0;
                    if let Some(a) = self.league.agents.get(aid) {
                        self.sim.mages[i].name = a.name.clone();
                        self.sim.mages[i].color = a.color;
                        self.sim.mages[i].set_grimoire(a.grimoire.clone());
                    }
                }
                FighterController::LoadedModel(mid) => {
                    self.sim.mages[i].is_sensei = false;
                    self.sim.mages[i].sensei_tier = 0;
                    if let Some(md) = self.ui_state.loaded_models.get(mid) {
                        self.sim.mages[i].name = md.name.clone();
                        self.sim.mages[i].set_grimoire(md.grimoire.clone());
                    }
                }
                FighterController::HumanP1 => {
                    self.sim.mages[i].is_sensei = false;
                    self.sim.mages[i].sensei_tier = 0;
                    self.sim.mages[i].name = "Player 1".to_string();
                }
                FighterController::SenseiScript => {
                    let st = crate::rl::SenseiTier::T5Elementalist;
                    self.sim.mages[i].is_sensei = true;
                    self.sim.mages[i].sensei_tier = st.as_u8();
                    self.sim.mages[i].name = format!("Sensei {}", st.short_label());
                    self.sim.mages[i].color = [0.97, 0.94, 0.85];
                }
                FighterController::SenseiTier(tier) => {
                    self.sim.mages[i].is_sensei = true;
                    self.sim.mages[i].sensei_tier = tier.as_u8();
                    self.sim.mages[i].name = format!("Sensei {}", tier.short_label());
                    self.sim.mages[i].color = if tier.as_u8() >= 10 {
                        [1.0, 0.98, 0.91]
                    } else {
                        [0.97, 0.94, 0.85]
                    };
                }
            }
        }
    }

    fn spawn_current_tournament_match(&mut self) {
        let Some(tourney) = &self.ui_state.tournament else {
            return;
        };
        let Some(tm) = tourney.matches.get(tourney.current_match) else {
            return;
        };
        self.seed = self.seed.wrapping_add(1);
        self.ui_state.selected_mode = ArenaMode::Tournament;
        self.ui_state.fighter_controllers[0] = FighterController::NeuralNet(tm.a_id);
        self.ui_state.fighter_controllers[1] = FighterController::NeuralNet(tm.b_id);
        let match_biome = tm.biome;
        self.ui_state.selected_biome = match_biome;
        self.ui_state.tourney_score_a = 0;
        self.ui_state.tourney_score_b = 0;
        self.ui_state.tourney_round = 1;
        self.sim = SimState::new(self.seed, ArenaMode::Tournament, match_biome);
        self.sim.record_visual_events = true;
        if self.ui_state.draft_mode {
            let mut drng = Xoshiro256PlusPlus::seed_from_u64(self.seed ^ 0xD4AF_4300);
            self.sim.enable_arena_draft(&mut drng);
        }
        self.sync_sim_fighters();
        self.ui_state.auto_camera = true;
    }

    fn show_toast(&mut self, msg: String) {
        self.ui_state.status_msg = msg.clone();
        self.ui_state.toast_msg = msg;
        self.ui_state.toast_timer = 7.0;
    }

    fn handle_ui_requests(&mut self, dt: f32) {
        if self.ui_state.toast_timer > 0.0 {
            self.ui_state.toast_timer = (self.ui_state.toast_timer - dt).max(0.0);
        }
        if self.ui_state.refresh_models_req {
            self.ui_state.refresh_models_req = false;
            self.refresh_single_champions();
        }
        if self.ui_state.diversify_clones_req {
            self.ui_state.diversify_clones_req = false;
            self.league.diversify_clones();
            self.sync_sim_fighters();
            self.show_toast(
                "Diversified slots 1-3 (orthogonal perturbation + distinct lr/entropy) — ready to train!".to_string(),
            );
        }
        if self.ui_state.continue_train_req {
            self.ui_state.continue_train_req = false;
            if self.league.generation == 0 && !self.league.sensei_pretrained {
                if let Some(best) = find_best_checkpoint_in_dir("models") {
                    if let Some(ref p) = best.file_path {
                        let _ = self.league.load_and_resume_from_path(p, false);
                    }
                }
            }
            let order = self.league.sorted_agent_indices();
            for slot in 0..4 {
                self.ui_state.fighter_controllers[slot] =
                    FighterController::NeuralNet(order[slot % order.len()]);
            }
            self.ui_state.auto_save_enabled = true;
            self.ui_state.speed = SimSpeed::TurboTrain;
            self.sync_sim_fighters();
            self.show_toast(format!(
                "Continuing training '{}' (Gen {}) with TURBO TRAIN + auto-save!",
                self.league.active_checkpoint_name, self.league.generation
            ));
        }
        if self.ui_state.start_fresh_train_req {
            self.ui_state.start_fresh_train_req = false;
            self.seed = self.seed.wrapping_add(1337);
            self.league = LeagueManager::new(LEAGUE_SIZE, self.seed);
            let (bc_loss, bc_acc, wr_tot, _, _) = self.league.run_sensei_bc_pretrain(2400, 5);
            self.ui_state.fighter_controllers = [
                FighterController::NeuralNet(0),
                FighterController::NeuralNet(1),
                FighterController::NeuralNet(2),
                FighterController::NeuralNet(3),
            ];
            self.ui_state.auto_save_enabled = true;
            self.ui_state.speed = SimSpeed::TurboTrain;
            self.sync_sim_fighters();
            self.show_toast(format!(
                "Started fresh 4-mage league (Vaelor/Nyxis/Kaelen/Sorin)! BC Loss {:.3} | Acc {:.0}% | WR {:.0}%",
                bc_loss,
                bc_acc * 100.0,
                wr_tot * 100.0
            ));
        }
        if self.ui_state.save_snapshot_req {
            self.ui_state.save_snapshot_req = false;
            let idx = self.ui_state.save_agent_idx.min(self.league.agents.len().saturating_sub(1));
            let raw = self.ui_state.save_model_name.trim().replace(' ', "_");
            let path = if raw.is_empty() {
                let ag = &self.league.agents[idx];
                resolve_model_path(&format!(
                    "{}_gen{}_elo{:.0}",
                    ag.name.to_lowercase(),
                    self.league.generation,
                    ag.elo
                ))
            } else {
                resolve_model_path(&raw)
            };
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string();
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("model.rfv2").to_string();
            let desc = self.ui_state.save_model_desc.clone();
            match self.league.save_single_model_rfv2(idx, &stem, &desc, &path) {
                Ok(_) => {
                    self.league.active_checkpoint_name = fname.clone();
                    self.refresh_single_champions();
                    self.show_toast(format!(
                        "Saved Single Model '{}' (Gen {}, {:.1}k steps, AdamW preserved)",
                        fname,
                        self.league.generation,
                        self.league.total_env_steps as f64 / 1000.0
                    ));
                }
                Err(e) => self.show_toast(format!("Save error: {e}")),
            }
        }
        if self.ui_state.save_league_req {
            self.ui_state.save_league_req = false;
            let raw = self.ui_state.save_model_name.trim().replace(' ', "_");
            let top_elo = self.league.agents[self.league.top_agent_index()].elo;
            let path = if raw.is_empty() {
                resolve_model_path(&format!(
                    "league_gen{}_elo{:.0}",
                    self.league.generation, top_elo
                ))
            } else {
                resolve_model_path(&raw)
            };
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("league").to_string();
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("league.rfv2").to_string();
            let desc = self.ui_state.save_model_desc.clone();
            match self.league.save_full_league_rfv2(&stem, &desc, &path) {
                Ok(_) => {
                    self.league.active_checkpoint_name = fname.clone();
                    self.refresh_single_champions();
                    self.show_toast(format!(
                        "Saved Full League '{}' ({} agents + HoF, Gen {})",
                        fname,
                        self.league.agents.len(),
                        self.league.generation
                    ));
                }
                Err(e) => self.show_toast(format!("Save league error: {e}")),
            }
        }
        if let Some(path) = self.ui_state.resume_checkpoint_req.take() {
            let reset_opt = self.ui_state.reset_optimizer_on_load;
            match self.league.load_and_resume_from_path(&path, reset_opt) {
                Ok(meta) => {
                    let fname = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("checkpoint.rfv2");
                    self.ui_state.resume_banner_meta = None;
                    self.ui_state.fighter_controllers[0] = FighterController::NeuralNet(0);
                    if self.ui_state.fighter_controllers[1] == FighterController::SenseiScript {
                        self.ui_state.fighter_controllers[1] = FighterController::NeuralNet(1);
                    }
                    self.sync_sim_fighters();
                    self.show_toast(format!(
                        "Loaded '{}' into Trainer (Gen {}, {:.1}k steps{}) — press TURBO TRAIN to continue",
                        fname,
                        meta.generation,
                        meta.total_env_steps as f64 / 1000.0,
                        if reset_opt { ", optimizer reset" } else { "" }
                    ));
                }
                Err(e) => self.show_toast(format!("Load & Resume error: {e}")),
            }
        }
        if let Some((path, slot)) = self.ui_state.assign_checkpoint_req.take() {
            match load_playable_snapshot(&path) {
                Ok(snap) => {
                    let sname = snap.name.clone();
                    let mid = if let Some(pos) = self
                        .ui_state
                        .loaded_models
                        .iter()
                        .position(|m| m.file_path.as_ref() == Some(&path))
                    {
                        self.ui_state.loaded_models[pos] = snap;
                        pos
                    } else {
                        self.ui_state.loaded_models.push(snap);
                        self.ui_state.loaded_models.len() - 1
                    };
                    self.ui_state.fighter_controllers[slot % 4] = FighterController::LoadedModel(mid);
                    self.sync_sim_fighters();
                    self.show_toast(format!(
                        "Assigned '{}' to Fighter {} (active Trainer untouched)",
                        sname,
                        slot + 1
                    ));
                }
                Err(e) => self.show_toast(format!("Assign Fighter error: {e}")),
            }
        }
        if self.ui_state.load_dialog_req {
            self.ui_state.load_dialog_req = false;
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("RuneForge Checkpoint", &["rfv2", "json", "rfmodel"])
                .pick_file()
            {
                self.ui_state.resume_checkpoint_req = Some(path);
            }
        }
        if self.ui_state.load_manual_req {
            self.ui_state.load_manual_req = false;
            let p = self.ui_state.manual_load_path.trim().to_string();
            if !p.is_empty() {
                self.ui_state.resume_checkpoint_req = Some(resolve_model_path(&p));
            }
        }
        if let Some(del_path) = self.ui_state.delete_checkpoint_req.take() {
            match std::fs::remove_file(&del_path) {
                Ok(_) => {
                    self.ui_state.checkpoint_metas = scan_checkpoints_dir("models");
                    self.show_toast(format!("Deleted {}", del_path.display()));
                }
                Err(e) => self.show_toast(format!("Delete error: {e}")),
            }
        }
        if let Some(eval_path) = self.ui_state.eval_checkpoint_req.take() {
            let mut tmp_league = LeagueManager::new(crate::rl::LEAGUE_SIZE, 42);
            match tmp_league.load_and_resume_from_path(&eval_path, false) {
                Ok(meta) => {
                    let rep = tmp_league.evaluate_top_30_matches();
                    let summary = format!(
                        "Eval50 [{}]: SenseiWR {:.1}% (L {:.1}% / R {:.1}%) | AvgSpell {:.2} | ActiveRunes {}/{} | Dmg {:.1}/{:.1}",
                        meta.name,
                        rep.sensei_wr_50 * 100.0,
                        rep.left_wr * 100.0,
                        rep.right_wr * 100.0,
                        rep.avg_spell_len,
                        rep.active_runes_count,
                        Rune::COUNT,
                        rep.mean_damage_dealt,
                        rep.mean_damage_taken
                    );
                    self.ui_state.last_eval_summary = summary.clone();
                    self.show_toast(summary);
                }
                Err(e) => self.show_toast(format!("Eval error: {e}")),
            }
        }
        if let Some((old_path, new_stem)) = self.ui_state.rename_confirm_req.take() {
            let safe = new_stem.replace(['/', '\\', ' '], "_");
            let ext = old_path.extension().and_then(|s| s.to_str()).unwrap_or("rfv2");
            let new_path = old_path.with_file_name(format!("{safe}.{ext}"));
            match std::fs::rename(&old_path, &new_path) {
                Ok(_) => {
                    self.ui_state.checkpoint_metas = scan_checkpoints_dir("models");
                    self.show_toast(format!("Renamed to {}", new_path.display()));
                }
                Err(e) => self.show_toast(format!("Rename error: {e}")),
            }
        }

        if self.ui_state.run_sensei_warmup {
            self.ui_state.run_sensei_warmup = false;
            let (bc_loss, bc_acc, wr_tot, wr_l, wr_r) = self.league.run_sensei_bc_pretrain(2400, 6);
            self.sync_sim_fighters();
            self.show_toast(format!(
                "Sensei BC Warmup done! Loss {:.3} | Acc {:.0}% | WR vs Sensei {:.0}% (L {:.0}% / R {:.0}%)",
                bc_loss, bc_acc * 100.0, wr_tot * 100.0, wr_l * 100.0, wr_r * 100.0
            ));
        }
        if self.ui_state.run_training_gen || self.ui_state.speed == SimSpeed::TurboTrain {
            self.ui_state.run_training_gen = false;
            let t0 = Instant::now();
            self.league.run_parallel_training_round(4, 180);
            let el = t0.elapsed().as_secs_f64().max(1e-4);
            self.ui_state.turbo_steps_per_sec = (4.0 * 180.0) / el;

            if self.ui_state.auto_save_enabled
                && self.ui_state.auto_save_every > 0
                && self.league.ppo_updates % self.ui_state.auto_save_every == 0
            {
                if self.league.autosave_default().is_ok() {
                    self.ui_state.checkpoint_metas = scan_checkpoints_dir("models");
                }
            }
        }
        if self.ui_state.start_live_tournament_req {
            self.ui_state.start_live_tournament_req = false;
            self.ui_state.tournament = Some(LiveTournament::start_from_league_with_maps(
                &self.league,
                self.ui_state.tournament_rotate_all_biomes,
                self.ui_state.selected_biome,
                self.seed,
            ));
            self.ui_state.tab = UiTab::Arena;
            self.spawn_current_tournament_match();
        }
        if self.ui_state.skip_tournament_match_req {
            self.ui_state.skip_tournament_match_req = false;
            if let Some(tourney) = self.ui_state.tournament.as_mut() {
                if tourney.active {
                    let tm = tourney.matches[tourney.current_match].clone();
                    self.ui_state.selected_biome = tm.biome;
                    let (a_won, da, db, wa, wb) =
                        self.league.fast_sim_1v1(tm.a_id, tm.b_id, tm.biome);
                    tourney.record_match_result(a_won, da, db, wa, wb);
                    if tourney.active && tourney.advance_to_next_match() {
                        self.spawn_current_tournament_match();
                    }
                }
            }
        }
        if self.ui_state.sim_rest_tournament_req {
            self.ui_state.sim_rest_tournament_req = false;
            if let Some(tourney) = self.ui_state.tournament.as_mut() {
                while tourney.active {
                    let tm = tourney.matches[tourney.current_match].clone();
                    self.ui_state.selected_biome = tm.biome;
                    let (a_won, da, db, wa, wb) =
                        self.league.fast_sim_1v1(tm.a_id, tm.b_id, tm.biome);
                    tourney.record_match_result(a_won, da, db, wa, wb);
                    if tourney.active {
                        tourney.advance_to_next_match();
                    }
                }
            }
        }
        if self.ui_state.next_tournament_match_req {
            self.ui_state.next_tournament_match_req = false;
            if let Some(tourney) = self.ui_state.tournament.as_mut() {
                if tourney.active && tourney.advance_to_next_match() {
                    self.spawn_current_tournament_match();
                }
            }
        }

        let mut spawn_next = false;
        if let Some(tourney) = self.ui_state.tournament.as_mut() {
            if tourney.active {
                let cur_done = tourney
                    .matches
                    .get(tourney.current_match)
                    .and_then(|m| m.winner_id)
                    .is_some();
                if cur_done {
                    tourney.pause_timer -= dt;
                    if tourney.pause_timer <= 0.0 && tourney.advance_to_next_match() {
                        spawn_next = true;
                    }
                } else if self.sim.round_over && self.sim.mages.len() >= 2 {
                    let a_won = self.sim.winner_team == Some(self.sim.mages[0].team)
                        || (self.sim.winner_team.is_none()
                            && self.sim.mages[0].hp >= self.sim.mages[1].hp);
                    if a_won {
                        self.ui_state.tourney_score_a += 1;
                    } else {
                        self.ui_state.tourney_score_b += 1;
                    }
                    let wins_needed = if self.ui_state.tournament_bo3 { 2 } else { 1 };
                    if self.ui_state.tourney_score_a >= wins_needed || self.ui_state.tourney_score_b >= wins_needed {
                        tourney.record_match_result(
                            self.ui_state.tourney_score_a >= self.ui_state.tourney_score_b,
                            self.sim.mages[0].damage_dealt,
                            self.sim.mages[1].damage_dealt,
                            self.sim.mages[0].weaves,
                            self.sim.mages[1].weaves,
                        );
                    } else {
                        // Next round of the SAME Bo3 series: rotate to next map & preserve self.gru_h!
                        self.ui_state.tourney_round += 1;
                        self.seed = self.seed.wrapping_add(1);
                        let next_biome = tourney.next_round_biome();
                        self.ui_state.selected_biome = next_biome;
                        let saved_h = self.gru_h;
                        self.sim = SimState::new(self.seed, ArenaMode::Tournament, next_biome);
                        self.sim.record_visual_events = true;
                        if self.ui_state.draft_mode {
                            let mut drng = Xoshiro256PlusPlus::seed_from_u64(self.seed ^ 0xD4AF_4300);
                            self.sim.enable_arena_draft(&mut drng);
                        }
                        self.sync_sim_fighters();
                        self.gru_h = saved_h;
                    }
                }
            }
        }
        if spawn_next {
            self.spawn_current_tournament_match();
        }

        if self.ui_state.reset_cam_req {
            self.ui_state.reset_cam_req = false;
            self.ui_state.auto_camera = true;
            self.ui_state.follow_mage = None;
            self.cam = Camera2D::default();
        }
        if let Some((jx, jy)) = self.ui_state.minimap_jump.take() {
            self.cam.x = jx;
            self.cam.y = jy;
        }
        if self.ui_state.reset_requested
            || (self.sim.round_over
                && !self
                    .ui_state
                    .tournament
                    .as_ref()
                    .map(|t| t.active)
                    .unwrap_or(false))
        {
            self.ui_state.reset_requested = false;
            self.seed = self.seed.wrapping_add(1);
            if let Some((kind, tier)) = self.ui_state.selected_drill {
                let cfg = crate::sim::DrillConfig {
                    kind,
                    tier,
                    mirror_right: (self.seed & 1) == 1,
                };
                self.sim = crate::sim::setup_drill_sim(self.seed, self.ui_state.selected_biome, cfg);
                self.sim.record_visual_events = true;
            } else {
                self.sim = SimState::new(
                    self.seed,
                    self.ui_state.selected_mode,
                    self.ui_state.selected_biome,
                );
                self.sim.record_visual_events = true;
                if self.ui_state.draft_mode {
                    let mut drng = Xoshiro256PlusPlus::seed_from_u64(self.seed ^ 0xD4AF_4300);
                    self.sim.enable_arena_draft(&mut drng);
                }
            }
            self.sync_sim_fighters();
        }
    }

    fn render_frame(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0001, 0.1);
        self.last_frame = now;
        self.fps_smooth = self.fps_smooth * 0.9 + (1.0 / dt) * 0.1;

        self.handle_ui_requests(dt);

        let (win_w, win_h) = self
            .gpu
            .as_ref()
            .map(|g| (g.config.width.max(1) as f32, g.config.height.max(1) as f32))
            .unwrap_or((1440.0, 860.0));
        let aspect = win_w / win_h;

        let is_p1 = self.ui_state.selected_mode == ArenaMode::PlayP1
            || self.ui_state.fighter_controllers[0] == FighterController::HumanP1;
        if !is_p1 && self.ui_state.tab == UiTab::Arena {
            let pan_speed = 920.0 / self.cam.zoom;
            let mut moved = false;
            if self.input.left {
                self.cam.x -= pan_speed * dt;
                moved = true;
            }
            if self.input.right {
                self.cam.x += pan_speed * dt;
                moved = true;
            }
            if self.input.up {
                self.cam.y -= pan_speed * dt;
                moved = true;
            }
            if self.input.down {
                self.cam.y += pan_speed * dt;
                moved = true;
            }
            if moved {
                self.ui_state.auto_camera = false;
                self.ui_state.follow_mage = None;
            }
        }

        // Sync GUI SFX controls
        self.audio.muted = self.ui_state.sfx_muted;
        self.audio.volume = self.ui_state.sfx_volume;

        // Cinema FX micro-slowmo timers (active strictly at 1x / 2x, never in TurboTrain)
        let cinema_eligible = self.ui_state.cinema_fx_enabled
            && matches!(self.ui_state.speed, SimSpeed::Normal | SimSpeed::Double);
        if !cinema_eligible {
            self.cinema_slowmo_timer = 0.0;
        } else {
            self.cinema_slowmo_timer = (self.cinema_slowmo_timer - dt).max(0.0);
            self.cinema_slowmo_cd = (self.cinema_slowmo_cd - dt).max(0.0);
        }
        let cinema_scale = if self.cinema_slowmo_timer > 0.0 {
            // 0.25s total: 0.30x smoothly ramping back to 1.0x
            let u = 1.0 - (self.cinema_slowmo_timer / 0.25).clamp(0.0, 1.0);
            0.30 + 0.70 * u * u
        } else {
            1.0
        };

        let speed_mul = match self.ui_state.speed {
            SimSpeed::Pause => 0.0,
            SimSpeed::Quarter => 0.25,
            SimSpeed::Half => 0.5,
            SimSpeed::Normal => 1.0 * cinema_scale,
            SimSpeed::Double => 2.0 * cinema_scale,
            SimSpeed::FiveX => 5.0,
            SimSpeed::TurboTrain => 4.0,
        };
        let tourney_paused = self
            .ui_state
            .tournament
            .as_ref()
            .map(|t| t.active && t.pause_timer > 0.0)
            .unwrap_or(false);
        let step_once = self.ui_state.speed == SimSpeed::Pause && self.ui_state.step_one_frame_req;
        if step_once {
            self.ui_state.step_one_frame_req = false;
            self.accum = crate::sim::FIXED_DT;
        } else if !tourney_paused {
            self.accum += dt * speed_mul;
        }
        let max_steps = if step_once { 1 } else { 8 };
        let mut steps = 0;
        let cam_sz_now = self.cam.view_size(aspect);
        let p1_world_x = self.cam.x + ((self.input.cursor_px[0] / win_w) - 0.5) * cam_sz_now[0];
        let p1_world_y = self.cam.y + ((self.input.cursor_px[1] / win_h) - 0.5) * cam_sz_now[1];
        let prev_beam_clashes = self.sim.beam_clashes;
        let prev_clashes = self.sim.beam_clashes + self.sim.spell_clashes;
        let mut audio_pitch = if cinema_scale < 0.98 {
            0.55 + 0.45 * cinema_scale
        } else if matches!(self.ui_state.speed, SimSpeed::Quarter | SimSpeed::Half) {
            0.68
        } else {
            1.0
        };
        if !self.sim.stasis_fields.is_empty() {
            audio_pitch = audio_pitch.min(0.72);
        }
        let sfx_active = !matches!(self.ui_state.speed, SimSpeed::TurboTrain | SimSpeed::FiveX);

        while self.accum >= crate::sim::FIXED_DT && steps < max_steps && !self.sim.round_over {
            let decide_ai = (self.sim.tick as usize) % crate::rl::league::ACTION_REPEAT == 0;
            let mut inputs = Vec::with_capacity(self.sim.mages.len());
            for i in 0..self.sim.mages.len() {
                let ctrl = self.ui_state.fighter_controllers[i % 4].clone();
                if !matches!(ctrl, FighterController::HumanP1) && !decide_ai {
                    if let Some(mut held) = self.cached_ai_inputs[i % 4] {
                        held.rune_action = 0;
                        held.jump = false;
                        inputs.push(held);
                        continue;
                    }
                }
                let inp = match ctrl {
                    FighterController::HumanP1 => {
                        let move_dir = (self.input.right as i8) - (self.input.left as i8);
                        let mut rune_action = if self.input.lmb { 1 } else if self.input.rmb { 2 } else { 0 };
                        if self.input.clear_req {
                            self.input.clear_req = false;
                            rune_action = 2;
                        } else if self.input.pop_req {
                            self.input.pop_req = false;
                            rune_action = crate::runes::RUNE_ACTION_POP;
                        } else if let Some(act) = self.ui_state.p1_pending_rune_act.take() {
                            rune_action = act;
                        }
                        MageInput {
                            move_dir,
                            jump: self.input.jump,
                            aim_target_x: p1_world_x.clamp(24.0, WORLD_W - 24.0),
                            aim_target_y: p1_world_y.clamp(24.0, self.sim.terrain.playable_max_y()),
                            hand_cast: 0,
                            rune_action,
                        }
                    }
                    FighterController::SenseiScript => {
                        let full = sensei_action(&self.sim, i)
                            .to_mage_input(self.sim.mages[i].x, self.sim.mages[i].y);
                        self.cached_ai_inputs[i % 4] = Some(full);
                        full
                    }
                    FighterController::SenseiTier(tier) => {
                        let full = sensei_action_tier(&self.sim, i, tier)
                            .to_mage_input(self.sim.mages[i].x, self.sim.mages[i].y);
                        self.cached_ai_inputs[i % 4] = Some(full);
                        full
                    }
                    FighterController::NeuralNet(aid) => {
                        build_spatial_observation_into(&self.sim, i, false, 0, 0, &mut self.obs_scratch);
                        let mask = compute_live_action_mask(&self.sim, i);
                        let agent = &self.league.agents[aid % self.league.agents.len()];
                        let (act, h_next) = agent.policy.act_eval(
                            &self.obs_scratch,
                            &self.gru_h[i % 4],
                            &mask,
                            &mut self.nn_rng,
                        );
                        self.gru_h[i % 4] = h_next;
                        let full = act.to_mage_input(self.sim.mages[i].x, self.sim.mages[i].y);
                        self.cached_ai_inputs[i % 4] = Some(full);
                        full
                    }
                    FighterController::LoadedModel(mid) => {
                        build_spatial_observation_into(&self.sim, i, false, 0, 0, &mut self.obs_scratch);
                        let mask = compute_live_action_mask(&self.sim, i);
                        if let Some(md) = self.ui_state.loaded_models.get(mid) {
                            let (act, h_next) = md.policy.act_eval(
                                &self.obs_scratch,
                                &self.gru_h[i % 4],
                                &mask,
                                &mut self.nn_rng,
                            );
                            self.gru_h[i % 4] = h_next;
                            let full = act.to_mage_input(self.sim.mages[i].x, self.sim.mages[i].y);
                            self.cached_ai_inputs[i % 4] = Some(full);
                            full
                        } else {
                            MageInput::default()
                        }
                    }
                };
                let inp = if i == 1 && self.sim.drill.is_some() {
                    crate::sim::drill_opponent_input(&self.sim, i).unwrap_or(inp)
                } else {
                    inp
                };
                inputs.push(inp);
            }
            let prev_ev_len = self.sim.visual_events.len();
            let prev_boulders = self.sim.boulders.len();
            let mut pre_snap: [(bool, f32, u32, f32, f32, Vec<Rune>); 4] = [
                (false, 0.0, 0, 0.0, 0.0, Vec::new()),
                (false, 0.0, 0, 0.0, 0.0, Vec::new()),
                (false, 0.0, 0, 0.0, 0.0, Vec::new()),
                (false, 0.0, 0, 0.0, 0.0, Vec::new()),
            ];
            for (mi, m) in self.sim.mages.iter().enumerate().take(4) {
                pre_snap[mi] = (
                    m.alive,
                    m.hp,
                    m.style_counters.total_casts,
                    m.damage_dealt,
                    m.healed_hp_total,
                    m.rune_buf.runes.clone(),
                );
            }

            self.sim.step_with_inputs(&inputs);

            // GUI-only live telemetry: Procedural SFX, Cinema FX triggers, Grimoire rune usage & Hall of Deadly Combos
            let mut trigger_cinema = false;
            let mut max_hp_drop = 0.0_f32;
            for (mi, m) in self.sim.mages.iter().enumerate().take(4) {
                let (was_alive, prev_hp, prev_casts, prev_dmg, prev_healed, ref buf_runes) = pre_snap[mi];
                let hp_drop = (prev_hp - m.hp).max(0.0);
                if hp_drop > max_hp_drop {
                    max_hp_drop = hp_drop;
                }
                if was_alive && !m.alive {
                    trigger_cinema = true;
                    if sfx_active {
                        self.audio.play(audio::SfxKind::Ko, audio_pitch);
                    }
                }
                if sfx_active && m.healed_hp_total > prev_healed + 0.5 {
                    self.audio.play(audio::SfxKind::Heal, audio_pitch);
                }
                // Detect new cast from pre-step rune buffer
                if m.style_counters.total_casts > prev_casts && !buf_runes.is_empty() {
                    if let FighterController::NeuralNet(aid) = self.ui_state.fighter_controllers[mi] {
                        if aid < 4 {
                            for &r in buf_runes {
                                self.ui_state.session_agent_rune_counts[aid][r as usize] += 1;
                            }
                        }
                    }
                    if buf_runes.len() >= 2 {
                        self.last_cast_combo[mi] = Some((
                            m.name.clone(),
                            buf_runes.clone(),
                            self.sim.time,
                            0.0,
                        ));
                    }
                    if sfx_active {
                        let sfx = if buf_runes.contains(&Rune::Catalyst) {
                            Some(audio::SfxKind::Catalyst)
                        } else if buf_runes.contains(&Rune::NullField) {
                            Some(audio::SfxKind::NullField)
                        } else if buf_runes.contains(&Rune::SoulLink) {
                            Some(audio::SfxKind::SoulLink)
                        } else if buf_runes.contains(&Rune::Briar) {
                            Some(audio::SfxKind::Briar)
                        } else if buf_runes.contains(&Rune::BlackHole) {
                            Some(audio::SfxKind::BlackHole)
                        } else if buf_runes.contains(&Rune::WorldSlash) {
                            Some(audio::SfxKind::WorldSlash)
                        } else if buf_runes.contains(&Rune::Portal) || buf_runes.contains(&Rune::Rewind) || buf_runes.contains(&Rune::AstralEcho) || buf_runes.contains(&Rune::ChronoHaste) {
                            Some(audio::SfxKind::PortalRewind)
                        } else if buf_runes.contains(&Rune::Golem) || buf_runes.contains(&Rune::Architect) || buf_runes.contains(&Rune::Solidify) || buf_runes.contains(&Rune::Obelisk) {
                            Some(audio::SfxKind::GolemConstruct)
                        } else if buf_runes.contains(&Rune::Devour) || buf_runes.contains(&Rune::Mimic) {
                            Some(audio::SfxKind::Devour)
                        } else if buf_runes.contains(&Rune::Domain) || buf_runes.contains(&Rune::Maelstrom) {
                            Some(audio::SfxKind::Domain)
                        } else if buf_runes.contains(&Rune::SpiritWalk) {
                            Some(audio::SfxKind::Warp)
                        } else if buf_runes.contains(&Rune::Heal) || buf_runes.contains(&Rune::ManaFont) {
                            Some(audio::SfxKind::Heal)
                        } else if buf_runes.contains(&Rune::Warp) || buf_runes.contains(&Rune::Anchor) || buf_runes.contains(&Rune::Swap) {
                            Some(audio::SfxKind::Warp)
                        } else if buf_runes.contains(&Rune::Lightning) {
                            Some(audio::SfxKind::Lightning)
                        } else if buf_runes.contains(&Rune::Ice) || buf_runes.contains(&Rune::FrostSpike) {
                            Some(audio::SfxKind::Ice)
                        } else if buf_runes.contains(&Rune::Fire) {
                            Some(audio::SfxKind::Fire)
                        } else if buf_runes.contains(&Rune::Acid) {
                            Some(audio::SfxKind::Acid)
                        } else if buf_runes.contains(&Rune::Water) {
                            Some(audio::SfxKind::Water)
                        } else if buf_runes.contains(&Rune::Earth) || buf_runes.contains(&Rune::Quake) {
                            Some(audio::SfxKind::Earth)
                        } else if buf_runes.contains(&Rune::Wind) || buf_runes.contains(&Rune::Nova) || buf_runes.contains(&Rune::ForcePush) {
                            Some(audio::SfxKind::Wind)
                        } else {
                            None
                        };
                        if let Some(k) = sfx {
                            self.audio.play(k, audio_pitch);
                        }
                    }
                }
                // Attribute damage dealt within 1.8s of a cast to Hall of Deadly Combos
                let d_dmg = (m.damage_dealt - prev_dmg).max(0.0);
                if d_dmg > 0.5 {
                    if let Some((ref author, ref runes, cast_t, ref mut acc_dmg)) = self.last_cast_combo[mi] {
                        if self.sim.time - cast_t <= 1.8 {
                            *acc_dmg += d_dmg;
                            if *acc_dmg >= 14.0 {
                                let total = *acc_dmg;
                                let author_s = author.clone();
                                let runes_v = runes.clone();
                                if let Some(existing) = self
                                    .ui_state
                                    .hall_of_combos
                                    .iter_mut()
                                    .find(|c| c.author == author_s && c.runes == runes_v)
                                {
                                    if total > existing.max_damage {
                                        existing.max_damage = total;
                                    }
                                    existing.uses += 1;
                                } else {
                                    let fkey = runes_v
                                        .iter()
                                        .map(|r| r.name())
                                        .collect::<Vec<_>>()
                                        .join("->");
                                    self.ui_state.hall_of_combos.push(ComboRecord {
                                        author: author_s,
                                        author_color: m.color,
                                        formula_key: fkey,
                                        runes: runes_v,
                                        max_damage: total,
                                        uses: 1,
                                    });
                                }
                                self.ui_state.hall_of_combos.sort_by(|a, b| {
                                    b.max_damage
                                        .partial_cmp(&a.max_damage)
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                });
                                if self.ui_state.hall_of_combos.len() > 10 {
                                    self.ui_state.hall_of_combos.truncate(10);
                                }
                            }
                        }
                    }
                }
            }
            if sfx_active && self.sim.boulders.len() > prev_boulders {
                self.audio.play(audio::SfxKind::ChunkBreak, audio_pitch);
            }
            if self.sim.visual_events.len() > prev_ev_len {
                for ev in &self.sim.visual_events[prev_ev_len..] {
                    match ev {
                        VisualEvent::Popup { text, .. } => {
                            let t = text.as_str();
                            if t.contains("OIL BLAST") {
                                if sfx_active { self.audio.play(audio::SfxKind::OilBlast, audio_pitch); }
                            } else if t.contains("COLLAPSE") {
                                trigger_cinema = true;
                                if sfx_active { self.audio.play(audio::SfxKind::ChunkBreak, audio_pitch); }
                            } else if t.contains("WALL SLAM") {
                                if max_hp_drop >= 18.0 { trigger_cinema = true; }
                                if sfx_active { self.audio.play(audio::SfxKind::WallSlam, audio_pitch); }
                            } else if t.contains("SHIELD BREAK") {
                                trigger_cinema = true;
                                if sfx_active { self.audio.play(audio::SfxKind::ShieldBreak, audio_pitch); }
                            } else if t.contains("CRYSTAL SHATTERED") {
                                trigger_cinema = true;
                                if sfx_active { self.audio.play(audio::SfxKind::CrystalShatter, audio_pitch); }
                            } else if t.contains("WARP") || t.contains("ANCHOR") {
                                if sfx_active { self.audio.play(audio::SfxKind::Warp, audio_pitch); }
                            }
                        }
                        VisualEvent::PortalFlash { .. } => {
                            if sfx_active { self.audio.play(audio::SfxKind::Warp, audio_pitch); }
                        }
                        VisualEvent::RuneWeave { mage_id, buf_len, tier, .. } => {
                            if *mage_id < 4 {
                                self.vfx.weave_pop[*mage_id] = (0.14, *buf_len as usize);
                            }
                            if sfx_active {
                                // Smooth pentatonic scale rising across buffer lengths 1..16 + harmonic overtones on Resonance T2-T4
                                const PENTA: [f32; 16] = [
                                    0.80, 0.90, 1.00, 1.125, 1.25, 1.50, 1.667, 1.80,
                                    2.00, 2.08, 2.15, 2.22, 2.28, 2.34, 2.39, 2.44,
                                ];
                                let idx = (*buf_len as usize).saturating_sub(1).min(15);
                                let base_p = PENTA[idx] * audio_pitch;
                                self.audio.play_scaled(audio::SfxKind::RuneWeave, base_p, 0.52);
                                if *tier >= 2 {
                                    self.audio.play_scaled(audio::SfxKind::RuneWeave, (base_p * 1.498).min(2.85), 0.36);
                                }
                                if *tier >= 4 {
                                    self.audio.play_scaled(audio::SfxKind::RuneWeave, (base_p * 1.995).min(3.10), 0.30);
                                }
                            }
                        }
                        VisualEvent::RunePop { .. } => {
                            if sfx_active {
                                self.audio.play_scaled(audio::SfxKind::RunePop, audio_pitch, 0.56);
                            }
                        }
                        VisualEvent::SpellClear { .. } => {
                            if sfx_active {
                                self.audio.play_scaled(audio::SfxKind::SpellClear, audio_pitch, 0.58);
                            }
                        }
                        VisualEvent::HealBurst { tier, .. } => {
                            if sfx_active && *tier >= 2 {
                                let p_boost = 1.0 + ((*tier - 2) as f32) * 0.06;
                                self.audio.play_scaled(audio::SfxKind::HealMajor, audio_pitch * p_boost, 0.85);
                            }
                        }
                        VisualEvent::SpellCast { mage_id, rune_count, max_tier, .. } => {
                            if *mage_id < 4 {
                                let kick = if *rune_count >= 8 || *max_tier >= 3 { 1.0 } else if *rune_count >= 4 { 0.65 } else { 0.38 };
                                self.vfx.cast_recoil[*mage_id] = kick;
                            }
                            if sfx_active {
                                let deep_pitch = if *rune_count >= 6 || *max_tier >= 3 { 0.78 } else { 1.04 };
                                let vol = if *rune_count >= 6 || *max_tier >= 3 { 0.78 } else { 0.56 };
                                self.audio.play_scaled(audio::SfxKind::CastRelease, audio_pitch * deep_pitch, vol);
                            }
                        }
                        VisualEvent::CombatNumber { mage_id, x, y, amount, kind, big, .. } => {
                            self.vfx.record_combat_number(
                                &mut self.ui_state.combat_numbers,
                                *mage_id,
                                *x,
                                *y,
                                *amount,
                                *kind,
                                *big,
                            );
                        }
                        VisualEvent::TerrainImpact { x, y, radius, kind, .. } => {
                            self.vfx.push_decal(*x, *y, *radius, *kind);
                        }
                        _ => {}
                    }
                }
            }
            if trigger_cinema && cinema_eligible && self.cinema_slowmo_cd <= 0.0 {
                self.cinema_slowmo_timer = 0.25;
                self.cinema_slowmo_cd = 1.8;
            }

            self.accum -= crate::sim::FIXED_DT;
            steps += 1;
        }

        let allow_shake = self.ui_state.fx_shake_enabled
            && matches!(
                self.ui_state.speed,
                SimSpeed::Quarter | SimSpeed::Half | SimSpeed::Normal | SimSpeed::Double
            );
        if allow_shake {
            if self.sim.pending_shake > 0.0 {
                self.cam.shake = (self.cam.shake + self.sim.pending_shake).min(16.0);
            }
            if self.sim.beam_clashes + self.sim.spell_clashes > prev_clashes {
                self.cam.shake = (self.cam.shake + 6.5).min(16.0);
            }
        }
        if self.sim.beam_clashes > prev_beam_clashes
            && matches!(
                self.ui_state.speed,
                SimSpeed::Quarter | SimSpeed::Half | SimSpeed::Normal | SimSpeed::Double
            )
        {
            let slowmo = match self.ui_state.speed {
                SimSpeed::Quarter => 0.55,
                SimSpeed::Half => 0.75,
                _ => 1.0,
            };
            self.audio.play(audio::SfxKind::BeamClash, slowmo);
        }
        self.sim.pending_shake = 0.0;
        self.cam.shake = (self.cam.shake - dt * 38.0).max(0.0);

        if let Some(fid) = self.ui_state.follow_mage {
            if let Some(m) = self.sim.mages.get(fid) {
                if m.alive {
                    let a = (dt * 7.0).clamp(0.01, 1.0);
                    self.cam.x += (m.x - self.cam.x) * a;
                    self.cam.y += (m.y - self.cam.y) * a;
                }
            }
        } else if self.ui_state.auto_camera {
            self.cam.update_auto(&self.sim, aspect, dt, is_p1, [p1_world_x, p1_world_y]);
        }
        self.cam.clamp_to_world(aspect);

        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        gpu.upload_terrain(&mut self.sim);
        self.vfx.tick(dt, &self.sim, &mut self.ui_state.combat_numbers);
        gpu.build_scene_instances_and_lights(
            &self.sim,
            self.ui_state.follow_mage,
            self.ui_state.lights_enabled,
            &self.vfx,
        );

        let cam_size = self.cam.view_size(aspect);
        let cam_rect_world = [
            self.cam.x - cam_size[0] * 0.5,
            self.cam.y - cam_size[1] * 0.5,
            cam_size[0],
            cam_size[1],
        ];
        let tod = match self.sim.time_of_day {
            TimeOfDay::Day => 0.0,
            TimeOfDay::Dusk => 1.0,
            TimeOfDay::Night => 2.0,
        };
        let shake_x = (self.sim.time * 47.0).sin() * self.cam.shake;
        let shake_y = (self.sim.time * 53.0).cos() * self.cam.shake;

        let biome_id = match self.sim.biome {
            Biome::GrandMageSpire => 0,
            Biome::ObsidianMagmaRift => 1,
            Biome::SunkenFloodedTemple => 2,
            Biome::ShatteredSkyIslands => 3,
            Biome::AlchemicalVault => 4,
            Biome::FrozenGlacierCitadel => 5,
            Biome::ObsidianPrismSanctum => 6,
        };
        let weather_id = match self.sim.weather {
            Weather::Clear => 0,
            Weather::Rain => 1,
            Weather::Windstorm => 2,
            Weather::Ashfall => 3,
        };
        let cam_u = CameraUniform {
            cam_pos: [self.cam.x, self.cam.y],
            cam_size,
            world_size: [WORLD_W, WORLD_H],
            time: self.sim.time,
            tod,
            void_y: self.sim.void_level_y,
            light_count: gpu.lights.len() as u32,
            shake_x,
            shake_y,
            biome_id,
            weather_id,
            _pad0: 0,
            _pad1: 0,
        };
        gpu.queue
            .write_buffer(&gpu.camera_buf, 0, bytemuck::bytes_of(&cam_u));
        if !gpu.lights.is_empty() {
            gpu.queue
                .write_buffer(&gpu.lights_buf, 0, bytemuck::cast_slice(&gpu.lights));
        }
        if !gpu.instances.is_empty() {
            gpu.queue
                .write_buffer(&gpu.instance_buf, 0, bytemuck::cast_slice(&gpu.instances));
        }
        if !gpu.fluid_splats.is_empty() {
            gpu.queue
                .write_buffer(&gpu.fluid_splat_buf, 0, bytemuck::cast_slice(&gpu.fluid_splats));
        }

        let bloom_down_u = BloomUniform {
            texel_size: [
                1.0 / gpu.config.width.max(1) as f32,
                1.0 / gpu.config.height.max(1) as f32,
            ],
            threshold: 0.80,
            offset: 2.0,
        };
        let bloom_up_u = BloomUniform {
            texel_size: [
                2.0 / gpu.config.width.max(1) as f32,
                2.0 / gpu.config.height.max(1) as f32,
            ],
            threshold: 0.0,
            offset: 1.5,
        };
        gpu.queue
            .write_buffer(&gpu.bloom_down_buf, 0, bytemuck::bytes_of(&bloom_down_u));
        gpu.queue
            .write_buffer(&gpu.bloom_up_buf, 0, bytemuck::bytes_of(&bloom_up_u));

        let mut comp_u = CompositeUniform {
            wells: [[0.0; 4]; 8],
            well_count: 0,
            bloom_intensity: 0.65,
            time: self.sim.time,
            _pad: 0.0,
        };
        for g in self.sim.gravity_wells.iter().take(8) {
            let ux = (g.x - self.cam.x) / cam_size[0] + 0.5;
            let uy = (g.y - self.cam.y) / cam_size[1] + 0.5;
            let ur = (g.radius / cam_size[0]).clamp(0.02, 0.30);
            comp_u.wells[comp_u.well_count as usize] = [ux, uy, ur, 0.85];
            comp_u.well_count += 1;
        }
        gpu.queue
            .write_buffer(&gpu.composite_buf, 0, bytemuck::bytes_of(&comp_u));

        let output = match gpu.surface.get_current_texture() {
            Ok(tex) => tex,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                return;
            }
            Err(_) => return,
        };
        let swap_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let raw_input = gpu.egui_winit.take_egui_input(&gpu.window);
        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            draw_ui(
                ctx,
                &mut self.sim,
                &mut self.league,
                &mut self.ui_state,
                cam_rect_world,
                self.fps_smooth,
            );
        });
        gpu.egui_winit
            .handle_platform_output(&gpu.window, full_output.platform_output);
        let tris = gpu
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, delta) in &full_output.textures_delta.set {
            gpu.egui_renderer
                .update_texture(&gpu.device, &gpu.queue, *id, delta);
        }
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gpu.config.width, gpu.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame_encoder"),
            });
        gpu.egui_renderer.update_buffers(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &tris,
            &screen_desc,
        );

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bg_hdr_scene_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &gpu.targets.bg_scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            rpass.set_pipeline(&gpu.arena_pipeline);
            rpass.set_bind_group(0, &gpu.arena_bind_group, &[]);
            rpass.draw(0..3, 0..1);

            if gpu.world_instance_count > 0 {
                rpass.set_pipeline(&gpu.effects_pipeline);
                rpass.set_bind_group(0, &gpu.effects_bind_group, &[]);
                rpass.set_vertex_buffer(0, gpu.instance_buf.slice(..));
                rpass.draw(0..6, 0..gpu.world_instance_count);
            }
        }

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fluid_splat_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gpu.targets.fluid_a_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gpu.targets.fluid_b_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            if !gpu.fluid_splats.is_empty() {
                rpass.set_pipeline(&gpu.fluid_splat_pipeline);
                rpass.set_bind_group(0, &gpu.fluid_splat_bg, &[]);
                rpass.set_vertex_buffer(0, gpu.fluid_splat_buf.slice(..));
                rpass.draw(0..6, 0..gpu.fluid_splats.len() as u32);
            }
        }

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr_scene_resolve_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &gpu.targets.scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            rpass.set_pipeline(&gpu.fluid_resolve_pipeline);
            rpass.set_bind_group(0, &gpu.targets.fluid_resolve_bg, &[]);
            rpass.draw(0..3, 0..1);

            let total_inst = gpu.instances.len() as u32;
            if total_inst > gpu.world_instance_count {
                rpass.set_pipeline(&gpu.effects_pipeline);
                rpass.set_bind_group(0, &gpu.effects_bind_group, &[]);
                rpass.set_vertex_buffer(0, gpu.instance_buf.slice(..));
                rpass.draw(0..6, gpu.world_instance_count..total_inst);
            }
        }

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom_down_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &gpu.targets.bloom_b_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            rpass.set_pipeline(&gpu.bloom_down_pipeline);
            rpass.set_bind_group(0, &gpu.targets.bloom_down_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom_up_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &gpu.targets.bloom_a_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            rpass.set_pipeline(&gpu.bloom_up_pipeline);
            rpass.set_bind_group(0, &gpu.targets.bloom_up_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            rpass.set_pipeline(&gpu.composite_pipeline);
            rpass.set_bind_group(0, &gpu.targets.composite_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            let mut rpass_static = rpass.forget_lifetime();
            gpu.egui_renderer
                .render(&mut rpass_static, &tris, &screen_desc);
        }

        gpu.queue.submit(std::iter::once(encoder.finish()));
        output.present();

        for id in &full_output.textures_delta.free {
            gpu.egui_renderer.free_texture(id);
        }
    }
}

impl ApplicationHandler for RuneForgeApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_none() {
            let attrs = Window::default_attributes()
                .with_title("RuneForge v4.7.0 — v51 Engine Optimization & Dark Arcane Visuals")
                .with_inner_size(LogicalSize::new(1440.0, 860.0));
            let window = Arc::new(
                event_loop
                    .create_window(attrs)
                    .expect("failed to create window"),
            );
            let gpu = GpuState::new(window.clone()).expect("failed to initialize wgpu");
            self.gpu = Some(gpu);
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let mut consumed = false;
        let mut egui_wants_ptr = false;
        let mut egui_wants_kbd = false;
        if let Some(gpu) = self.gpu.as_mut() {
            let resp = gpu.egui_winit.on_window_event(&gpu.window, &event);
            consumed = resp.consumed;
            egui_wants_ptr = gpu.egui_ctx.wants_pointer_input();
            egui_wants_kbd = gpu.egui_ctx.wants_keyboard_input();
        }

        let is_p1 = self.ui_state.selected_mode == ArenaMode::PlayP1
            || self.ui_state.fighter_controllers[0] == FighterController::HumanP1;

        match event {
            WindowEvent::CloseRequested => {
                if self.ui_state.auto_save_enabled && self.league.ppo_updates > 0 {
                    let _ = self.league.autosave_default();
                }
                self.gpu = None;
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.resize(new_size.width, new_size.height);
                }
            }
            WindowEvent::KeyboardInput { event: kev, .. } if !egui_wants_kbd => {
                let pressed = kev.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = kev.physical_key {
                    match code {
                        KeyCode::KeyA | KeyCode::ArrowLeft => self.input.left = pressed,
                        KeyCode::KeyD | KeyCode::ArrowRight => self.input.right = pressed,
                        KeyCode::KeyW | KeyCode::ArrowUp => {
                            self.input.up = pressed;
                            if is_p1 {
                                self.input.jump = pressed;
                            }
                        }
                        KeyCode::KeyS | KeyCode::ArrowDown => self.input.down = pressed,
                        KeyCode::Space => self.input.jump = pressed,
                        KeyCode::KeyR if pressed && !kev.repeat && is_p1 => {
                            self.input.clear_req = true;
                        }
                        KeyCode::Backspace | KeyCode::KeyX if pressed && !kev.repeat && is_p1 => {
                            self.input.pop_req = true;
                        }
                        KeyCode::Escape if pressed && !kev.repeat => {
                            self.ui_state.follow_mage = None;
                            self.ui_state.auto_camera = true;
                        }
                        KeyCode::Period if pressed && !kev.repeat && self.ui_state.speed == SimSpeed::Pause => {
                            self.ui_state.step_one_frame_req = true;
                        }
                        KeyCode::KeyC if pressed && !kev.repeat => {
                            self.ui_state.reset_cam_req = true;
                        }
                        KeyCode::KeyV if pressed && !kev.repeat => {
                            self.ui_state.show_ai_vision = !self.ui_state.show_ai_vision;
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } if !consumed && !egui_wants_ptr => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) * 0.02,
                };
                self.ui_state.auto_camera = false;
                self.ui_state.follow_mage = None;
                let (w, h) = self
                    .gpu
                    .as_ref()
                    .map(|g| (g.config.width.max(1) as f32, g.config.height.max(1) as f32))
                    .unwrap_or((1440.0, 860.0));
                let aspect = w / h;
                let old_sz = self.cam.view_size(aspect);
                let norm_x = (self.input.cursor_px[0] / w) - 0.5;
                let norm_y = (self.input.cursor_px[1] / h) - 0.5;
                let world_under_x = self.cam.x + norm_x * old_sz[0];
                let world_under_y = self.cam.y + norm_y * old_sz[1];

                self.cam.zoom = (self.cam.zoom * (1.0 + scroll * 0.14)).clamp(1.0, 2.8);
                let new_sz = self.cam.view_size(aspect);
                self.cam.x = world_under_x - norm_x * new_sz[0];
                self.cam.y = world_under_y - norm_y * new_sz[1];
                self.cam.clamp_to_world(aspect);
            }
            WindowEvent::MouseInput { state, button, .. } if !consumed && !egui_wants_ptr => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Middle => {
                        self.cam.dragging = pressed;
                        if pressed {
                            self.ui_state.auto_camera = false;
                            self.ui_state.follow_mage = None;
                        }
                    }
                    MouseButton::Right => {
                        if is_p1 {
                            self.input.rmb = pressed;
                        } else {
                            self.cam.dragging = pressed;
                            if pressed {
                                self.ui_state.auto_camera = false;
                                self.ui_state.follow_mage = None;
                            }
                        }
                    }
                    MouseButton::Left => {
                        if is_p1 {
                            self.input.lmb = pressed;
                        } else {
                            self.cam.dragging = pressed;
                            if pressed {
                                self.ui_state.auto_camera = false;
                                self.ui_state.follow_mage = None;
                            }
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let cur = [position.x as f32, position.y as f32];
                self.input.cursor_px = cur;
                if self.cam.dragging {
                    let (w, h) = self
                        .gpu
                        .as_ref()
                        .map(|g| (g.config.width.max(1) as f32, g.config.height.max(1) as f32))
                        .unwrap_or((1440.0, 860.0));
                    let aspect = w / h;
                    let vsz = self.cam.view_size(aspect);
                    let dx = cur[0] - self.cam.last_cursor[0];
                    let dy = cur[1] - self.cam.last_cursor[1];
                    self.cam.x -= (dx / w) * vsz[0];
                    self.cam.y -= (dy / h) * vsz[1];
                    self.cam.clamp_to_world(aspect);
                }
                self.cam.last_cursor = cur;
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
                if let Some(gpu) = self.gpu.as_ref() {
                    gpu.window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

pub fn run_app(seed: u64) -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| format!("EventLoop error: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = RuneForgeApp::new(seed);
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("run_app error: {e}"))
}

#[cfg(test)]
mod tests {
    #[test]
    fn wgsl_shaders_and_bind_group_layouts_validate_on_gpu() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })) else {
            return;
        };
        let (device, _queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("test-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("request_device failed");

        for (label, src) in [
            ("arena.wgsl", include_str!("arena.wgsl")),
            ("effects.wgsl", include_str!("effects.wgsl")),
            ("fluid_resolve.wgsl", include_str!("fluid_resolve.wgsl")),
            ("bloom_kawase.wgsl", include_str!("bloom_kawase.wgsl")),
            ("composite.wgsl", include_str!("composite.wgsl")),
        ] {
            let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
        }

        // Validate effects.wgsl bind group layout (camera + 2D dynamic lights)
        let effects_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("effects_validate"),
            source: wgpu::ShaderSource::Wgsl(include_str!("effects.wgsl").into()),
        });
        let effects_bgl_test = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("effects_bgl_test"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let effects_pl_test = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("effects_pl_test"),
            bind_group_layouts: &[&effects_bgl_test],
            push_constant_ranges: &[],
        });
        let inst_layout_test = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<super::InstanceGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x2 },
                wgpu::VertexAttribute { offset: 8, shader_location: 1, format: wgpu::VertexFormat::Float32x2 },
                wgpu::VertexAttribute { offset: 16, shader_location: 2, format: wgpu::VertexFormat::Float32x4 },
                wgpu::VertexAttribute { offset: 32, shader_location: 3, format: wgpu::VertexFormat::Float32x4 },
                wgpu::VertexAttribute { offset: 48, shader_location: 4, format: wgpu::VertexFormat::Float32 },
                wgpu::VertexAttribute { offset: 52, shader_location: 5, format: wgpu::VertexFormat::Uint32 },
                wgpu::VertexAttribute { offset: 56, shader_location: 6, format: wgpu::VertexFormat::Float32 },
            ],
        };
        let _effects_pipe_test = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("effects_pipeline_test"),
            layout: Some(&effects_pl_test),
            vertex: wgpu::VertexState {
                module: &effects_shader,
                entry_point: "vs_main",
                buffers: &[inst_layout_test],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &effects_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let fluid_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_resolve_validate"),
            source: wgpu::ShaderSource::Wgsl(include_str!("fluid_resolve.wgsl").into()),
        });
        let fluid_splat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_splat_bgl_test"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let fluid_resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_resolve_bgl_test"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let fluid_splat_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_splat_pl_test"),
            bind_group_layouts: &[&fluid_splat_bgl],
            push_constant_ranges: &[],
        });
        let fluid_resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_resolve_pl_test"),
            bind_group_layouts: &[&fluid_resolve_bgl],
            push_constant_ranges: &[],
        });
        let hdr_format = wgpu::TextureFormat::Rgba16Float;
        let splat_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<super::FluidSplatGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x2 },
                wgpu::VertexAttribute { offset: 8, shader_location: 1, format: wgpu::VertexFormat::Float32 },
                wgpu::VertexAttribute { offset: 12, shader_location: 2, format: wgpu::VertexFormat::Uint32 },
                wgpu::VertexAttribute { offset: 16, shader_location: 3, format: wgpu::VertexFormat::Float32 },
                wgpu::VertexAttribute { offset: 20, shader_location: 4, format: wgpu::VertexFormat::Float32 },
            ],
        };
        let _splat_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fluid_splat_pipeline_test"),
            layout: Some(&fluid_splat_pl),
            vertex: wgpu::VertexState {
                module: &fluid_shader,
                entry_point: "vs_splat",
                buffers: &[splat_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &fluid_shader,
                entry_point: "fs_splat",
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let _resolve_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fluid_resolve_pipeline_test"),
            layout: Some(&fluid_resolve_pl),
            vertex: wgpu::VertexState {
                module: &fluid_shader,
                entry_point: "vs_resolve",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &fluid_shader,
                entry_point: "fs_resolve",
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let _bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("arena_bgl_test"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
    }

    #[test]
    fn test_terrain_tex_encoding_and_cracks() {
        use super::*;
        let mut grid = TerrainGrid::new();
        grid.cells.fill(Material::Empty);
        grid.hp.fill(0);
        // Place a 3x3 Stone block centered at (100, 100)
        for dy in -1_isize..=1 {
            for dx in -1_isize..=1 {
                let x = (100 + dx) as usize;
                let y = (100 + dy) as usize;
                let i = y * GRID_W + x;
                grid.cells[i] = Material::Stone;
                grid.hp[i] = Material::Stone.base_hp();
            }
        }
        // Damage center cell to ~40% HP
        let center = 100 * GRID_W + 100;
        grid.hp[center] = 26;

        let mut rgba = vec![0u8; GRID_W * GRID_H * 4];
        encode_terrain_rgba(&grid, &mut rgba);

        // Empty cell -> [0, 0, 0, 0]
        assert_eq!(&rgba[0..4], &[0, 0, 0, 0]);
        // Top-middle cell (100, 99): Stone(2), full HP(255), top_air bit0=1, bottom_air bit1=0
        let top_mid = (99 * GRID_W + 100) * 4;
        assert_eq!(rgba[top_mid], Material::Stone as u8);
        assert_eq!(rgba[top_mid + 1], 255);
        assert_eq!(rgba[top_mid + 2] & 1, 1, "Top cell must have top_air bit set");
        assert_eq!(rgba[top_mid + 2] & 2, 0, "Top cell must NOT have bottom_air bit set");
        assert!(rgba[top_mid + 3] >= 1, "Solid cell must have non-zero alpha");

        // Damaged center cell (100, 100): Stone(2), hp_ratio ~102, air_mask = 0 (surrounded!)
        let c_off = center * 4;
        assert_eq!(rgba[c_off], Material::Stone as u8);
        assert!(rgba[c_off + 1] > 90 && rgba[c_off + 1] < 120, "Damaged cell G channel must encode ~40% HP, got {}", rgba[c_off + 1]);
        assert_eq!(rgba[c_off + 2], 0, "Interior cell must have air_mask == 0");
    }
}
