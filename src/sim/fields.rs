use wide::f32x8;
use crate::sim::terrain::{Material, TerrainGrid, CELL_SIZE, GRID_H, GRID_W, WORLD_H, WORLD_W};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const FIELD_W: usize = 160;
pub const FIELD_H: usize = 80;
pub const FIELD_CELL: f32 = 20.0;
pub const MAX_PARTICLES: usize = 16_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Weather {
    Clear,
    Rain,
    Windstorm,
    Ashfall,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimeOfDay {
    Day,
    Dusk,
    Night,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum ParticleKind {
    Water = 0,
    Acid = 1,
    Lava = 2,
    Oil = 3,
    Fire = 4,
    BlueFire = 5,
    Steam = 6,
    Smoke = 7,
    IceShard = 8,
    Ember = 9,
    Spark = 10,
    Debris = 11,
}

#[derive(Debug, Clone, Copy)]
pub struct Particle {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub life: f32,
    pub max_life: f32,
    pub kind: ParticleKind,
    pub owner: i8, // -1 = environment
}

#[derive(Debug, Clone, Copy)]
pub struct ShieldDome {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
}

pub const DOME_HIT_ACID: u8 = 1;
pub const DOME_HIT_LAVA: u8 = 2;
pub const DOME_HIT_FIRE: u8 = 4;
pub const DOME_HIT_BFIRE: u8 = 8;
pub const DOME_HIT_OIL: u8 = 16;

#[derive(Debug, Clone)]
pub struct LightningArc {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub life: f32,
    pub intensity: f32,
}

/// Layer 2: 2D Eulerian wind/pressure/temperature/steam fields + PIC/FLIP-lite fluid/smoke solver + lightning conductivity.
pub struct ElementalFields {
    pub wind_x: Vec<f32>,
    pub wind_y: Vec<f32>,
    pub pressure: Vec<f32>,
    pub temp: Vec<f32>,
    pub steam: Vec<f32>,
    pub water_density: Vec<u16>,
    pub acid_density: Vec<u16>,
    pub lava_density: Vec<u16>,
    pub oil_density: Vec<u16>,
    pub fire_density: Vec<u16>,
    pub blue_fire_density: Vec<u16>,
    pub smoke_density: Vec<u16>,
    pub fluid_vx: Vec<[f32; 4]>,
    pub fluid_vy: Vec<[f32; 4]>,
    pub oil_explosions: Vec<(f32, f32, i8)>,
    pub acid_metal_fumes: Vec<(f32, f32, i8)>,
    pub briar_ignitions: Vec<(f32, f32, i8)>,
    pub ring_cursor: usize,
    pub px: Vec<f32>,
    pub py: Vec<f32>,
    pub pvx: Vec<f32>,
    pub pvy: Vec<f32>,
    pub plife: Vec<f32>,
    pub pmax_life: Vec<f32>,
    pub pkind: Vec<ParticleKind>,
    pub powner: Vec<i8>,
    pub lightning_arcs: Vec<LightningArc>,
    pub visited_stamp: Vec<u32>,
    pub current_stamp: u32,
    pub cell_flags: Vec<u8>,
    pub active_fidxs: Vec<u16>,
    pub dense_reset: bool,
    pub has_dense_smoke: bool,
    pub spawn_scratch: Vec<Particle>,
    pub step_seq: u32,
}

impl ElementalFields {
    pub fn new() -> Self {
        let n = FIELD_W * FIELD_H;
        Self {
            wind_x: vec![0.0; n],
            wind_y: vec![0.0; n],
            pressure: vec![0.0; n],
            temp: vec![20.0; n],
            steam: vec![0.0; n],
            water_density: vec![0; n],
            acid_density: vec![0; n],
            lava_density: vec![0; n],
            oil_density: vec![0; n],
            fire_density: vec![0; n],
            blue_fire_density: vec![0; n],
            smoke_density: vec![0; n],
            fluid_vx: vec![[0.0; 4]; n],
            fluid_vy: vec![[0.0; 4]; n],
            oil_explosions: Vec::with_capacity(16),
            acid_metal_fumes: Vec::with_capacity(16),
            briar_ignitions: Vec::with_capacity(16),
            ring_cursor: 0,
            px: Vec::with_capacity(MAX_PARTICLES),
            py: Vec::with_capacity(MAX_PARTICLES),
            pvx: Vec::with_capacity(MAX_PARTICLES),
            pvy: Vec::with_capacity(MAX_PARTICLES),
            plife: Vec::with_capacity(MAX_PARTICLES),
            pmax_life: Vec::with_capacity(MAX_PARTICLES),
            pkind: Vec::with_capacity(MAX_PARTICLES),
            powner: Vec::with_capacity(MAX_PARTICLES),
            lightning_arcs: Vec::with_capacity(256),
            visited_stamp: vec![0; n],
            current_stamp: 1,
            cell_flags: vec![0u8; n],
            active_fidxs: Vec::with_capacity(4096),
            dense_reset: false,
            has_dense_smoke: false,
            spawn_scratch: Vec::with_capacity(256),
            step_seq: 0,
        }
    }

    #[inline(always)]
    pub fn field_coords(wx: f32, wy: f32) -> (usize, usize) {
        const INV_FIELD_CELL: f32 = 1.0 / FIELD_CELL;
        let fx = ((wx * INV_FIELD_CELL) as usize).min(FIELD_W - 1);
        let fy = ((wy * INV_FIELD_CELL) as usize).min(FIELD_H - 1);
        (fx, fy)
    }

    #[inline]
    pub fn sample_wind(&self, wx: f32, wy: f32) -> (f32, f32) {
        let (fx, fy) = Self::field_coords(wx, wy);
        let idx = fy * FIELD_W + fx;
        (self.wind_x[idx], self.wind_y[idx])
    }

    #[inline]
    pub fn sample_temp(&self, wx: f32, wy: f32) -> f32 {
        let (fx, fy) = Self::field_coords(wx, wy);
        self.temp[fy * FIELD_W + fx]
    }

    pub fn add_wind_impulse(&mut self, wx: f32, wy: f32, radius: f32, dvx: f32, dvy: f32, pressure_add: f32) {
        let (cx, cy) = Self::field_coords(wx, wy);
        let r = ((radius / FIELD_CELL).ceil() as isize).max(1);
        let r2 = (radius / FIELD_CELL).max(1.0).powi(2);
        for dy in -r..=r {
            for dx in -r..=r {
                let fx = cx as isize + dx;
                let fy = cy as isize + dy;
                if fx < 0 || fy < 0 || fx >= FIELD_W as isize || fy >= FIELD_H as isize {
                    continue;
                }
                let d2 = (dx * dx + dy * dy) as f32;
                if d2 <= r2 {
                    let w = 1.0 - (d2 / r2).sqrt() * 0.65;
                    let idx = fy as usize * FIELD_W + fx as usize;
                    self.wind_x[idx] = (self.wind_x[idx] + dvx * w).clamp(-1200.0, 1200.0);
                    self.wind_y[idx] = (self.wind_y[idx] + dvy * w).clamp(-1200.0, 1200.0);
                    self.pressure[idx] = (self.pressure[idx] + pressure_add * w).clamp(-500.0, 500.0);
                }
            }
        }
    }

    pub fn add_heat(&mut self, wx: f32, wy: f32, radius: f32, target_temp: f32) {
        let (cx, cy) = Self::field_coords(wx, wy);
        let r = ((radius / FIELD_CELL).ceil() as isize).max(1);
        let r2 = (radius / FIELD_CELL).max(1.0).powi(2);
        for dy in -r..=r {
            for dx in -r..=r {
                let fx = cx as isize + dx;
                let fy = cy as isize + dy;
                if fx < 0 || fy < 0 || fx >= FIELD_W as isize || fy >= FIELD_H as isize {
                    continue;
                }
                let d2 = (dx * dx + dy * dy) as f32;
                if d2 <= r2 {
                    let idx = fy as usize * FIELD_W + fx as usize;
                    self.temp[idx] = self.temp[idx] * 0.6 + target_temp * 0.4;
                }
            }
        }
    }

    #[inline]
    pub fn particle_count(&self) -> usize {
        self.px.len()
    }

    #[inline]
    pub fn clear_particles(&mut self) {
        self.px.clear();
        self.py.clear();
        self.pvx.clear();
        self.pvy.clear();
        self.plife.clear();
        self.pmax_life.clear();
        self.pkind.clear();
        self.powner.clear();
    }

    #[inline]
    fn swap_remove_particle(&mut self, i: usize) {
        self.px.swap_remove(i);
        self.py.swap_remove(i);
        self.pvx.swap_remove(i);
        self.pvy.swap_remove(i);
        self.plife.swap_remove(i);
        self.pmax_life.swap_remove(i);
        self.pkind.swap_remove(i);
        self.powner.swap_remove(i);
    }

    #[inline]
    pub fn swap_remove_particle_pub(&mut self, i: usize) {
        self.swap_remove_particle(i);
    }

    #[inline]
    pub fn spawn_burst(&mut self, x: f32, y: f32, count: usize, kind: ParticleKind, speed: f32) {
        if count == 0 {
            return;
        }
        let n = count.min(32);
        for k in 0..n {
            let a = (k as f32) * std::f32::consts::TAU / (n as f32);
            let spd = speed * (0.65 + 0.35 * ((k % 3) as f32 / 2.0));
            self.spawn_particle(x, y, a.cos() * spd, a.sin() * spd, 0.55, kind, -1);
        }
    }

    pub fn spawn_particle(
        &mut self,
        x: f32,
        y: f32,
        vx: f32,
        vy: f32,
        life: f32,
        kind: ParticleKind,
        owner: i8,
    ) {
        if self.px.len() >= MAX_PARTICLES {
            // Soft ring overwrite: prefer evicting decorative Spark/Steam/Ember before combat fluids!
            let mut slot = self.ring_cursor % MAX_PARTICLES;
            for probe in 0..16 {
                let cand = (self.ring_cursor + probe * 37) % MAX_PARTICLES;
                if matches!(
                    self.pkind[cand],
                    ParticleKind::Spark | ParticleKind::Steam | ParticleKind::Ember | ParticleKind::Debris
                ) {
                    slot = cand;
                    break;
                }
            }
            self.ring_cursor = (slot + 1) % MAX_PARTICLES;
            self.px[slot] = x;
            self.py[slot] = y;
            self.pvx[slot] = vx;
            self.pvy[slot] = vy;
            self.plife[slot] = life;
            self.pmax_life[slot] = life;
            self.pkind[slot] = kind;
            self.powner[slot] = owner;
        } else {
            self.px.push(x);
            self.py.push(y);
            self.pvx.push(vx);
            self.pvy.push(vy);
            self.plife.push(life);
            self.pmax_life.push(life);
            self.pkind.push(kind);
            self.powner.push(owner);
        }
        if kind == ParticleKind::Smoke {
            let (fx, fy) = Self::field_coords(x, y);
            let fidx = fy * FIELD_W + fx;
            let d = self.smoke_density[fidx].saturating_add(1);
            self.smoke_density[fidx] = d;
            if d >= 2 {
                self.has_dense_smoke = true;
            }
            if !self.dense_reset && (self.cell_flags[fidx] & 0x80) == 0 {
                self.cell_flags[fidx] |= 0x80;
                self.active_fidxs.push(fidx as u16);
            }
        }
    }

    pub fn step_fields(&mut self, dt: f32, weather: Weather, time: f32) {
        let weather_wind_x = match weather {
            Weather::Windstorm => 210.0 * (time * 0.7).sin().signum() * (0.6 + 0.4 * (time * 1.3).cos()),
            Weather::Rain => 35.0,
            _ => 0.0,
        };

        let damp_w = f32x8::splat((1.0 - 1.05 * dt).max(0.0));
        let damp_p = f32x8::splat((1.0 - 4.0 * dt).max(0.0));
        let damp_s = f32x8::splat((1.0 - 0.55 * dt).max(0.0));
        let w_add = f32x8::splat(weather_wind_x * dt * 1.5);
        let t_amb = f32x8::splat(20.0);
        let t_cool = f32x8::splat(0.45 * dt);
        let t_thresh = f32x8::splat(120.0);
        let t_lift = f32x8::splat(0.15 * dt);
        let s_lift = f32x8::splat(28.0 * dt);
        let zero = f32x8::splat(0.0);

        let n = FIELD_W * FIELD_H;
        let wx = &mut self.wind_x[..n];
        let wy = &mut self.wind_y[..n];
        let pr = &mut self.pressure[..n];
        let tp = &mut self.temp[..n];
        let st = &mut self.steam[..n];

        let damp_row = |fy: usize, wx: &mut [f32], wy: &mut [f32], pr: &mut [f32], tp: &mut [f32], st: &mut [f32]| {
            let base = fy * FIELD_W;
            let mut i = base;
            let end = base + FIELD_W;
            while i < end {
                let v_wx = f32x8::new(wx[i..i + 8].try_into().unwrap());
                let v_wy = f32x8::new(wy[i..i + 8].try_into().unwrap());
                let v_pr = f32x8::new(pr[i..i + 8].try_into().unwrap());
                let v_tp = f32x8::new(tp[i..i + 8].try_into().unwrap());
                let v_st = f32x8::new(st[i..i + 8].try_into().unwrap());

                let n_wx = v_wx * damp_w + w_add;
                let excess_t = (v_tp - t_thresh).max(zero);
                let n_wy = v_wy * damp_w - excess_t * t_lift - v_st * s_lift;
                let n_pr = v_pr * damp_p;
                let n_tp = v_tp + (t_amb - v_tp) * t_cool;
                let n_st = v_st * damp_s;

                wx[i..i + 8].copy_from_slice(&n_wx.to_array());
                wy[i..i + 8].copy_from_slice(&n_wy.to_array());
                pr[i..i + 8].copy_from_slice(&n_pr.to_array());
                tp[i..i + 8].copy_from_slice(&n_tp.to_array());
                st[i..i + 8].copy_from_slice(&n_st.to_array());
                i += 8;
            }
        };

        // Row-pipelined damping + pressure gradient: keeps pr/wx/wy L1-resident across both passes.
        damp_row(0, wx, wy, pr, tp, st);
        damp_row(1, wx, wy, pr, tp, st);
        let p_scale = f32x8::splat(1.4 * dt);
        for fy in 1..(FIELD_H - 1) {
            damp_row(fy + 1, wx, wy, pr, tp, st);
            let row = fy * FIELD_W;
            let mut fx = 1;
            while fx + 8 < FIELD_W - 1 {
                let idx = row + fx;
                let pr_r = f32x8::new([pr[idx+1], pr[idx+2], pr[idx+3], pr[idx+4], pr[idx+5], pr[idx+6], pr[idx+7], pr[idx+8]]);
                let pr_l = f32x8::new([pr[idx-1], pr[idx], pr[idx+1], pr[idx+2], pr[idx+3], pr[idx+4], pr[idx+5], pr[idx+6]]);
                let d_b = idx + FIELD_W;
                let d_t = idx - FIELD_W;
                let pr_b = f32x8::new([pr[d_b], pr[d_b+1], pr[d_b+2], pr[d_b+3], pr[d_b+4], pr[d_b+5], pr[d_b+6], pr[d_b+7]]);
                let pr_t = f32x8::new([pr[d_t], pr[d_t+1], pr[d_t+2], pr[d_t+3], pr[d_t+4], pr[d_t+5], pr[d_t+6], pr[d_t+7]]);
                let v_wx = f32x8::new([wx[idx], wx[idx+1], wx[idx+2], wx[idx+3], wx[idx+4], wx[idx+5], wx[idx+6], wx[idx+7]]);
                let v_wy = f32x8::new([wy[idx], wy[idx+1], wy[idx+2], wy[idx+3], wy[idx+4], wy[idx+5], wy[idx+6], wy[idx+7]]);
                wx[idx..idx+8].copy_from_slice(&(v_wx - (pr_r - pr_l) * p_scale).to_array());
                wy[idx..idx+8].copy_from_slice(&(v_wy - (pr_b - pr_t) * p_scale).to_array());
                fx += 8;
            }
            while fx < FIELD_W - 1 {
                let idx = row + fx;
                wx[idx] -= (pr[idx + 1] - pr[idx - 1]) * 1.4 * dt;
                wy[idx] -= (pr[idx + FIELD_W] - pr[idx - FIELD_W]) * 1.4 * dt;
                fx += 1;
            }
        }

        // Decay lightning visual arcs
        let mut i = 0;
        while i < self.lightning_arcs.len() {
            self.lightning_arcs[i].life -= dt;
            if self.lightning_arcs[i].life <= 0.0 {
                self.lightning_arcs.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Steps all elemental particles, liquid flow, and phase transitions (Fire+Water->Steam, Water+Ice->Ice, Lava+Water->Stone+Steam, Acid->Corrode).
    pub fn step_particles(&mut self, dt: f32, terrain: &mut TerrainGrid) {
        self.step_particles_with_domes(dt, terrain, &[], &mut []);
    }

    /// Zero-alloc particle step with optional physical ShieldDome / BarrierDome deflection (early-outs when `domes` is empty).
    #[inline]
    pub fn step_particles_with_domes(
        &mut self,
        dt: f32,
        terrain: &mut TerrainGrid,
        domes: &[ShieldDome],
        dome_hits: &mut [u8],
    ) {
        self.step_particles_with_effects(dt, terrain, domes, dome_hits, &[], &[], &[]);
    }

    /// Extended zero-alloc particle step supporting Stasis (`0.25x` slowdown), Levitator (anti-gravity), and Magnet pull on Debris.
    #[allow(clippy::too_many_arguments)]
    pub fn step_particles_with_effects(
        &mut self,
        dt: f32,
        terrain: &mut TerrainGrid,
        domes: &[ShieldDome],
        dome_hits: &mut [u8],
        stasis_circles: &[(f32, f32, f32)],
        levitator_circles: &[(f32, f32, f32)],
        magnet_points: &[(f32, f32)],
    ) {
        let has_domes = !domes.is_empty();
        let has_stasis = !stasis_circles.is_empty();
        let has_lev = !levitator_circles.is_empty();
        let has_mag = !magnet_points.is_empty();
        self.step_seq = self.step_seq.wrapping_add(1);
        const F_FIRE: u8 = 1;
        const F_BLUE: u8 = 2;
        const F_WATER: u8 = 4;
        const F_ICE: u8 = 8;
        const F_LAVA: u8 = 16;
        const F_OIL: u8 = 32;
        const F_OIL_IGNITE: u8 = 64;
        const F_TRACKED: u8 = 0x80;

        // Branchless physics LUT indexed by ParticleKind as usize (0..12)
        // [Water, Acid, Lava, Oil, Fire, BlueFire, Steam, Smoke, IceShard, Ember, Spark, Debris]
        const GRAV_LUT: [f32; 12] = [
            740.0, 680.0, 620.0, 740.0, -120.0, -165.0, -160.0, -35.0, 520.0, -40.0, 200.0, 820.0,
        ];
        const WIND_LUT: [f32; 12] = [
            0.42, 0.36, 0.18, 0.26, 1.10, 1.15, 1.25, 1.75, 0.55, 1.05, 0.65, 0.35,
        ];
        const DRAG_LUT: [f32; 12] = [
            0.990, 0.986, 0.968, 0.974, 0.965, 0.972, 0.955, 0.962, 0.990, 0.970, 0.950, 0.992,
        ];
        // PIC/FLIP-lite rheology for liquids [Water, Acid, Lava, Oil]
        const VISC_LUT: [f32; 4] = [0.08, 0.18, 0.44, 0.36];
        const P_STRENGTH_LUT: [f32; 4] = [520.0, 380.0, 210.0, 260.0];
        const INCOMP_LUT: [f32; 4] = [260.0, 190.0, 140.0, 170.0];

        if self.dense_reset {
            self.water_density.fill(0);
            self.acid_density.fill(0);
            self.lava_density.fill(0);
            self.oil_density.fill(0);
            self.fire_density.fill(0);
            self.blue_fire_density.fill(0);
            self.smoke_density.fill(0);
            self.fluid_vx.fill([0.0; 4]);
            self.fluid_vy.fill([0.0; 4]);
            self.cell_flags.fill(0);
            self.dense_reset = false;
            self.has_dense_smoke = false;
        } else if !self.active_fidxs.is_empty() {
            for &fidx_u16 in &self.active_fidxs {
                let fidx = fidx_u16 as usize;
                self.water_density[fidx] = 0;
                self.acid_density[fidx] = 0;
                self.lava_density[fidx] = 0;
                self.oil_density[fidx] = 0;
                self.fire_density[fidx] = 0;
                self.blue_fire_density[fidx] = 0;
                self.smoke_density[fidx] = 0;
                self.fluid_vx[fidx] = [0.0; 4];
                self.fluid_vy[fidx] = [0.0; 4];
                self.cell_flags[fidx] = 0;
            }
            self.active_fidxs.clear();
            self.has_dense_smoke = false;
        } else {
            self.has_dense_smoke = false;
        }
        self.spawn_scratch.clear();
        self.oil_explosions.clear();
        self.acid_metal_fumes.clear();
        self.briar_ignitions.clear();

        let n = self.px.len();
        if n == 0 {
            return;
        }
        let mut has_oil = false;
        let use_dense = n > 2800;
        if use_dense {
            self.dense_reset = true;
            for idx in 0..n {
                let (fx, fy) = Self::field_coords(self.px[idx], self.py[idx]);
                let fidx = fy * FIELD_W + fx;
                match self.pkind[idx] {
                    ParticleKind::Water => {
                        self.cell_flags[fidx] |= F_WATER;
                        self.water_density[fidx] = self.water_density[fidx].saturating_add(1);
                        self.fluid_vx[fidx][0] += self.pvx[idx];
                        self.fluid_vy[fidx][0] += self.pvy[idx];
                    }
                    ParticleKind::Acid => {
                        self.acid_density[fidx] = self.acid_density[fidx].saturating_add(1);
                        self.fluid_vx[fidx][1] += self.pvx[idx];
                        self.fluid_vy[fidx][1] += self.pvy[idx];
                    }
                    ParticleKind::Lava => {
                        self.cell_flags[fidx] |= F_LAVA;
                        self.lava_density[fidx] = self.lava_density[fidx].saturating_add(1);
                        self.fluid_vx[fidx][2] += self.pvx[idx];
                        self.fluid_vy[fidx][2] += self.pvy[idx];
                    }
                    ParticleKind::Oil => {
                        has_oil = true;
                        self.cell_flags[fidx] |= F_OIL;
                        self.oil_density[fidx] = self.oil_density[fidx].saturating_add(1);
                        self.fluid_vx[fidx][3] += self.pvx[idx];
                        self.fluid_vy[fidx][3] += self.pvy[idx];
                    }
                    ParticleKind::Fire => {
                        self.cell_flags[fidx] |= F_FIRE;
                        self.fire_density[fidx] = self.fire_density[fidx].saturating_add(1);
                    }
                    ParticleKind::BlueFire => {
                        self.cell_flags[fidx] |= F_BLUE;
                        self.blue_fire_density[fidx] = self.blue_fire_density[fidx].saturating_add(1);
                    }
                    ParticleKind::Smoke => {
                        let d = self.smoke_density[fidx].saturating_add(1);
                        self.smoke_density[fidx] = d;
                        if d >= 2 {
                            self.has_dense_smoke = true;
                        }
                    }
                    ParticleKind::IceShard => self.cell_flags[fidx] |= F_ICE,
                    _ => {}
                }
            }
        } else {
            for idx in 0..n {
                let (fx, fy) = Self::field_coords(self.px[idx], self.py[idx]);
                let fidx = fy * FIELD_W + fx;
                match self.pkind[idx] {
                    ParticleKind::Water => {
                        let cf = self.cell_flags[fidx];
                        if (cf & F_TRACKED) == 0 {
                            self.active_fidxs.push(fidx as u16);
                        }
                        self.cell_flags[fidx] = cf | F_WATER | F_TRACKED;
                        self.water_density[fidx] = self.water_density[fidx].saturating_add(1);
                        self.fluid_vx[fidx][0] += self.pvx[idx];
                        self.fluid_vy[fidx][0] += self.pvy[idx];
                    }
                    ParticleKind::Acid => {
                        let cf = self.cell_flags[fidx];
                        if (cf & F_TRACKED) == 0 {
                            self.cell_flags[fidx] = cf | F_TRACKED;
                            self.active_fidxs.push(fidx as u16);
                        }
                        self.acid_density[fidx] = self.acid_density[fidx].saturating_add(1);
                        self.fluid_vx[fidx][1] += self.pvx[idx];
                        self.fluid_vy[fidx][1] += self.pvy[idx];
                    }
                    ParticleKind::Lava => {
                        let cf = self.cell_flags[fidx];
                        if (cf & F_TRACKED) == 0 {
                            self.active_fidxs.push(fidx as u16);
                        }
                        self.cell_flags[fidx] = cf | F_LAVA | F_TRACKED;
                        self.lava_density[fidx] = self.lava_density[fidx].saturating_add(1);
                        self.fluid_vx[fidx][2] += self.pvx[idx];
                        self.fluid_vy[fidx][2] += self.pvy[idx];
                    }
                    ParticleKind::Oil => {
                        has_oil = true;
                        let cf = self.cell_flags[fidx];
                        if (cf & F_TRACKED) == 0 {
                            self.active_fidxs.push(fidx as u16);
                        }
                        self.cell_flags[fidx] = cf | F_OIL | F_TRACKED;
                        self.oil_density[fidx] = self.oil_density[fidx].saturating_add(1);
                        self.fluid_vx[fidx][3] += self.pvx[idx];
                        self.fluid_vy[fidx][3] += self.pvy[idx];
                    }
                    ParticleKind::Fire => {
                        let cf = self.cell_flags[fidx];
                        if (cf & F_TRACKED) == 0 {
                            self.active_fidxs.push(fidx as u16);
                        }
                        self.cell_flags[fidx] = cf | F_FIRE | F_TRACKED;
                        self.fire_density[fidx] = self.fire_density[fidx].saturating_add(1);
                    }
                    ParticleKind::BlueFire => {
                        let cf = self.cell_flags[fidx];
                        if (cf & F_TRACKED) == 0 {
                            self.active_fidxs.push(fidx as u16);
                        }
                        self.cell_flags[fidx] = cf | F_BLUE | F_TRACKED;
                        self.blue_fire_density[fidx] = self.blue_fire_density[fidx].saturating_add(1);
                    }
                    ParticleKind::Smoke => {
                        let cf = self.cell_flags[fidx];
                        if (cf & F_TRACKED) == 0 {
                            self.cell_flags[fidx] = cf | F_TRACKED;
                            self.active_fidxs.push(fidx as u16);
                        }
                        let d = self.smoke_density[fidx].saturating_add(1);
                        self.smoke_density[fidx] = d;
                        if d >= 2 {
                            self.has_dense_smoke = true;
                        }
                    }
                    ParticleKind::IceShard => {
                        let cf = self.cell_flags[fidx];
                        if (cf & F_TRACKED) == 0 {
                            self.active_fidxs.push(fidx as u16);
                        }
                        self.cell_flags[fidx] = cf | F_ICE | F_TRACKED;
                    }
                    _ => {}
                }
            }
        }

        // Pass 1.5a: Normalize grid fluid velocity field (O(active_cells)) for PIC/FLIP-lite viscosity
        if use_dense {
            let total_cells = FIELD_W * FIELD_H;
            for fidx in 0..total_cells {
                let wd = self.water_density[fidx];
                if wd > 1 {
                    let inv = 1.0 / (wd as f32);
                    self.fluid_vx[fidx][0] *= inv;
                    self.fluid_vy[fidx][0] *= inv;
                }
                let ad = self.acid_density[fidx];
                if ad > 1 {
                    let inv = 1.0 / (ad as f32);
                    self.fluid_vx[fidx][1] *= inv;
                    self.fluid_vy[fidx][1] *= inv;
                }
                let ld = self.lava_density[fidx];
                if ld > 1 {
                    let inv = 1.0 / (ld as f32);
                    self.fluid_vx[fidx][2] *= inv;
                    self.fluid_vy[fidx][2] *= inv;
                }
                let od = self.oil_density[fidx];
                if od > 1 {
                    let inv = 1.0 / (od as f32);
                    self.fluid_vx[fidx][3] *= inv;
                    self.fluid_vy[fidx][3] *= inv;
                }
            }
        } else {
            for &fidx_u16 in &self.active_fidxs {
                let fidx = fidx_u16 as usize;
                let wd = self.water_density[fidx];
                if wd > 1 {
                    let inv = 1.0 / (wd as f32);
                    self.fluid_vx[fidx][0] *= inv;
                    self.fluid_vy[fidx][0] *= inv;
                }
                let ad = self.acid_density[fidx];
                if ad > 1 {
                    let inv = 1.0 / (ad as f32);
                    self.fluid_vx[fidx][1] *= inv;
                    self.fluid_vy[fidx][1] *= inv;
                }
                let ld = self.lava_density[fidx];
                if ld > 1 {
                    let inv = 1.0 / (ld as f32);
                    self.fluid_vx[fidx][2] *= inv;
                    self.fluid_vy[fidx][2] *= inv;
                }
                let od = self.oil_density[fidx];
                if od > 1 {
                    let inv = 1.0 / (od as f32);
                    self.fluid_vx[fidx][3] *= inv;
                    self.fluid_vy[fidx][3] *= inv;
                }
            }
        }

        // Pass 1.5b: Connected-puddle Oil chain detonation when ignited by Fire / BlueFire / Lava / High Heat
        if has_oil {
            let mut queue = [(0usize, 0usize); 256];
            let check_len = if use_dense { FIELD_W * FIELD_H } else { self.active_fidxs.len() };
            for k in 0..check_len {
                let s_fidx = if use_dense { k } else { self.active_fidxs[k] as usize };
                if self.oil_density[s_fidx] == 0 {
                    continue;
                }
                let cf = self.cell_flags[s_fidx];
                if (cf & F_OIL_IGNITE) != 0 {
                    continue;
                }
                let has_spark = (cf & (F_FIRE | F_BLUE | F_LAVA)) != 0 || self.temp[s_fidx] >= 350.0;
                if !has_spark {
                    continue;
                }
                let sx = s_fidx % FIELD_W;
                let sy = s_fidx / FIELD_W;
                self.cell_flags[s_fidx] |= F_OIL_IGNITE;
                queue[0] = (sx, sy);
                let mut q_head = 0usize;
                let mut q_tail = 1usize;
                let mut sum_x = 0.0_f32;
                let mut sum_y = 0.0_f32;
                let mut cnt = 0.0_f32;
                while q_head < q_tail {
                    let (cx, cy) = queue[q_head];
                    q_head += 1;
                    let cidx = cy * FIELD_W + cx;
                    let wx_c = (cx as f32 + 0.5) * FIELD_CELL;
                    let wy_c = (cy as f32 + 0.5) * FIELD_CELL;
                    sum_x += wx_c;
                    sum_y += wy_c;
                    cnt += 1.0;
                    self.temp[cidx] = self.temp[cidx].max(650.0);
                    self.pressure[cidx] = (self.pressure[cidx] + 220.0).min(500.0);
                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = cx as isize + dx;
                            let ny = cy as isize + dy;
                            if nx < 0 || ny < 0 || nx >= FIELD_W as isize || ny >= FIELD_H as isize {
                                continue;
                            }
                            let nux = nx as usize;
                            let nuy = ny as usize;
                            let nidx = nuy * FIELD_W + nux;
                            if self.oil_density[nidx] > 0 && (self.cell_flags[nidx] & F_OIL_IGNITE) == 0 {
                                self.cell_flags[nidx] |= F_OIL_IGNITE;
                                if q_tail < queue.len() {
                                    queue[q_tail] = (nux, nuy);
                                    q_tail += 1;
                                }
                            }
                        }
                    }
                }
                if cnt > 0.0 {
                    self.oil_explosions.push((sum_x / cnt, sum_y / cnt, -1));
                }
            }
        }

        #[inline(always)]
        fn cell_solid_at_gy(terrain: &TerrainGrid, fx: usize, gy: usize) -> bool {
            let gx = (fx * 5 + 2).min(GRID_W - 1);
            let gyc = gy.min(GRID_H - 1);
            terrain.cells[gyc * GRID_W + gx] != Material::Empty
        }

        let mut i = 0;
        while i < self.px.len() {
            let mut life = self.plife[i] - dt;
            let mut x = self.px[i];
            let mut y = self.py[i];
            if life <= 0.0 || x < 0.0 || x >= WORLD_W || y < 0.0 || y >= WORLD_H {
                self.swap_remove_particle(i);
                continue;
            }
            let mut vx = self.pvx[i];
            let mut vy = self.pvy[i];
            let mut kind = self.pkind[i];
            let owner = self.powner[i];

            let (fx, fy) = Self::field_coords(x, y);
            let fidx = fy * FIELD_W + fx;
            let wx_f = self.wind_x[fidx];
            let wy_f = self.wind_y[fidx];
            let cflags = self.cell_flags[fidx];

            match kind {
                ParticleKind::Fire => {
                    if self.temp[fidx] < 420.0 { self.temp[fidx] = 420.0; }
                    if wx_f * wx_f + wy_f * wy_f > 18225.0 {
                        kind = ParticleKind::BlueFire;
                        life = life.max(0.55);
                    }
                    if (cflags & F_WATER) != 0 {
                        kind = ParticleKind::Steam;
                        vy = -85.0;
                        life = 1.6;
                        self.steam[fidx] = (self.steam[fidx] + 0.6).min(3.0);
                    }
                }
                ParticleKind::BlueFire => {
                    if self.temp[fidx] < 1100.0 { self.temp[fidx] = 1100.0; }
                    if (cflags & F_WATER) != 0 {
                        self.steam[fidx] = (self.steam[fidx] + 1.2).min(3.0);
                        self.spawn_scratch.push(Particle {
                            x, y: y - 6.0, vx: vx * 0.2, vy: -130.0,
                            life: 1.8, max_life: 1.8, kind: ParticleKind::Steam, owner,
                        });
                    }
                }
                ParticleKind::Water => {
                    if (cflags & (F_FIRE | F_BLUE)) != 0 || self.temp[fidx] >= 220.0 {
                        kind = ParticleKind::Steam;
                        vy = -95.0;
                        life = 1.8;
                        self.steam[fidx] = (self.steam[fidx] + 0.8).min(3.0);
                    } else if (cflags & F_ICE) != 0 || self.temp[fidx] < -5.0 {
                        // Freeze connected 3x2 Ice block to form real walkable ice bridges & barriers!
                        let gx0 = (x / CELL_SIZE) as usize;
                        let gy0 = (y / CELL_SIZE) as usize;
                        for dy_i in 0..2 {
                            for dx_i in 0..3 {
                                let gx = gx0 + dx_i;
                                let gy = gy0 + dy_i;
                                if gx < GRID_W && gy < GRID_H && terrain.get(gx, gy) == Material::Empty {
                                    terrain.set(gx, gy, Material::Ice);
                                }
                            }
                        }
                        self.swap_remove_particle(i);
                        continue;
                    } else if (cflags & F_LAVA) != 0 {
                        let gx = (x / CELL_SIZE) as usize;
                        let gy = (y / CELL_SIZE) as usize;
                        if gx < GRID_W && gy < GRID_H && terrain.get(gx, gy) == Material::Empty {
                            terrain.set(gx, gy, Material::Stone);
                        }
                        kind = ParticleKind::Steam;
                        vy = -120.0;
                        life = 1.7;
                        self.steam[fidx] = (self.steam[fidx] + 1.1).min(3.0);
                    }
                }
                ParticleKind::Lava => {
                    if self.temp[fidx] < 900.0 { self.temp[fidx] = 900.0; }
                    if (cflags & (F_WATER | F_ICE)) != 0 || self.temp[fidx] < 0.0 {
                        let gx = (x / CELL_SIZE) as usize;
                        let gy = (y / CELL_SIZE) as usize;
                        if gx < GRID_W && gy < GRID_H && terrain.get(gx, gy) == Material::Empty {
                            terrain.set(gx, gy, Material::Stone);
                        }
                        kind = ParticleKind::Steam;
                        vy = -135.0;
                        life = 1.8;
                        self.steam[fidx] = (self.steam[fidx] + 1.2).min(3.0);
                        self.spawn_scratch.push(Particle {
                            x,
                            y: (y - 6.0).max(4.0),
                            vx: -vx * 0.35 + if (i & 1) == 0 { 55.0 } else { -55.0 },
                            vy: -145.0,
                            life: 1.7,
                            max_life: 1.7,
                            kind: ParticleKind::Steam,
                            owner,
                        });
                    }
                }
                ParticleKind::Acid => {
                    if (cflags & F_WATER) != 0 {
                        kind = ParticleKind::Steam;
                        vy = -85.0;
                        life = 1.2;
                        self.steam[fidx] = (self.steam[fidx] + 0.5).min(3.0);
                    }
                }
                ParticleKind::Oil => {
                    if (cflags & F_OIL_IGNITE) != 0 {
                        kind = ParticleKind::Fire;
                        let spread = if (i & 1) == 0 { 1.0 } else { -1.0 };
                        vx = vx * 0.4 + spread * (110.0 + ((i % 7) as f32) * 24.0);
                        vy = -175.0 - ((i % 5) as f32) * 32.0;
                        life = 1.35;
                        self.temp[fidx] = self.temp[fidx].max(650.0);
                    }
                }
                ParticleKind::IceShard => {
                    if self.temp[fidx] > -35.0 { self.temp[fidx] = -35.0; }
                }
                ParticleKind::Steam => {
                    self.steam[fidx] = (self.steam[fidx] + 0.25 * dt).min(3.0);
                }
                _ => {}
            }

            let ki = kind as usize;
            let mut p_dt = dt;
            if has_stasis {
                for &(sx, sy, sr) in stasis_circles {
                    let sdx = x - sx;
                    let sdy = y - sy;
                    if sdx * sdx + sdy * sdy <= sr * sr {
                        p_dt = dt * 0.25;
                        break;
                    }
                }
            }
            let mut grav = GRAV_LUT[ki];
            if has_lev
                && matches!(
                    kind,
                    ParticleKind::Water
                        | ParticleKind::Acid
                        | ParticleKind::Lava
                        | ParticleKind::Oil
                        | ParticleKind::IceShard
                        | ParticleKind::Debris
                )
            {
                for &(lx, ly, lr) in levitator_circles {
                    let ldx = x - lx;
                    let ldy = y - ly;
                    if ldx * ldx + ldy * ldy <= lr * lr {
                        grav = -760.0;
                        break;
                    }
                }
            }
            if has_mag && kind == ParticleKind::Debris {
                for &(mx, my) in magnet_points {
                    let mdx = mx - x;
                    let mdy = my - y;
                    let md2 = mdx * mdx + mdy * mdy;
                    if md2 > 4.0 && md2 <= 260.0 * 260.0 {
                        let md = md2.sqrt();
                        vx += (mdx / md) * 1650.0 * p_dt;
                        vy += (mdy / md) * 1650.0 * p_dt;
                    }
                }
            }
            let wind_k = WIND_LUT[ki];
            let drag = DRAG_LUT[ki];

            vx = (vx + wx_f * wind_k * p_dt) * drag;
            vy = (vy + (grav + wy_f * wind_k) * p_dt) * drag;

            // PIC/FLIP-lite viscosity/cohesion + multi-neighbor pressure + upward incompressibility for ALL 4 liquids
            if ki < 4 {
                let grid: &[u16] = match ki {
                    0 => &self.water_density,
                    1 => &self.acid_density,
                    2 => &self.lava_density,
                    _ => &self.oil_density,
                };
                let cur_d = grid[fidx];
                if cur_d >= 2 {
                    // Velocity cohesion / rheology from Eulerian fluid velocity grid
                    let avg_vx = self.fluid_vx[fidx][ki];
                    let avg_vy = self.fluid_vy[fidx][ki];
                    let visc = VISC_LUT[ki];
                    vx += (avg_vx - vx) * visc;
                    vy += (avg_vy - vy) * visc;

                    // Multi-neighbor pressure gradient (4 cardinal + 2 far-horizontal + 2 lower diagonals + wall check)
                    let gy_p = ((y * 0.25) as usize).min(GRID_H - 1);
                    let wall_p = cur_d + 5;
                    let left_solid = fx == 0 || cell_solid_at_gy(terrain, fx - 1, gy_p);
                    let right_solid = fx + 1 >= FIELD_W || cell_solid_at_gy(terrain, fx + 1, gy_p);
                    let up_solid = fy == 0 || cell_solid_at_gy(terrain, fx, gy_p.saturating_sub(3));
                    let down_solid = fy + 1 >= FIELD_H || cell_solid_at_gy(terrain, fx, (gy_p + 2).min(GRID_H - 1));

                    let left_d = if left_solid { wall_p } else { grid[fidx - 1] };
                    let right_d = if right_solid { wall_p } else { grid[fidx + 1] };
                    let up_d = if up_solid { wall_p } else { grid[fidx - FIELD_W] };
                    let down_d = if down_solid { wall_p } else { grid[fidx + FIELD_W] };

                    let far_l = if fx >= 2 && !left_solid && !cell_solid_at_gy(terrain, fx - 2, gy_p) {
                        grid[fidx - 2]
                    } else {
                        left_d
                    };
                    let far_r = if fx + 2 < FIELD_W && !right_solid && !cell_solid_at_gy(terrain, fx + 2, gy_p) {
                        grid[fidx + 2]
                    } else {
                        right_d
                    };
                    let gy_below = (gy_p + 4).min(GRID_H - 1);
                    let (dl_d, dr_d) = if fy + 1 < FIELD_H {
                        let dl = if fx > 0 && !cell_solid_at_gy(terrain, fx - 1, gy_below) {
                            grid[fidx + FIELD_W - 1]
                        } else {
                            wall_p
                        };
                        let dr = if fx + 1 < FIELD_W && !cell_solid_at_gy(terrain, fx + 1, gy_below) {
                            grid[fidx + FIELD_W + 1]
                        } else {
                            wall_p
                        };
                        (dl, dr)
                    } else {
                        (wall_p, wall_p)
                    };

                    let p_str = P_STRENGTH_LUT[ki];
                    let grad_x = (left_d as f32 - right_d as f32)
                        + 0.35 * (far_l as f32 - far_r as f32)
                        + 0.35 * (dl_d as f32 - dr_d as f32);
                    vx += grad_x.clamp(-14.0, 14.0) * p_str * 0.25 * dt;

                    // Multi-lane sub-cell repulsion when symmetric so coincident droplets spread cleanly
                    if left_d == right_d {
                        let lane = ((i % 7) as f32 - 3.0) * 0.35;
                        let push_dir = if lane != 0.0 {
                            lane
                        } else if (i & 1) == 0 {
                            0.55
                        } else {
                            -0.55
                        };
                        vx += push_dir * p_str * 0.45 * dt;
                    }

                    // Upward incompressibility from overfilled cells on floors/pools
                    if cur_d >= 3 && (down_solid || down_d >= 2) && up_d < cur_d {
                        let excess = (cur_d - 2).min(8) as f32;
                        vy -= excess * INCOMP_LUT[ki] * dt;
                    } else if down_d > cur_d + 1 && up_d < cur_d {
                        vy -= (down_d - cur_d).min(6) as f32 * INCOMP_LUT[ki] * 0.65 * dt;
                    }
                }
            } else if ki == 7 {
                // Smoke lateral billow dispersion
                let sd = self.smoke_density[fidx];
                if sd >= 3 {
                    let ld = if fx > 0 { self.smoke_density[fidx - 1] } else { sd + 2 };
                    let rd = if fx + 1 < FIELD_W { self.smoke_density[fidx + 1] } else { sd + 2 };
                    vx += ((ld as f32 - rd as f32).clamp(-6.0, 6.0) * 18.0
                        + if (i & 1) == 0 { 22.0 } else { -22.0 })
                        * dt;
                }
            }

            let nx = x + vx * p_dt;
            let ny = y + vy * p_dt;

            if terrain.is_solid_world(nx, ny) {
                match kind {
                    ParticleKind::Acid => {
                        let hit_mat = terrain.material_at_world(nx, ny);
                        if hit_mat == Material::Metal {
                            // v4.0.0 Acid + Metal -> Accelerated Toxic Corrosion + caustic green fume cloud
                            if terrain.corrode_metal_area(nx, ny, 14.0) && self.acid_metal_fumes.len() < 12 {
                                self.acid_metal_fumes.push((nx, ny, owner));
                            }
                            if ((i + self.step_seq as usize) & 1) == 0 {
                                self.spawn_scratch.push(Particle {
                                    x: nx,
                                    y: (ny - 6.0).max(4.0),
                                    vx: if (i & 1) == 0 { 26.0 } else { -26.0 },
                                    vy: -62.0,
                                    life: 1.5,
                                    max_life: 1.5,
                                    kind: ParticleKind::Smoke,
                                    owner,
                                });
                            }
                        } else if vx * vx + vy * vy > 9000.0 || ((i + self.step_seq as usize) & 3) == 0 {
                            terrain.corrode_area(nx, ny, 8.0);
                        }
                        if !terrain.is_solid_world(nx, y) {
                            x = nx;
                            vy = 0.0;
                        } else if !terrain.is_solid_world(x, ny) {
                            y = ny;
                            vx = -vx * 0.35;
                        } else {
                            vx = if (i & 1) == 0 { 52.0 } else { -52.0 };
                            vy = 0.0;
                        }
                    }
                    ParticleKind::Fire | ParticleKind::BlueFire => {
                        if terrain.material_at_world(nx, ny) == Material::Briar && self.briar_ignitions.len() < 12 {
                            self.briar_ignitions.push((nx, ny, owner));
                        }
                        terrain.apply_heat(nx, ny, 10.0, kind == ParticleKind::BlueFire);
                        vx *= 0.5;
                        vy = -vy.abs() * 0.3;
                    }
                    ParticleKind::Water | ParticleKind::Lava | ParticleKind::Oil => {
                        if kind == ParticleKind::Lava && terrain.material_at_world(nx, ny) == Material::Briar && self.briar_ignitions.len() < 12 {
                            self.briar_ignitions.push((nx, ny, owner));
                        }
                        if !terrain.is_solid_world(nx, y) {
                            x = nx;
                            vy = 0.0;
                            if kind == ParticleKind::Oil {
                                vx *= 0.94;
                            }
                        } else if !terrain.is_solid_world(x, ny) {
                            y = ny;
                            vx = -vx * 0.35;
                        } else {
                            vx = if (i & 1) == 0 { 48.0 } else { -48.0 };
                            vy = 0.0;
                        }
                    }
                    ParticleKind::Smoke | ParticleKind::Steam => {
                        if !terrain.is_solid_world(nx, y) {
                            x = nx;
                            vy = -vy * 0.25;
                        } else if !terrain.is_solid_world(x, ny) {
                            y = ny;
                            vx = -vx * 0.35;
                        } else {
                            vx *= -0.35;
                            vy *= -0.25;
                        }
                    }
                    _ => {
                        vx *= -0.35;
                        vy *= -0.35;
                    }
                }
            } else {
                x = nx;
                y = ny;
            }

            if has_domes
                && matches!(
                    kind,
                    ParticleKind::Water
                        | ParticleKind::Acid
                        | ParticleKind::Lava
                        | ParticleKind::Oil
                        | ParticleKind::Fire
                        | ParticleKind::BlueFire
                        | ParticleKind::IceShard
                        | ParticleKind::Debris
                )
            {
                for (di, dome) in domes.iter().enumerate() {
                    let dx = x - dome.x;
                    let dy = y - dome.y;
                    let d2 = dx * dx + dy * dy;
                    let r2 = dome.radius * dome.radius;
                    if d2 < r2 {
                        if di < dome_hits.len() {
                            match kind {
                                ParticleKind::Acid => dome_hits[di] |= DOME_HIT_ACID,
                                ParticleKind::Lava => dome_hits[di] |= DOME_HIT_LAVA,
                                ParticleKind::Oil => dome_hits[di] |= DOME_HIT_OIL,
                                ParticleKind::Fire => dome_hits[di] |= DOME_HIT_FIRE,
                                ParticleKind::BlueFire => dome_hits[di] |= DOME_HIT_BFIRE,
                                _ => {}
                            }
                        }
                        let (nx_d, ny_d) = if d2 > 1e-4 {
                            let d = d2.sqrt();
                            (dx / d, dy / d)
                        } else {
                            (0.0, -1.0)
                        };
                        x = (dome.x + nx_d * (dome.radius + 1.5)).clamp(1.0, WORLD_W - 2.0);
                        y = (dome.y + ny_d * (dome.radius + 1.5)).clamp(1.0, WORLD_H - 2.0);
                        let vn = vx * nx_d + vy * ny_d;
                        if vn < 0.0 {
                            vx -= 1.65 * vn * nx_d;
                            vy -= 1.65 * vn * ny_d;
                        }
                        vx += nx_d * 65.0;
                        vy += ny_d * 65.0;
                    }
                }
            }

            self.px[i] = x;
            self.py[i] = y;
            self.pvx[i] = vx;
            self.pvy[i] = vy;
            self.plife[i] = life;
            self.pkind[i] = kind;
            i += 1;
        }

        let n_sp = self.spawn_scratch.len();
        for k in 0..n_sp {
            let sp = self.spawn_scratch[k];
            self.spawn_particle(sp.x, sp.y, sp.vx, sp.vy, sp.life, sp.kind, sp.owner);
        }
    }

    /// Ignites any Oil puddle connected to `(wx, wy)` (used by Lightning & instant spark triggers).
    /// Zero heap allocation; converts connected Oil particles into Fire and records shockwave centroid.
    pub fn ignite_oil_at(&mut self, wx: f32, wy: f32, owner: i8) -> bool {
        let n = self.px.len();
        if n == 0 {
            return false;
        }
        let r2 = 52.0 * 52.0;
        let mut seed_cell = None;
        for i in 0..n {
            if self.pkind[i] == ParticleKind::Oil {
                let dx = self.px[i] - wx;
                let dy = self.py[i] - wy;
                if dx * dx + dy * dy <= r2 {
                    seed_cell = Some(Self::field_coords(self.px[i], self.py[i]));
                    break;
                }
            }
        }
        let Some((sx, sy)) = seed_cell else {
            return false;
        };

        self.current_stamp = self.current_stamp.wrapping_add(2);
        if self.current_stamp <= 2 {
            self.visited_stamp.fill(0);
            self.current_stamp = 3;
        }
        let oil_stamp = self.current_stamp - 1;
        let ign_stamp = self.current_stamp;

        for i in 0..n {
            if self.pkind[i] == ParticleKind::Oil {
                let (fx, fy) = Self::field_coords(self.px[i], self.py[i]);
                self.visited_stamp[fy * FIELD_W + fx] = oil_stamp;
            }
        }

        let mut queue = [(0usize, 0usize); 256];
        let sidx = sy * FIELD_W + sx;
        self.visited_stamp[sidx] = ign_stamp;
        queue[0] = (sx, sy);
        let mut q_head = 0usize;
        let mut q_tail = 1usize;
        let mut sum_x = 0.0_f32;
        let mut sum_y = 0.0_f32;
        let mut cnt = 0.0_f32;

        while q_head < q_tail {
            let (cx, cy) = queue[q_head];
            q_head += 1;
            let cidx = cy * FIELD_W + cx;
            sum_x += (cx as f32 + 0.5) * FIELD_CELL;
            sum_y += (cy as f32 + 0.5) * FIELD_CELL;
            cnt += 1.0;
            self.temp[cidx] = self.temp[cidx].max(650.0);
            self.pressure[cidx] = (self.pressure[cidx] + 220.0).min(500.0);

            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx < 0 || ny < 0 || nx >= FIELD_W as isize || ny >= FIELD_H as isize {
                        continue;
                    }
                    let nux = nx as usize;
                    let nuy = ny as usize;
                    let nidx = nuy * FIELD_W + nux;
                    if self.visited_stamp[nidx] == oil_stamp {
                        self.visited_stamp[nidx] = ign_stamp;
                        if q_tail < queue.len() {
                            queue[q_tail] = (nux, nuy);
                            q_tail += 1;
                        }
                    }
                }
            }
        }

        let cx_w = if cnt > 0.0 { sum_x / cnt } else { wx };
        let cy_w = if cnt > 0.0 { sum_y / cnt } else { wy };
        let mut ignited = false;
        for i in 0..n {
            if self.pkind[i] == ParticleKind::Oil {
                let (fx, fy) = Self::field_coords(self.px[i], self.py[i]);
                if self.visited_stamp[fy * FIELD_W + fx] == ign_stamp {
                    ignited = true;
                    self.pkind[i] = ParticleKind::Fire;
                    let spread = if (i & 1) == 0 { 1.0 } else { -1.0 };
                    self.pvx[i] = self.pvx[i] * 0.4 + spread * (110.0 + ((i % 7) as f32) * 24.0);
                    self.pvy[i] = -175.0 - ((i % 5) as f32) * 32.0;
                    self.plife[i] = 1.35;
                    self.pmax_life[i] = 1.35;
                    if owner >= 0 {
                        self.powner[i] = owner;
                    }
                }
            }
        }
        if ignited {
            self.oil_explosions.push((cx_w, cy_w, owner));
        }
        ignited
    }

    /// Conducts lightning across connected Water cells and Metal terrain cells via stamped BFS.
    /// Returns list of electrified field cells (world coordinates) for mage damage checks.
    #[inline]
    pub fn conduct_lightning(
        &mut self,
        start_x: f32,
        start_y: f32,
        terrain: &TerrainGrid,
        max_nodes: usize,
    ) -> Vec<(f32, f32)> {
        self.conduct_lightning_with_magnets(start_x, start_y, terrain, max_nodes, &[])
    }

    /// Conducts lightning across connected Water/Metal cells AND curves arcs toward active Magnet points within 260 px.
    pub fn conduct_lightning_with_magnets(
        &mut self,
        start_x: f32,
        start_y: f32,
        terrain: &TerrainGrid,
        max_nodes: usize,
        magnet_points: &[(f32, f32)],
    ) -> Vec<(f32, f32)> {
        self.current_stamp = self.current_stamp.wrapping_add(1);
        if self.current_stamp == 0 {
            self.visited_stamp.fill(0);
            self.current_stamp = 1;
        }
        let stamp = self.current_stamp;

        let (sx, sy) = Self::field_coords(start_x, start_y);
        let mut queue = VecDeque::with_capacity(64);
        let mut electrified = Vec::with_capacity(64);

        let sidx = sy * FIELD_W + sx;
        self.visited_stamp[sidx] = stamp;
        queue.push_back((sx, sy));
        electrified.push((sx as f32 * FIELD_CELL + 10.0, sy as f32 * FIELD_CELL + 10.0));

        // Magnetic lightning attraction within 260 px: bend/arc straight to Magnetized targets!
        for &(mx, my) in magnet_points {
            let d2 = (mx - start_x).powi(2) + (my - start_y).powi(2);
            if d2 <= 260.0 * 260.0 && electrified.len() < max_nodes {
                let (mfx, mfy) = Self::field_coords(mx, my);
                let midx = mfy * FIELD_W + mfx;
                if self.visited_stamp[midx] != stamp {
                    self.visited_stamp[midx] = stamp;
                    queue.push_back((mfx, mfy));
                }
                electrified.push((mx, my));
                self.lightning_arcs.push(LightningArc {
                    x0: start_x,
                    y0: start_y,
                    x1: mx,
                    y1: my,
                    life: 0.28,
                    intensity: 1.0,
                });
            }
        }

        let dirs: [(isize, isize); 8] = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (1, 1),
        ];

        while let Some((fx, fy)) = queue.pop_front() {
            if electrified.len() >= max_nodes {
                break;
            }
            let wx0 = fx as f32 * FIELD_CELL + 10.0;
            let wy0 = fy as f32 * FIELD_CELL + 10.0;

            for &(dx, dy) in &dirs {
                let nx = fx as isize + dx;
                let ny = fy as isize + dy;
                if nx < 0 || ny < 0 || nx >= FIELD_W as isize || ny >= FIELD_H as isize {
                    continue;
                }
                let nux = nx as usize;
                let nuy = ny as usize;
                let nidx = nuy * FIELD_W + nux;
                if self.visited_stamp[nidx] == stamp {
                    continue;
                }
                let has_water = self.water_density[nidx] > 0;
                let has_metal = self.field_cell_has_metal(nux, nuy, terrain);
                if has_water || has_metal {
                    self.visited_stamp[nidx] = stamp;
                    queue.push_back((nux, nuy));
                    let wx1 = nux as f32 * FIELD_CELL + 10.0;
                    let wy1 = nuy as f32 * FIELD_CELL + 10.0;
                    electrified.push((wx1, wy1));
                    self.lightning_arcs.push(LightningArc {
                        x0: wx0,
                        y0: wy0,
                        x1: wx1,
                        y1: wy1,
                        life: 0.24,
                        intensity: 1.0,
                    });
                }
            }
        }
        electrified
    }

    #[inline]
    fn field_cell_has_metal(&self, fx: usize, fy: usize, terrain: &TerrainGrid) -> bool {
        let gx0 = fx * 5;
        let gy0 = fy * 5;
        for gy in gy0..(gy0 + 5).min(GRID_H) {
            for gx in gx0..(gx0 + 5).min(GRID_W) {
                if terrain.cells[gy * GRID_W + gx] == Material::Metal {
                    return true;
                }
            }
        }
        false
    }
}

impl Default for ElementalFields {
    fn default() -> Self {
        Self::new()
    }
}
