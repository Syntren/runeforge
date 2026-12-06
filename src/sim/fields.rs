use crate::sim::terrain::{Material, TerrainGrid, CELL_SIZE, GRID_H, GRID_W, WORLD_H, WORLD_W};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const FIELD_W: usize = 160;
pub const FIELD_H: usize = 80;
pub const FIELD_CELL: f32 = 20.0;
pub const MAX_PARTICLES: usize = 10_000;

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
    Fire = 3,
    BlueFire = 4,
    Steam = 5,
    IceShard = 6,
    Ember = 7,
    Spark = 8,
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

#[derive(Debug, Clone)]
pub struct LightningArc {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub life: f32,
    pub intensity: f32,
}

/// Layer 2: 2D Eulerian wind/pressure/temperature/steam fields + hybrid fluid/elemental particles + lightning conductivity.
pub struct ElementalFields {
    pub wind_x: Vec<f32>,
    pub wind_y: Vec<f32>,
    pub pressure: Vec<f32>,
    pub temp: Vec<f32>,
    pub steam: Vec<f32>,
    pub water_density: Vec<u16>,
    pub particles: Vec<Particle>,
    pub lightning_arcs: Vec<LightningArc>,
    pub visited_stamp: Vec<u32>,
    pub current_stamp: u32,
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
            particles: Vec::with_capacity(MAX_PARTICLES),
            lightning_arcs: Vec::with_capacity(256),
            visited_stamp: vec![0; n],
            current_stamp: 1,
        }
    }

    #[inline]
    pub fn field_coords(wx: f32, wy: f32) -> (usize, usize) {
        let fx = ((wx / FIELD_CELL).floor() as isize).clamp(0, (FIELD_W - 1) as isize) as usize;
        let fy = ((wy / FIELD_CELL).floor() as isize).clamp(0, (FIELD_H - 1) as isize) as usize;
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
        if self.particles.len() >= MAX_PARTICLES {
            // Recycle oldest non-liquid particle or overwrite slot 0
            let slot = (x as usize ^ y as usize) % MAX_PARTICLES;
            self.particles[slot] = Particle {
                x,
                y,
                vx,
                vy,
                life,
                max_life: life,
                kind,
                owner,
            };
        } else {
            self.particles.push(Particle {
                x,
                y,
                vx,
                vy,
                life,
                max_life: life,
                kind,
                owner,
            });
        }
    }

    pub fn step_fields(&mut self, dt: f32, weather: Weather, time: f32) {
        // Weather ambient forcing
        let weather_wind_x = match weather {
            Weather::Windstorm => 210.0 * (time * 0.7).sin().signum() * (0.6 + 0.4 * (time * 1.3).cos()),
            Weather::Rain => 35.0,
            _ => 0.0,
        };

        // Decay & simple 4-neighbor diffusion of wind, pressure, temp, steam
        let damp_w = (1.0 - 1.6 * dt).max(0.0);
        let damp_p = (1.0 - 4.0 * dt).max(0.0);
        let damp_s = (1.0 - 0.55 * dt).max(0.0);

        for fy in 0..FIELD_H {
            let row = fy * FIELD_W;
            for fx in 0..FIELD_W {
                let idx = row + fx;
                self.wind_x[idx] = self.wind_x[idx] * damp_w + weather_wind_x * dt * 1.5;
                self.wind_y[idx] *= damp_w;
                // Thermal updraft from hot zones & rising steam
                if self.temp[idx] > 120.0 {
                    self.wind_y[idx] -= (self.temp[idx] - 120.0) * 0.15 * dt;
                }
                if self.steam[idx] > 0.05 {
                    self.wind_y[idx] -= self.steam[idx] * 28.0 * dt;
                }
                self.pressure[idx] *= damp_p;
                self.temp[idx] += (20.0 - self.temp[idx]) * (0.45 * dt);
                self.steam[idx] *= damp_s;
            }
        }

        // Propagate pressure gradient into wind velocity (shockwaves)
        for fy in 1..(FIELD_H - 1) {
            let row = fy * FIELD_W;
            for fx in 1..(FIELD_W - 1) {
                let idx = row + fx;
                let gx = self.pressure[idx + 1] - self.pressure[idx - 1];
                let gy = self.pressure[idx + FIELD_W] - self.pressure[idx - FIELD_W];
                self.wind_x[idx] -= gx * 1.4 * dt;
                self.wind_y[idx] -= gy * 1.4 * dt;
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
        self.water_density.fill(0);
        // Track per-cell elemental presence for O(N) phase transitions
        let mut cell_fire = vec![false; FIELD_W * FIELD_H];
        let mut cell_blue_fire = vec![false; FIELD_W * FIELD_H];
        let mut cell_water = vec![false; FIELD_W * FIELD_H];
        let mut cell_ice = vec![false; FIELD_W * FIELD_H];
        let mut cell_lava = vec![false; FIELD_W * FIELD_H];

        for p in &self.particles {
            let (fx, fy) = Self::field_coords(p.x, p.y);
            let fidx = fy * FIELD_W + fx;
            match p.kind {
                ParticleKind::Water => {
                    cell_water[fidx] = true;
                    self.water_density[fidx] = self.water_density[fidx].saturating_add(1);
                }
                ParticleKind::Fire => cell_fire[fidx] = true,
                ParticleKind::BlueFire => cell_blue_fire[fidx] = true,
                ParticleKind::IceShard => cell_ice[fidx] = true,
                ParticleKind::Lava => cell_lava[fidx] = true,
                _ => {}
            }
        }

        let mut new_spawns: Vec<Particle> = Vec::new();
        let mut i = 0;
        while i < self.particles.len() {
            let mut p = self.particles[i];
            p.life -= dt;
            if p.life <= 0.0 || p.x < 0.0 || p.x >= WORLD_W || p.y < 0.0 || p.y >= WORLD_H {
                self.particles.swap_remove(i);
                continue;
            }

            let (fx, fy) = Self::field_coords(p.x, p.y);
            let fidx = fy * FIELD_W + fx;
            let wx_f = self.wind_x[fidx];
            let wy_f = self.wind_y[fidx];

            // Phase transitions!
            match p.kind {
                ParticleKind::Fire => {
                    self.temp[fidx] = self.temp[fidx].max(420.0);
                    // Fire + strong Wind -> BlueFire!
                    if wx_f * wx_f + wy_f * wy_f > 220.0 * 220.0 {
                        p.kind = ParticleKind::BlueFire;
                        p.life = p.life.max(0.55);
                    }
                    // Fire + Water -> Steam
                    if cell_water[fidx] {
                        p.kind = ParticleKind::Steam;
                        p.vy = -85.0;
                        p.life = 1.6;
                        self.steam[fidx] = (self.steam[fidx] + 0.6).min(3.0);
                    }
                }
                ParticleKind::BlueFire => {
                    self.temp[fidx] = self.temp[fidx].max(1100.0);
                    if cell_water[fidx] {
                        self.steam[fidx] = (self.steam[fidx] + 1.2).min(3.0);
                        new_spawns.push(Particle {
                            x: p.x,
                            y: p.y - 6.0,
                            vx: p.vx * 0.2,
                            vy: -130.0,
                            life: 1.8,
                            max_life: 1.8,
                            kind: ParticleKind::Steam,
                            owner: p.owner,
                        });
                    }
                }
                ParticleKind::Water => {
                    if cell_fire[fidx] || cell_blue_fire[fidx] {
                        p.kind = ParticleKind::Steam;
                        p.vy = -95.0;
                        p.life = 1.8;
                        self.steam[fidx] = (self.steam[fidx] + 0.8).min(3.0);
                    } else if cell_ice[fidx] || self.temp[fidx] < -5.0 {
                        // Water + Ice -> Solid Ice block in terrain!
                        let gx = (p.x / CELL_SIZE) as usize;
                        let gy = (p.y / CELL_SIZE) as usize;
                        if gx < GRID_W && gy < GRID_H && terrain.get(gx, gy) == Material::Empty {
                            terrain.set(gx, gy, Material::Ice);
                            if gx + 1 < GRID_W {
                                terrain.set(gx + 1, gy, Material::Ice);
                            }
                        }
                        self.particles.swap_remove(i);
                        continue;
                    } else if cell_lava[fidx] {
                        // Lava + Water -> Stone + Steam!
                        let gx = (p.x / CELL_SIZE) as usize;
                        let gy = (p.y / CELL_SIZE) as usize;
                        if gx < GRID_W && gy < GRID_H && terrain.get(gx, gy) == Material::Empty {
                            terrain.set(gx, gy, Material::Stone);
                        }
                        p.kind = ParticleKind::Steam;
                        p.vy = -110.0;
                        p.life = 1.6;
                        self.steam[fidx] = (self.steam[fidx] + 1.0).min(3.0);
                    }
                }
                ParticleKind::IceShard => {
                    self.temp[fidx] = self.temp[fidx].min(-35.0);
                }
                ParticleKind::Lava => {
                    self.temp[fidx] = self.temp[fidx].max(900.0);
                }
                ParticleKind::Steam => {
                    self.steam[fidx] = (self.steam[fidx] + 0.25 * dt).min(3.0);
                }
                _ => {}
            }

            // Gravity & wind coupling per kind
            let (grav, wind_k, drag) = match p.kind {
                ParticleKind::Water => (680.0, 0.35, 0.985),
                ParticleKind::Acid => (650.0, 0.30, 0.985),
                ParticleKind::Lava => (620.0, 0.15, 0.97),
                ParticleKind::Fire => (-130.0, 0.95, 0.96),
                ParticleKind::BlueFire => (-180.0, 1.05, 0.97),
                ParticleKind::Steam => (-160.0, 1.10, 0.95),
                ParticleKind::IceShard => (520.0, 0.45, 0.99),
                ParticleKind::Ember => (-40.0, 1.0, 0.97),
                ParticleKind::Spark => (200.0, 0.6, 0.95),
            };

            p.vx = (p.vx + wx_f * wind_k * dt) * drag;
            p.vy = (p.vy + (grav + wy_f * wind_k) * dt) * drag;

            // Simple liquid lateral pressure spreading in crowded cells
            if matches!(p.kind, ParticleKind::Water | ParticleKind::Acid | ParticleKind::Lava)
                && self.water_density[fidx] > 3
            {
                let left_d = if fx > 0 { self.water_density[fidx - 1] } else { 99 };
                let right_d = if fx + 1 < FIELD_W { self.water_density[fidx + 1] } else { 99 };
                if left_d < right_d {
                    p.vx -= 140.0 * dt;
                } else if right_d < left_d {
                    p.vx += 140.0 * dt;
                }
            }

            let nx = p.x + p.vx * dt;
            let ny = p.y + p.vy * dt;

            if terrain.is_solid_world(nx, ny) {
                match p.kind {
                    ParticleKind::Acid => {
                        terrain.corrode_area(nx, ny, 8.0);
                        p.vy = -p.vy * 0.15;
                        p.vx *= 0.65;
                    }
                    ParticleKind::Fire | ParticleKind::BlueFire => {
                        terrain.apply_heat(nx, ny, 10.0, p.kind == ParticleKind::BlueFire);
                        p.vx *= 0.5;
                        p.vy = -p.vy.abs() * 0.3;
                    }
                    ParticleKind::Water | ParticleKind::Lava => {
                        // Slide along slope
                        if !terrain.is_solid_world(nx, p.y) {
                            p.x = nx;
                            p.vy = 0.0;
                        } else if !terrain.is_solid_world(p.x, ny) {
                            p.y = ny;
                            p.vx = -p.vx * 0.35;
                        } else {
                            p.vx = if (i & 1) == 0 { 45.0 } else { -45.0 };
                            p.vy = 0.0;
                        }
                    }
                    _ => {
                        p.vx *= -0.35;
                        p.vy *= -0.35;
                    }
                }
            } else {
                p.x = nx;
                p.y = ny;
            }

            self.particles[i] = p;
            i += 1;
        }

        for sp in new_spawns {
            self.spawn_particle(sp.x, sp.y, sp.vx, sp.vy, sp.life, sp.kind, sp.owner);
        }
    }

    /// Conducts lightning across connected Water cells and Metal terrain cells via stamped BFS.
    /// Returns list of electrified field cells (world coordinates) for mage damage checks.
    pub fn conduct_lightning(
        &mut self,
        start_x: f32,
        start_y: f32,
        terrain: &TerrainGrid,
        max_nodes: usize,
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
