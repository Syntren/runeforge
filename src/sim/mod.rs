use crate::runes::{Grimoire, OffHandMode};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

pub const WORLD_W: f32 = 3200.0;
pub const WORLD_H: f32 = 1600.0;
pub const GRID_W: usize = 800;
pub const GRID_H: usize = 400;
pub const CELL_SIZE: f32 = 4.0;
pub const FIXED_DT: f32 = 1.0 / 60.0;

pub const MAGE_MAX_HP: f32 = 250.0;
pub const MAGE_MAX_MANA: f32 = 150.0;
pub const MANA_REGEN_GROUND: f32 = 22.0;
pub const MANA_REGEN_AIR: f32 = 9.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Material {
    Empty = 0,
    Soil = 1,
    Stone = 2,
    Bedrock = 3,
    Ice = 4,
    Metal = 5,
    Wood = 6,
    CorrodedStone = 7,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArenaMode {
    Ffa4,
    Team2v2,
    Duel1v1,
    Tournament,
    Sandbox,
    SenseiDojo,
    PlayP1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Biome {
    GrandMageSpire,
    ObsidianMagmaRift,
    SunkenFloodedTemple,
    ShatteredSkyIslands,
    AlchemicalVault,
}

impl Biome {
    pub const ALL: [Biome; 5] = [
        Biome::GrandMageSpire,
        Biome::ObsidianMagmaRift,
        Biome::SunkenFloodedTemple,
        Biome::ShatteredSkyIslands,
        Biome::AlchemicalVault,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Biome::GrandMageSpire => "Grand Mage Spire",
            Biome::ObsidianMagmaRift => "Obsidian Magma Rift",
            Biome::SunkenFloodedTemple => "Sunken Flooded Temple",
            Biome::ShatteredSkyIslands => "Shattered Sky Islands",
            Biome::AlchemicalVault => "Alchemical Vault",
        }
    }
}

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

#[derive(Debug, Clone)]
pub struct MageState {
    pub id: usize,
    pub team: u8,
    pub alive: bool,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub aim_x: f32,
    pub aim_y: f32,
    pub hp: f32,
    pub mana: f32,
    pub grounded: bool,
    pub off_hand_mode: OffHandMode,
    pub grimoire: Grimoire,
    pub color: [f32; 3],
}

impl MageState {
    pub fn new(id: usize, team: u8, x: f32, y: f32, color: [f32; 3]) -> Self {
        Self {
            id,
            team,
            alive: true,
            x,
            y,
            vx: 0.0,
            vy: 0.0,
            aim_x: x + 120.0,
            aim_y: y,
            hp: MAGE_MAX_HP,
            mana: MAGE_MAX_MANA,
            grounded: false,
            off_hand_mode: OffHandMode::Converge,
            grimoire: Grimoire::default(),
            color,
        }
    }
}

pub struct SimState {
    pub seed: u64,
    pub rng: Xoshiro256PlusPlus,
    pub tick: u64,
    pub time: f32,
    pub mode: ArenaMode,
    pub biome: Biome,
    pub weather: Weather,
    pub time_of_day: TimeOfDay,
    pub cells: Vec<Material>,
    pub mages: Vec<MageState>,
}

impl SimState {
    pub fn new(seed: u64, mode: ArenaMode, biome: Biome) -> Self {
        let mut sim = Self {
            seed,
            rng: Xoshiro256PlusPlus::seed_from_u64(seed),
            tick: 0,
            time: 0.0,
            mode,
            biome,
            weather: Weather::Clear,
            time_of_day: TimeOfDay::Dusk,
            cells: vec![Material::Empty; GRID_W * GRID_H],
            mages: Vec::new(),
        };
        sim.build_basic_terrain();
        sim.spawn_mages();
        sim
    }

    fn build_basic_terrain(&mut self) {
        self.cells.fill(Material::Empty);
        // Main central floor & multi-tier bridges (expanded in Stage 2)
        for gx in 70..730 {
            for gy in 330..375 {
                let mat = if gy > 362 {
                    Material::Bedrock
                } else if gy > 340 {
                    Material::Stone
                } else {
                    Material::Soil
                };
                self.cells[gy * GRID_W + gx] = mat;
            }
        }
        // Upper twin spires / bridges
        for gx in 160..320 {
            for gy in 230..244 {
                self.cells[gy * GRID_W + gx] = Material::Stone;
            }
        }
        for gx in 480..640 {
            for gy in 230..244 {
                self.cells[gy * GRID_W + gx] = Material::Stone;
            }
        }
        for gx in 320..480 {
            for gy in 165..178 {
                self.cells[gy * GRID_W + gx] = Material::Ice;
            }
        }
    }

    fn spawn_mages(&mut self) {
        let colors = [
            [0.95, 0.35, 0.25],
            [0.25, 0.72, 0.98],
            [0.40, 0.92, 0.45],
            [0.86, 0.45, 0.96],
        ];
        let spawns = [
            (720.0, 860.0),
            (2480.0, 860.0),
            (1260.0, 1240.0),
            (1940.0, 1240.0),
        ];
        let count = match self.mode {
            ArenaMode::Duel1v1 | ArenaMode::SenseiDojo => 2,
            _ => 4,
        };
        self.mages.clear();
        for i in 0..count {
            let team = match self.mode {
                ArenaMode::Team2v2 => (i / 2) as u8,
                _ => i as u8,
            };
            self.mages
                .push(MageState::new(i, team, spawns[i].0, spawns[i].1, colors[i]));
        }
    }

    #[inline]
    pub fn cell_at(&self, gx: usize, gy: usize) -> Material {
        if gx < GRID_W && gy < GRID_H {
            self.cells[gy * GRID_W + gx]
        } else {
            Material::Empty
        }
    }

    pub fn step(&mut self) {
        self.tick += 1;
        self.time += FIXED_DT;
        for m in &mut self.mages {
            if !m.alive {
                continue;
            }
            // Basic gravity & floor check (full 3-layer physics in Stage 2)
            m.vy += 880.0 * FIXED_DT;
            let next_y = m.y + m.vy * FIXED_DT;
            let gx = ((m.x / CELL_SIZE) as isize).clamp(0, (GRID_W - 1) as isize) as usize;
            let gy = (((next_y + 24.0) / CELL_SIZE) as isize).clamp(0, (GRID_H - 1) as isize) as usize;
            if self.cells[gy * GRID_W + gx] != Material::Empty {
                m.y = gy as f32 * CELL_SIZE - 24.0;
                m.vy = 0.0;
                m.grounded = true;
            } else {
                m.y = next_y;
                m.grounded = false;
            }
            let regen = if m.grounded {
                MANA_REGEN_GROUND
            } else {
                MANA_REGEN_AIR
            };
            m.mana = (m.mana + regen * FIXED_DT).min(MAGE_MAX_MANA);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_sim_step() {
        let mut a = SimState::new(12345, ArenaMode::Ffa4, Biome::GrandMageSpire);
        let mut b = SimState::new(12345, ArenaMode::Ffa4, Biome::GrandMageSpire);
        for _ in 0..120 {
            a.step();
            b.step();
        }
        assert_eq!(a.tick, b.tick);
        assert_eq!(a.mages.len(), 4);
        for (ma, mb) in a.mages.iter().zip(b.mages.iter()) {
            assert_eq!(ma.x.to_bits(), mb.x.to_bits());
            assert_eq!(ma.y.to_bits(), mb.y.to_bits());
            assert_eq!(ma.mana.to_bits(), mb.mana.to_bits());
        }
    }
}
