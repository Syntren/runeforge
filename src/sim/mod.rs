pub mod entities;
pub mod fields;
pub mod spells;
pub mod drills;
pub use drills::*;
pub mod terrain;
pub mod world_v4;
pub use world_v4::*;

pub use entities::{
    ArcaneCrystal, TerrainChunk, CURSOR_MAX_RADIUS, MAX_CHUNKS, RewindSample, REWIND_HIST_LEN,
    Boulder, GravityWell, MageState, OpponentStyleCounters, StatusEffects, CURSOR_MAX_ANGULAR_SPEED, MAGE_MAX_HP,
    BORDER_MARGIN, MAGE_MAX_MANA, MAGE_RADIUS, MANA_REGEN_AIR, MANA_REGEN_GROUND,
};
pub use fields::{
    ElementalFields, LightningArc, Particle, ParticleKind, ShieldDome, TimeOfDay, Weather,
    DOME_HIT_ACID, DOME_HIT_BFIRE, DOME_HIT_FIRE, DOME_HIT_LAVA, DOME_HIT_OIL, FIELD_CELL, FIELD_H,
    FIELD_W, MAX_PARTICLES,
};
pub use spells::{
    ActiveBeam, AnchorMark, AstralEchoEntity, BeamEvent, BEAM_ACTIVE_TIME, BEAM_TELEGRAPH_TIME, BlackHoleEntity, ClashFlash, CombatEvent,
    DecoyIllusion, DelayedSegment, DomainField, GolemEntity, LevitatorZone, MaelstromEntity,
    MagnetPoint, MandalaEvent, NovaWave, ObeliskEntity, PortalPair, PrismNode, Projectile,
    ProjectileKind, QuakeWave, SpellZone, StasisField, TetherLink, WorldSlashEntity,
};
pub use terrain::{
    Biome, DebrisSpawn, Material, TerrainGrid, CELL_SIZE, CHUNKS_X, CHUNKS_Y, CHUNK_SIZE, GRID_H,
    GRID_W, WORLD_H, WORLD_W,
};

use crate::runes::{unique_mage_color, Grimoire, UniqueNameGen};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

pub const FIXED_DT: f32 = 1.0 / 60.0;
pub const DEFAULT_ROUND_DURATION: f32 = 120.0;
pub const SUDDEN_DEATH_START: f32 = 90.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArenaMode {
    Ffa4,
    Team2v2,
    Duel1v1,
    Tournament,
    Sandbox,
    SenseiDojo,
    PlayP1,
    Boss3v1,
}

impl ArenaMode {
    /// True for team-based modes where mages with equal `team` are allies (2v2 and 3v1).
    #[inline]
    pub const fn is_team_mode(self) -> bool {
        matches!(self, ArenaMode::Team2v2 | ArenaMode::Boss3v1)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MageInput {
    pub move_dir: i8, // -1, 0, +1
    pub jump: bool,
    pub aim_target_x: f32,
    pub aim_target_y: f32,
    pub hand_cast: u8,   // Legacy/test macro slot trigger (0=Idle, 1..=4=Slot 0..3)
    pub rune_action: u8, // v3.0 single-hand live action: 0=Idle, 1=CAST, 2=CLEAR, 3..47=Rune
}

impl Default for MageInput {
    fn default() -> Self {
        Self {
            move_dir: 0,
            jump: false,
            aim_target_x: WORLD_W * 0.5,
            aim_target_y: WORLD_H * 0.5,
            hand_cast: 0,
            rune_action: 0,
        }
    }
}


pub const MAX_VISUAL_EVENTS: usize = 64;

#[derive(Debug, Clone)]
pub enum VisualEvent {
    Popup {
        text: String,
        x: f32,
        y: f32,
        color: [f32; 3],
        scale: f32,
        life: f32,
        max_life: f32,
    },
    WarpAfterimage {
        x: f32,
        y: f32,
        to_x: f32,
        to_y: f32,
        facing: f32,
        color: [f32; 3],
        life: f32,
        max_life: f32,
    },
    PortalFlash {
        x: f32,
        y: f32,
        radius: f32,
        color: [f32; 3],
        life: f32,
        max_life: f32,
    },
    ManipVfx {
        kind: u8, // 0=Gather, 1=Hurl, 2=Transmute, 3=Redirect
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        radius: f32,
        color: [f32; 3],
        life: f32,
        max_life: f32,
    },
    RuneWeave {
        mage_id: usize,
        x: f32,
        y: f32,
        rune: crate::runes::Rune,
        buf_len: u8,
        tier: u8,
        color: [f32; 3],
        life: f32,
        max_life: f32,
    },
    RunePop {
        mage_id: usize,
        x: f32,
        y: f32,
        rune: crate::runes::Rune,
        buf_len_after: u8,
        color: [f32; 3],
        life: f32,
        max_life: f32,
    },
    SpellClear {
        mage_id: usize,
        x: f32,
        y: f32,
        count: u8,
        life: f32,
        max_life: f32,
    },
    ShieldRipple {
        x: f32,
        y: f32,
        tier: u8,
        color: [f32; 3],
        life: f32,
        max_life: f32,
    },
    HealBurst {
        x: f32,
        y: f32,
        tier: u8,
        life: f32,
        max_life: f32,
    },
    /// v4.6.0 Expressive CAST choreography: converging orbital runes + aim-oriented Cast Mandala
    SpellCast {
        mage_id: usize,
        x: f32,
        y: f32,
        dir_x: f32,
        dir_y: f32,
        rune_count: u8,
        max_tier: u8,
        primary_rune: crate::runes::Rune,
        color: [f32; 3],
        life: f32,
        max_life: f32,
    },
    /// v4.6.0 Shield Shatter hexagonal energy shards
    ShieldBreak {
        x: f32,
        y: f32,
        tier: u8,
        color: [f32; 3],
        life: f32,
        max_life: f32,
    },
    /// v4.6.0 Traveling light pulse along SoulLink chain on damage transfer
    SoulLinkPulse {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        color: [f32; 3],
        life: f32,
        max_life: f32,
    },
    /// v4.6.0 Combat floating numbers (kind: 0=Damage, 1=Heal, 2=ShieldAbsorb), consumed by GUI ring buffer
    CombatNumber {
        mage_id: usize,
        x: f32,
        y: f32,
        amount: f32,
        kind: u8,
        big: bool,
        life: f32,
    },
    /// v4.6.0 Surface decal event (kind: 0=Scorch, 1=Frost, 2=Acid, 3=ArcaneBurn), consumed by GUI ring buffer
    TerrainImpact {
        x: f32,
        y: f32,
        radius: f32,
        kind: u8,
        life: f32,
    },
}

impl VisualEvent {
    #[inline]
    pub fn tick(&mut self, dt: f32) -> bool {
        match self {
            VisualEvent::Popup { life, y, .. } => {
                *life -= dt;
                *y -= 34.0 * dt;
                *life > 0.0
            }
            VisualEvent::WarpAfterimage { life, .. }
            | VisualEvent::PortalFlash { life, .. }
            | VisualEvent::ManipVfx { life, .. }
            | VisualEvent::RuneWeave { life, .. }
            | VisualEvent::RunePop { life, .. }
            | VisualEvent::SpellClear { life, .. }
            | VisualEvent::ShieldRipple { life, .. }
            | VisualEvent::HealBurst { life, .. }
            | VisualEvent::SpellCast { life, .. }
            | VisualEvent::ShieldBreak { life, .. }
            | VisualEvent::SoulLinkPulse { life, .. }
            | VisualEvent::CombatNumber { life, .. }
            | VisualEvent::TerrainImpact { life, .. } => {
                *life -= dt;
                *life > 0.0
            }
        }
    }
}

pub struct SimState {
    pub seed: u64,
    pub rng: Xoshiro256PlusPlus,
    pub tick: u64,
    pub time: f32,
    pub round_duration: f32,
    pub mode: ArenaMode,
    pub biome: Biome,
    pub weather: Weather,
    pub time_of_day: TimeOfDay,
    pub terrain: TerrainGrid,
    pub fields: ElementalFields,
    pub mages: Vec<MageState>,
    pub boulders: Vec<Boulder>,
    pub gravity_wells: Vec<GravityWell>,
    pub projectiles: Vec<Projectile>,
    pub beams: Vec<BeamEvent>,
    pub active_beams: Vec<ActiveBeam>,
    pub zones: Vec<SpellZone>,
    pub delayed: Vec<DelayedSegment>,
    pub mandalas: Vec<MandalaEvent>,
    pub clash_flashes: Vec<ClashFlash>,
    pub combat_log: Vec<CombatEvent>,
    pub tethers: Vec<TetherLink>,
    pub prisms: Vec<PrismNode>,
    pub nova_waves: Vec<NovaWave>,
    pub quake_waves: Vec<QuakeWave>,
    pub stasis_fields: Vec<StasisField>,
    pub levitators: Vec<LevitatorZone>,
    pub anchors: Vec<AnchorMark>,
    pub decoys: Vec<DecoyIllusion>,
    pub magnets: Vec<MagnetPoint>,
    pub obelisks: Vec<ObeliskEntity>,
    pub astral_echoes: Vec<AstralEchoEntity>,
    pub black_holes: Vec<BlackHoleEntity>,
    pub maelstroms: Vec<MaelstromEntity>,
    pub world_slashes: Vec<WorldSlashEntity>,
    pub portals: Vec<PortalPair>,
    pub domains: Vec<DomainField>,
    pub golems: Vec<GolemEntity>,
    // v4.0.0 World Runes, Interactive Biomes & Deep Reactions
    pub briar_patches: Vec<BriarPatch>,
    pub soul_links: Vec<SoulLinkEntity>,
    pub null_fields: Vec<NullFieldEntity>,
    pub catalyst_waves: Vec<CatalystWave>,
    pub stalactites: Vec<IceStalactite>,
    pub tesla_coils: Vec<TeslaCoil>,
    pub biome_vents: Vec<BiomeVent>,
    pub support_beams: Vec<SupportBeam>,
    pub updrafts: Vec<AirUpdraft>,
    pub relay_pylons: Vec<RelayPylon>,
    pub storm_clouds: Vec<StormCloud>,
    pub in_soul_link_transfer: bool,
    pub last_cast_by_mage: [(u64, Vec<crate::runes::Rune>, f32); 4],
    pub arcane_crystal: Option<ArcaneCrystal>,
    pub crystal_spawned: bool,
    pub weave_counts: [u32; 6],
    pub rune_usage_counts: [u32; crate::runes::Rune::COUNT],
    pub total_live_spell_len: u64,
    pub total_live_casts: u64,
    pub max_live_buffer_len: usize,
    pub beam_clashes: u32,
    pub spell_clashes: u32,
    pub void_kos: u32,
    pub round_best_combo_runes: Vec<crate::runes::Rune>,
    pub round_best_combo_mage: String,
    pub round_best_combo_len: usize,
    pub void_level_y: f32,
    pub round_over: bool,
    pub winner_team: Option<u8>,
    pub record_visual_events: bool,
    pub visual_events: Vec<VisualEvent>,
    pub pending_shake: f32,
    pub active_cast_seq: u32,
    // v4.3.0 Symmetric Arena-Draft runtime state (zero checkpoint v49 change!)
    pub draft_mode: bool,
    pub round_banned_mask: [bool; crate::runes::Rune::COUNT],
    pub draft_active_count: u8,
    // v4.5.0 3-Tier Combat Drills runtime state (NOT exposed in observations!)
    pub drill: Option<DrillState>,
}

impl SimState {
    pub fn new(seed: u64, mode: ArenaMode, biome: Biome) -> Self {
        let mut sim = Self {
            seed,
            rng: Xoshiro256PlusPlus::seed_from_u64(seed),
            tick: 0,
            time: 0.0,
            round_duration: DEFAULT_ROUND_DURATION,
            mode,
            biome,
            weather: Weather::Clear,
            time_of_day: TimeOfDay::Dusk,
            terrain: TerrainGrid::new(),
            fields: ElementalFields::new(),
            mages: Vec::new(),
            boulders: Vec::new(),
            gravity_wells: Vec::new(),
            projectiles: Vec::with_capacity(256),
            beams: Vec::with_capacity(64),
            active_beams: Vec::with_capacity(16),
            zones: Vec::with_capacity(64),
            delayed: Vec::with_capacity(64),
            mandalas: Vec::with_capacity(64),
            clash_flashes: Vec::with_capacity(64),
            combat_log: Vec::with_capacity(32),
            tethers: Vec::with_capacity(8),
            prisms: Vec::with_capacity(8),
            nova_waves: Vec::with_capacity(8),
            quake_waves: Vec::with_capacity(16),
            stasis_fields: Vec::with_capacity(8),
            levitators: Vec::with_capacity(8),
            anchors: Vec::with_capacity(8),
            decoys: Vec::with_capacity(8),
            magnets: Vec::with_capacity(8),
            obelisks: Vec::with_capacity(4),
            astral_echoes: Vec::with_capacity(4),
            black_holes: Vec::with_capacity(4),
            maelstroms: Vec::with_capacity(4),
            world_slashes: Vec::with_capacity(4),
            portals: Vec::with_capacity(4),
            domains: Vec::with_capacity(4),
            golems: Vec::with_capacity(4),
            briar_patches: Vec::with_capacity(8),
            soul_links: Vec::with_capacity(4),
            null_fields: Vec::with_capacity(4),
            catalyst_waves: Vec::with_capacity(4),
            stalactites: Vec::with_capacity(4),
            tesla_coils: Vec::with_capacity(4),
            biome_vents: Vec::with_capacity(4),
            support_beams: Vec::with_capacity(2),
            updrafts: Vec::with_capacity(4),
            relay_pylons: Vec::with_capacity(2),
            storm_clouds: Vec::with_capacity(4),
            in_soul_link_transfer: false,
            last_cast_by_mage: [
                (0, Vec::new(), 0.0),
                (0, Vec::new(), 0.0),
                (0, Vec::new(), 0.0),
                (0, Vec::new(), 0.0),
            ],
            arcane_crystal: None,
            crystal_spawned: false,
            weave_counts: [0; 6],
            rune_usage_counts: [0; crate::runes::Rune::COUNT],
            total_live_spell_len: 0,
            total_live_casts: 0,
            max_live_buffer_len: crate::runes::MAX_SPELL_RUNES,
            beam_clashes: 0,
            spell_clashes: 0,
            void_kos: 0,
            round_best_combo_runes: Vec::new(),
            round_best_combo_mage: String::new(),
            round_best_combo_len: 0,
            void_level_y: WORLD_H + 100.0,
            round_over: false,
            winner_team: None,
            record_visual_events: false,
            visual_events: Vec::new(),
            pending_shake: 0.0,
            active_cast_seq: 0,
            draft_mode: false,
            round_banned_mask: [false; crate::runes::Rune::COUNT],
            draft_active_count: crate::runes::Rune::COUNT as u8,
            drill: None,
        };
        let spawns = sim.terrain.build_biome(biome);
        sim.populate_biome_fluids();
        sim.init_biome_interactives();
        sim.spawn_mages(&spawns);
        sim
    }

    fn populate_biome_fluids(&mut self) {
        match self.biome {
            Biome::ObsidianMagmaRift => {
                for i in 0..220 {
                    let x = 200.0 + (i as f32) * 12.5;
                    let y = 1410.0 + (i % 5) as f32 * 5.0;
                    self.fields
                        .spawn_particle(x, y, 0.0, 0.0, 999.0, ParticleKind::Lava, -1);
                }
            }
            Biome::SunkenFloodedTemple => {
                for i in 0..320 {
                    let x = 560.0 + (i as f32) * 6.5;
                    let y = 1320.0 + (i % 8) as f32 * 8.0;
                    self.fields
                        .spawn_particle(x, y, 0.0, 0.0, 999.0, ParticleKind::Water, -1);
                }
            }
            Biome::AlchemicalVault => {
                for i in 0..140 {
                    let x = 1320.0 + (i as f32) * 4.0;
                    let y = 1350.0 + (i % 4) as f32 * 5.0;
                    self.fields
                        .spawn_particle(x, y, 0.0, 0.0, 999.0, ParticleKind::Acid, -1);
                }
            }
            _ => {}
        }
    }

    fn spawn_mages(&mut self, spawns: &[(f32, f32)]) {
        let count = match self.mode {
            ArenaMode::Duel1v1 | ArenaMode::SenseiDojo | ArenaMode::Tournament => 2,
            _ => 4,
        };
        let mut spawn_perm: [usize; 4] = [0, 1, 2, 3];
        if self.mode == ArenaMode::Boss3v1 && !spawns.is_empty() {
            // Shuffle which validated spawn slot (0..3) the Solo mage and 3 Hunters receive
            for k in (1..4).rev() {
                let j = self.rng.gen_range(0..=k);
                spawn_perm.swap(k, j);
            }
        }
        let mut name_gen = UniqueNameGen::default();
        self.mages.clear();
        for i in 0..count {
            let team = match self.mode {
                ArenaMode::Team2v2 => (i / 2) as u8,
                ArenaMode::Boss3v1 => if i == 0 { 0 } else { 1 },
                _ => i as u8,
            };
            let sp_idx = if self.mode == ArenaMode::Boss3v1 {
                spawn_perm[i] % spawns.len()
            } else {
                i % spawns.len()
            };
            let (pref_x, pref_y) = spawns[sp_idx];
            let (sx, sy) = self.terrain.find_safe_spawn(pref_x, pref_y, MAGE_RADIUS);
            let mut m = MageState::new(i, team, sx, sy, unique_mage_color(i));
            if self.mode == ArenaMode::Boss3v1 && team == 0 {
                m.max_hp_mult = 1.55;
                m.mana_regen_mult = 1.25;
                m.hp = m.max_hp();
                for sample in &mut m.rewind_hist {
                    sample.hp = m.hp;
                }
            }
            m.name = name_gen.next_unique();
            // Completely free random valid Grimoire from all 40 runes (no hardcoded classes!)
            let g = Grimoire::random_free(&mut self.rng, 3);
            m.set_grimoire(g);
            self.mages.push(m);
        }
    }

    #[inline]
    pub fn damage_multiplier(&self) -> f32 {
        if self.time <= SUDDEN_DEATH_START {
            1.0
        } else {
            let stages = ((self.time - SUDDEN_DEATH_START) / 15.0).floor() + 1.0;
            1.0 + 0.15 * stages
        }
    }

    #[inline]
    pub fn healing_multiplier(&self) -> f32 {
        if self.time <= SUDDEN_DEATH_START {
            1.0
        } else {
            let stages = ((self.time - SUDDEN_DEATH_START) / 15.0).floor() + 1.0;
            (1.0 - 0.15 * stages).max(0.15)
        }
    }


    #[inline]
    pub fn push_vfx(&mut self, ev: VisualEvent) {
        if !self.record_visual_events {
            return;
        }
        if self.visual_events.len() >= MAX_VISUAL_EVENTS {
            self.visual_events.remove(0);
        }
        self.visual_events.push(ev);
    }

    #[inline]
    pub fn push_popup(
        &mut self,
        x: f32,
        y: f32,
        text: impl Into<String>,
        color: [f32; 3],
        scale: f32,
    ) {
        if !self.record_visual_events {
            return;
        }
        self.push_vfx(VisualEvent::Popup {
            text: text.into(),
            x,
            y,
            color,
            scale,
            life: 0.85,
            max_life: 0.85,
        });
    }

    #[inline]
    pub fn add_shake(&mut self, amount: f32) {
        if self.record_visual_events {
            self.pending_shake = (self.pending_shake + amount).min(24.0);
        }
    }

    /// v4.3.0 Balanced symmetric Arena-Draft pool generator (~60% banned, 32-36 legal runes):
    /// Always keeps `Self` and `Bolt` open plus strict category minimums so gameplay stays fluid
    /// under rotational cooldowns while forcing mastery of all 88 runes.
    pub fn generate_draft_pool(rng: &mut impl Rng) -> ([bool; crate::runes::Rune::COUNT], u8) {
        use crate::runes::{Rune, RuneCategory};
        let target_open: u8 = rng.gen_range(32..=36);
        let mut banned = [true; Rune::COUNT];
        let mut open_cnt: u8 = 0;

        let unlock = |r: Rune, banned: &mut [bool; Rune::COUNT], open_cnt: &mut u8| {
            let idx = r as usize;
            if banned[idx] {
                banned[idx] = false;
                *open_cnt += 1;
            }
        };

        // 1. Self and Bolt are ALWAYS open (never banned)
        unlock(Rune::SelfCast, &mut banned, &mut open_cnt);
        unlock(Rune::Bolt, &mut banned, &mut open_cnt);

        let shuffle_pick = |pool: &mut Vec<Rune>, need: usize, rng: &mut dyn rand::RngCore, banned: &mut [bool; Rune::COUNT], open_cnt: &mut u8| {
            for i in (1..pool.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                pool.swap(i, j);
            }
            for &r in pool.iter().take(need) {
                let idx = r as usize;
                if banned[idx] {
                    banned[idx] = false;
                    *open_cnt += 1;
                }
            }
        };

        // 2. Guaranteed category minimums (total 30 runes <= 32):
        // 4 other Delivery
        let mut deliveries: Vec<Rune> = Rune::ALL
            .iter()
            .copied()
            .filter(|&r| r.category() == RuneCategory::Delivery && !matches!(r, Rune::SelfCast | Rune::Bolt))
            .collect();
        shuffle_pick(&mut deliveries, 4, rng, &mut banned, &mut open_cnt);

        // 2 Triggers
        let mut triggers: Vec<Rune> = Rune::ALL
            .iter()
            .copied()
            .filter(|&r| r.category() == RuneCategory::Trigger)
            .collect();
        shuffle_pick(&mut triggers, 2, rng, &mut banned, &mut open_cnt);

        // 5 Modifiers
        let mut modifiers: Vec<Rune> = Rune::ALL
            .iter()
            .copied()
            .filter(|&r| r.category() == RuneCategory::Modifier)
            .collect();
        shuffle_pick(&mut modifiers, 5, rng, &mut banned, &mut open_cnt);

        // 7 Elemental & Force
        let mut elementals: Vec<Rune> = Rune::ALL
            .iter()
            .copied()
            .filter(|&r| r.category() == RuneCategory::Elemental)
            .collect();
        shuffle_pick(&mut elementals, 7, rng, &mut banned, &mut open_cnt);

        // 6 Arcane & Sustain (including >= 2 from {Shield, Heal, Warp, Cleanse})
        let mut core_sustain = vec![Rune::Shield, Rune::Heal, Rune::Warp, Rune::Cleanse];
        shuffle_pick(&mut core_sustain, 2, rng, &mut banned, &mut open_cnt);
        let mut remaining_arcane: Vec<Rune> = Rune::ALL
            .iter()
            .copied()
            .filter(|&r| r.category() == RuneCategory::Arcane && banned[r as usize])
            .collect();
        shuffle_pick(&mut remaining_arcane, 4, rng, &mut banned, &mut open_cnt);

        // 4 Physical Manipulation
        let mut manips: Vec<Rune> = Rune::ALL
            .iter()
            .copied()
            .filter(|&r| r.category() == RuneCategory::Manipulation)
            .collect();
        shuffle_pick(&mut manips, 4, rng, &mut banned, &mut open_cnt);

        // 3. Fill remaining slots up to target_open (32..=36) uniformly at random from all 88 runes
        if open_cnt < target_open {
            let need = (target_open - open_cnt) as usize;
            let mut rest: Vec<Rune> = Rune::ALL
                .iter()
                .copied()
                .filter(|&r| banned[r as usize])
                .collect();
            shuffle_pick(&mut rest, need, rng, &mut banned, &mut open_cnt);
        }

        (banned, open_cnt)
    }

    /// Enables symmetric Arena-Draft for the current round (identical banned mask for all mages).
    /// Disabled automatically in drill rounds so tactical runes (Shield/Heal/Warp/Cleanse) are never banned.
    pub fn enable_arena_draft(&mut self, rng: &mut impl Rng) {
        if self.drill.is_some() {
            return;
        }
        let (banned, active) = Self::generate_draft_pool(rng);
        self.draft_mode = true;
        self.round_banned_mask = banned;
        self.draft_active_count = active;
    }

    pub fn apply_damage(
        &mut self,
        target_id: usize,
        attacker_id: Option<usize>,
        raw_damage: f32,
    ) -> f32 {
        self.apply_damage_ext(target_id, attacker_id, raw_damage, false)
    }

    pub fn apply_damage_ext(
        &mut self,
        target_id: usize,
        attacker_id: Option<usize>,
        raw_damage: f32,
        from_soul_link: bool,
    ) -> f32 {
        // v4.5.0 Drill combat rules (real physics, zero fake obs markers):
        // - Sustain T1: enemy aegis prevents trivial rushing during survival window.
        // - Movement T1 / T2 relay: close-range mannequin ignores long-range sniping (>110 px).
        if let Some(d) = self.drill.as_ref() {
            if target_id == 1 && d.enemy_aegis_timer > 0.0 {
                return 0.0;
            }
            if target_id == 1 && d.target_close_only {
                if let Some(att) = attacker_id {
                    if let (Some(a), Some(t)) = (self.mages.get(att), self.mages.get(target_id)) {
                        let dist2 = (a.x - t.x).powi(2) + (a.y - t.y).powi(2);
                        if dist2 > 110.0 * 110.0 {
                            return 0.0;
                        }
                    }
                } else {
                    return 0.0;
                }
            }
        }
        let mult = self.damage_multiplier();
        let active_seq = self.active_cast_seq;
        let Some(target) = self.mages.get_mut(target_id) else {
            return 0.0;
        };
        if !target.alive
            || target.statuses.dodge_timer > 0.0
            || target.statuses.shield_break_iframe > 0.0
        {
            return 0.0;
        }
        let mut dmg = raw_damage * mult;
        if target.statuses.corroded > 0.0 {
            dmg *= 1.35;
        }

        // Per-Cast / Short-Window Burst Compression (v3.7.4):
        // 0..75 HP passes 1:1; >75 HP compressed at 0.35x with hard 125 HP cap per cast/0.35s window.
        if let Some(att) = attacker_id {
            if att != target_id && dmg > 0.0 {
                let same_burst = (active_seq != 0
                    && target.burst_cast_seq == active_seq
                    && target.burst_attacker == Some(att))
                    || (target.burst_window_timer > 0.0 && target.burst_attacker == Some(att));
                if !same_burst {
                    target.burst_window_dmg = 0.0;
                    target.burst_cast_seq = active_seq;
                    target.burst_attacker = Some(att);
                } else if active_seq != 0 {
                    target.burst_cast_seq = active_seq;
                }
                target.burst_window_timer = 0.35;

                let prev = target.burst_window_dmg;
                let linear_rem = (75.0 - prev).max(0.0);
                let linear_part = dmg.min(linear_rem);
                let excess = (dmg - linear_part).max(0.0);
                let compressed = linear_part + excess * 0.35;
                let cap_rem = (125.0 - prev).max(0.0);
                dmg = compressed.min(cap_rem);
                target.burst_window_dmg = prev + dmg;
            }
        }

        // Self T4 mini cast-barrier absorption (0.15s on cast)
        if target.statuses.cast_barrier_timer > 0.0 && dmg > 0.0 {
            dmg *= 0.45;
        }

        // Physical Shield absorption + Shield-Gating (prevents oneshots when shield_hp >= 15 before hit)
        let mut shield_broken = false;
        let mut shield_absorbed = 0.0_f32;
        let prev_shield_tier = target.shield_tier;
        if target.statuses.shield_hp > 0.0 {
            let prev_shield = target.statuses.shield_hp;
            let absorbed = prev_shield.min(dmg);
            shield_absorbed = absorbed;
            target.statuses.shield_hp -= absorbed;
            if attacker_id.is_some_and(|a| a != target_id) {
                target.shield_absorbed_enemy += absorbed;
            }
            dmg -= absorbed;
            if target.statuses.shield_hp <= 0.0 {
                target.statuses.shield_hp = 0.0;
                target.statuses.shield_timer = 0.0;
                target.shield_tier = 0;
                if prev_shield >= 15.0 {
                    dmg *= 0.15;
                    target.statuses.shield_break_iframe = 0.20;
                    shield_broken = true;
                }
            }
        }

        target.hp = (target.hp - dmg).max(0.0);
        target.damage_taken += dmg;
        let (mx, my) = (target.x, target.y);
        let (tx, ty) = (mx, my - 34.0);
        if let Some(att) = attacker_id {
            if att != target_id {
                target.last_hit_by = Some(att);
            }
        }
        let died = target.hp <= 0.0;
        if died {
            target.alive = false;
        }
        if let Some(att) = attacker_id {
            if att != target_id {
                let seq = self.active_cast_seq;
                if let Some(attacker) = self.mages.get_mut(att) {
                    attacker.damage_dealt += dmg;
                    if seq != 0 && attacker.counted_hit_seq != seq && raw_damage > 0.0 {
                        attacker.counted_hit_seq = seq;
                        attacker.offensive_hits += 1;
                    }
                    if died {
                        attacker.kills += 1;
                    }
                }
            }
        }
        if shield_broken && self.record_visual_events {
            let stier = prev_shield_tier.clamp(1, 4);
            let scol = match stier {
                1 => [0.36, 0.84, 1.0],
                2 => [0.24, 0.92, 0.96],
                3 => [0.68, 0.56, 1.0],
                _ => [1.0, 0.84, 0.34],
            };
            self.push_vfx(VisualEvent::ShieldBreak {
                x: mx,
                y: my,
                tier: stier,
                color: scol,
                life: 0.42,
                max_life: 0.42,
            });
            self.clash_flashes.push(ClashFlash {
                x: mx,
                y: my,
                radius: 48.0,
                color: [1.0, 0.90, 0.45],
                life: 0.30,
            });
            self.push_popup(mx, my - 46.0, "SHIELD BREAK!", [1.0, 0.92, 0.42], 1.28);
            let tname = self
                .mages
                .get(target_id)
                .map(|m| m.name.clone())
                .unwrap_or_else(|| format!("M{}", target_id + 1));
            self.push_event(format!("{tname} SHIELD BREAK!"), [1.0, 0.88, 0.40]);
            self.add_shake(7.0);
        }
        if self.record_visual_events && shield_absorbed >= 1.0 {
            self.push_vfx(VisualEvent::CombatNumber {
                mage_id: target_id,
                x: mx,
                y: my - 38.0,
                amount: shield_absorbed,
                kind: 2,
                big: false,
                life: 0.05,
            });
        }
        if self.record_visual_events && dmg >= 0.5 {
            self.push_vfx(VisualEvent::CombatNumber {
                mage_id: target_id,
                x: tx,
                y: ty,
                amount: dmg,
                kind: 0,
                big: dmg >= 45.0,
                life: 0.05,
            });
            if dmg >= 45.0 {
                self.add_shake(8.5);
            } else if dmg >= 28.0 {
                self.add_shake(4.5);
            }
        }
        if self.record_visual_events {
            let target_name = self
                .mages
                .get(target_id)
                .map(|m| m.name.clone())
                .unwrap_or_else(|| format!("M{}", target_id + 1));
            if died {
                let msg = if let Some(att) = attacker_id {
                    if att != target_id {
                        let att_name = self
                            .mages
                            .get(att)
                            .map(|m| m.name.clone())
                            .unwrap_or_else(|| format!("M{}", att + 1));
                        format!("{att_name} ELIMINATED {target_name}!")
                    } else {
                        format!("{target_name} ELIMINATED!")
                    }
                } else {
                    format!("{target_name} ELIMINATED!")
                };
                self.push_event(msg, [1.0, 0.35, 0.30]);
            } else if dmg >= 8.0 {
                if let Some(att) = attacker_id {
                    if att != target_id {
                        let (att_name, att_col) = self
                            .mages
                            .get(att)
                            .map(|m| (m.name.clone(), m.color))
                            .unwrap_or_else(|| (format!("M{}", att + 1), [1.0, 0.78, 0.4]));
                        self.push_event(
                            format!("{att_name} hit {target_name} (-{dmg:.0} HP)"),
                            att_col,
                        );
                    }
                }
            }
        }
        if let Some(att) = attacker_id {
            if att != target_id && dmg > 0.0 {
                self.mark_enemy_hit(target_id, att);
            }
        }
        // v4.0.0 SoulLink non-recursive damage transfer (hard recursion lock: from_soul_link && in_soul_link_transfer)
        if !from_soul_link && !self.in_soul_link_transfer && dmg > 0.0 && !self.soul_links.is_empty() {
            let mut transfers: [(usize, usize, f32); 6] = [(0, 0, 0.0); 6];
            let mut t_cnt = 0usize;
            for sl in &self.soul_links {
                let n = (sl.target_count as usize).min(3);
                let mut contains_target = false;
                let mut contains_owner = false;
                for i in 0..n {
                    if sl.targets[i] == target_id {
                        contains_target = true;
                    }
                    if sl.targets[i] == sl.owner {
                        contains_owner = true;
                    }
                }
                if !contains_target {
                    continue;
                }
                if contains_owner && n == 2 {
                    let other = if sl.targets[0] == target_id { sl.targets[1] } else { sl.targets[0] };
                    if target_id == sl.owner {
                        if t_cnt < 6 {
                            transfers[t_cnt] = (other, sl.owner, dmg * sl.share_frac);
                            t_cnt += 1;
                        }
                    } else if t_cnt < 6 {
                        transfers[t_cnt] = (target_id, sl.owner, dmg * sl.share_frac * 0.35);
                        t_cnt += 1;
                    }
                } else {
                    for i in 0..n {
                        let other = sl.targets[i];
                        if other != target_id && t_cnt < 6 {
                            transfers[t_cnt] = (other, sl.owner, dmg * sl.share_frac);
                            t_cnt += 1;
                        }
                    }
                }
            }
            if t_cnt > 0 {
                self.in_soul_link_transfer = true;
                for i in 0..t_cnt {
                    let (dst, own, tdmg) = transfers[i];
                    if tdmg > 0.25 {
                        if self.record_visual_events {
                            if let Some((ox, oy)) = self.mages.get(dst).map(|m| (m.x, m.y)) {
                                self.push_vfx(VisualEvent::SoulLinkPulse {
                                    x0: mx,
                                    y0: my,
                                    x1: ox,
                                    y1: oy,
                                    color: [1.0, 0.42, 0.76],
                                    life: 0.30,
                                    max_life: 0.30,
                                });
                            }
                        }
                        let _ = self.apply_damage_ext(dst, Some(own), tdmg, true);
                    }
                }
                self.in_soul_link_transfer = false;
            }
        }
        dmg
    }

    pub fn apply_heal(&mut self, target_id: usize, raw_heal: f32) -> f32 {
        let mult = self.healing_multiplier();
        let Some(target) = self.mages.get_mut(target_id) else {
            return 0.0;
        };
        if !target.alive {
            return 0.0;
        }
        let effective = raw_heal * mult;
        let before = target.hp;
        target.hp = (target.hp + effective).min(MAGE_MAX_HP);
        let gained = (target.hp - before).max(0.0);
        target.healed_hp_total += gained;
        gained
    }

    pub fn spawn_arcane_crystal(&mut self) {
        self.crystal_spawned = true;
        let cx = WORLD_W * 0.5;
        let mut cy = WORLD_H * 0.44;
        // Pick a safe central open-air spot above solid terrain
        let max_y = (self.terrain.playable_max_y() - 90.0).max(260.0);
        let mut scan_y = 280.0_f32;
        while scan_y < max_y {
            if !self.terrain.is_solid_world(cx, scan_y)
                && !self.terrain.is_solid_world(cx, scan_y - 28.0)
                && self.terrain.is_solid_world(cx, scan_y + 96.0)
            {
                cy = scan_y;
                break;
            }
            scan_y += 24.0;
        }
        self.arcane_crystal = Some(ArcaneCrystal {
            x: cx,
            y: cy,
            radius: 22.0,
            hp: 85.0,
            max_hp: 85.0,
            active: true,
            pulse_phase: 0.0,
        });
        if self.record_visual_events {
            self.push_popup(cx, cy - 38.0, "ARCANE CRYSTAL!", [0.42, 0.94, 1.0], 1.15);
        }
    }

    /// Applies damage to the central ArcaneCrystal. Returns true if the crystal was hit.
    pub fn damage_arcane_crystal(&mut self, attacker: Option<usize>, raw_dmg: f32) -> bool {
        if raw_dmg <= 0.0 {
            return false;
        }
        let Some((cx, cy, shattered)) = (match self.arcane_crystal.as_mut() {
            Some(c) if c.active => {
                c.hp = (c.hp - raw_dmg).max(0.0);
                let sh = c.hp <= 0.0;
                if sh {
                    c.active = false;
                }
                Some((c.x, c.y, sh))
            }
            _ => None,
        }) else {
            return false;
        };
        if shattered {
            self.arcane_crystal = None;
            if let Some(aid) = attacker {
                if let Some(m) = self.mages.get_mut(aid) {
                    if m.alive {
                        m.statuses.overcharge_timer = m.statuses.overcharge_timer.max(6.0);
                        m.statuses.overcharge_max_bonus = m.statuses.overcharge_max_bonus.max(10.0);
                        m.mana = (m.mana + 45.0).min(m.max_mana());
                        m.crystals_shattered += 1;
                    }
                }
            }
            for k in 0..24 {
                let ang = (k as f32 / 24.0) * std::f32::consts::TAU;
                let spd = 140.0 + (k % 4) as f32 * 55.0;
                self.fields.spawn_particle(
                    cx,
                    cy,
                    ang.cos() * spd,
                    ang.sin() * spd - 40.0,
                    0.95,
                    ParticleKind::Spark,
                    attacker.map(|a| a as i8).unwrap_or(-1),
                );
            }
            if self.record_visual_events {
                self.push_popup(cx, cy - 32.0, "CRYSTAL SHATTERED!", [0.45, 0.98, 1.0], 1.35);
                self.pending_shake = (self.pending_shake + 9.0).min(18.0);
            }
        }
        true
    }

    fn process_oil_explosions(&mut self) {
        if self.fields.oil_explosions.is_empty() {
            return;
        }
        let n_exp = self.fields.oil_explosions.len();
        for idx in 0..n_exp {
            let (ex, ey, owner) = self.fields.oil_explosions[idx];
            self.fields.add_wind_impulse(ex, ey, 165.0, 0.0, -140.0, 260.0);
            self.fields.add_heat(ex, ey, 145.0, 680.0);
            let att = if owner >= 0 { Some(owner as usize) } else { None };
            let r2 = 135.0 * 135.0;
            let mut hit_ids = [usize::MAX; 4];
            let mut hit_n = 0usize;
            for m in &mut self.mages {
                if !m.alive {
                    continue;
                }
                let dx = m.x - ex;
                let dy = m.y - ey;
                let d2 = dx * dx + dy * dy;
                if d2 <= r2 {
                    let d = d2.sqrt().max(1.0);
                    let kb = if m.statuses.shield_hp > 0.0 { 0.35 } else { 1.0 };
                    m.vx += (dx / d) * 380.0 * kb;
                    m.vy += (dy / d) * 240.0 * kb - 160.0 * kb;
                    m.last_knockback_time = self.time;
                    if m.statuses.shield_hp <= 0.0 && m.statuses.cleanse_immunity <= 0.0 {
                        m.statuses.burning = m.statuses.burning.max(3.5);
                        m.statuses.oiled = 0.0;
                    }
                    if hit_n < 4 {
                        hit_ids[hit_n] = m.id;
                        hit_n += 1;
                    }
                }
            }
            for &tid in &hit_ids[..hit_n] {
                self.apply_damage(tid, att, 16.0);
            }
            if self.record_visual_events {
                self.clash_flashes.push(ClashFlash {
                    x: ex,
                    y: ey,
                    radius: 78.0,
                    color: [1.0, 0.45, 0.08],
                    life: 0.30,
                });
                self.push_popup(ex, ey - 32.0, "OIL BLAST!", [1.0, 0.48, 0.10], 1.15);
            }
            self.add_shake(7.0);
        }
        self.fields.oil_explosions.clear();
    }

    #[inline]
    pub fn stasis_scale(&self, x: f32, y: f32) -> f32 {
        for sf in &self.stasis_fields {
            let dx = x - sf.x;
            let dy = y - sf.y;
            if dx * dx + dy * dy <= sf.radius * sf.radius {
                return match sf.tier {
                    1 => 0.25,
                    2 => 0.20,
                    3 => 0.1667,
                    _ => 0.125,
                };
            }
        }
        1.0
    }

    #[inline]
    pub fn levitator_owner(&self, x: f32, y: f32) -> Option<usize> {
        for lv in &self.levitators {
            let dx = x - lv.x;
            let dy = y - lv.y;
            if dx * dx + dy * dy <= lv.radius * lv.radius {
                return Some(lv.owner);
            }
        }
        None
    }

    #[inline]
    pub fn domain_at(&self, x: f32, y: f32) -> Option<(usize, u8, u8)> {
        for d in &self.domains {
            let dx = x - d.x;
            let dy = y - d.y;
            if dx * dx + dy * dy <= d.radius * d.radius {
                return Some((d.owner, d.team, d.elem));
            }
        }
        None
    }

    #[inline]
    pub fn has_arcane_domain_reveal(&self, observer_team: u8, x: f32, y: f32) -> bool {
        for d in &self.domains {
            if d.elem == 0 && d.team == observer_team {
                let dx = x - d.x;
                let dy = y - d.y;
                if dx * dx + dy * dy <= d.radius * d.radius {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    pub fn latest_enemy_mimic_spell(&self, mage_id: usize) -> Option<(&[crate::runes::Rune], f32)> {
        let my_team = self.mages.get(mage_id).map(|m| m.team).unwrap_or(0);
        let mut best_tick = 0u64;
        let mut best_idx = None;
        for (i, (tick, runes, _)) in self.last_cast_by_mage.iter().enumerate() {
            if i == mage_id || *tick == 0 || runes.len() < 2 {
                continue;
            }
            if let Some(om) = self.mages.get(i) {
                if self.mode.is_team_mode() && om.team == my_team {
                    continue;
                }
            }
            if *tick > best_tick {
                best_tick = *tick;
                best_idx = Some(i);
            }
        }
        best_idx.map(|i| (self.last_cast_by_mage[i].1.as_slice(), self.last_cast_by_mage[i].2))
    }

    #[inline]
    pub fn has_enemy_mimic_spell(&self, mage_id: usize) -> bool {
        self.latest_enemy_mimic_spell(mage_id).is_some()
    }

    #[inline]
    pub fn collect_magnet_points(&self, out: &mut [(f32, f32); 12]) -> usize {
        let mut n = 0usize;
        for mp in &self.magnets {
            if n < out.len() {
                out[n] = (mp.x, mp.y);
                n += 1;
            }
        }
        for m in &self.mages {
            if m.alive && m.statuses.magnetized_timer > 0.0 && n < out.len() {
                out[n] = (m.x, m.y);
                n += 1;
            }
        }
        n
    }

    pub fn remove_boulder_swap(&mut self, idx: usize) {
        let last = self.boulders.len().saturating_sub(1);
        for t in &mut self.tethers {
            if t.target_chunk_idx == Some(idx) {
                t.target_chunk_idx = None;
            } else if idx != last && t.target_chunk_idx == Some(last) {
                t.target_chunk_idx = Some(idx);
            }
        }
        for p in &mut self.projectiles {
            if p.stuck_chunk_idx == Some(idx) {
                p.stuck_chunk_idx = None;
            } else if idx != last && p.stuck_chunk_idx == Some(last) {
                p.stuck_chunk_idx = Some(idx);
            }
        }
        for d in &mut self.delayed {
            if d.attached_chunk_idx == Some(idx) {
                d.attached_chunk_idx = None;
            } else if idx != last && d.attached_chunk_idx == Some(last) {
                d.attached_chunk_idx = Some(idx);
            }
        }
        self.boulders.swap_remove(idx);
    }

    pub fn trigger_lightning_strike(
        &mut self,
        x: f32,
        y: f32,
        base_damage: f32,
        attacker_id: Option<usize>,
    ) -> usize {
        let mut mag_pts = [(0.0_f32, 0.0_f32); 12];
        let mag_n = self.collect_magnet_points(&mut mag_pts);
        let mut nodes = self.fields.conduct_lightning_with_magnets(
            x,
            y,
            &self.terrain,
            64,
            &mag_pts[..mag_n],
        );
        // Mark nearby tethers as lightning-conducting and push both wire endpoints into nodes!
        for ti in 0..self.tethers.len() {
            let (ax, ay) = self.tether_end_a(&self.tethers[ti]);
            let (bx, by) = self.tether_end_b(&self.tethers[ti]);
            let near_a = (ax - x).powi(2) + (ay - y).powi(2) <= 95.0 * 95.0;
            let near_b = (bx - x).powi(2) + (by - y).powi(2) <= 95.0 * 95.0;
            if near_a || near_b {
                self.tethers[ti].lightning_conduct = self.tethers[ti].lightning_conduct.max(0.75);
                self.fields.lightning_arcs.push(LightningArc {
                    x0: ax,
                    y0: ay,
                    x1: bx,
                    y1: by,
                    life: 0.28,
                    intensity: 1.0,
                });
                nodes.push((ax, ay));
                nodes.push((bx, by));
            }
        }
        let owner_i8 = attacker_id.map(|id| id as i8).unwrap_or(-1);
        self.fields.ignite_oil_at(x, y, owner_i8);
        for &(nx, ny) in &nodes {
            self.fields.ignite_oil_at(nx, ny, owner_i8);
        }
        self.process_oil_explosions();
        if let Some(att) = attacker_id {
            self.charge_tesla_coil_near(x, y, 75.0, att);
            self.try_spawn_storm_cloud(x, y, att);
            self.ignite_briar_near(x, y, 48.0, Some(att));
        }
        let mut hit_count = 0;
        let mut hits: Vec<(usize, f32)> = Vec::new();

        for m in &self.mages {
            if !m.alive {
                continue;
            }
            if Some(m.id) == attacker_id {
                continue;
            }
            let near = nodes.iter().any(|&(nx, ny)| {
                let dx = m.x - nx;
                let dy = m.y - ny;
                dx * dx + dy * dy <= 44.0 * 44.0
            });
            if near {
                let crit = if m.statuses.wet > 0.0 { 2.2 } else { 1.0 };
                hits.push((m.id, base_damage * crit));
            }
        }
        for (tid, mut dmg) in hits {
            // BarrierDome protects mages standing inside from conducted Water+Lightning discharges (v3.8.4)
            if let Some((mx, my)) = self.mages.get(tid).map(|m| (m.x, m.y)) {
                for z in &mut self.zones {
                    if z.is_barrier && z.barrier_hp > 0.0 && dmg > 0.0 {
                        let dx = mx - z.x;
                        let dy = my - z.y;
                        if dx * dx + dy * dy <= z.radius * z.radius {
                            let absorbed = z.barrier_hp.min(dmg);
                            z.barrier_hp -= absorbed;
                            dmg -= absorbed;
                            if z.barrier_hp <= 0.0 {
                                z.life = 0.0;
                            }
                        }
                    }
                }
            }
            if dmg > 0.0 {
                let shield_info = self
                    .mages
                    .get(tid)
                    .filter(|m| m.statuses.shield_hp > 0.0)
                    .map(|m| (m.x, m.y, m.shield_tier.max(1)));
                self.apply_damage(tid, attacker_id, dmg);
                if let Some((sx, sy, stier)) = shield_info {
                    if self.record_visual_events {
                        self.push_vfx(VisualEvent::ShieldRipple {
                            x: sx,
                            y: sy,
                            tier: stier,
                            color: [0.45, 0.90, 1.0],
                            life: 0.26,
                            max_life: 0.26,
                        });
                    }
                }
            }
            hit_count += 1;
        }
        hit_count
    }

    pub fn step(&mut self) {
        let default_inputs: Vec<MageInput> = self
            .mages
            .iter()
            .map(|m| MageInput {
                aim_target_x: m.aim_x,
                aim_target_y: m.aim_y,
                ..Default::default()
            })
            .collect();
        self.step_with_inputs(&default_inputs);
    }

    pub fn step_with_inputs(&mut self, inputs: &[MageInput]) {
        self.tick += 1;
        self.time += FIXED_DT;
        if self.record_visual_events && !self.visual_events.is_empty() {
            self.visual_events.retain_mut(|ev| ev.tick(FIXED_DT));
        }

        // Once-per-round central Arcane Crystal objective (spawns at 18s or Sudden Death)
        if !self.crystal_spawned && (self.time >= 18.0 || self.time >= SUDDEN_DEATH_START) {
            self.spawn_arcane_crystal();
        }
        if let Some(ref mut cr) = self.arcane_crystal {
            cr.pulse_phase += FIXED_DT * 3.2;
        }

        if self.time >= SUDDEN_DEATH_START {
            let elapsed = (self.time - SUDDEN_DEATH_START).max(0.0);
            self.void_level_y = (WORLD_H - elapsed * 14.0).max(WORLD_H * 0.45);
            match self.biome {
                Biome::ShatteredSkyIslands | Biome::FrozenGlacierCitadel => {
                    // Strong inward gale winds from both outer edges toward center islands!
                    if self.tick % 4 == 0 {
                        let strength = (520.0 + elapsed * 18.0).min(1100.0);
                        for y_step in 0..5 {
                            let wy = 320.0 + (y_step as f32) * 220.0;
                            self.fields.add_wind_impulse(140.0, wy, 360.0, strength, -35.0, 20.0);
                            self.fields.add_wind_impulse(WORLD_W - 140.0, wy, 360.0, -strength, -35.0, 20.0);
                        }
                    }
                }
                _ => {
                    // Rising physical Lava along the arena floor (strictly bounded by MAX_PARTICLES)
                    if self.tick % 3 == 0 && self.fields.particle_count() + 16 < MAX_PARTICLES {
                        let floor_y = self.terrain.playable_max_y();
                        let lava_y = (floor_y - 10.0 - elapsed * 5.5).max(WORLD_H * 0.48);
                        for _ in 0..4 {
                            let lx = self.rng.gen_range(56.0..(WORLD_W - 56.0));
                            let vy = self.rng.gen_range(-85.0..-30.0);
                            let vx = self.rng.gen_range(-35.0..35.0);
                            self.fields.spawn_particle(lx, lava_y, vx, vy, 6.5, ParticleKind::Lava, -1);
                        }
                    }
                }
            }
        }

        match self.weather {
            Weather::Rain if self.tick % 2 == 0 => {
                for _ in 0..3 {
                    let rx = self.rng.gen_range(40.0..(WORLD_W - 40.0));
                    self.fields
                        .spawn_particle(rx, 12.0, 25.0, 280.0, 5.5, ParticleKind::Water, -1);
                }
            }
            Weather::Ashfall if self.tick % 4 == 0 => {
                let rx = self.rng.gen_range(40.0..(WORLD_W - 40.0));
                self.fields
                    .spawn_particle(rx, 12.0, -20.0, 45.0, 7.0, ParticleKind::Ember, -1);
            }
            _ => {}
        }

        if self.tick % 2 == 0 {
            self.terrain.step_cellular();
        }
        if self.tick % 15 == 0 && self.terrain.structure_dirty {
            let chunks = self.terrain.collapse_unsupported();
            if !chunks.is_empty() {
                for ch in chunks {
                    let c_hp = (ch.material.base_hp() as f32 * 1.4 + ch.mass * 15.0).clamp(35.0, 160.0);
                    self.boulders.push(TerrainChunk {
                        x: ch.x,
                        y: ch.y,
                        vx: self.rng.gen_range(-45.0..45.0),
                        vy: 55.0,
                        half_w: ch.half_w,
                        half_h: ch.half_h,
                        radius: ch.radius,
                        mass: ch.mass,
                        material: ch.material,
                        angle: self.rng.gen_range(-0.25..0.25),
                        ang_vel: self.rng.gen_range(-4.0..4.0),
                        hp: c_hp,
                        max_hp: c_hp,
                        life: 9.0,
                        on_ground_time: 0.0,
                        owner: usize::MAX,
                        is_magma: false,
                        is_ice: ch.is_ice,
                        is_hurled: false,
                        portal_tp_cd: 0.0,
                    tier: 1,
                });
                    for k in 0..10 {
                        let ang = (k as f32) * std::f32::consts::TAU / 10.0;
                        self.fields.spawn_particle(
                            ch.x,
                            ch.y,
                            ang.cos() * 140.0,
                            ang.sin() * 90.0 - 40.0,
                            1.8,
                            if ch.is_ice { ParticleKind::IceShard } else { ParticleKind::Debris },
                            -1,
                        );
                    }
                    if self.record_visual_events {
                        self.clash_flashes.push(ClashFlash {
                            x: ch.x,
                            y: ch.y,
                            radius: ch.radius * 1.4,
                            color: [0.85, 0.80, 0.72],
                            life: 0.25,
                        });
                    }
                }
                if self.record_visual_events {
                    self.push_event("STRUCTURE COLLAPSED!".to_string(), [0.95, 0.78, 0.45]);
                    if let Some(first) = self.boulders.last() {
                        self.push_popup(first.x, first.y - 24.0, "COLLAPSE!", [1.0, 0.80, 0.35], 1.35);
                    }
                }
                if !self.boulders.is_empty() {
                    self.add_shake(13.0);
                }
            }
        }

        self.fields.step_fields(FIXED_DT, self.weather, self.time);

        // Zero-alloc stack array of active personal Shield domes + BarrierDome zones (early-outs when empty!)
        let mut domes = [ShieldDome { x: 0.0, y: 0.0, radius: 0.0 }; 12];
        let mut dome_mage_map = [usize::MAX; 12];
        let mut dome_count = 0usize;
        for m in &self.mages {
            if m.alive && m.statuses.shield_hp > 0.0 && dome_count < domes.len() {
                domes[dome_count] = ShieldDome {
                    x: m.x,
                    y: m.y,
                    radius: MAGE_RADIUS + 14.0,
                };
                dome_mage_map[dome_count] = m.id;
                dome_count += 1;
            }
        }
        for z in &self.zones {
            if z.is_barrier && z.barrier_hp > 0.0 && dome_count < domes.len() {
                domes[dome_count] = ShieldDome {
                    x: z.x,
                    y: z.y,
                    radius: z.radius,
                };
                dome_count += 1;
            }
        }
        let mut stasis_circles = [(0.0_f32, 0.0_f32, 0.0_f32); 8];
        let mut stasis_n = 0usize;
        for sf in &self.stasis_fields {
            if stasis_n < stasis_circles.len() {
                stasis_circles[stasis_n] = (sf.x, sf.y, sf.radius);
                stasis_n += 1;
            }
        }
        let mut lev_circles = [(0.0_f32, 0.0_f32, 0.0_f32); 8];
        let mut lev_n = 0usize;
        for lv in &self.levitators {
            if lev_n < lev_circles.len() {
                lev_circles[lev_n] = (lv.x, lv.y, lv.radius);
                lev_n += 1;
            }
        }
        let mut mag_pts = [(0.0_f32, 0.0_f32); 12];
        let mag_n = self.collect_magnet_points(&mut mag_pts);

        let mut dome_hits = [0u8; 12];
        self.fields.step_particles_with_effects(
            FIXED_DT,
            &mut self.terrain,
            &domes[..dome_count],
            &mut dome_hits[..dome_count],
            &stasis_circles[..stasis_n],
            &lev_circles[..lev_n],
            &mag_pts[..mag_n],
        );
        self.process_oil_explosions();
        let mut mage_dome_hits = [0u8; 4];
        for di in 0..dome_count {
            let mid = dome_mage_map[di];
            if mid < 4 {
                mage_dome_hits[mid] |= dome_hits[di];
            }
        }

        self.step_gravity_wells();
        self.step_boulders();
        self.step_mages(inputs, &mage_dome_hits);

        // Execute v3.5 single-hand 69-rune live weaving actions
        let max_len = self.max_live_buffer_len;
        for idx in 0..self.mages.len() {
            if let Some(inp) = inputs.get(idx) {
                if inp.hand_cast > 0 {
                    self.cast_spell(idx, (inp.hand_cast - 1) as usize);
                }
                if inp.rune_action != 0 {
                    self.apply_live_rune_action(idx, inp.rune_action, max_len);
                }
            }
        }

        self.step_hurled_particles();
        self.step_v35_entities();
        self.step_v37_entities();
        self.step_v4_world_and_runes(FIXED_DT);
        self.step_spells();
        self.enforce_mage_arena_bounds();
        if self.drill.is_some() {
            crate::sim::drills::tick_drill_state(self);
        }
        self.check_round_end();
    }

    fn step_gravity_wells(&mut self) {
        if self.gravity_wells.is_empty() {
            return;
        }
        let mut i = 0;
        while i < self.gravity_wells.len() {
            self.gravity_wells[i].life -= FIXED_DT;
            if self.gravity_wells[i].life <= 0.0 {
                let expired = self.gravity_wells.swap_remove(i);
                if expired.tier >= 4 {
                    // T4 Singularity Well: short implosion pull + burst on expire
                    let imp_r2 = (expired.radius * 0.95).powi(2);
                    let mut imp_hits = Vec::new();
                    for m in &mut self.mages {
                        if !m.alive || m.id == expired.owner {
                            continue;
                        }
                        let dx = expired.x - m.x;
                        let dy = expired.y - m.y;
                        let d2 = dx * dx + dy * dy;
                        if d2 < imp_r2 {
                            let d = d2.sqrt().max(1.0);
                            m.vx += (dx / d) * 260.0;
                            m.vy += (dy / d) * 220.0 - 90.0;
                            imp_hits.push(m.id);
                        }
                    }
                    for mid in imp_hits {
                        self.apply_damage(mid, Some(expired.owner), 14.0);
                    }
                    self.fields.spawn_burst(expired.x, expired.y, 16, ParticleKind::Spark, 140.0);
                }
                continue;
            }
            let gw = self.gravity_wells[i].clone();
            if gw.tier >= 3 {
                // T3+: pulls enemy projectiles toward well center
                let pr2 = gw.radius * gw.radius;
                for p in &mut self.projectiles {
                    if p.owner == gw.owner {
                        continue;
                    }
                    let dx = gw.x - p.x;
                    let dy = gw.y - p.y;
                    let d2 = dx * dx + dy * dy;
                    if d2 < pr2 {
                        let d = d2.sqrt().max(1.0);
                        let f = (gw.strength * 2600.0) / (d2 + 625.0);
                        p.vx += (dx / d) * f * FIXED_DT;
                        p.vy += (dy / d) * f * FIXED_DT;
                    }
                }
            }
            let eps = 625.0_f32;

            let r2 = gw.radius * gw.radius;
            for pi in 0..self.fields.px.len() {
                let dx = gw.x - self.fields.px[pi];
                let dy = gw.y - self.fields.py[pi];
                let d2 = dx * dx + dy * dy;
                if d2 < r2 {
                    let d = d2.sqrt().max(1.0);
                    let f = (gw.strength * 3400.0) / (d2 + eps);
                    self.fields.pvx[pi] += ((dx / d) * f - (dy / d) * f * 0.35) * FIXED_DT;
                    self.fields.pvy[pi] += ((dy / d) * f + (dx / d) * f * 0.35) * FIXED_DT;
                }
            }

            for b in &mut self.boulders {
                let dx = gw.x - b.x;
                let dy = gw.y - b.y;
                let d2 = dx * dx + dy * dy;
                if d2 < r2 {
                    let d = d2.sqrt().max(1.0);
                    let f = (gw.strength * 2200.0) / ((d2 + eps) * b.mass.max(0.5));
                    b.vx += ((dx / d) * f - (dy / d) * f * 0.3) * FIXED_DT;
                    b.vy += ((dy / d) * f + (dx / d) * f * 0.3) * FIXED_DT;
                }
            }

            let mut gw_core_hits = [(0usize, 0usize); 8];
            let mut gw_hits_n = 0usize;
            for m in &mut self.mages {
                if !m.alive || m.id == gw.owner {
                    continue;
                }
                let dx = gw.x - m.x;
                let dy = gw.y - m.y;
                let d2 = dx * dx + dy * dy;
                if d2 < r2 {
                    let d = d2.sqrt().max(1.0);
                    let f = (gw.strength * 3800.0) / (d2 + eps);
                    m.vx += (dx / d) * f * FIXED_DT;
                    m.vy += (dy / d) * f * FIXED_DT;
                    m.last_knockback_time = self.time;
                    m.last_hit_by = Some(gw.owner);
                    if d < 75.0 && gw_hits_n < 8 {
                        gw_core_hits[gw_hits_n] = (m.id, gw.owner);
                        gw_hits_n += 1;
                    }
                }
            }
            for &(tid, att) in &gw_core_hits[..gw_hits_n] {
                self.apply_damage(tid, Some(att), 14.0 * FIXED_DT);
            }
            i += 1;
        }
    }

    fn step_boulders(&mut self) {
        if self.boulders.is_empty() {
            return;
        }
        let mut debris = Vec::new();
        let mut spawned_shards: Vec<TerrainChunk> = Vec::new();
        let n_cur = self.boulders.len();

        for a in 0..n_cur {
            for b_idx in (a + 1)..n_cur {
                let dx = self.boulders[b_idx].x - self.boulders[a].x;
                let dy = self.boulders[b_idx].y - self.boulders[a].y;
                let min_d = (self.boulders[a].radius + self.boulders[b_idx].radius) * 0.85;
                let d2 = dx * dx + dy * dy;
                if d2 > 0.01 && d2 < min_d * min_d {
                    let d = d2.sqrt();
                    let nx = dx / d;
                    let ny = dy / d;
                    let overlap = (min_d - d) * 0.5;
                    self.boulders[a].x -= nx * overlap;
                    self.boulders[a].y -= ny * overlap;
                    self.boulders[b_idx].x += nx * overlap;
                    self.boulders[b_idx].y += ny * overlap;
                    let rvx = self.boulders[b_idx].vx - self.boulders[a].vx;
                    let rvy = self.boulders[b_idx].vy - self.boulders[a].vy;
                    let rel_n = rvx * nx + rvy * ny;
                    if rel_n < 0.0 {
                        let imp = -0.65 * rel_n;
                        self.boulders[a].vx -= nx * imp;
                        self.boulders[a].vy -= ny * imp;
                        self.boulders[b_idx].vx += nx * imp;
                        self.boulders[b_idx].vy += ny * imp;
                    }
                }
            }
        }

        let mut mag_pts = [(0.0_f32, 0.0_f32); 12];
        let mag_n = self.collect_magnet_points(&mut mag_pts);
        let has_lev = !self.levitators.is_empty();
        let has_stasis = !self.stasis_fields.is_empty();

        let mut i = 0;
        while i < self.boulders.len() {
            let mut b = self.boulders[i].clone();
            let b_dt = if has_stasis {
                FIXED_DT * self.stasis_scale(b.x, b.y)
            } else {
                FIXED_DT
            };
            b.life -= b_dt;
            if b.hp <= 0.0 || b.y > WORLD_H + 24.0 {
                self.remove_boulder_swap(i);
                continue;
            }
            let speed_now = (b.vx * b.vx + b.vy * b.vy).sqrt();
            let should_settle = (b.on_ground_time > 0.65 && speed_now < 38.0 && (self.boulders.len() >= MAX_CHUNKS || b.life <= 0.0))
                || (b.life <= 0.0 && b.on_ground_time > 0.35);
            if should_settle {
                if matches!(b.material, Material::Stone | Material::Soil | Material::Ice | Material::Wood | Material::CorrodedStone) {
                    self.terrain.fill_circle(b.x, b.y, b.radius * 0.78, b.material);
                }
                self.remove_boulder_swap(i);
                continue;
            }
            if b.life <= 0.0 {
                self.remove_boulder_swap(i);
                continue;
            }

            b.portal_tp_cd = (b.portal_tp_cd - FIXED_DT).max(0.0);
            let b_grav = if self.domain_at(b.x, b.y).map(|d| d.2) == Some(1) { 760.0 * 0.35 } else { 760.0 };
            let (wx, wy) = self.fields.sample_wind(b.x, b.y);
            b.vx += (wx * 0.12 / b.mass.max(0.5)) * b_dt;
            if has_lev {
                if let Some(lev_owner) = self.levitator_owner(b.x, b.y) {
                    b.vy += (-620.0 + wy * 0.12 / b.mass.max(0.5)) * b_dt;
                    b.on_ground_time = 0.0;
                    b.owner = lev_owner;
                    b.is_hurled = true;
                } else {
                    b.vy += (b_grav + wy * 0.12 / b.mass.max(0.5)) * b_dt;
                }
            } else {
                b.vy += (b_grav + wy * 0.12 / b.mass.max(0.5)) * b_dt;
            }
            if mag_n > 0 && b.material == Material::Metal {
                for &(mx, my) in &mag_pts[..mag_n] {
                    let mdx = mx - b.x;
                    let mdy = my - b.y;
                    let md2 = mdx * mdx + mdy * mdy;
                    if md2 > 16.0 && md2 <= 260.0 * 260.0 {
                        let md = md2.sqrt();
                        b.vx += (mdx / md) * 1450.0 * b_dt;
                        b.vy += (mdy / md) * 1450.0 * b_dt;
                        b.on_ground_time = 0.0;
                    }
                }
            }
            let nx = b.x + b.vx * b_dt;
            let ny = b.y + b.vy * b_dt;
            b.angle += b.ang_vel * b_dt;

            if b.material == Material::Wood {
                let (fx, fy) = ElementalFields::field_coords(b.x, b.y);
                let fidx = fy * FIELD_W + fx;
                if self.fields.fire_density[fidx] > 0 || self.fields.blue_fire_density[fidx] > 0 || self.fields.lava_density[fidx] > 0 {
                    b.hp -= 18.0 * FIXED_DT;
                    if self.tick % 4 == 0 {
                        self.fields.spawn_particle(b.x, b.y - 6.0, b.vx * 0.2, -90.0, 1.4, ParticleKind::Fire, b.owner as i8);
                    }
                }
            }

            let probe_y = ny + b.radius * 0.72;
            let hit_mat = self.terrain.get_world(nx, probe_y);
            if hit_mat.is_solid() {
                let speed = (b.vx * b.vx + b.vy * b.vy).sqrt();
                let crushes_weaker = matches!(b.material, Material::Stone | Material::Metal)
                    && matches!(hit_mat, Material::Wood | Material::Ice)
                    && speed > 170.0;
                if crushes_weaker {
                    self.terrain.carve_crater(nx, probe_y, b.radius * 1.15, 65, &mut debris);
                    b.vy *= 0.78;
                    b.vx *= 0.85;
                    b.x = nx;
                    b.y = ny;
                } else {
                    if speed > 320.0 {
                        self.terrain.carve_crater(nx, ny, b.radius * 1.35, 48, &mut debris);
                        if b.is_magma {
                            for k in 0..32 {
                                let ang = (k as f32) * std::f32::consts::TAU / 32.0;
                                let spd = 135.0 + (k % 3) as f32 * 45.0;
                                self.fields.spawn_particle(
                                    nx, ny, ang.cos() * spd, ang.sin() * spd * 0.85 - 95.0,
                                    10.0, ParticleKind::Lava, b.owner as i8,
                                );
                            }
                        } else if b.material == Material::Ice || b.is_ice {
                            for k in 0..14 {
                                let ang = (k as f32) * std::f32::consts::TAU / 14.0;
                                self.fields.spawn_particle(
                                    nx, ny, ang.cos() * 290.0, ang.sin() * 240.0 - 80.0,
                                    2.4, ParticleKind::IceShard, b.owner as i8,
                                );
                            }
                            b.hp = 0.0;
                        } else if b.material == Material::Metal {
                            for k in 0..10 {
                                let ang = (k as f32) * std::f32::consts::TAU / 10.0;
                                self.fields.spawn_particle(
                                    nx, ny, ang.cos() * 240.0, ang.sin() * 220.0 - 60.0,
                                    0.45, ParticleKind::Spark, b.owner as i8,
                                );
                            }
                        } else if b.material == Material::Wood {
                            for k in 0..8 {
                                let ang = (k as f32) * std::f32::consts::TAU / 8.0;
                                self.fields.spawn_particle(
                                    nx, ny, ang.cos() * 180.0, ang.sin() * 160.0 - 60.0,
                                    1.8, ParticleKind::Debris, b.owner as i8,
                                );
                            }
                            b.hp -= speed * 0.16;
                        } else if b.half_w > 13.0 && self.boulders.len() + spawned_shards.len() + 2 <= MAX_CHUNKS {
                            let sub_hw = (b.half_w * 0.62).max(8.0);
                            let sub_hh = (b.half_h * 0.68).max(6.0);
                            let sub_r = ((sub_hw * sub_hw + sub_hh * sub_hh).sqrt() * 0.78).max(9.0);
                            for side in [-1.0_f32, 1.0_f32] {
                                spawned_shards.push(TerrainChunk {
                                    x: nx + side * sub_hw * 0.8,
                                    y: ny - 6.0,
                                    vx: b.vx * 0.45 + side * 145.0,
                                    vy: -b.vy.abs() * 0.35 - 70.0,
                                    half_w: sub_hw,
                                    half_h: sub_hh,
                                    radius: sub_r,
                                    mass: (b.mass * 0.52).max(0.8),
                                    material: b.material,
                                    angle: b.angle + side * 0.4,
                                    ang_vel: side * 5.0,
                                    hp: b.max_hp * 0.48,
                                    max_hp: b.max_hp * 0.48,
                                    life: 6.5,
                                    on_ground_time: 0.0,
                                    owner: b.owner,
                                    is_magma: b.is_magma,
                                    is_ice: b.is_ice,
                                    is_hurled: false,
                                    portal_tp_cd: 0.0,
                    tier: 1,
                });
                            }
                            b.hp = 0.0;
                        }
                        b.hp -= speed * 0.09;
                    }
                    b.vy = -b.vy * 0.30;
                    b.vx *= 0.72;
                    b.ang_vel = b.vx / b.radius.max(4.0);
                    b.on_ground_time += FIXED_DT;
                    b.is_hurled = false;
                }
            } else {
                b.x = nx;
                b.y = ny;
                b.on_ground_time = 0.0;
            }
            // Invisible arena side walls & ceiling for TerrainChunks
            let b_min_x = BORDER_MARGIN.max(b.radius);
            let b_max_x = WORLD_W - b_min_x;
            let b_min_y = BORDER_MARGIN.max(b.radius);
            if b.x <= b_min_x {
                b.x = b_min_x;
                if b.vx < 0.0 {
                    b.vx = -b.vx * 0.35;
                }
            } else if b.x >= b_max_x {
                b.x = b_max_x;
                if b.vx > 0.0 {
                    b.vx = -b.vx * 0.35;
                }
            }
            if b.y <= b_min_y {
                b.y = b_min_y;
                b.vy = b.vy.max(0.0);
            }

            // BarrierDome physical deflection for TerrainChunk
            let spd2 = b.vx * b.vx + b.vy * b.vy;
            let mut bounced_by_barrier = false;
            if spd2 > 2500.0 {
                for z in &mut self.zones {
                    if !z.is_barrier || z.barrier_hp <= 0.0 || z.owner == b.owner {
                        continue;
                    }
                    let dx = b.x - z.x;
                    let dy = b.y - z.y;
                    let rad = z.radius + b.radius;
                    let d2 = dx * dx + dy * dy;
                    if d2 < rad * rad {
                        let speed = spd2.sqrt();
                        let (nx_b, ny_b) = if d2 > 1e-4 {
                            let d = d2.sqrt();
                            (dx / d, dy / d)
                        } else {
                            (-b.vx.signum(), -0.5)
                        };
                        b.x = (z.x + nx_b * (rad + 2.0)).clamp(b.radius, WORLD_W - b.radius);
                        b.y = (z.y + ny_b * (rad + 2.0)).clamp(b.radius, WORLD_H - b.radius);
                        let vn = b.vx * nx_b + b.vy * ny_b;
                        if vn < 0.0 {
                            b.vx = (b.vx - 1.85 * vn * nx_b) * 0.58;
                            b.vy = (b.vy - 1.85 * vn * ny_b) * 0.58;
                        } else {
                            b.vx = nx_b * 160.0;
                            b.vy = ny_b * 160.0 - 50.0;
                        }
                        let k_dmg = (speed * 0.09 * b.mass).clamp(12.0, 58.0);
                        z.barrier_hp = (z.barrier_hp - k_dmg).max(0.0);
                        b.hp -= 35.0;
                        b.is_hurled = false;
                        bounced_by_barrier = true;
                        break;
                    }
                }
            }
            if bounced_by_barrier {
                for k in 0..6 {
                    let a = (k as f32) * std::f32::consts::TAU / 6.0;
                    self.fields.spawn_particle(
                        b.x,
                        b.y,
                        a.cos() * 190.0,
                        a.sin() * 190.0 - 40.0,
                        0.40,
                        ParticleKind::Spark,
                        -1,
                    );
                }
                if self.record_visual_events {
                    self.clash_flashes.push(ClashFlash {
                        x: b.x,
                        y: b.y,
                        radius: 28.0,
                        color: [0.42, 0.90, 1.0],
                        life: 0.22,
                    });
                }
            }

            if !bounced_by_barrier && spd2 > 11025.0 {
                if let Some(ref cr) = self.arcane_crystal {
                    if cr.active {
                        let cdx = cr.x - b.x;
                        let cdy = cr.y - b.y;
                        let crr = cr.radius + b.radius;
                        if cdx * cdx + cdy * cdy <= crr * crr {
                            let speed = spd2.sqrt();
                            let cdmg = (speed * 0.06 * b.mass).clamp(12.0, 36.0);
                            let att = (b.owner < self.mages.len()).then_some(b.owner);
                            self.damage_arcane_crystal(att, cdmg);
                            b.hp = 0.0;
                        }
                    }
                }
            }
            // v3.8.2: Active Reflect reflects flying enemy TerrainChunks back toward aim & switches owner!
            let mut reflected_by_mage = false;
            if !bounced_by_barrier && spd2 > 6400.0 {
                let speed = spd2.sqrt();
                for m in &self.mages {
                    if !m.alive || m.id == b.owner || m.statuses.reflect_timer <= 0.0 {
                        continue;
                    }
                    let dx = b.x - m.x;
                    let dy = b.y - m.y;
                    let rad = MAGE_RADIUS + 28.0 + b.radius;
                    if dx * dx + dy * dy < rad * rad {
                        let ax = m.aim_angle.cos();
                        let ay = m.aim_angle.sin();
                        let refl_spd = speed.max(540.0) * 1.18;
                        b.owner = m.id;
                        b.is_hurled = true;
                        b.on_ground_time = 0.0;
                        b.vx = ax * refl_spd;
                        b.vy = ay * refl_spd - 75.0;
                        b.x = (m.x + ax * (rad + 4.0)).clamp(b.radius, WORLD_W - b.radius);
                        b.y = (m.y + ay * (rad + 4.0)).clamp(b.radius, WORLD_H - b.radius);
                        reflected_by_mage = true;
                        break;
                    }
                }
            }
            if reflected_by_mage {
                for k in 0..8 {
                    let a = (k as f32) * std::f32::consts::TAU / 8.0;
                    self.fields.spawn_particle(
                        b.x, b.y, a.cos() * 220.0, a.sin() * 220.0 - 40.0,
                        0.42, ParticleKind::Spark, b.owner as i8,
                    );
                }
                self.push_popup(b.x, b.y - 26.0, "REFLECT!", [0.55, 0.92, 1.0], 1.12);
            }

            let mut hit_mage = None;
            if !bounced_by_barrier && !reflected_by_mage && spd2 > 11025.0 {
                let speed = spd2.sqrt();
                for m in &self.mages {
                    if !m.alive || m.id == b.owner || m.statuses.spirit_walk_timer > 0.0 {
                        continue;
                    }
                    let dx = m.x - b.x;
                    let dy = m.y - b.y;
                    let shield_extra = if m.statuses.shield_hp > 0.0 { 14.0 } else { 0.0 };
                    let rad = MAGE_RADIUS + shield_extra + b.radius;
                    if dx * dx + dy * dy < rad * rad {
                        hit_mage = Some((m.id, speed, m.statuses.shield_hp > 0.0));
                        break;
                    }
                }
            }
            if let Some((tid, speed, was_shielded)) = hit_mage {
                let mult = if b.is_hurled { 1.25 } else { 1.0 };
                let dmg = (speed * 0.09 * b.mass * mult).clamp(12.0, 62.0);
                let att = (b.owner < self.mages.len()).then_some(b.owner);
                let dealt = self.apply_damage(tid, att, dmg);
                if b.is_hurled && dealt > 0.0 {
                    if let Some(a_id) = att {
                        self.mages[a_id].manip_hits += 1;
                    }
                }
                if was_shielded {
                    // Physical Shield dome bounces the TerrainChunk elastically back with sparks!
                    if let Some(m) = self.mages.get_mut(tid) {
                        let dx = b.x - m.x;
                        let dy = b.y - m.y;
                        let d2 = dx * dx + dy * dy;
                        let (nx_b, ny_b) = if d2 > 1e-4 {
                            let d = d2.sqrt();
                            (dx / d, dy / d)
                        } else {
                            (-b.vx.signum(), -0.5)
                        };
                        let push_r = MAGE_RADIUS + 14.0 + b.radius + 2.0;
                        b.x = (m.x + nx_b * push_r).clamp(b.radius, WORLD_W - b.radius);
                        b.y = (m.y + ny_b * push_r).clamp(b.radius, WORLD_H - b.radius);
                        let vn = b.vx * nx_b + b.vy * ny_b;
                        if vn < 0.0 {
                            b.vx = (b.vx - 1.85 * vn * nx_b) * 0.60;
                            b.vy = (b.vy - 1.85 * vn * ny_b) * 0.60;
                        } else {
                            b.vx = nx_b * 180.0;
                            b.vy = ny_b * 180.0 - 60.0;
                        }
                        let kb_m = m.shield_fluid_kb_mult();
                        m.vx += -nx_b * 65.0 * kb_m;
                        m.vy += (-ny_b * 40.0 - 35.0) * kb_m;
                        m.last_knockback_time = self.time;
                        let (rx, ry, rtier) = (m.x, m.y, m.shield_tier.max(1));
                        if self.record_visual_events {
                            self.push_vfx(VisualEvent::ShieldRipple {
                                x: rx,
                                y: ry,
                                tier: rtier,
                                color: [0.55, 0.90, 1.0],
                                life: 0.24,
                                max_life: 0.24,
                            });
                        }
                    }
                    for k in 0..7 {
                        let a = (k as f32) * std::f32::consts::TAU / 7.0;
                        self.fields.spawn_particle(
                            b.x,
                            b.y,
                            a.cos() * 210.0,
                            a.sin() * 210.0 - 45.0,
                            0.42,
                            ParticleKind::Spark,
                            -1,
                        );
                    }
                } else if let Some(m) = self.mages.get_mut(tid) {
                    m.vx += b.vx * 0.65;
                    m.vy += b.vy * 0.42 - 125.0;
                    m.last_knockback_time = self.time;
                    if m.statuses.shield_hp <= 0.0 {
                        if b.material == Material::Ice || b.is_ice {
                            m.statuses.frozen = m.statuses.frozen.max(0.8);
                        } else if b.is_magma {
                            m.statuses.burning = m.statuses.burning.max(3.5);
                        }
                    }
                    // Transfer momentum and separate chunk so one impact deals 1 honest hit (not 5x62 HP multi-tick phasing!)
                    let sep_dx = b.x - m.x;
                    let sep_dy = b.y - m.y;
                    let sep_d = (sep_dx * sep_dx + sep_dy * sep_dy).sqrt().max(1.0);
                    let push_r = MAGE_RADIUS + b.radius + 3.0;
                    b.x = (m.x + (sep_dx / sep_d) * push_r).clamp(b.radius, WORLD_W - b.radius);
                    b.y = (m.y + (sep_dy / sep_d) * push_r).clamp(b.radius, WORLD_H - b.radius);
                    b.vx *= -0.22;
                    b.vy = (b.vy * -0.22).min(-35.0);
                }
                b.hp -= 35.0;
                b.is_hurled = false;
            }

            self.boulders[i] = b;
            i += 1;
        }
        for sh in spawned_shards {
            if self.boulders.len() < MAX_CHUNKS {
                self.boulders.push(sh);
            }
        }
    }

    fn step_mages(&mut self, inputs: &[MageInput], mage_dome_hits: &[u8; 4]) {
        let mut dot_damage: Vec<(usize, Option<usize>, f32)> = Vec::new();
        let mut wall_slams: Vec<(usize, Option<usize>, f32, f32, f32)> = Vec::new();
        let mut void_kos: Vec<(usize, String, f32, Option<usize>)> = Vec::new();
        let now = self.time;
        let max_cursor_y = self.terrain.playable_max_y();
        for idx in 0..self.mages.len() {
            if !self.mages[idx].alive {
                continue;
            }
            let inp = inputs.get(idx).copied().unwrap_or_default();
            let (wx, wy) = self.fields.sample_wind(self.mages[idx].x, self.mages[idx].y);
            let local_temp = self.fields.sample_temp(self.mages[idx].x, self.mages[idx].y);
            let (fx, fy) = ElementalFields::field_coords(self.mages[idx].x, self.mages[idx].y);
            let fidx = fy * FIELD_W + fx;
            let water_d = self.fields.water_density[fidx];
            let acid_d = self.fields.acid_density[fidx];
            let lava_d = self.fields.lava_density[fidx];
            let oil_d = self.fields.oil_density[fidx];
            let fire_d = self.fields.fire_density[fidx];
            let bfire_d = self.fields.blue_fire_density[fidx];
            let wet_here = water_d > 0;

            let dome_hit = if idx < 4 { mage_dome_hits[idx] } else { 0 };
            let m_stasis = self.stasis_scale(self.mages[idx].x, self.mages[idx].y);
            let lev_att = self.levitator_owner(self.mages[idx].x, self.mages[idx].y);
            let dom_info = self.domain_at(self.mages[idx].x, self.mages[idx].y);
            let m_dt = FIXED_DT * m_stasis;
            let m = &mut self.mages[idx];
            m.record_rewind_sample();
            let hasted = m.statuses.chrono_haste_timer > 0.0;
            let cd_dt = if hasted { FIXED_DT * 2.0 } else { FIXED_DT };
            m.statuses.tick(FIXED_DT);
            if m.statuses.shield_hp <= 0.0 {
                m.shield_tier = 0;
            }
            m.heal_cd = (m.heal_cd - cd_dt).max(0.0);
            m.pop_cd = (m.pop_cd - cd_dt).max(0.0);
            if m.burst_window_timer > 0.0 {
                m.burst_window_timer = (m.burst_window_timer - FIXED_DT).max(0.0);
                if m.burst_window_timer <= 0.0 {
                    m.burst_window_dmg = 0.0;
                    m.burst_cast_seq = 0;
                    m.burst_attacker = None;
                }
            }
            for cd in &mut m.cooldowns {
                *cd = (*cd - cd_dt).max(0.0);
            }
            for rcd in &mut m.rune_cooldowns {
                if *rcd > 0.0 {
                    *rcd = (*rcd - cd_dt).max(0.0);
                }
            }
            let had_runes = !m.rune_buf.runes.is_empty();
            m.rune_buf.tick(cd_dt);
            if had_runes && m.rune_buf.runes.is_empty() {
                m.max_buf_len_since_cast = 0;
                m.pops_since_cast = 0;
            }
            if hasted && m.rune_buf.channel_cd > 0 {
                m.rune_buf.channel_cd = m.rune_buf.channel_cd.saturating_sub(1);
            }
            m.style_counters.total_ticks += 1;
            if !m.grounded {
                m.style_counters.airborne_ticks += 1;
            }
            m.hand_glow = (m.hand_glow - FIXED_DT * 2.5).max(0.0);

            m.steer_cursor_toward_clamped(inp.aim_target_x, inp.aim_target_y, FIXED_DT, max_cursor_y);

            let is_spirit = m.statuses.spirit_walk_timer > 0.0;
            if is_spirit {
                // Astral body ignores fluids, fire, acid, and lava
            } else if m.statuses.shield_hp > 0.0 {
                // Physical Shield blocks Wet/Burning/Frozen/Corroded/Oiled and absorbs environmental hazards first:
                // 0.0x for Water/Oil, 0.6x for Fire/BlueFire/Lava, 1.4x for Acid (shield counter), with Shield-Gating on break.
                let prev_sh = m.statuses.shield_hp;
                if acid_d > 0 || (dome_hit & DOME_HIT_ACID) != 0 {
                    m.statuses.shield_hp = (m.statuses.shield_hp - (18.0 * 1.4) * FIXED_DT).max(0.0);
                }
                if lava_d > 0 || (dome_hit & DOME_HIT_LAVA) != 0 {
                    m.statuses.shield_hp = (m.statuses.shield_hp - (32.0 * 0.6) * FIXED_DT).max(0.0);
                }
                if bfire_d > 0 || (dome_hit & DOME_HIT_BFIRE) != 0 {
                    m.statuses.shield_hp = (m.statuses.shield_hp - (34.0 * 0.6) * FIXED_DT).max(0.0);
                } else if fire_d > 0 || (dome_hit & DOME_HIT_FIRE) != 0 {
                    m.statuses.shield_hp = (m.statuses.shield_hp - (16.0 * 0.6) * FIXED_DT).max(0.0);
                }
                if m.statuses.shield_hp <= 0.0 {
                    m.statuses.shield_hp = 0.0;
                    m.statuses.shield_timer = 0.0;
                    m.shield_tier = 0;
                    if prev_sh >= 15.0 {
                        m.statuses.shield_break_iframe = m.statuses.shield_break_iframe.max(0.20);
                    }
                }
            } else {
                if wet_here && m.statuses.cleanse_immunity <= 0.0 {
                    m.statuses.wet = m.statuses.wet.max(3.5);
                    m.statuses.burning = 0.0;
                }
                if oil_d > 0 && m.statuses.cleanse_immunity <= 0.0 {
                    m.statuses.oiled = m.statuses.oiled.max(0.75);
                }
                if acid_d > 0 {
                    dot_damage.push((idx, m.last_hit_by, 18.0 * FIXED_DT));
                    if m.statuses.cleanse_immunity <= 0.0 {
                        m.statuses.corroded = m.statuses.corroded.max(3.5);
                    }
                }
                if lava_d > 0 {
                    dot_damage.push((idx, m.last_hit_by, 32.0 * FIXED_DT));
                    m.vy -= 140.0 * FIXED_DT;
                    if m.statuses.cleanse_immunity <= 0.0 {
                        m.statuses.burning = m.statuses.burning.max(3.5);
                    }
                }
                if bfire_d > 0 {
                    dot_damage.push((idx, m.last_hit_by, 34.0 * FIXED_DT));
                    m.vy -= 180.0 * FIXED_DT;
                    if m.statuses.cleanse_immunity <= 0.0 {
                        m.statuses.burning = m.statuses.burning.max(3.5);
                    }
                } else if fire_d > 0 {
                    dot_damage.push((idx, m.last_hit_by, 16.0 * FIXED_DT));
                    if m.statuses.cleanse_immunity <= 0.0 {
                        m.statuses.burning = m.statuses.burning.max(3.0);
                    }
                } else if local_temp > 260.0 && m.statuses.cleanse_immunity <= 0.0 {
                    m.statuses.burning = m.statuses.burning.max(2.0);
                }
            }
            if m.statuses.burning > 0.0 {
                if m.statuses.oiled > 0.0 {
                    m.statuses.burning = m.statuses.burning.max(4.0);
                }
                dot_damage.push((idx, m.last_hit_by, 14.0 * FIXED_DT));
            }
            if m.y > self.void_level_y {
                dot_damage.push((idx, None, 60.0 * FIXED_DT));
            }

            let mut speed_mult = if m.statuses.frozen > 0.0 {
                0.0
            } else if m.statuses.chilled > 0.0 {
                0.6
            } else {
                1.0
            };
            if water_d >= 3 {
                speed_mult *= 0.82;
            }
            let in_oil = (m.statuses.shield_hp <= 0.0 && oil_d > 0) || m.statuses.oiled > 0.0;
            if in_oil {
                speed_mult *= 0.48;
            }
            if hasted {
                let ch_mult = match m.statuses.chrono_haste_tier {
                    4.. => 1.85,
                    3 => 1.75,
                    2 => 1.65,
                    _ => 1.55,
                };
                speed_mult *= ch_mult;
            }
            if m.statuses.sacrifice_haste > 0.0 {
                speed_mult *= 1.25;
            }
            if m.statuses.rooted > 0.0 {
                speed_mult *= 0.32;
                let rb = if m.statuses.rooted_by >= 0 { Some(m.statuses.rooted_by as usize) } else { None };
                dot_damage.push((idx, rb, 4.5 * FIXED_DT));
            }
            speed_mult *= m_stasis;
            let in_ice_dom = dom_info.map(|d| d.2 == 2).unwrap_or(false);
            let in_wind_dom = dom_info.map(|d| d.2 == 1).unwrap_or(false);
            let accel = if m.grounded {
                if m.on_ice || in_ice_dom { 700.0 } else { 2200.0 }
            } else {
                1150.0
            };
            let max_run = 320.0 * speed_mult;
            if inp.move_dir != 0 && speed_mult > 0.0 {
                let target_vx = (inp.move_dir as f32) * max_run;
                let dv = (target_vx - m.vx).clamp(-accel * m_dt, accel * m_dt);
                m.vx += dv;
            } else if m.grounded {
                let fric = if in_ice_dom {
                    0.988
                } else if m.on_ice {
                    0.985
                } else {
                    0.80
                };
                m.vx *= fric;
            } else {
                m.vx *= 0.992;
            }

            if inp.jump && m.jumps_left > 0 && m.statuses.frozen <= 0.0 {
                let jump_mult = (if in_oil { 0.60 } else { 1.0 })
                    * (if m_stasis < 1.0 { 0.50 } else { 1.0 })
                    * (if m.statuses.rooted > 0.0 { 0.42 } else { 1.0 });
                m.vy = -490.0 * jump_mult;
                m.grounded = false;
                m.jumps_left -= 1;
            }

            let wind_k = if m.grounded { 0.25 } else { 0.85 };
            m.vx += wx * wind_k * m_dt;
            if let Some(la) = lev_att {
                if la != m.id {
                    m.vy += (-560.0 + wy * wind_k) * m_dt;
                    m.grounded = false;
                    m.last_hit_by = Some(la);
                    m.last_knockback_time = now;
                    m.last_enemy_hit_time = now;
                    m.last_enemy_hit_by = la as i32;
                } else {
                    m.vy += (880.0 + wy * wind_k) * m_dt;
                }
            } else {
                let g_base = if in_wind_dom { 880.0 * 0.35 } else { 880.0 };
                m.vy += (g_base + wy * wind_k) * m_dt;
            }

            if inp.move_dir != 0 && (m.x - m.last_x).abs() < 0.8 {
                m.stuck_timer += FIXED_DT;
            } else {
                m.stuck_timer = (m.stuck_timer - FIXED_DT * 2.0).max(0.0);
            }
            m.last_x = m.x;
            let knocked_recently = (now - m.last_knockback_time) <= 2.2;
            let slam_mult = if in_ice_dom { 1.6 } else { 1.0 };
            let raw_nx = m.x + m.vx * m_dt;
            if raw_nx <= BORDER_MARGIN {
                m.x = BORDER_MARGIN;
                if m.vx < 0.0 {
                    m.vx = (-m.vx * 0.35).min(380.0);
                }
            } else if raw_nx >= WORLD_W - BORDER_MARGIN {
                m.x = WORLD_W - BORDER_MARGIN;
                if m.vx > 0.0 {
                    m.vx = (-m.vx * 0.35).max(-380.0);
                }
            } else {
                let probe_x = raw_nx + m.vx.signum() * MAGE_RADIUS;
                let blocked_x = if probe_x <= 0.0 || probe_x >= WORLD_W {
                    false
                } else if is_spirit {
                    self.terrain.material_at_world(probe_x, m.y) == Material::Bedrock
                } else {
                    self.terrain.is_solid_world(probe_x, m.y)
                };
                if !blocked_x {
                    m.x = raw_nx;
                } else {
                    let impact = m.vx.abs();
                    if !is_spirit && impact > 460.0 && (knocked_recently || impact > 560.0) {
                        let slam_dmg = ((impact - 460.0) * 0.065 * slam_mult).clamp(8.0, 56.0);
                        wall_slams.push((idx, m.last_hit_by, slam_dmg, m.x + m.vx.signum() * MAGE_RADIUS, m.y));
                        m.last_knockback_time = -10.0;
                    }
                    m.vx *= -0.18;
                }
            }

            let raw_ny = m.y + m.vy * m_dt;
            if raw_ny <= BORDER_MARGIN {
                m.y = BORDER_MARGIN;
                m.vy = m.vy.max(0.0);
                m.grounded = false;
                m.on_ice = false;
            } else {
                let blocked_down = if is_spirit {
                    self.terrain.material_at_world(m.x, raw_ny + MAGE_RADIUS) == Material::Bedrock
                } else {
                    self.terrain.is_solid_world(m.x, raw_ny + MAGE_RADIUS)
                };
                let blocked_up = if raw_ny - MAGE_RADIUS <= 0.0 {
                    false
                } else if is_spirit {
                    self.terrain.material_at_world(m.x, raw_ny - MAGE_RADIUS) == Material::Bedrock
                } else {
                    self.terrain.is_solid_world(m.x, raw_ny - MAGE_RADIUS)
                };
                if m.vy >= 0.0 && blocked_down {
                    let impact = m.vy.abs();
                    if !is_spirit && impact > 460.0 && knocked_recently {
                        let slam_dmg = ((impact - 460.0) * 0.065 * slam_mult).clamp(8.0, 56.0);
                        wall_slams.push((idx, m.last_hit_by, slam_dmg, m.x, raw_ny + MAGE_RADIUS));
                        m.last_knockback_time = -10.0;
                    }
                    let mat = self.terrain.material_at_world(m.x, raw_ny + MAGE_RADIUS);
                    let gy = ((raw_ny + MAGE_RADIUS) / CELL_SIZE).floor();
                    m.y = (gy * CELL_SIZE - MAGE_RADIUS - 0.1).max(BORDER_MARGIN);
                    m.vy = 0.0;
                    m.grounded = true;
                    m.on_ice = mat == Material::Ice;
                    m.jumps_left = 2;
                } else if m.vy < 0.0 && blocked_up {
                    let impact = m.vy.abs();
                    if !is_spirit && impact > 460.0 && knocked_recently {
                        let slam_dmg = ((impact - 460.0) * 0.065 * slam_mult).clamp(8.0, 56.0);
                        wall_slams.push((idx, m.last_hit_by, slam_dmg, m.x, raw_ny - MAGE_RADIUS));
                        m.last_knockback_time = -10.0;
                    }
                    m.vy = 0.0;
                    m.grounded = false;
                } else {
                    m.y = raw_ny.clamp(BORDER_MARGIN, WORLD_H + 80.0);
                    m.grounded = false;
                    m.on_ice = false;
                }
            }

            if m.y > WORLD_H + 24.0 {
                let rem_hp = m.hp;
                m.void_ko_remaining_hp = rem_hp;
                let ringout = (now - m.last_enemy_hit_time) <= 2.5 && m.last_enemy_hit_by >= 0;
                m.void_self_suicide = !ringout;
                let killer_opt = if ringout { Some(m.last_enemy_hit_by as usize) } else { None };
                m.hp = 0.0;
                m.alive = false;
                void_kos.push((m.id, m.name.clone(), m.x, killer_opt));
                continue;
            }

            let in_leyline = self.zones.iter().any(|z| {
                z.is_leyline && {
                    let dx = m.x - z.x;
                    let dy = m.y - z.y;
                    let r = z.radius + MAGE_RADIUS;
                    dx * dx + dy * dy <= r * r
                }
            });
            m.statuses.leyline_max_bonus = if in_leyline { 55.0 } else { 0.0 };

            let mut regen = if m.grounded {
                MANA_REGEN_GROUND
            } else {
                MANA_REGEN_AIR
            };
            if m.statuses.overcharge_timer > 0.0 {
                let oc_bonus = if m.statuses.overcharge_max_bonus >= 55.0 {
                    30.0
                } else if m.statuses.overcharge_max_bonus >= 38.0 {
                    26.0
                } else {
                    22.0
                };
                regen += oc_bonus;
            }
            if in_leyline {
                regen += 26.0;
            }
            if m.statuses.chrono_haste_timer > 0.0 && m.statuses.chrono_haste_tier >= 3 {
                regen *= 1.25;
            }
            if let Some((_, d_team, 0)) = dom_info {
                if d_team == m.team {
                    regen *= 1.18;
                }
            }
            if m.statuses.mana_regen_slow > 0.0 {
                regen *= 0.50;
            }
            if self.null_fields.iter().any(|nf| {
                nf.tier >= 3
                    && nf.owner != m.id
                    && !(self.mode.is_team_mode() && (nf.owner as u8 % 2) == m.team)
                    && (m.x - nf.x).powi(2) + (m.y - nf.y).powi(2) <= nf.radius * nf.radius
            }) {
                regen *= 0.30;
            }
            regen *= m.mana_regen_mult;
            m.mana = (m.mana + regen * FIXED_DT).min(m.max_mana());
            m.step_cape(wx, wy, FIXED_DT);
        }

        // Soft elastic Mage-vs-Mage body separation (prevents mages overlapping in the same pixel)
        let min_dist = 2.0 * MAGE_RADIUS;
        let min_dist2 = min_dist * min_dist;
        let n_mages = self.mages.len();
        for i in 0..n_mages {
            if !self.mages[i].alive {
                continue;
            }
            for j in (i + 1)..n_mages {
                if !self.mages[j].alive {
                    continue;
                }
                let dx = self.mages[j].x - self.mages[i].x;
                let dy = self.mages[j].y - self.mages[i].y;
                let d2 = dx * dx + dy * dy;
                if d2 < min_dist2 {
                    let (nx, ny, dist) = if d2 > 1e-6 {
                        let d = d2.sqrt();
                        (dx / d, dy / d, d)
                    } else {
                        (if (i + j) % 2 == 0 { 1.0 } else { -1.0 }, 0.0, 0.0)
                    };
                    let overlap = min_dist - dist;
                    let half = overlap * 0.52;
                    let max_sep_y = WORLD_H + 80.0;
                    let ix = (self.mages[i].x - nx * half).clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
                    let iy = (self.mages[i].y - ny * half).clamp(BORDER_MARGIN, max_sep_y);
                    let jx = (self.mages[j].x + nx * half).clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN);
                    let jy = (self.mages[j].y + ny * half).clamp(BORDER_MARGIN, max_sep_y);
                    if !self.terrain.is_solid_world(ix, iy) {
                        self.mages[i].x = ix;
                        self.mages[i].y = iy;
                    }
                    if !self.terrain.is_solid_world(jx, jy) {
                        self.mages[j].x = jx;
                        self.mages[j].y = jy;
                    }
                    let push_v = overlap * 10.0;
                    self.mages[i].vx -= nx * push_v;
                    self.mages[i].vy -= ny * push_v * 0.5;
                    self.mages[j].vx += nx * push_v;
                    self.mages[j].vy += ny * push_v * 0.5;
                }
            }
        }

        for (tid, att, dmg) in dot_damage {
            self.apply_damage(tid, att, dmg);
        }
        let mut slam_debris = Vec::new();
        for (tid, att, dmg, sx, sy) in wall_slams {
            let shield_before = self
                .mages
                .get(tid)
                .filter(|m| m.statuses.shield_hp > 0.0)
                .map(|m| (m.x, m.y, m.shield_tier.max(1)));
            let dealt = self.apply_damage(tid, att, dmg);
            if let Some((mx, my, stier)) = shield_before {
                if self.record_visual_events {
                    self.push_vfx(VisualEvent::ShieldRipple {
                        x: mx,
                        y: my,
                        tier: stier,
                        color: [0.60, 0.88, 1.0],
                        life: 0.28,
                        max_life: 0.28,
                    });
                }
            }
            self.terrain.carve_crater(sx, sy, 20.0, 35, &mut slam_debris);
            for k in 0..8 {
                let a = (k as f32) * std::f32::consts::TAU / 8.0;
                self.fields.spawn_particle(
                    sx,
                    sy,
                    a.cos() * 190.0,
                    a.sin() * 190.0 - 60.0,
                    0.9,
                    if k % 2 == 0 { ParticleKind::Debris } else { ParticleKind::Spark },
                    -1,
                );
            }
            if self.record_visual_events {
                self.clash_flashes.push(ClashFlash {
                    x: sx,
                    y: sy,
                    radius: 32.0,
                    color: [1.0, 0.72, 0.35],
                    life: 0.25,
                });
                if dealt >= 1.0 {
                    let tname = self.mages.get(tid).map(|m| m.name.clone()).unwrap_or_else(|| format!("M{}", tid + 1));
                    self.push_event(format!("{tname} WALL SLAM! (-{dealt:.0} HP)"), [1.0, 0.58, 0.22]);
                    let (wx, wy) = (self.mages[tid].x, self.mages[tid].y - 44.0);
                    self.push_popup(wx, wy, "WALL SLAM!", [1.0, 0.62, 0.18], 1.28);
                }
            }
            if dealt >= 1.0 {
                self.add_shake(10.0);
            }
        }
        for (_id, name, vx_pos, killer_opt) in void_kos {
            self.void_kos += 1;
            if let Some(kid) = killer_opt {
                if let Some(k) = self.mages.get_mut(kid) {
                    k.kills += 1;
                    k.ringout_kills += 1;
                }
            }
            if self.record_visual_events {
                let lbl = if killer_opt.is_some() { "RING-OUT!" } else { "VOID KO!" };
                self.push_event(format!("{name} {lbl}"), [0.72, 0.45, 1.0]);
                self.push_popup(
                    vx_pos.clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN),
                    WORLD_H - 64.0,
                    lbl,
                    [0.78, 0.48, 1.0],
                    1.35,
                );
            }
        }
    }

    fn step_hurled_particles(&mut self) {
        let n_p = self.fields.px.len();
        if n_p == 0 {
            return;
        }
        let mut hits: Vec<(usize, usize, ParticleKind, f32, f32)> = Vec::new();
        for pi in 0..n_p {
            let owner = self.fields.powner[pi];
            if owner < 0 {
                continue;
            }
            let vx = self.fields.pvx[pi];
            let vy = self.fields.pvy[pi];
            if vx * vx + vy * vy < 380.0 * 380.0 {
                continue;
            }
            let oid = owner as usize;
            let px = self.fields.px[pi];
            let py = self.fields.py[pi];
            for m in &self.mages {
                if !m.alive || m.id == oid {
                    continue;
                }
                let dx = m.x - px;
                let dy = m.y - py;
                if dx * dx + dy * dy <= (MAGE_RADIUS + 14.0).powi(2) {
                    hits.push((m.id, oid, self.fields.pkind[pi], vx, vy));
                    self.fields.plife[pi] = 0.0;
                    break;
                }
            }
        }
        let mut manip_credited = [false; 4];
        for (tid, oid, kind, vx, vy) in hits {
            let dmg = match kind {
                ParticleKind::BlueFire => 14.0,
                ParticleKind::Lava | ParticleKind::IceShard => 11.5,
                ParticleKind::Fire | ParticleKind::Acid => 10.0,
                ParticleKind::Debris => 9.0,
                ParticleKind::Water | ParticleKind::Oil => 7.5,
                _ => 5.0,
            };
            let dealt = self.apply_damage(tid, Some(oid), dmg);
            if dealt > 0.0 && oid < self.mages.len() && oid < 4 && !manip_credited[oid] {
                self.mages[oid].manip_hits += 1;
                manip_credited[oid] = true;
            }
            if let Some(m) = self.mages.get_mut(tid) {
                let push = if kind == ParticleKind::Water { 0.24 } else { 0.16 };
                let kb = m.shield_fluid_kb_mult();
                m.vx += vx * push * kb;
                m.vy += (vy * (push * 0.7) - 35.0) * kb;
                m.last_knockback_time = self.time;
                if m.statuses.shield_hp <= 0.0 && m.statuses.cleanse_immunity <= 0.0 {
                    match kind {
                        ParticleKind::Water => m.statuses.wet = m.statuses.wet.max(4.0),
                        ParticleKind::Oil => m.statuses.oiled = m.statuses.oiled.max(3.5),
                        ParticleKind::IceShard => {
                            m.statuses.chilled = m.statuses.chilled.max(3.0);
                            m.statuses.frozen = m.statuses.frozen.max(0.45);
                        }
                        ParticleKind::Fire | ParticleKind::BlueFire | ParticleKind::Lava => {
                            m.statuses.burning = m.statuses.burning.max(3.2)
                        }
                        ParticleKind::Acid => m.statuses.corroded = m.statuses.corroded.max(4.0),
                        _ => {}
                    }
                }
            }
        }
    }

    /// Maximum safe Y coordinate for teleports/clamping (playable floor on bedrock biomes, above abyss on Sky Islands).
    #[inline]
    pub fn safe_mage_max_y(&self) -> f32 {
        if self.biome == Biome::ShatteredSkyIslands {
            WORLD_H - BORDER_MARGIN
        } else {
            self.terrain.playable_max_y().max(BORDER_MARGIN + 16.0)
        }
    }

    /// End-of-tick safety clamp ensuring no alive mage can ever stay outside invisible side walls/ceiling,
    /// remain embedded inside solid Material::Bedrock, or survive below the universal abyss (WORLD_H + 24).
    pub fn enforce_mage_arena_bounds(&mut self) {
        let mut void_kos: Vec<(usize, String, f32, Option<usize>)> = Vec::new();
        for m in &mut self.mages {
            if !m.alive {
                continue;
            }
            if m.x <= BORDER_MARGIN {
                m.x = BORDER_MARGIN;
                if m.vx < 0.0 {
                    m.vx = (-m.vx * 0.35).min(380.0);
                }
            } else if m.x >= WORLD_W - BORDER_MARGIN {
                m.x = WORLD_W - BORDER_MARGIN;
                if m.vx > 0.0 {
                    m.vx = (-m.vx * 0.35).max(-380.0);
                }
            }
            if m.y <= BORDER_MARGIN {
                m.y = BORDER_MARGIN;
                m.vy = m.vy.max(0.0);
            }
            // Push upward ONLY if the mage physically intersects solid Material::Bedrock (never in empty air!)
            if m.y <= WORLD_H + 24.0 {
                let foot_y = m.y + MAGE_RADIUS;
                let center_in_bedrock = self.terrain.material_at_world(m.x, m.y) == Material::Bedrock;
                let foot_in_bedrock = self.terrain.material_at_world(m.x, foot_y) == Material::Bedrock;
                if center_in_bedrock || foot_in_bedrock {
                    let gx = (m.x / CELL_SIZE).floor().max(0.0) as usize;
                    let sample_y = if center_in_bedrock { m.y } else { foot_y };
                    let mut gy = (sample_y.min(WORLD_H - 1.0) / CELL_SIZE).floor().max(0.0) as usize;
                    while gy > 0 && self.terrain.get(gx, gy) == Material::Bedrock {
                        gy -= 1;
                    }
                    let safe_y = ((gy + 1) as f32 * CELL_SIZE - MAGE_RADIUS - 0.1).max(BORDER_MARGIN);
                    if safe_y < m.y {
                        m.y = safe_y;
                        m.vy = m.vy.min(0.0);
                        m.grounded = true;
                        m.jumps_left = 2;
                    }
                }
            }
            // Universal Void KO across ALL 7 biomes (including SpiritWalk)
            if m.y > WORLD_H + 24.0 {
                let rem_hp = m.hp;
                m.void_ko_remaining_hp = rem_hp;
                let ringout = (self.time - m.last_enemy_hit_time) <= 2.5 && m.last_enemy_hit_by >= 0;
                m.void_self_suicide = !ringout;
                let killer_opt = if ringout { Some(m.last_enemy_hit_by as usize) } else { None };
                m.hp = 0.0;
                m.alive = false;
                void_kos.push((m.id, m.name.clone(), m.x, killer_opt));
            }
        }
        for (_id, name, vx_pos, killer_opt) in void_kos {
            self.void_kos += 1;
            if let Some(kid) = killer_opt {
                if let Some(k) = self.mages.get_mut(kid) {
                    k.kills += 1;
                    k.ringout_kills += 1;
                }
            }
            if self.record_visual_events {
                let lbl = if killer_opt.is_some() { "RING-OUT!" } else { "VOID KO!" };
                self.push_event(format!("{name} {lbl}"), [0.72, 0.45, 1.0]);
                self.push_popup(vx_pos.clamp(BORDER_MARGIN, WORLD_W - BORDER_MARGIN), WORLD_H - 64.0, lbl, [0.78, 0.48, 1.0], 1.35);
            }
        }
    }

    fn check_round_end(&mut self) {
        if self.round_over || self.mode == ArenaMode::Sandbox {
            return;
        }
        let mut alive_teams: Vec<u8> = Vec::new();
        for m in &self.mages {
            if m.alive && !alive_teams.contains(&m.team) {
                alive_teams.push(m.team);
            }
        }
        if alive_teams.len() <= 1 || self.time >= self.round_duration {
            self.round_over = true;
            self.winner_team = if alive_teams.len() == 1 {
                Some(alive_teams[0])
            } else {
                None
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runes::{Rune, SpellFormula};



    #[test]
    fn test_live_single_hand_fusion_and_timing() {
        let mut sim = SimState::new(99, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let seq0 = [Rune::Bolt, Rune::Fire, Rune::Wind];
        let seq1 = [Rune::Bolt, Rune::Amplify, Rune::Split, Rune::Fire, Rune::OnHit, Rune::Shatter];
        let (mut i0, mut i1) = (0usize, 0usize);
        let (mut t0_cast, mut t1_cast) = (0u64, 0u64);

        for tick in 1..=60u64 {
            let mut inps = [MageInput::default(); 2];
            if i0 < seq0.len() && sim.mages[0].rune_buf.channel_cd == 0 {
                inps[0].rune_action = (seq0[i0] as u8) + 3;
                i0 += 1;
            } else if i0 == seq0.len() && t0_cast == 0 {
                inps[0].rune_action = 1;
                t0_cast = tick;
            }
            if i1 < seq1.len() && sim.mages[1].rune_buf.channel_cd == 0 {
                inps[1].rune_action = (seq1[i1] as u8) + 3;
                i1 += 1;
            } else if i1 == seq1.len() && t1_cast == 0 {
                inps[1].rune_action = 1;
                t1_cast = tick;
            }
            sim.step_with_inputs(&inps);
        }

        assert!(t0_cast > 0 && t1_cast > 0, "Both spells must cast");
        assert!(t0_cast < t1_cast, "3-rune spell ({t0_cast}) must cast faster than 6-rune spell ({t1_cast})");
        assert!(sim.mages[0].weaves >= 1, "Single-spell Fire+Wind must trigger Elemental Fusion!");
    }

    #[test]
    fn test_all_maps_safe_spawns() {
        for biome in Biome::ALL {
            for mode in [ArenaMode::Duel1v1, ArenaMode::Team2v2, ArenaMode::Ffa4] {
                let sim = SimState::new(42, mode, biome);
                assert!(!sim.mages.is_empty());
                for m in &sim.mages {
                    assert!(
                        sim.terrain.is_aabb_clear(m.x, m.y, MAGE_RADIUS, MAGE_RADIUS),
                        "Mage {} spawned inside solid terrain on {:?} ({:?}) at ({}, {})",
                        m.id, biome, mode, m.x, m.y
                    );
                    assert!(
                        sim.terrain.is_aabb_clear(m.x, m.y - MAGE_RADIUS * 1.2, MAGE_RADIUS * 0.8, MAGE_RADIUS * 0.6),
                        "Mage {} has no jump headroom on {:?} ({:?})",
                        m.id, biome, mode
                    );
                }
            }
        }
    }

    #[test]
    fn cursor_inertia_prevents_instant_180_flip() {
        let mut m = MageState::new(0, 0, 500.0, 500.0, [1.0, 0.0, 0.0]);
        m.aim_x = 800.0;
        m.aim_y = 500.0;
        m.aim_angle = 0.0;
        m.steer_cursor_toward(200.0, 500.0, FIXED_DT);
        assert!(m.aim_x > 500.0, "Single tick step must be bounded to 260px");
        for _ in 0..3 {
            m.steer_cursor_toward(200.0, 500.0, FIXED_DT);
        }
        assert!((m.aim_x - 200.0).abs() < 1.0 && (m.aim_y - 500.0).abs() < 1.0);
    }

    #[test]
    fn test_direct_cursor_clamped_inside_arena() {
        let mut m = MageState::new(0, 0, 500.0, WORLD_H - 120.0, [1.0, 0.5, 0.2]);
        m.aim_x = 500.0;
        m.aim_y = WORLD_H - 120.0;
        for _ in 0..4 {
            m.steer_cursor_toward(m.x, m.y + 620.0, FIXED_DT);
        }
        assert!(m.aim_y <= WORLD_H - 96.0 + 1e-3, "Cursor must NEVER drop below bedrock: aim_y={}", m.aim_y);
        assert!(m.aim_x >= 24.0 && m.aim_x <= WORLD_W - 24.0);
        let mut m2 = MageState::new(1, 1, 1500.0, 700.0, [0.2, 0.7, 1.0]);
        m2.aim_x = 1500.0;
        m2.aim_y = 700.0;
        for _ in 0..4 {
            m2.steer_cursor_toward(2900.0, 700.0, FIXED_DT);
        }
        let dist = ((m2.aim_x - m2.x).powi(2) + (m2.aim_y - m2.y).powi(2)).sqrt();
        assert!(dist <= CURSOR_MAX_RADIUS + 1.0, "Cursor must obey 620px radius limit, got {dist}");
    }

    #[test]
    fn test_instant_spell_cancel_clear_resets_channel_cd() {
        let mut sim = SimState::new(320, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let mana_before = sim.mages[0].mana;
        assert!(sim.apply_live_rune_action(0, 3 + crate::runes::Rune::Bolt as u8, 8));
        assert!(sim.mages[0].rune_buf.channel_cd > 0);
        assert!(sim.apply_live_rune_action(0, 2, 8));
        assert!(sim.mages[0].rune_buf.runes.is_empty());
        assert_eq!(sim.mages[0].rune_buf.channel_cd, 0, "CLEAR must reset channel_cd to 0 immediately");
        assert_eq!(sim.mages[0].rune_buf.global_cd, 0.0, "CLEAR must NOT incur global_cd");
        assert_eq!(sim.mages[0].mana, mana_before, "CLEAR must NOT cost mana");
        assert!(sim.apply_live_rune_action(0, 3 + crate::runes::Rune::SelfCast as u8, 8));
    }

    #[test]
    fn ground_vs_air_mana_regen() {
        let mut sim = SimState::new(7, ArenaMode::Sandbox, Biome::GrandMageSpire);
        sim.mages[0].mana = 50.0;
        sim.mages[0].grounded = true;
        sim.mages[0].x = 1200.0;
        sim.mages[0].y = 330.0 * CELL_SIZE - MAGE_RADIUS - 0.1;
        sim.mages[1].mana = 50.0;
        sim.mages[1].x = 1600.0;
        sim.mages[1].y = 120.0;

        for _ in 0..30 {
            sim.step();
        }
        assert!(sim.mages[0].mana > sim.mages[1].mana + 4.0);
    }

    #[test]
    fn elemental_phase_transitions_steam_ice_stone_and_blue_fire() {
        let mut terrain = TerrainGrid::new();
        let mut fields = ElementalFields::new();

        fields.spawn_particle(400.0, 400.0, 0.0, 0.0, 2.0, ParticleKind::Fire, 0);
        fields.spawn_particle(402.0, 400.0, 0.0, 0.0, 2.0, ParticleKind::Water, 0);
        fields.step_particles(FIXED_DT, &mut terrain);
        assert!(fields.pkind.iter().any(|&k| k == ParticleKind::Steam));

        fields.clear_particles();
        fields.spawn_particle(600.0, 600.0, 0.0, 0.0, 2.0, ParticleKind::Water, 0);
        fields.spawn_particle(602.0, 600.0, 0.0, 0.0, 2.0, ParticleKind::IceShard, 0);
        fields.step_particles(FIXED_DT, &mut terrain);
        assert_eq!(terrain.material_at_world(600.0, 600.0), Material::Ice);

        fields.clear_particles();
        fields.spawn_particle(800.0, 800.0, 0.0, 0.0, 2.0, ParticleKind::Lava, 0);
        fields.spawn_particle(802.0, 800.0, 0.0, 0.0, 2.0, ParticleKind::Water, 0);
        fields.step_particles(FIXED_DT, &mut terrain);
        assert_eq!(terrain.material_at_world(800.0, 800.0), Material::Stone);

        fields.clear_particles();
        fields.add_wind_impulse(1000.0, 500.0, 80.0, 450.0, 0.0, 0.0);
        fields.spawn_particle(1000.0, 500.0, 0.0, 0.0, 2.0, ParticleKind::Fire, 0);
        fields.step_particles(FIXED_DT, &mut terrain);
        assert!(fields.pkind.iter().any(|&k| k == ParticleKind::BlueFire));
    }

    #[test]
    fn lightning_conducts_through_metal_and_crits_wet_mage() {
        let mut sim = SimState::new(11, ArenaMode::Sandbox, Biome::SunkenFloodedTemple);
        sim.mages[1].x = 228.0 * CELL_SIZE;
        sim.mages[1].y = 220.0 * CELL_SIZE;
        sim.mages[1].statuses.wet = 4.0;
        let hp_before = sim.mages[1].hp;

        let hits = sim.trigger_lightning_strike(228.0 * CELL_SIZE, 240.0 * CELL_SIZE, 20.0, Some(0));
        assert!(hits >= 1);
        let dmg = hp_before - sim.mages[1].hp;
        assert!((dmg - 44.0).abs() < 0.5);
    }

    #[test]
    fn sudden_death_healing_dampening_and_damage_scaling() {
        let mut sim = SimState::new(9, ArenaMode::Ffa4, Biome::GrandMageSpire);
        sim.mages[0].hp = 100.0;
        assert!((sim.apply_heal(0, 40.0) - 40.0).abs() < 1e-3);
        sim.time = 106.0;
        sim.mages[0].hp = 100.0;
        assert!(sim.apply_heal(0, 40.0) < 30.0);
        assert!(sim.damage_multiplier() > 1.25);
    }

    #[test]
    fn dual_hand_weaving_fire_plus_wind_spawns_blue_fire_and_dual_mandala() {
        let mut sim = SimState::new(42, ArenaMode::Sandbox, Biome::GrandMageSpire);
        sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::Bolt, Rune::Fire, Rune::Wind]);
        assert!(sim.cast_spell(0, 0));
        assert_eq!(sim.mages[0].weaves, 1);
        assert!(sim.mandalas.iter().any(|m| m.dual_weave));
        assert!(sim.fields.pkind.iter().any(|&k| k == ParticleKind::BlueFire));
    }

    #[test]
    fn dual_hand_weaving_earth_fire_and_water_lightning() {
        let mut sim = SimState::new(43, ArenaMode::Sandbox, Biome::GrandMageSpire);
        sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::Bolt, Rune::Earth, Rune::Fire]);
        sim.cast_spell(0, 0);
        assert!(sim.boulders.iter().any(|b| b.is_magma));

        sim.mages[1].grimoire.slots[0] = SpellFormula::new(vec![Rune::Bolt, Rune::Water, Rune::Lightning]);
        sim.cast_spell(1, 0);
        assert_eq!(sim.mages[1].weaves, 1);
    }

    #[test]
    fn mid_air_beam_clash_and_reflect_owner_flip() {
        let mut sim = SimState::new(50, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim.mages[0].x = 800.0;
        sim.mages[0].y = 400.0;
        sim.mages[0].aim_x = 1200.0;
        sim.mages[0].aim_y = 400.0;
        sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::Beam, Rune::Fire]);

        sim.mages[1].x = 1000.0;
        sim.mages[1].y = 250.0;
        sim.mages[1].aim_x = 1000.0;
        sim.mages[1].aim_y = 650.0;
        sim.mages[1].grimoire.slots[0] = SpellFormula::new(vec![Rune::Beam, Rune::Lightning]);

        // Crossing beams trigger Beam Clash after 0.12s (7-tick) telegraph!
        sim.cast_spell(0, 0);
        sim.cast_spell(1, 0);
        assert_eq!(sim.beam_clashes, 0, "Telegraph phase must not clash or deal damage yet");
        for _ in 0..9 {
            sim.step_spells();
        }
        assert!(sim.beam_clashes >= 1, "Crossing beams must trigger Beam Clash");

        // Reflect flips projectile owner!
        sim.mages[1].x = 920.0;
        sim.mages[1].y = 400.0;
        sim.mages[1].statuses.reflect_timer = 1.0;
        sim.mages[0].cooldowns[0] = 0.0;
        sim.mages[0].mana = 150.0;
        sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::Bolt, Rune::Fire]);
        sim.cast_spell(0, 0);
        for _ in 0..15 {
            sim.step_spells();
        }
        assert!(sim.mages[1].reflects >= 1, "Reflect must bounce projectile and increment reflects");
    }

    #[test]
    fn siphon_lifesteal_and_cleanse_immunity() {
        let mut sim = SimState::new(60, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim.mages[0].x = 1000.0;
        sim.mages[0].y = 400.0;
        sim.mages[0].hp = 150.0;
        sim.mages[0].aim_x = 1040.0;
        sim.mages[0].aim_y = 400.0;
        sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::Touch, Rune::Siphon]);

        sim.mages[1].x = 1045.0;
        sim.mages[1].y = 400.0;
        sim.cast_spell(0, 0);
        assert!(sim.mages[0].hp > 150.0, "Siphon must heal caster on hit");
        assert!(sim.mages[1].hp < MAGE_MAX_HP);

        sim.mages[1].statuses.burning = 4.0;
        sim.mages[1].statuses.frozen = 2.0;
        sim.mages[1].grimoire.slots[3] = SpellFormula::new(vec![Rune::SelfCast, Rune::Cleanse]);
        sim.mages[1].statuses.frozen = 0.0;
        sim.cast_spell(1, 3);
        assert_eq!(sim.mages[1].statuses.burning, 0.0);
        assert!(sim.mages[1].statuses.cleanse_immunity > 1.0);
    }

    #[test]
    fn test_mage_body_separation() {
        let mut sim = SimState::new(77, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim.terrain.cells.fill(Material::Empty);
        // Place two mages at the exact same pixel
        sim.mages[0].x = 1200.0;
        sim.mages[0].y = 600.0;
        sim.mages[1].x = 1200.0;
        sim.mages[1].y = 600.0;
        sim.mages[0].vx = 0.0;
        sim.mages[0].vy = 0.0;
        sim.mages[1].vx = 0.0;
        sim.mages[1].vy = 0.0;

        for _ in 0..5 {
            sim.step();
        }
        let dx = sim.mages[1].x - sim.mages[0].x;
        let dy = sim.mages[1].y - sim.mages[0].y;
        let dist = (dx * dx + dy * dy).sqrt();
        assert!(
            dist >= 2.0 * MAGE_RADIUS - 0.5,
            "Overlapping mages must separate to >= 2*MAGE_RADIUS ({}), got {:.2}",
            2.0 * MAGE_RADIUS,
            dist
        );
    }

    #[test]
    fn test_reflect_cooldown_prevents_mana_starvation() {
        let mut sim = SimState::new(88, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim.mages[0].mana = 150.0;
        // Weave Self -> Reflect on Off Hand and CAST
        assert!(sim.mages[0].rune_buf.push_rune(Rune::SelfCast, 6));
        sim.mages[0].rune_buf.channel_cd = 0;
        assert!(sim.mages[0].rune_buf.push_rune(Rune::Reflect, 6));
        assert!(sim.apply_live_rune_action(0, 1, 6));
        assert!(
            sim.mages[0].statuses.reflect_cd >= 2.0,
            "Reflect cooldown must be >= 2.0s, got {:.2}",
            sim.mages[0].statuses.reflect_cd
        );
        assert!(
            sim.mages[0].rune_buf.global_cd >= 2.0,
            "Reflect hand global_cd must be >= 2.0s, got {:.2}",
            sim.mages[0].rune_buf.global_cd
        );

        // Advance 1.0s (60 ticks): Reflect must STILL be blocked from re-casting!
        for _ in 0..60 {
            sim.step();
        }
        let mask = crate::rl::compute_live_action_mask(&sim, 0);
        assert!(
            !mask.rune[3 + Rune::Reflect as usize],
            "Reflect must stay masked out at 1.0s (cooldown >= 2.0s)"
        );
        sim.mages[0].rune_buf.runes = vec![Rune::SelfCast, Rune::Reflect];
        sim.mages[0].rune_buf.global_cd = 0.0;
        assert!(
            !sim.apply_live_rune_action(0, 1, 6),
            "Reflect cast must be rejected while reflect_cd > 0"
        );
    }

    #[test]
    fn test_grand_mage_spire_stone_column_and_structural_collapse() {
        // 1. Central column on Grand Mage Spire must be destructible Stone (NOT Metal!)
        let mut sim = SimState::new(230, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        assert_eq!(sim.terrain.get(400, 210), Material::Stone, "Central column must be Stone");
        assert_eq!(sim.terrain.get(400, 162), Material::Stone, "Upper platform must exist before collapse");

        // Carve completely through the central column around y=220 (x=390..410)
        let mut deb = Vec::new();
        for x in [392, 400, 408] {
            sim.terrain.carve_crater(x as f32 * CELL_SIZE, 220.0 * CELL_SIZE, 44.0, 200, &mut deb);
        }
        assert!(sim.terrain.structure_dirty, "Carving column must mark structure_dirty");

        // Step 15 ticks to trigger structural collapse BFS
        for _ in 0..16 {
            sim.step();
        }
        assert_eq!(
            sim.terrain.get(400, 162),
            Material::Empty,
            "Upper platform above broken central column must collapse (not float in mid-air!)"
        );
        assert!(
            !sim.boulders.is_empty(),
            "Collapsed platform must spawn falling physical boulders"
        );

        // 2. Intentional floating islands on Shattered Sky Islands (anchored by Bedrock) must NOT fall!
        let mut sky = SimState::new(231, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sky.terrain.structure_dirty = true;
        let collapsed_sky = sky.terrain.collapse_unsupported();
        assert!(
            collapsed_sky.is_empty(),
            "Anchored Shattered Sky Islands must not collapse on their own (got {} chunks)",
            collapsed_sky.len()
        );
        assert_eq!(sky.terrain.get(400, 120), Material::Stone);
    }

    #[test]
    fn test_fluid_puddles_and_environmental_hazard_damage() {
        let mut sim = SimState::new(232, ArenaMode::Sandbox, Biome::GrandMageSpire);
        // Spawn dense Lava puddle at unshielded mage 0's feet and Acid at shielded mage 1's feet
        let (x0, y0) = (sim.mages[0].x, sim.mages[0].y);
        let (x1, y1) = (sim.mages[1].x, sim.mages[1].y);
        for k in 0..24 {
            sim.fields.spawn_particle(x0 + (k as f32 - 12.0) * 0.5, y0, 0.0, 0.0, 11.0, ParticleKind::Lava, -1);
            sim.fields.spawn_particle(x1 + (k as f32 - 12.0) * 0.5, y1, 0.0, 0.0, 10.0, ParticleKind::Acid, 0);
        }
        let hp0_before = sim.mages[0].hp;
        sim.mages[1].statuses.shield_hp = 50.0;
        sim.mages[1].statuses.shield_timer = 5.0;

        // Spawn dense Water cluster on flat ground to verify lateral spreading via pressure gradient
        for _ in 0..20 {
            sim.fields.spawn_particle(1600.0, 1300.0, 0.0, 0.0, 13.0, ParticleKind::Water, -1);
        }
        for _ in 0..30 {
            sim.step();
        }
        assert!(sim.mages[0].hp < hp0_before - 5.0, "Standing in Lava must deal direct HP damage");
        assert!(sim.mages[1].statuses.shield_hp < 50.0, "Acid contact must corrode Shield HP");
        assert!(
            sim.mages[1].statuses.corroded == 0.0,
            "Intact physical Shield must block Corroded status"
        );

        // Verify water spread horizontally beyond single cell
        let mut min_wx = f32::MAX;
        let mut max_wx = f32::MIN;
        for i in 0..sim.fields.particle_count() {
            if sim.fields.pkind[i] == ParticleKind::Water {
                min_wx = min_wx.min(sim.fields.px[i]);
                max_wx = max_wx.max(sim.fields.px[i]);
            }
        }
        assert!(max_wx - min_wx > 12.0, "Fluid particles must spread laterally via pressure gradient");
    }

    #[test]
    fn test_wall_slam_and_shield_knockback_penetration() {
        let mut sim = SimState::new(233, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        // 1. Wind / ForcePush must partially knock back even a shielded mage (0.35x)
        sim.mages[0].x = 900.0;
        sim.mages[0].y = 940.0;
        sim.mages[0].aim_x = 1000.0;
        sim.mages[0].aim_y = 940.0;
        sim.mages[1].x = 955.0;
        sim.mages[1].y = 940.0;
        sim.mages[1].vx = 0.0;
        sim.mages[1].statuses.shield_hp = 60.0;
        sim.mages[1].statuses.shield_timer = 3.0;
        sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::Touch, Rune::ForcePush]);
        sim.cast_spell(0, 0);
        assert!(
            sim.mages[1].vx > 100.0,
            "ForcePush must still knock back a shielded mage at 0.35x, got vx={:.1}",
            sim.mages[1].vx
        );

        // 2. High-speed knockback into solid wall must trigger WALL SLAM kinetic damage!
        sim.mages[1].x = 640.0; // right next to left tower wall (x=130..170 -> 520..680)
        sim.mages[1].y = 940.0;
        sim.mages[1].statuses.shield_hp = 0.0;
        sim.mages[1].vx = -650.0;
        sim.mages[1].last_knockback_time = sim.time;
        sim.mages[1].last_hit_by = Some(0);
        let hp_before = sim.mages[1].hp;
        for _ in 0..5 {
            sim.step();
        }
        assert!(
            sim.mages[1].hp < hp_before - 5.0,
            "High-speed wall impact after knockback must deal WALL SLAM damage (before={hp_before}, after={})",
            sim.mages[1].hp
        );
    }

    #[test]
    fn test_fixed_runes_earth_blink_swap_onexpire_bounce_boulder_clash() {
        let mut sim = SimState::new(234, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim.terrain.cells.fill(Material::Empty);
        // Floor under mages
        sim.terrain.fill_rect(100, 260, 700, 275, Material::Stone);

        // 1. Self -> Earth must NOT trap caster inside solid terrain
        sim.mages[0].x = 1000.0;
        sim.mages[0].y = 260.0 * CELL_SIZE - MAGE_RADIUS - 0.5;
        sim.mages[0].grounded = true;
        sim.mages[0].aim_x = 1200.0;
        sim.mages[0].aim_y = sim.mages[0].y;
        sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::SelfCast, Rune::Earth]);
        assert!(sim.cast_spell(0, 0));
        assert!(
            !sim.terrain.is_solid_world(sim.mages[0].x, sim.mages[0].y),
            "Self -> Earth must never trap caster inside stone"
        );
        assert!(
            sim.terrain.is_solid_world(sim.mages[0].x + 52.0, sim.mages[0].y),
            "Grounded Self -> Earth must raise protective wall ahead of caster"
        );

        // 2. Self -> Blink toward a solid wall stops safely in air before the wall
        sim.mages[0].cooldowns[0] = 0.0;
        sim.mages[0].mana = 150.0;
        sim.terrain.fill_rect(320, 180, 340, 260, Material::Stone); // wall at x = 1280..1360
        sim.mages[0].x = 1150.0;
        sim.mages[0].aim_x = 1500.0;
        sim.mages[0].aim_y = sim.mages[0].y;
        sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::SelfCast, Rune::Warp]);
        assert!(sim.cast_spell(0, 0));
        assert!(sim.mages[0].x > 1180.0 && sim.mages[0].x < 1280.0, "Blink must advance and stop safely before wall, got x={}", sim.mages[0].x);
        assert!(!sim.terrain.is_solid_world(sim.mages[0].x, sim.mages[0].y));

        // 3. AOE Swap via Zone works without direct_target
        sim.mages[0].x = 800.0;
        sim.mages[0].y = 950.0;
        sim.mages[1].x = 1600.0;
        sim.mages[1].y = 950.0;
        sim.mages[0].aim_x = 1625.0; // slightly offset from mage 1 (AOE radius catches mage 1!)
        sim.mages[0].aim_y = 950.0;
        sim.mages[0].cooldowns[0] = 0.0;
        sim.mages[0].mana = 150.0;
        sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::Zone, Rune::Aoe, Rune::Swap]);
        assert!(sim.cast_spell(0, 0));
        for _ in 0..8 {
            sim.step_spells();
        }
        assert!((sim.mages[0].x - 1600.0).abs() < 20.0, "Zone+AOE+Swap must swap caster with nearby enemy, got x={}", sim.mages[0].x);
        sim.zones.clear();

        // 4. Beam -> Fire -> OnExpire -> Shatter schedules delayed expiration detonation!
        sim.mages[0].cooldowns[0] = 0.0;
        sim.mages[0].mana = 150.0;
        sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::Beam, Rune::Fire, Rune::OnExpire, Rune::Shatter]);
        assert!(sim.cast_spell(0, 0));
        for _ in 0..9 {
            sim.step_spells();
        }
        assert!(!sim.delayed.is_empty(), "Beam -> OnExpire must schedule delayed detonation");
        sim.delayed.clear();
        sim.active_beams.clear();

        // 5. Bounce + Shatter damages wall on bounce!
        let wall_hp_before = sim.terrain.hp[220 * GRID_W + 320];
        sim.mages[0].x = 1220.0;
        sim.mages[0].y = 220.0 * CELL_SIZE;
        sim.mages[0].aim_x = 1320.0;
        sim.mages[0].aim_y = 220.0 * CELL_SIZE;
        sim.mages[0].cooldowns[0] = 0.0;
        sim.mages[0].mana = 150.0;
        sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::Bolt, Rune::Bounce, Rune::Shatter]);
        assert!(sim.cast_spell(0, 0));
        for _ in 0..15 {
            sim.step_spells();
        }
        assert!(
            sim.terrain.hp[220 * GRID_W + 320] < wall_hp_before,
            "Bounce + Shatter must chip/crater wall on ricochet"
        );

        // 6. Boulder vs Projectile clash crushes enemy Bolt
        sim.boulders.clear();
        sim.projectiles.clear();
        let clashes_before = sim.spell_clashes;
        sim.boulders.push(TerrainChunk {
x: 1000.0, y: 700.0, vx: 200.0, vy: 0.0, radius: 18.0, mass: 2.0,
            angle: 0.0, ang_vel: 1.0, hp: 75.0, life: 4.0, owner: 0, is_magma: false, is_ice: false,
            half_w: 20.0, half_h: 16.0, material: Material::Stone, max_hp: 100.0, on_ground_time: 0.0, is_hurled: false,
            portal_tp_cd: 0.0,
                    tier: 1,
                });
        sim.mages[1].x = 1020.0;
        sim.mages[1].y = 700.0;
        sim.mages[1].aim_x = 900.0;
        sim.mages[1].aim_y = 700.0;
        sim.mages[1].statuses.frozen = 0.0;
        sim.mages[1].cooldowns[0] = 0.0;
        sim.mages[1].mana = 150.0;
        sim.mages[1].grimoire.slots[0] = SpellFormula::new(vec![Rune::Bolt, Rune::Fire]);
        sim.cast_spell(1, 0);
        sim.step_spells();
        assert!(sim.spell_clashes > clashes_before, "Boulder vs enemy Bolt must trigger mid-air spell clash");
    }

    #[test]
    fn test_warp_self_and_spell_origin_at_cursor() {
        let mut sim = SimState::new(300, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim.terrain.cells.fill(Material::Empty);
        sim.terrain.fill_rect(100, 260, 700, 275, Material::Stone);
        // Separating wall at x = 1400..1440
        sim.terrain.fill_rect(350, 140, 360, 260, Material::Stone);

        // 1. Self -> Warp teleports caster to cursor (clamped safely before wall!)
        sim.mages[0].x = 1100.0;
        sim.mages[0].y = 900.0;
        sim.mages[0].aim_x = 1520.0;
        sim.mages[0].aim_y = 900.0;
        sim.mages[0].mana = 150.0;
        sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::SelfCast, Rune::Warp]);
        assert!(sim.cast_spell(0, 0));
        assert!(sim.mages[0].x > 1250.0 && sim.mages[0].x < 1400.0, "Self->Warp must teleport toward cursor and stop safely before wall, got {}", sim.mages[0].x);
        assert!(sim.mages[0].statuses.dodge_timer > 0.1, "Self->Warp must grant brief dodge window");

        // 2. Zone -> Warp -> Fire teleports spell origin directly to cursor!
        sim.mages[0].x = 900.0;
        sim.mages[0].y = 900.0;
        sim.mages[0].aim_x = 1280.0;
        sim.mages[0].aim_y = 780.0;
        sim.mages[0].cooldowns[1] = 0.0;
        sim.mages[0].mana = 150.0;
        sim.mages[0].grimoire.slots[1] = SpellFormula::new(vec![Rune::Zone, Rune::Warp, Rune::Fire]);
        assert!(sim.cast_spell(0, 1));
        assert!(!sim.zones.is_empty());
        assert!((sim.zones[0].x - 1280.0).abs() < 20.0 && (sim.zones[0].y - 780.0).abs() < 20.0);
    }

    #[test]
    fn test_manipulators_gather_transmute_hurl_redirect() {
        let mut sim = SimState::new(301, ArenaMode::Sandbox, Biome::ShatteredSkyIslands);
        sim.terrain.cells.fill(Material::Empty);
        sim.terrain.fill_rect(100, 280, 700, 295, Material::Stone);

        sim.mages[0].x = 1000.0;
        sim.mages[0].y = 1000.0;
        sim.mages[0].aim_x = 1220.0;
        sim.mages[0].aim_y = 1000.0;
        sim.mages[1].x = 1220.0;
        sim.mages[1].y = 1000.0;

        // Spawn Water near mage 0
        for k in 0..16 {
            sim.fields.spawn_particle(960.0 + k as f32 * 4.0, 1010.0, 0.0, 0.0, 10.0, ParticleKind::Water, -1);
        }

        // 1. Self -> Gather -> Transmute -> Hurl converts Water -> IceShard and launches at mage 1!
        sim.mages[0].mana = 150.0;
        sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::SelfCast, Rune::Gather, Rune::Transmute, Rune::Hurl]);
        assert!(sim.cast_spell(0, 0));
        assert!(sim.fields.pkind.iter().any(|&k| k == ParticleKind::IceShard), "Transmute must convert Water into IceShard");
        let hp1_before = sim.mages[1].hp;
        for _ in 0..35 {
            sim.step();
        }
        assert!(sim.mages[1].hp < hp1_before, "Hurled IceShards must damage enemy mage 1");

        // 2. Redirect flips enemy Bolt toward mage 0's cursor and takes ownership!
        sim.projectiles.clear();
        sim.mages[1].x = 1350.0;
        sim.mages[1].y = 1000.0;
        sim.mages[1].aim_x = 1000.0;
        sim.mages[1].aim_y = 1000.0;
        sim.mages[1].statuses.frozen = 0.0;
        sim.mages[1].cooldowns[0] = 0.0;
        sim.mages[1].mana = 150.0;
        sim.mages[1].grimoire.slots[0] = SpellFormula::new(vec![Rune::Bolt, Rune::Fire]);
        assert!(sim.cast_spell(1, 0));
        // Move projectile right in front of mage 0
        sim.projectiles[0].x = 1060.0;
        sim.projectiles[0].y = 1000.0;
        sim.mages[0].aim_x = 1350.0;
        sim.mages[0].aim_y = 1000.0;
        sim.mages[0].cooldowns[1] = 0.0;
        sim.mages[0].mana = 150.0;
        sim.mages[0].grimoire.slots[1] = SpellFormula::new(vec![Rune::SelfCast, Rune::Redirect]);
        assert!(sim.cast_spell(0, 1));
        assert_eq!(sim.projectiles[0].owner, 0, "Redirect must flip projectile owner to caster");
        assert!(sim.projectiles[0].vx > 200.0, "Redirect must bend velocity toward caster's cursor");
    }

    #[test]
    fn test_headless_visual_events_zero_alloc_and_gui_recording() {
        let mut headless = SimState::new(901, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        assert!(!headless.record_visual_events, "Headless SimState must default record_visual_events = false");
        headless.apply_damage(1, Some(0), 55.0);
        headless.push_popup(500.0, 500.0, "TEST", [1.0, 1.0, 1.0], 1.0);
        headless.add_shake(12.0);
        assert!(headless.visual_events.is_empty(), "Headless mode must record ZERO visual events");
        assert_eq!(headless.pending_shake, 0.0, "Headless mode must accumulate ZERO shake");

        let mut gui = SimState::new(901, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        gui.record_visual_events = true;
        gui.apply_damage(1, Some(0), 55.0);
        assert!(!gui.visual_events.is_empty(), "GUI mode must record damage popup");
        assert!(gui.pending_shake > 0.0, "GUI mode must trigger shake on crit");
    }

    #[test]
    fn test_cursor_never_enters_bedrock_all_5_biomes() {
        for biome in Biome::ALL {
            let mut sim = SimState::new(777, ArenaMode::Duel1v1, biome);
            let max_y = sim.terrain.playable_max_y();
            assert!(
                max_y <= WORLD_H - 120.0 + 1e-3,
                "Biome {:?} playable_max_y={} should stay strictly above bottom bedrock",
                biome,
                max_y
            );
            // Push mage near the bottom and aim straight down past WORLD_H
            sim.mages[0].y = max_y - 30.0;
            let mut inputs = [MageInput::default(); 2];
            inputs[0].aim_target_x = sim.mages[0].x;
            inputs[0].aim_target_y = WORLD_H + 500.0;
            for _ in 0..10 {
                sim.step_with_inputs(&inputs);
            }
            assert!(
                sim.mages[0].aim_y <= max_y + 1e-3,
                "Biome {:?}: cursor aim_y={} exceeded playable_max_y={}",
                biome,
                sim.mages[0].aim_y,
                max_y
            );
            assert_ne!(
                sim.terrain.get_world(sim.mages[0].aim_x, sim.mages[0].aim_y),
                Material::Bedrock,
                "Biome {:?}: cursor landed inside Material::Bedrock at ({}, {})",
                biome,
                sim.mages[0].aim_x,
                sim.mages[0].aim_y
            );
        }
    }

    #[test]
    fn test_anti_oneshot_segment_diminishing_and_burst_cap() {
        let mut sim = SimState::new(3411, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim.max_live_buffer_len = crate::runes::MAX_SPELL_RUNES;
        sim.mages[0].x = 1200.0;
        sim.mages[0].y = 900.0;
        sim.mages[1].x = 1360.0;
        sim.mages[1].y = 900.0;
        sim.mages[0].aim_x = sim.mages[1].x;
        sim.mages[0].aim_y = sim.mages[1].y;
        sim.mages[0].aim_angle = 0.0;
        sim.mages[0].statuses.overcharge_timer = 8.0;
        sim.mages[0].statuses.overcharge_max_bonus = 90.0;
        sim.mages[0].mana = 240.0;

        let nuke = [
            Rune::Beam,
            Rune::Amplify,
            Rune::Fire,
            Rune::Earth,
            Rune::Chain,
            Rune::Amplify,
            Rune::Lightning,
            Rune::OnHit,
            Rune::Amplify,
            Rune::Shatter,
            Rune::OnHit,
            Rune::Amplify,
            Rune::Acid,
        ];
        let comp = crate::runes::compile_spell(&nuke).expect("4-segment nuke must compile");
        assert_eq!(comp.segments.len(), 4);
        assert!((comp.segments[0].segment_damage_mult() - 1.00).abs() < 1e-4);
        assert!((comp.segments[1].segment_damage_mult() - 0.75).abs() < 1e-4);
        assert!((comp.segments[2].segment_damage_mult() - 0.55).abs() < 1e-4);
        assert!((comp.segments[3].segment_damage_mult() - 0.40).abs() < 1e-4);

        let hp_before = sim.mages[1].hp;
        for &r in &nuke {
            sim.mages[0].rune_buf.channel_cd = 0;
            assert!(sim.apply_live_rune_action(0, (r as u8) + 3, crate::runes::MAX_SPELL_RUNES));
        }
        assert!(sim.apply_live_rune_action(0, 1, crate::runes::MAX_SPELL_RUNES));
        for _ in 0..8 {
            sim.step();
        }
        let lost = hp_before - sim.mages[1].hp;
        assert!(
            sim.mages[1].alive && lost <= 125.5,
            "Anti-oneshot burst compression must cap single 4-segment nuke at <= 125 HP (lost={lost:.1}, hp={:.1})",
            sim.mages[1].hp
        );
        assert!(
            lost >= 55.0,
            "4-segment nuke must still deal meaningful combo damage (lost={lost:.1})"
        );
    }

    #[test]
    fn test_physical_shield_blocks_chunks_fluids_statuses_and_gates_oneshot() {
        let mut sim = SimState::new(3412, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim.record_visual_events = true;
        sim.mages[0].x = 1100.0;
        sim.mages[0].y = 900.0;
        sim.mages[1].x = 1320.0;
        sim.mages[1].y = 900.0;

        // 1. Cast Self -> Shield and verify v3.7.4 parameters (+55 HP, 3.4s, 2.5s cd)
        for &r in &[Rune::SelfCast, Rune::Shield] {
            sim.mages[1].rune_buf.channel_cd = 0;
            assert!(sim.apply_live_rune_action(1, (r as u8) + 3, crate::runes::MAX_SPELL_RUNES));
        }
        assert!(sim.apply_live_rune_action(1, 1, crate::runes::MAX_SPELL_RUNES));
        assert!(sim.mages[1].statuses.shield_hp >= 54.5);
        assert!(sim.mages[1].statuses.shield_timer >= 3.35);
        assert!(sim.mages[1].statuses.shield_cd >= 2.45);

        // 2. Spawn Water, Lava, and Fire flying into shielded mage -> must be repelled outside r=32 px & block Wet/Burning!
        let (mx, my) = (sim.mages[1].x, sim.mages[1].y);
        for k in 0..9 {
            let kind = match k % 3 {
                0 => ParticleKind::Water,
                1 => ParticleKind::Lava,
                _ => ParticleKind::Fire,
            };
            sim.fields.spawn_particle(mx - 14.0, my - 4.0 + (k as f32), 260.0, 0.0, 5.0, kind, 0);
        }
        for _ in 0..4 {
            sim.step();
        }
        let (mx_now, my_now) = (sim.mages[1].x, sim.mages[1].y);
        for i in 0..sim.fields.particle_count() {
            if matches!(
                sim.fields.pkind[i],
                ParticleKind::Water | ParticleKind::Lava | ParticleKind::Fire
            ) {
                let d = ((sim.fields.px[i] - mx_now).powi(2) + (sim.fields.py[i] - my_now).powi(2)).sqrt();
                assert!(
                    d >= 30.0,
                    "Shield dome must physically repel fluid/fire particles outside r=32px, got dist={d:.1}"
                );
            }
        }
        assert_eq!(sim.mages[1].statuses.wet, 0.0, "Shield must block Wet status");
        assert_eq!(sim.mages[1].statuses.burning, 0.0, "Shield must block Burning status");
        assert_eq!(sim.mages[1].hp, MAGE_MAX_HP, "Shield must absorb environmental hazards without HP loss");

        // 3. Throw a fast TerrainChunk at shielded mage -> must physically bounce back!
        sim.mages[1].statuses.shield_hp = 80.0;
        sim.mages[1].statuses.shield_timer = 3.4;
        sim.boulders.push(TerrainChunk {
            x: sim.mages[1].x - 36.0,
            y: sim.mages[1].y,
            vx: 480.0,
            vy: 0.0,
            half_w: 16.0,
            half_h: 14.0,
            radius: 16.0,
            mass: 2.0,
            material: Material::Stone,
            angle: 0.0,
            ang_vel: 2.0,
            hp: 90.0,
            max_hp: 90.0,
            life: 4.0,
            on_ground_time: 0.0,
            owner: 0,
            is_magma: false,
            is_ice: false,
            is_hurled: true,
            portal_tp_cd: 0.0,
                    tier: 1,
                });
        sim.step();
        assert!(!sim.boulders.is_empty());
        assert!(
            sim.boulders[0].vx < 0.0,
            "Physical Shield must bounce TerrainChunk back, got vx={:.1}",
            sim.boulders[0].vx
        );
        assert!(sim.mages[1].statuses.shield_hp < 80.0, "Shield must absorb boulder kinetic damage");

        // 4. Shield-Gating: shield_hp >= 15 absorbs overflow of a massive 300 dmg hit + grants 0.20s i-frames!
        sim.mages[1].statuses.shield_hp = 20.0;
        sim.mages[1].statuses.shield_timer = 3.0;
        sim.mages[1].hp = MAGE_MAX_HP;
        sim.visual_events.clear();
        let dealt = sim.apply_damage(1, None, 300.0);
        assert_eq!(sim.mages[1].statuses.shield_hp, 0.0);
        assert!(
            sim.mages[1].statuses.shield_break_iframe >= 0.19,
            "Shield break must grant 0.20s i-frames"
        );
        assert!(
            dealt <= 45.0 && sim.mages[1].hp >= 205.0,
            "Shield-Gating must cap 300 dmg overflow to <=15% (dealt={dealt:.1}, hp={:.1})",
            sim.mages[1].hp
        );
        assert!(
            sim.visual_events.iter().any(|e| matches!(e, VisualEvent::Popup { text, .. } if text == "SHIELD BREAK!")),
            "Shield break must emit SHIELD BREAK! popup when record_visual_events is true"
        );
        assert_eq!(sim.apply_damage(1, Some(0), 100.0), 0.0);
    }

    #[test]
    fn test_deployable_barrier_dome_blocks_projectiles_and_chunks() {
        let mut sim = SimState::new(3413, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim.mages[0].x = 1000.0;
        sim.mages[0].y = 900.0;
        sim.mages[1].x = 1360.0;
        sim.mages[1].y = 900.0;
        // Mage 1 deploys Zone -> Shield BarrierDome at (1200, 900) between them
        sim.mages[1].aim_x = 1200.0;
        sim.mages[1].aim_y = 900.0;
        for &r in &[Rune::Zone, Rune::Shield] {
            sim.mages[1].rune_buf.channel_cd = 0;
            assert!(sim.apply_live_rune_action(1, (r as u8) + 3, crate::runes::MAX_SPELL_RUNES));
        }
        assert!(sim.apply_live_rune_action(1, 1, crate::runes::MAX_SPELL_RUNES));
        assert_eq!(sim.zones.len(), 1);
        assert!(sim.zones[0].is_barrier, "Zone -> Shield must create a BarrierDome");
        let hp_dome_init = sim.zones[0].barrier_hp;
        assert!((hp_dome_init - 110.0).abs() < 1.0);

        // Mage 0 fires Bolt -> Fire straight at Mage 1 through the BarrierDome
        sim.mages[0].aim_x = 1360.0;
        sim.mages[0].aim_y = 900.0;
        sim.mages[0].aim_angle = 0.0;
        for &r in &[Rune::Bolt, Rune::Fire] {
            sim.mages[0].rune_buf.channel_cd = 0;
            assert!(sim.apply_live_rune_action(0, (r as u8) + 3, crate::runes::MAX_SPELL_RUNES));
        }
        assert!(sim.apply_live_rune_action(0, 1, crate::runes::MAX_SPELL_RUNES));
        for _ in 0..25 {
            sim.step();
        }
        assert_eq!(sim.mages[1].hp, MAGE_MAX_HP, "BarrierDome must block enemy Bolt projectile");
        assert!(
            sim.zones[0].barrier_hp < hp_dome_init,
            "BarrierDome must absorb projectile damage into its barrier_hp"
        );

        // Mage 0 throws a TerrainChunk at the BarrierDome -> must bounce back!
        let dome_hp_before_rock = sim.zones[0].barrier_hp;
        sim.boulders.push(TerrainChunk {
            x: 1120.0,
            y: 900.0,
            vx: 500.0,
            vy: 0.0,
            half_w: 16.0,
            half_h: 14.0,
            radius: 16.0,
            mass: 2.0,
            material: Material::Stone,
            angle: 0.0,
            ang_vel: 2.0,
            hp: 90.0,
            max_hp: 90.0,
            life: 4.0,
            on_ground_time: 0.0,
            owner: 0,
            is_magma: false,
            is_ice: false,
            is_hurled: true,
            portal_tp_cd: 0.0,
                    tier: 1,
                });
        for _ in 0..4 {
            sim.step();
        }
        assert!(
            sim.boulders[0].vx < 0.0,
            "BarrierDome must physically deflect TerrainChunk, got vx={:.1}",
            sim.boulders[0].vx
        );
        assert!(
            sim.zones[0].barrier_hp < dome_hp_before_rock,
            "BarrierDome must lose HP when deflecting TerrainChunk"
        );
    }

    #[test]
    fn test_continuous_fluid_physics_oil_ignition_and_lava_water_stone() {
        // 1. Flat puddle spreading: Water spreads significantly wider than viscous Lava
        let mut sim = SimState::new(3501, ArenaMode::Sandbox, Biome::GrandMageSpire);
        sim.terrain.cells.fill(Material::Empty);
        sim.terrain.fill_rect(50, 300, 750, 320, Material::Stone);
        sim.fields.clear_particles();
        for _ in 0..32 {
            sim.fields.spawn_particle(1000.0, 1185.0, 0.0, 0.0, 12.0, ParticleKind::Water, -1);
            sim.fields.spawn_particle(2000.0, 1185.0, 0.0, 0.0, 12.0, ParticleKind::Lava, -1);
        }
        for _ in 0..36 {
            sim.step();
        }
        let (mut min_w, mut max_w) = (f32::MAX, f32::MIN);
        let (mut min_l, mut max_l) = (f32::MAX, f32::MIN);
        for i in 0..sim.fields.particle_count() {
            match sim.fields.pkind[i] {
                ParticleKind::Water => {
                    min_w = min_w.min(sim.fields.px[i]);
                    max_w = max_w.max(sim.fields.px[i]);
                }
                ParticleKind::Lava => {
                    min_l = min_l.min(sim.fields.px[i]);
                    max_l = max_l.max(sim.fields.px[i]);
                }
                _ => {}
            }
        }
        let span_w = max_w - min_w;
        let span_l = max_l - min_l;
        assert!(span_w > 40.0, "Water must spread into wide flat puddle, got span_w={span_w:.1}");
        assert!(span_w > span_l, "Low-viscosity Water ({span_w:.1}) must spread wider than viscous Lava ({span_l:.1})");

        // 2. Oil slows mage movement (0.48x) & jump (0.60x) and triggers chain detonation with Fire!
        sim.fields.clear_particles();
        sim.mages[0].x = 1200.0;
        sim.mages[0].y = 1200.0 - MAGE_RADIUS - 0.1;
        sim.mages[0].grounded = true;
        sim.mages[0].vx = 0.0;
        sim.mages[0].vy = 0.0;
        sim.mages[0].statuses.shield_hp = 0.0;
        sim.mages[1].x = 1800.0;
        sim.mages[1].y = 1200.0 - MAGE_RADIUS - 0.1;
        sim.mages[1].grounded = true;
        sim.mages[1].vx = 0.0;
        sim.mages[1].vy = 0.0;
        for k in 0..38 {
            sim.fields.spawn_particle(1180.0 + (k as f32) * 2.5, 1188.0, 0.0, 0.0, 12.0, ParticleKind::Oil, 1);
        }
        let mut run_inps = [MageInput::default(); 2];
        run_inps[0].move_dir = 1;
        run_inps[0].aim_target_x = 1400.0;
        run_inps[0].aim_target_y = 1100.0;
        run_inps[1].move_dir = 1;
        run_inps[1].aim_target_x = 2000.0;
        run_inps[1].aim_target_y = 1100.0;
        // Let oil density populate for 1 tick, then run on flat ground to steady-state speed
        sim.step();
        for _ in 0..15 {
            sim.step_with_inputs(&run_inps);
        }
        assert!(sim.mages[0].statuses.oiled > 0.0, "Standing in Oil puddle must apply Oiled status");
        assert!(
            (sim.mages[0].vx - 320.0 * 0.48).abs() < 2.0 && sim.mages[0].vx < sim.mages[1].vx * 0.55,
            "Oiled mage run speed must be slowed (~0.48x): oiled vx={:.1}, normal vx={:.1}",
            sim.mages[0].vx, sim.mages[1].vx
        );
        // Now verify jump impulse dampening (~0.60x)
        run_inps[0].jump = true;
        run_inps[1].jump = true;
        sim.step_with_inputs(&run_inps);
        assert!(
            sim.mages[0].vy > sim.mages[1].vy + 100.0,
            "Oiled mage jump impulse must be dampened (~0.60x): oiled vy={:.1}, normal vy={:.1}",
            sim.mages[0].vy, sim.mages[1].vy
        );

        // Chain detonation across connected Oil puddle from a single Fire spark at one edge
        sim.fields.clear_particles();
        for k in 0..38 {
            sim.fields.spawn_particle(1400.0 + (k as f32) * 3.0, 1188.0, 0.0, 0.0, 12.0, ParticleKind::Oil, 0);
        }
        sim.fields.spawn_particle(1402.0, 1185.0, 0.0, 0.0, 1.5, ParticleKind::Fire, 0);
        for _ in 0..4 {
            sim.step();
        }
        let oil_left = sim.fields.pkind.iter().filter(|&&k| k == ParticleKind::Oil).count();
        let fire_cnt = sim.fields.pkind.iter().filter(|&&k| k == ParticleKind::Fire).count();
        assert_eq!(oil_left, 0, "Connected Oil puddle must chain-detonate completely on Fire contact");
        assert!(fire_cnt >= 30, "Detonated Oil puddle must erupt into Fire, got {fire_cnt}");

        // 3. Lava + Water -> solid Material::Stone + Steam cloud
        sim.fields.clear_particles();
        for k in 0..10 {
            sim.fields.spawn_particle(900.0 + (k as f32) * 1.5, 900.0, 0.0, 0.0, 8.0, ParticleKind::Lava, -1);
            sim.fields.spawn_particle(902.0 + (k as f32) * 1.5, 900.0, 0.0, 0.0, 8.0, ParticleKind::Water, -1);
        }
        sim.step();
        let stone_formed = (0..10).any(|k| sim.terrain.material_at_world(900.0 + (k as f32) * 1.5, 900.0) == Material::Stone);
        let steam_cnt = sim.fields.pkind.iter().filter(|&&k| k == ParticleKind::Steam).count();
        assert!(stone_formed, "Lava + Water contact must solidify into Material::Stone");
        assert!(steam_cnt >= 10, "Lava + Water contact must erupt into a cloud of Steam (got {steam_cnt})");

        // 4. Smoke buoyancy (grav = -35) + wind transport
        sim.fields.clear_particles();
        sim.fields.add_wind_impulse(1600.0, 800.0, 140.0, 320.0, 0.0, 0.0);
        sim.fields.spawn_particle(1600.0, 800.0, 0.0, 0.0, 5.5, ParticleKind::Smoke, 0);
        for _ in 0..10 {
            sim.step();
        }
        assert_eq!(sim.fields.pkind[0], ParticleKind::Smoke);
        assert!(sim.fields.py[0] < 800.0, "Smoke must rise buoyantly (y={:.1})", sim.fields.py[0]);
        assert!(sim.fields.px[0] > 1605.0, "Smoke must drift strongly with wind (x={:.1})", sim.fields.px[0]);
    }

    #[test]
    fn test_24_new_runes_delivery_modifiers_triggers() {
        use crate::runes::{compile_spell, Rune};

        let cast_runes = |sim: &mut SimState, mid: usize, runes: &[Rune]| -> bool {
            sim.mages[mid].rune_buf.clear();
            sim.mages[mid].rune_buf.global_cd = 0.0;
            sim.mages[mid].rune_cooldowns = [0.0; Rune::COUNT];
            for &r in runes {
                sim.mages[mid].rune_buf.channel_cd = 0;
                if !sim.apply_live_rune_action(mid, (r as u8) + 3, 16) {
                    return false;
                }
            }
            sim.apply_live_rune_action(mid, 1, 16)
        };

        let make_flat = |seed: u64| -> SimState {
            let mut s = SimState::new(seed, ArenaMode::Duel1v1, Biome::GrandMageSpire);
            s.terrain.cells.fill(Material::Empty);
            s.terrain.fill_rect(20, 300, GRID_W - 20, 320, Material::Stone);
            s.fields.clear_particles();
            s
        };

        // 1. Meteor: drops 3-4 (5 with Split) projectiles from top edge over obstacle onto enemy!
        {
            let mut sim = make_flat(35001);
            sim.terrain.fill_rect(350, 100, 355, 300, Material::Stone); // tall pillar between mages
            sim.mages[0].x = 600.0;
            sim.mages[0].y = 1180.0;
            sim.mages[0].mana = 200.0;
            sim.mages[1].x = 2000.0;
            sim.mages[1].y = 1180.0;
            sim.mages[0].aim_x = 2000.0;
            sim.mages[0].aim_y = 1180.0;
            assert!(cast_runes(&mut sim, 0, &[Rune::Meteor, Rune::Split, Rune::Fire]));
            assert_eq!(sim.projectiles.len(), 5, "Meteor+Split must spawn 5 sky projectiles");
            assert!(sim.projectiles.iter().all(|p| p.y < 100.0 && (p.x - 2000.0).abs() < 120.0));
            let hp0 = sim.mages[1].hp;
            for _ in 0..140 {
                sim.step();
            }
            assert!(sim.mages[1].hp < hp0, "Meteor barrage must strike enemy behind stone pillar");
        }

        // 2. Tether: max 1 active, pulls enemy + conducts Lightning/Fire + Warp pins to wall!
        {
            let mut sim = make_flat(35002);
            sim.mages[0].x = 1000.0;
            sim.mages[0].y = 1180.0;
            sim.mages[0].mana = 220.0;
            sim.mages[1].x = 1180.0;
            sim.mages[1].y = 1180.0;
            sim.mages[0].aim_x = 1180.0;
            sim.mages[0].aim_y = 1180.0;
            assert!(cast_runes(&mut sim, 0, &[Rune::Tether, Rune::Fire]));
            for _ in 0..16 {
                sim.step();
            }
            assert_eq!(sim.tethers.len(), 1, "Tether hitting mage must create TetherLink");
            let hp_before_bolt = sim.mages[1].hp;
            // Casting a second Tether replaces previous (max 1 active per caster) + Lightning conducts!
            sim.mages[0].aim_x = 1180.0;
            sim.mages[0].aim_y = 1180.0;
            sim.mages[0].mana = 200.0;
            assert!(cast_runes(&mut sim, 0, &[Rune::Tether, Rune::Lightning]));
            for _ in 0..24 {
                sim.step();
            }
            assert_eq!(sim.tethers.len(), 1, "Max 1 active TetherLink per mage");
            assert!(sim.tethers[0].lightning_conduct > 0.0);
            assert!(sim.mages[1].hp < hp_before_bolt, "Lightning must conduct along TetherLink");
            // Elastic pull check: move enemy far away, tether pulls back!
            sim.mages[1].x = 1600.0;
            sim.mages[1].vx = 0.0;
            for _ in 0..5 {
                sim.step();
            }
            assert!(sim.mages[1].vx < -10.0, "Extended tether must physically pull enemy back toward caster");
        }

        // 3. Nova: expanding 30->190 (270 with Aoe) wave pushing enemy + hitting
        {
            let mut sim = make_flat(35003);
            sim.mages[0].x = 1000.0;
            sim.mages[0].y = 1180.0;
            sim.mages[0].mana = 200.0;
            sim.mages[1].x = 1230.0;
            sim.mages[1].y = 1180.0;
            assert!(cast_runes(&mut sim, 0, &[Rune::Nova, Rune::Aoe, Rune::ForcePush]));
            assert_eq!(sim.nova_waves.len(), 1);
            assert!((sim.nova_waves[0].max_r - 270.0).abs() < 1e-3);
            let x_before = sim.mages[1].x;
            for _ in 0..20 {
                sim.step();
            }
            assert!(sim.mages[1].x > x_before + 30.0, "Nova+Aoe must expand to 270 px and hurl enemy away");
        }

        // 4. Boomerang: outbound, hover 0.18s, curved return + double hit (outbound & inbound) + Gather!
        {
            let mut sim = make_flat(35004);
            let gy = 1200.0 - MAGE_RADIUS - 0.1;
            sim.mages[0].x = 900.0;
            sim.mages[0].y = gy;
            sim.mages[0].grounded = true;
            sim.mages[0].mana = 200.0;
            sim.mages[1].x = 1100.0;
            sim.mages[1].y = gy;
            sim.mages[1].grounded = true;
            sim.mages[0].aim_x = 1280.0;
            sim.mages[0].aim_y = gy;
            sim.fields.spawn_particle(1220.0, gy, 0.0, 0.0, 6.0, ParticleKind::Water, -1);
            assert!(cast_runes(&mut sim, 0, &[Rune::Boomerang, Rune::Gather, Rune::Ice]));
            let mut hits = 0;
            let mut prev_hp = sim.mages[1].hp;
            let mut saw_hover = false;
            let mut saw_return = false;
            for _ in 0..110 {
                sim.step();
                if sim.projectiles.iter().any(|p| p.kind == ProjectileKind::Boomerang && p.phase_state == 1) {
                    saw_hover = true;
                }
                if sim.projectiles.iter().any(|p| p.kind == ProjectileKind::Boomerang && p.phase_state == 2) {
                    saw_return = true;
                }
                if sim.mages[1].hp < prev_hp - 1.0 {
                    hits += 1;
                    prev_hp = sim.mages[1].hp;
                }
                sim.mages[1].vx = 0.0; // keep enemy in path for return test
                sim.mages[1].x = 1100.0;
                sim.mages[1].y = gy;
            }
            assert!(saw_hover && saw_return, "Boomerang must hover and enter return phase");
            assert!(hits >= 2, "Boomerang must be able to strike twice (outbound + return, got {hits})");
        }

        // 5. Prism: max 2 per caster, hp=45, life=8s, Beam splits into 3 refracted beams (-28, 0, +28 deg)!
        {
            let mut sim = make_flat(35005);
            sim.mages[0].x = 900.0;
            sim.mages[0].y = 1180.0;
            sim.mages[0].mana = 220.0;
            sim.mages[1].x = 1600.0;
            sim.mages[1].y = 1180.0;
            for k in 0..3 {
                sim.mages[0].aim_x = 1200.0 + (k as f32) * 80.0;
                sim.mages[0].aim_y = 950.0;
                assert!(cast_runes(&mut sim, 0, &[Rune::Prism, Rune::Fire]));
            }
            assert_eq!(sim.prisms.len(), 2, "Prism limit is max 2 active per mage");
            let px0 = sim.prisms[0].x;
            let py0 = sim.prisms[0].y;
            let px1 = sim.prisms[1].x;
            let py1 = sim.prisms[1].y;
            assert!((sim.prisms[0].hp - 45.0).abs() < 1e-4);
            assert!((sim.prisms[0].life - 8.0).abs() < 1e-3);
            // Move second prism away temporarily to test exact 1->3 split, OR test chain refraction!
            sim.prisms.pop();
            sim.beams.clear();
            sim.active_beams.clear();
            sim.mages[0].aim_x = px0;
            sim.mages[0].aim_y = py0;
            sim.mages[0].mana = 200.0;
            assert!(cast_runes(&mut sim, 0, &[Rune::Beam, Rune::Lightning]));
            for _ in 0..9 {
                sim.step_spells();
            }
            // 1 incoming beam + 3 refracted beams = 4 ActiveBeams!
            assert_eq!(sim.active_beams.len(), 4, "Beam hitting Prism must split into 3 beams (1 + 3 = 4 total)");
            let _ = (px1, py1);
        }

        // 6. Sticky + Delay + Proximity + Phase + Cluster + Sacrifice + OnShieldBreak
        {
            // Sticky: Bolt -> Sticky -> Fire -> Delay -> Shatter moves bomb with running mage!
            let mut sim = make_flat(35006);
            sim.mages[0].x = 900.0;
            sim.mages[0].y = 1180.0;
            sim.mages[0].mana = 220.0;
            sim.mages[1].x = 1040.0;
            sim.mages[1].y = 1180.0;
            sim.mages[0].aim_x = 1040.0;
            sim.mages[0].aim_y = 1180.0;
            assert!(cast_runes(&mut sim, 0, &[Rune::Bolt, Rune::Sticky, Rune::Fire, Rune::Delay, Rune::Shatter]));
            let mut inp = [MageInput::default(), MageInput::default()];
            inp[1].move_dir = 1;
            for _ in 0..20 {
                sim.step_with_inputs(&inp);
            }
            assert!(!sim.delayed.is_empty(), "Sticky impact must attach DelayedSegment");
            assert_eq!(sim.delayed[0].attached_mage, Some(1));
            let m1x_now = sim.mages[1].x;
            assert!(
                (sim.delayed[0].x - m1x_now).abs() < 30.0,
                "Sticky bomb must follow moving enemy: delayed=({}, {}, off=({}, {}), att={:?}), m1=({}, {})",
                sim.delayed[0].x, sim.delayed[0].y, sim.delayed[0].off_x, sim.delayed[0].off_y,
                sim.delayed[0].attached_mage, m1x_now, sim.mages[1].y
            );
            let hp_before_pop = sim.mages[1].hp;
            for _ in 0..45 {
                sim.step_with_inputs(&inp);
            }
            assert!(sim.mages[1].hp < hp_before_pop, "Sticky Delayed Shatter must detonate on moved enemy");

            // Proximity: misses direct body radius (dy = ~40 px), but <= 55 px triggers auto-detonation!
            let mut sim_px = make_flat(35007);
            sim_px.mages[0].x = 900.0;
            sim_px.mages[0].y = 1180.0;
            sim_px.mages[0].mana = 200.0;
            sim_px.mages[1].x = 1140.0;
            sim_px.mages[1].y = 1180.0;
            sim_px.mages[0].aim_x = 1140.0;
            sim_px.mages[0].aim_y = 1130.0; // aims 50 px above grounded enemy (outside body hit, inside 55 px prox!)
            assert!(cast_runes(&mut sim_px, 0, &[Rune::Bolt, Rune::Proximity, Rune::Aoe, Rune::Fire]));
            let hp_px = sim_px.mages[1].hp;
            for _ in 0..35 {
                sim_px.step();
            }
            assert!(sim_px.mages[1].hp < hp_px, "Proximity fuse <= 55 px must detonate near-miss bolt");

            // Phase: shoots straight THROUGH thick solid stone wall and applies 0.75x damage!
            let mut sim_ph = make_flat(35008);
            sim_ph.terrain.fill_rect(260, 200, 275, 300, Material::Stone); // solid wall around x=1040..1100
            sim_ph.mages[0].x = 950.0;
            sim_ph.mages[0].y = 1180.0;
            sim_ph.mages[0].mana = 200.0;
            sim_ph.mages[1].x = 1220.0;
            sim_ph.mages[1].y = 1180.0;
            sim_ph.mages[0].aim_x = 1220.0;
            sim_ph.mages[0].aim_y = 1180.0;
            assert!(cast_runes(&mut sim_ph, 0, &[Rune::Bolt, Rune::Phase, Rune::Fire]));
            let hp_ph = sim_ph.mages[1].hp;
            for _ in 0..40 {
                sim_ph.step();
            }
            let phase_dmg = hp_ph - sim_ph.mages[1].hp;

            // Compare against non-Phase Bolt->Fire with no wall (verifies ~0.75x power & that wall blocks normal Bolt):
            let mut sim_noph = make_flat(35008);
            sim_noph.mages[0].x = 950.0;
            sim_noph.mages[0].y = 1180.0;
            sim_noph.mages[0].mana = 200.0;
            sim_noph.mages[1].x = 1220.0;
            sim_noph.mages[1].y = 1180.0;
            sim_noph.mages[0].aim_x = 1220.0;
            sim_noph.mages[0].aim_y = 1180.0;
            assert!(cast_runes(&mut sim_noph, 0, &[Rune::Bolt, Rune::Fire]));
            let hp_noph = sim_noph.mages[1].hp;
            for _ in 0..40 {
                sim_noph.step();
            }
            let norm_dmg = hp_noph - sim_noph.mages[1].hp;
            assert!(
                phase_dmg > 15.0 && phase_dmg < norm_dmg * 0.85,
                "Phase bolt must pierce solid wall & deal 0.75x damage (phase={phase_dmg:.1} vs norm={norm_dmg:.1})"
            );

            // Cluster: spawns 4 sub-munitions upon impact!
            let mut sim_cl = make_flat(35009);
            sim_cl.mages[0].x = 900.0;
            sim_cl.mages[0].y = 1100.0;
            sim_cl.mages[0].mana = 200.0;
            sim_cl.mages[0].aim_x = 1100.0;
            sim_cl.mages[0].aim_y = 1195.0; // strike floor
            assert!(cast_runes(&mut sim_cl, 0, &[Rune::Bolt, Rune::Cluster, Rune::Fire]));
            let mut saw_4_sub = false;
            for _ in 0..35 {
                sim_cl.step();
                let kids = sim_cl.projectiles.iter().filter(|p| p.is_cluster_child).count();
                if kids == 4 {
                    saw_4_sub = true;
                    break;
                }
            }
            assert!(saw_4_sub, "Cluster detonation must spawn 4 falling sub-munitions");

            // Sacrifice (v4.2.0): -9% max_hp ignoring Shield, -32% segment mana, +28% power, AND anti-suicide at HP <= cost + 12% max_hp!
            let normal = compile_spell(&[Rune::Bolt, Rune::Fire]).unwrap();
            let sac = compile_spell(&[Rune::Bolt, Rune::Sacrifice, Rune::Fire]).unwrap();
            assert!((sac.mana_cost - normal.mana_cost * 0.68).abs() < 1e-3, "Sacrifice must cut segment mana by -32%");
            assert!((sac.segments[0].power_mult() - 1.28).abs() < 1e-4, "Sacrifice must boost power by +28%");
            let max_hp = sim_cl.mages[0].max_hp();
            let sac_t1 = 0.09 * max_hp;
            sim_cl.mages[0].hp = 200.0;
            sim_cl.mages[0].statuses.shield_hp = 50.0;
            sim_cl.mages[0].statuses.shield_timer = 3.0;
            sim_cl.mages[0].mana = 150.0;
            assert!(cast_runes(&mut sim_cl, 0, &[Rune::Bolt, Rune::Sacrifice, Rune::Fire]));
            assert!((sim_cl.mages[0].hp - (200.0 - sac_t1)).abs() < 1e-2, "Sacrifice must remove 9% max_hp ignoring Shield");
            assert!((sim_cl.mages[0].statuses.shield_hp - 50.0).abs() < 1e-3);
            sim_cl.mages[0].hp = sac_t1 + max_hp * 0.10;
            assert!(!cast_runes(&mut sim_cl, 0, &[Rune::Bolt, Rune::Sacrifice, Rune::Fire]), "Anti-suicide must block Sacrifice at HP <= cost + 12% max_hp");

            // OnShieldBreak: triggers ONLY when parent hits enemy Shield / BarrierDome / Reflect!
            let mut sim_sb = make_flat(35010);
            sim_sb.mages[0].x = 900.0;
            sim_sb.mages[0].y = 1180.0;
            sim_sb.mages[0].mana = 200.0;
            sim_sb.mages[1].x = 1080.0;
            sim_sb.mages[1].y = 1180.0;
            sim_sb.mages[0].aim_x = 1080.0;
            sim_sb.mages[0].aim_y = 1180.0;
            sim_sb.mages[1].statuses.shield_hp = 0.0;
            assert!(cast_runes(&mut sim_sb, 0, &[Rune::Bolt, Rune::Fire, Rune::OnShieldBreak, Rune::Acid]));
            for _ in 0..25 {
                sim_sb.step();
            }
            assert_eq!(sim_sb.mages[1].statuses.corroded, 0.0, "OnShieldBreak must NOT fire without Shield/Dome/Reflect");

            sim_sb.mages[1].statuses.shield_hp = 20.0;
            sim_sb.mages[1].statuses.shield_timer = 3.0;
            sim_sb.mages[0].mana = 200.0;
            sim_sb.mages[0].aim_x = sim_sb.mages[1].x;
            sim_sb.mages[0].aim_y = sim_sb.mages[1].y;
            assert!(cast_runes(&mut sim_sb, 0, &[Rune::Bolt, Rune::Fire, Rune::OnShieldBreak, Rune::Acid]));
            for _ in 0..25 {
                sim_sb.step();
            }
            assert!(sim_sb.mages[1].statuses.corroded > 0.0, "OnShieldBreak MUST trigger counter Acid when hitting Shield!");
        }
    }

    #[test]
    fn test_physical_sudden_death_lava_and_sky_wind() {
        // Floored biome: ObsidianMagmaRift spawns rising Lava during Sudden Death
        let mut sim_floor = SimState::new(77, ArenaMode::Duel1v1, Biome::ObsidianMagmaRift);
        sim_floor.time = SUDDEN_DEATH_START + 0.5;
        let lava_before = sim_floor.fields.pkind.iter().filter(|&&k| k == ParticleKind::Lava).count();
        for _ in 0..30 {
            sim_floor.step();
        }
        let lava_after = sim_floor.fields.pkind.iter().filter(|&&k| k == ParticleKind::Lava).count();
        assert!(
            lava_after > lava_before,
            "Physical Sudden Death must spawn rising Lava on floored biomes (before={lava_before}, after={lava_after})"
        );
        assert!(sim_floor.fields.particle_count() <= MAX_PARTICLES);

        // Sky Islands: ShatteredSkyIslands applies inward storm wind from arena edges
        let mut sim_sky = SimState::new(78, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim_sky.time = SUDDEN_DEATH_START + 1.0;
        sim_sky.mages[0].x = 120.0;
        sim_sky.mages[0].y = 700.0;
        sim_sky.mages[0].vx = 0.0;
        sim_sky.mages[1].x = WORLD_W - 120.0;
        sim_sky.mages[1].y = 700.0;
        sim_sky.mages[1].vx = 0.0;
        let mut gust_x_left = 0.0_f32;
        let mut gust_x_right = 0.0_f32;
        for _ in 0..20 {
            sim_sky.step();
            gust_x_left += sim_sky.mages[0].vx;
            gust_x_right += sim_sky.mages[1].vx;
        }
        assert!(gust_x_left > 10.0, "Left edge storm wind must push mage inward (+x), got {gust_x_left}");
        assert!(gust_x_right < -10.0, "Right edge storm wind must push mage inward (-x), got {gust_x_right}");
    }

    #[test]
    fn test_mana_crystal_spawn_shatter_grants_overcharge() {
        let mut sim = SimState::new(91, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        assert!(!sim.arcane_crystal.as_ref().map(|c| c.active).unwrap_or(false));
        // Advance time to trigger Arcane Crystal spawn at 18.0s
        sim.time = 18.05;
        sim.step();
        let c = sim.arcane_crystal.as_ref().expect("ArcaneCrystal should spawn at 18.0s");
        assert!(c.active);
        assert_eq!(c.hp, 85.0);

        // Shatter crystal via direct damage attribution to mage 0
        sim.mages[0].mana = 60.0;
        let shattered = sim.damage_arcane_crystal(Some(0), 95.0);
        assert!(shattered, "95 damage must shatter 85 HP ArcaneCrystal");
        assert!(!sim.arcane_crystal.as_ref().map(|c| c.active).unwrap_or(false));
        assert_eq!(sim.mages[0].crystals_shattered, 1);
        assert!(sim.mages[0].statuses.overcharge_timer >= 5.5, "Killer must receive Overcharge timer");
        assert!(sim.mages[0].statuses.overcharge_max_bonus >= 10.0, "Overcharge max mana must reach 160");
        assert!(sim.mages[0].mana >= 100.0, "Killer must receive +45 MP burst");
    }
    #[test]
    fn test_15_mythic_runes_physics_and_antispam() {
        use crate::rl::compute_live_action_mask;
        use crate::runes::Rune;

        // 1. Mimic blocked in mask before any enemy casts; unlocked after enemy casts!
        let mut sim = SimState::new(42, ArenaMode::Duel1v1, Biome::ALL[0]);
        sim.mages[0].x = 400.0;
        sim.mages[0].y = 500.0;
        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[1].x = 760.0;
        sim.mages[1].y = 500.0;
        sim.mages[1].mana = 200.0;
        sim.mages[0].rune_buf.runes.push(Rune::SelfCast);
        let mask_pre = compute_live_action_mask(&sim, 0);
        assert!(!mask_pre.rune[3 + Rune::Mimic as usize], "Mimic must be masked before enemy casts");

        // Enemy casts Bolt + Fire
        sim.mages[1].rune_buf.runes.push(Rune::Bolt);
        sim.mages[1].rune_buf.runes.push(Rune::Fire);
        sim.apply_live_rune_action(1, 1, 16);
        let mask_post = compute_live_action_mask(&sim, 0);
        assert!(mask_post.rune[3 + Rune::Mimic as usize], "Mimic must unlock after enemy casts");
        // Mage 0 casts Self -> Mimic (replays enemy spell at -35% mana, no recursion)
        sim.mages[0].rune_buf.runes.push(Rune::Mimic);
        let projs_before = sim.projectiles.len();
        sim.apply_live_rune_action(0, 1, 16);
        assert!(sim.projectiles.len() > projs_before, "Mimic should replay enemy Bolt+Fire");
        assert!(sim.mages[0].statuses.mimic_cd > 0.0);

        // 2. Obelisk: spawns turret (hp=65, max 1) and auto-fires at enemy
        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].aim_x = 520.0;
        sim.mages[0].aim_y = 460.0;
        sim.mages[0].rune_buf.runes.push(Rune::Obelisk);
        sim.mages[0].rune_buf.runes.push(Rune::Lightning);
        sim.apply_live_rune_action(0, 1, 16);
        assert_eq!(sim.obelisks.len(), 1);
        assert!(!compute_live_action_mask(&sim, 0).rune[3 + Rune::Obelisk as usize], "Obelisk max 1 masked");
        for _ in 0..70 {
            sim.step_with_inputs(&[MageInput::default(); 4]);
        }
        assert!(sim.obelisks[0].shots_left < 5 || sim.projectiles.len() > 0, "Obelisk should auto-fire");

        // 3. AstralEcho: spawns echo and replays after 1.1s without spawning a second echo
        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].rune_buf.runes.push(Rune::Bolt);
        sim.mages[0].rune_buf.runes.push(Rune::AstralEcho);
        sim.mages[0].rune_buf.runes.push(Rune::Ice);
        sim.apply_live_rune_action(0, 1, 16);
        assert_eq!(sim.astral_echoes.len(), 1);
        for _ in 0..75 {
            sim.step_with_inputs(&[MageInput::default(); 4]);
        }
        assert_eq!(sim.astral_echoes.len(), 0, "AstralEcho must fire and NOT recurse");

        // 4. BlackHole: eats solid terrain/chunks & builds absorbed_mass, then explodes Supernova
        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].aim_x = 600.0;
        sim.mages[0].aim_y = 580.0;
        sim.mages[0].rune_buf.runes.push(Rune::SelfCast);
        sim.mages[0].rune_buf.runes.push(Rune::BlackHole);
        sim.apply_live_rune_action(0, 1, 16);
        assert_eq!(sim.black_holes.len(), 1);
        for _ in 0..170 {
            sim.step_with_inputs(&[MageInput::default(); 4]);
        }
        assert!(sim.black_holes.is_empty(), "BlackHole should complete and detonate Supernova");

        // 5. Maelstrom: spawns tornado and mutates when exposed to Fire
        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].rune_buf.runes.push(Rune::SelfCast);
        sim.mages[0].rune_buf.runes.push(Rune::Fire);
        sim.mages[0].rune_buf.runes.push(Rune::Maelstrom);
        sim.apply_live_rune_action(0, 1, 16);
        assert_eq!(sim.maelstroms.len(), 1);
        for _ in 0..15 {
            sim.step_with_inputs(&[MageInput::default(); 4]);
        }
        assert_eq!(sim.maelstroms[0].element, 1, "Maelstrom + Fire should mutate into Fire Tornado");

        // 6. WorldSlash: 0.35s telegraph then slices solid terrain
        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].aim_angle = 0.0;
        sim.mages[0].aim_x = sim.mages[0].x + 300.0;
        sim.mages[0].aim_y = sim.mages[0].y;
        sim.mages[0].rune_buf.runes.push(Rune::SelfCast);
        sim.mages[0].rune_buf.runes.push(Rune::WorldSlash);
        sim.apply_live_rune_action(0, 1, 16);
        assert_eq!(sim.world_slashes.len(), 1);
        assert!(!sim.world_slashes[0].triggered);
        for _ in 0..25 {
            sim.step_with_inputs(&[MageInput::default(); 4]);
        }
        assert!(sim.world_slashes.is_empty() || sim.world_slashes[0].triggered);

        // 7. Portal: opens linked pair & teleports mage with 0.25s anti-pingpong CD
        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].aim_x = 900.0;
        sim.mages[0].aim_y = 480.0;
        sim.mages[0].rune_buf.runes.push(Rune::SelfCast);
        sim.mages[0].rune_buf.runes.push(Rune::Portal);
        sim.apply_live_rune_action(0, 1, 16);
        assert_eq!(sim.portals.len(), 1);
        let pax = sim.portals[0].ax;
        let pay = sim.portals[0].ay;
        let pbx = sim.portals[0].bx;
        sim.mages[1].x = pax;
        sim.mages[1].y = pay;
        sim.mages[1].statuses.portal_tp_cd = 0.0;
        sim.step_with_inputs(&[MageInput::default(); 4]);
        assert!((sim.mages[1].x - pbx).abs() < 60.0, "Portal should teleport mage to exit B");
        assert!(sim.mages[1].statuses.portal_tp_cd > 0.15, "Portal anti-pingpong CD must trigger");

        // 8. Rewind: self-cast restores 65% of lost HP & moves back
        let mut sim2 = SimState::new(7, ArenaMode::Duel1v1, Biome::ALL[0]);
        sim2.mages[0].x = 420.0;
        sim2.mages[0].y = 500.0;
        sim2.mages[0].hp = MAGE_MAX_HP;
        sim2.mages[0].mana = 200.0;
        sim2.mages[0].rune_buf.global_cd = 0.0;
        for _ in 0..160 {
            sim2.step_with_inputs(&[MageInput::default(); 4]);
        }
        sim2.mages[0].hp = 100.0;
        sim2.mages[0].x = 700.0;
        sim2.mages[0].mana = 200.0;
        sim2.mages[0].rune_buf.global_cd = 0.0;
        sim2.mages[0].rune_buf.runes.push(Rune::SelfCast);
        sim2.mages[0].rune_buf.runes.push(Rune::Rewind);
        sim2.apply_live_rune_action(0, 1, 16);
        assert!(sim2.mages[0].hp > 140.0, "Self->Rewind should restore 65% of lost HP");
        assert!(sim2.mages[0].healed_hp_total > 40.0, "Rewind heal must count in healed_hp_total");

        // 9. SpiritWalk, Domain, Devour, ChronoHaste, Golem, Architect, Solidify
        sim2.mages[0].mana = 200.0;
        sim2.mages[0].rune_buf.global_cd = 0.0;
        sim2.mages[0].rune_buf.runes.push(Rune::SelfCast);
        sim2.mages[0].rune_buf.runes.push(Rune::SpiritWalk);
        sim2.apply_live_rune_action(0, 1, 16);
        assert!(sim2.mages[0].statuses.spirit_walk_timer > 1.0);
        assert!(!compute_live_action_mask(&sim2, 0).rune[3 + Rune::SpiritWalk as usize]);

        sim2.mages[0].mana = 200.0;
        sim2.mages[0].rune_buf.global_cd = 0.0;
        sim2.mages[0].rune_buf.runes.push(Rune::SelfCast);
        sim2.mages[0].rune_buf.runes.push(Rune::ChronoHaste);
        sim2.apply_live_rune_action(0, 1, 16);
        assert!(sim2.mages[0].statuses.chrono_haste_timer > 2.5);
        assert!(!compute_live_action_mask(&sim2, 0).rune[3 + Rune::ChronoHaste as usize]);

        sim2.mages[0].mana = 200.0;
        sim2.mages[0].rune_buf.global_cd = 0.0;
        sim2.mages[0].rune_buf.runes.push(Rune::SelfCast);
        sim2.mages[0].rune_buf.runes.push(Rune::Devour);
        sim2.apply_live_rune_action(0, 1, 16);
        assert!(sim2.mages[0].statuses.devour_timer > 0.5);
        assert!(!compute_live_action_mask(&sim2, 0).rune[3 + Rune::Devour as usize]);

        sim2.mages[0].mana = 200.0;
        sim2.mages[0].rune_buf.global_cd = 0.0;
        sim2.mages[0].rune_buf.runes.push(Rune::SelfCast);
        sim2.mages[0].rune_buf.runes.push(Rune::Wind);
        sim2.mages[0].rune_buf.runes.push(Rune::Domain);
        sim2.apply_live_rune_action(0, 1, 16);
        assert_eq!(sim2.domains.len(), 1);
        assert_eq!(sim2.domains[0].elem, 1);

        sim2.mages[0].mana = 200.0;
        sim2.mages[0].rune_buf.global_cd = 0.0;
        sim2.mages[0].rune_buf.runes.push(Rune::SelfCast);
        sim2.mages[0].rune_buf.runes.push(Rune::Golem);
        sim2.apply_live_rune_action(0, 1, 16);
        assert_eq!(sim2.golems.len(), 1);
        assert!(!compute_live_action_mask(&sim2, 0).rune[3 + Rune::Golem as usize]);

        sim2.mages[0].mana = 200.0;
        sim2.mages[0].rune_buf.global_cd = 0.0;
        sim2.mages[0].aim_x = 640.0;
        sim2.mages[0].aim_y = 420.0;
        sim2.mages[0].rune_buf.runes.push(Rune::SelfCast);
        sim2.mages[0].rune_buf.runes.push(Rune::Architect);
        sim2.apply_live_rune_action(0, 1, 16);
        assert!(sim2.terrain.is_solid_world(640.0, 420.0), "Architect must build solid terrain");

        // Solidify converts water particles into TerrainChunks
        for k in 0..18 {
            sim2.fields.spawn_particle(
                520.0 + (k as f32) * 3.0,
                420.0,
                0.0,
                0.0,
                5.0,
                ParticleKind::Water,
                0,
            );
        }
        let b_before = sim2.boulders.len();
        sim2.mages[0].mana = 200.0;
        sim2.mages[0].rune_buf.global_cd = 0.0;
        sim2.mages[0].aim_x = 540.0;
        sim2.mages[0].aim_y = 420.0;
        sim2.mages[0].rune_buf.runes.push(Rune::SelfCast);
        sim2.mages[0].rune_buf.runes.push(Rune::Solidify);
        sim2.apply_live_rune_action(0, 1, 16);
        assert!(sim2.boulders.len() > b_before, "Solidify must convert fluid particles into TerrainChunks");
    }


    #[test]
    fn test_beam_clash_annihilation_overpower_and_payload_release() {
        use crate::runes::SpellFormula;

        // 1) Mutual annihilation of equal-power crossing beams:
        //    - No damage during 0.12s (7-tick) telegraph
        //    - Both beams cut off at clash point (1000, 400); mage behind clash takes ZERO damage
        //    - Rune payloads (Fire & Water) detonate at clash point (1000, 400)
        {
            let mut sim = SimState::new(37101, ArenaMode::Sandbox, Biome::ShatteredSkyIslands);
            sim.record_visual_events = true;
            // Clear terrain around test zone so nothing blocks beams
            sim.mages[0].x = 750.0;
            sim.mages[0].y = 400.0;
            sim.mages[0].aim_x = 1300.0;
            sim.mages[0].aim_y = 400.0;
            sim.mages[0].mana = 200.0;
            sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::Beam, Rune::Fire]);

            sim.mages[1].x = 1000.0;
            sim.mages[1].y = 220.0;
            sim.mages[1].aim_x = 1000.0;
            sim.mages[1].aim_y = 650.0;
            sim.mages[1].mana = 200.0;
            sim.mages[1].grimoire.slots[0] = SpellFormula::new(vec![Rune::Beam, Rune::Fire]);

            // Mage 2 stands BEHIND clash point (1000, 400) on mage 0's beam line
            sim.mages[2].x = 1220.0;
            sim.mages[2].y = 400.0;
            sim.mages[2].hp = 100.0;
            // Move mage 3 far away
            sim.mages[3].x = 2400.0;
            sim.mages[3].y = 200.0;

            assert!(sim.cast_spell(0, 0));
            assert!(sim.cast_spell(1, 0));

            // During telegraph (first 6 ticks): zero clash, zero damage
            for _ in 0..6 {
                sim.step_spells();
            }
            assert_eq!(sim.beam_clashes, 0, "Beams must still be telegraphing at tick 6");
            assert!((sim.mages[2].hp - 100.0).abs() < 1e-4, "Telegraph must deal 0 damage");

            let particles_before = sim.fields.particle_count();
            // Step through activation + entire active window (20 more ticks)
            for _ in 0..20 {
                sim.step_spells();
            }
            assert_eq!(sim.beam_clashes, 1, "Equal crossing beams must clash once");
            assert!(
                (sim.mages[2].hp - 100.0).abs() < 1e-4,
                "Mutually annihilated beam must NOT damage mage behind clash point (hp={})",
                sim.mages[2].hp
            );
            assert!(
                sim.fields.particle_count() > particles_before,
                "Beam clash must release shockwave/sparks and rune effects at clash point"
            );
            assert!(
                !sim.clash_flashes.is_empty() || sim.combat_log.iter().any(|e| e.text.contains("BEAM CLASH")),
                "GUI visual events must record BEAM CLASH!"
            );
        }

        // 2) Overpower by stronger beam (Amplify+Fire vs Fire):
        //    - Stronger beam punches through clash point to hit target behind,
        //      but with substantially reduced damage compared to an unblocked Amplify+Fire beam!
        let unblocked_dmg = {
            let mut sim = SimState::new(37102, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
            sim.mages[0].x = 750.0;
            sim.mages[0].y = 400.0;
            sim.mages[0].aim_x = 1220.0;
            sim.mages[0].aim_y = 400.0;
            sim.mages[0].mana = 200.0;
            sim.mages[0].grimoire.slots[0] =
                SpellFormula::new(vec![Rune::Beam, Rune::Amplify, Rune::Fire]);

            sim.mages[1].x = 1220.0;
            sim.mages[1].y = 400.0;
            sim.mages[1].hp = 100.0;

            assert!(sim.cast_spell(0, 0));
            // Verify single-hit invariant across the entire 0.22s (13-tick) active window!
            let mut hp_after_first_hit = 100.0;
            let mut hit_seen = false;
            for _ in 0..25 {
                sim.step_spells();
                if !hit_seen && sim.mages[1].hp < 100.0 {
                    hit_seen = true;
                    hp_after_first_hit = sim.mages[1].hp;
                } else if hit_seen {
                    assert!(
                        (sim.mages[1].hp - hp_after_first_hit).abs() < 1e-3,
                        "Beam must damage a target at most ONCE per cast, not every active tick (first={}, later={})",
                        hp_after_first_hit,
                        sim.mages[1].hp
                    );
                }
            }
            assert!(hit_seen, "Unblocked Beam must hit target after telegraph");
            100.0 - hp_after_first_hit
        };

        let overpowered_dmg = {
            let mut sim = SimState::new(37103, ArenaMode::Sandbox, Biome::ShatteredSkyIslands);
            sim.mages[0].x = 750.0;
            sim.mages[0].y = 400.0;
            sim.mages[0].aim_x = 1220.0;
            sim.mages[0].aim_y = 400.0;
            sim.mages[0].mana = 200.0;
            sim.mages[0].grimoire.slots[0] =
                SpellFormula::new(vec![Rune::Beam, Rune::Amplify, Rune::Fire]);

            // Mage 1 fires weaker un-amplified Beam crossing at (1000, 400)
            sim.mages[1].x = 1000.0;
            sim.mages[1].y = 220.0;
            sim.mages[1].aim_x = 1000.0;
            sim.mages[1].aim_y = 650.0;
            sim.mages[1].mana = 200.0;
            sim.mages[1].grimoire.slots[0] = SpellFormula::new(vec![Rune::Beam, Rune::Fire]);

            // Target mage 2 behind clash point
            sim.mages[2].x = 1220.0;
            sim.mages[2].y = 400.0;
            sim.mages[2].hp = 100.0;
            sim.mages[3].x = 2400.0;
            sim.mages[3].y = 200.0;

            assert!(sim.cast_spell(0, 0));
            assert!(sim.cast_spell(1, 0));
            for _ in 0..25 {
                sim.step_spells();
            }
            assert_eq!(sim.beam_clashes, 1, "Overpowering beams must register a Beam Clash");
            100.0 - sim.mages[2].hp
        };

        assert!(
            overpowered_dmg > 1.0,
            "Stronger Amplify beam must punch through weaker beam (dmg={overpowered_dmg})"
        );
        assert!(
            overpowered_dmg < unblocked_dmg * 0.55,
            "Beam Clash must substantially absorb damage (overpowered={overpowered_dmg:.2} vs unblocked={unblocked_dmg:.2})"
        );
    }

    #[test]
    fn test_16_rune_cast_mana_feasibility_with_mana_font_and_mythics() {
        use crate::runes::{compile_spell, valid_rune_mask, LiveRuneBuffer, MAX_SPELL_RUNES};

        // Helper: verify every rune in a 16-rune sequence passes valid_rune_mask step-by-step and CAST is enabled
        let verify_weave_and_cast = |seq: &[Rune], max_mana: f32, label: &str| -> f32 {
            assert_eq!(seq.len(), MAX_SPELL_RUNES, "{label} must be 16 runes");
            let mut buf = LiveRuneBuffer::default();
            for (idx, &r) in seq.iter().enumerate() {
                buf.channel_cd = 0;
                let mask = valid_rune_mask(&buf, max_mana, max_mana, false, MAX_SPELL_RUNES);
                assert!(
                    mask[3 + (r as usize)],
                    "{label}: rune #{idx} ({r:?}) blocked by valid_rune_mask at max_mana={max_mana}"
                );
                assert!(buf.push_rune(r, MAX_SPELL_RUNES));
            }
            buf.global_cd = 0.0;
            let final_mask = valid_rune_mask(&buf, max_mana, max_mana, false, MAX_SPELL_RUNES);
            assert!(
                final_mask[1],
                "{label}: CAST action must be allowed at max_mana={max_mana} (est={:.1})",
                buf.estimated_mana()
            );
            let comp = compile_spell(seq).expect("16-rune formula must compile");
            assert!(
                comp.mana_cost <= max_mana * 0.95 + 1e-3,
                "{label}: mana_cost={:.1} exceeds 0.95*max_mana ({:.1})",
                comp.mana_cost,
                max_mana * 0.95
            );
            comp.mana_cost
        };

        // 1a. 16-rune light formula on base 100 MP
        let light_16 = [
            Rune::Bolt, Rune::Accelerate, Rune::Wind,
            Rune::OnHit, Rune::Oil, Rune::Fire,
            Rune::Delay, Rune::Smoke, Rune::ForcePush,
            Rune::OnExpire, Rune::Water, Rune::Ice,
            Rune::Delay, Rune::Gather, Rune::Hurl, Rune::Transmute,
        ];
        let light_cost = verify_weave_and_cast(&light_16, 100.0, "16r Light (100 MP)");
        assert!(light_cost <= 95.0);

        // 1b. 16-rune Sacrifice formula on base 100 MP
        let sac_16 = [
            Rune::Bolt, Rune::Sacrifice, Rune::Fire, Rune::Oil,
            Rune::OnHit, Rune::Sacrifice, Rune::Lightning, Rune::Water,
            Rune::Delay, Rune::Sacrifice, Rune::Ice, Rune::FrostSpike,
            Rune::OnExpire, Rune::Sacrifice, Rune::Shatter, Rune::ForcePush,
        ];
        let sac_cost = verify_weave_and_cast(&sac_16, 100.0, "16r Sacrifice (100 MP)");
        assert!(sac_cost <= 95.0);

        // 2. Heavy 16-rune Mythic + updated Beam (+4 MP) formula under ManaFont Overcharge (160-185 MP)
        let mythic_beam_16 = [
            Rune::Beam, Rune::Aoe, Rune::WorldSlash,
            Rune::OnHit, Rune::AstralEcho, Rune::BlackHole,
            Rune::Delay, Rune::Maelstrom, Rune::Lightning,
            Rune::OnExpire, Rune::Obelisk, Rune::Fire,
            Rune::Delay, Rune::Zone, Rune::Acid, Rune::Ice,
        ];
        let mythic_cost = verify_weave_and_cast(&mythic_beam_16, 160.0, "16r Mythic+Beam (160 MP Overcharge)");
        assert!(mythic_cost <= 160.0 * 0.95);

        // Also verify real in-sim ManaFont Overcharge -> weaving & casting all 16 mythic runes!
        let mut sim = SimState::new(37104, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim.max_live_buffer_len = MAX_SPELL_RUNES;
        // Cast SelfCast -> Amplify -> ManaFont to enter Overcharge (max_mana = 185 MP)
        sim.mages[0].mana = 100.0;
        sim.mages[0].rune_buf.clear();
        for &r in &[Rune::SelfCast, Rune::Amplify, Rune::ManaFont] {
            sim.mages[0].rune_buf.channel_cd = 0;
            assert!(sim.apply_live_rune_action(0, (r as u8) + 3, MAX_SPELL_RUNES));
        }
        assert!(sim.apply_live_rune_action(0, 1, MAX_SPELL_RUNES));
        assert!(
            sim.mages[0].max_mana() >= 180.0,
            "Amplify+ManaFont must raise max_mana to 185 MP, got {}",
            sim.mages[0].max_mana()
        );
        sim.mages[0].mana = sim.mages[0].max_mana();
        sim.mages[0].rune_buf.global_cd = 0.0;

        for &r in &mythic_beam_16 {
            sim.mages[0].rune_buf.channel_cd = 0;
            assert!(
                sim.apply_live_rune_action(0, (r as u8) + 3, MAX_SPELL_RUNES),
                "In-sim weaving failed for mythic rune {r:?}"
            );
        }
        assert!(
            sim.apply_live_rune_action(0, 1, MAX_SPELL_RUNES),
            "In-sim CAST of 16-rune Mythic+Beam spell must succeed under ManaFont Overcharge"
        );
        assert!(
            !sim.active_beams.is_empty(),
            "Casting 16-rune Mythic+Beam must spawn an ActiveBeam"
        );
    }
    #[test]
    fn test_v372_projectile_mid_iteration_removal_and_multi_beam_clash_no_panic() {
        use crate::runes::SpellFormula;

        // 1. Exact regression for spells.rs:5313 panic (`len is 2, index is 2`):
        //    When projectile at index pi=2 is an Orb with Dispel or Solidify,
        //    pulsing inside step_projectiles must NOT shrink self.projectiles before writeback.
        for &disruptor in &[Rune::Dispel, Rune::Solidify] {
            let mut sim = SimState::new(37201, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
            sim.mages[0].x = 700.0;
            sim.mages[0].y = 420.0;
            sim.mages[0].aim_x = 1100.0;
            sim.mages[0].aim_y = 420.0;
            sim.mages[0].mana = 200.0;
            sim.mages[1].x = 1300.0;
            sim.mages[1].y = 420.0;
            sim.mages[1].aim_x = 700.0;
            sim.mages[1].aim_y = 420.0;
            sim.mages[1].mana = 200.0;

            // Enemy mage 1 spawns two RuneTrap / Orbit projectiles (indices 0 and 1)
            sim.mages[1].grimoire.slots[0] = SpellFormula::new(vec![Rune::Orbit, Rune::Fire]);
            assert!(sim.cast_spell(1, 0));
            sim.mages[1].rune_buf.global_cd = 0.0;
            sim.mages[1].grimoire.slots[1] = SpellFormula::new(vec![Rune::RuneTrap, Rune::Ice]);
            assert!(sim.cast_spell(1, 1));

            // Place enemy projectiles near (820, 420) so mage 0's Orb Dispel/Solidify removes them
            for p in &mut sim.projectiles {
                p.x = 820.0;
                p.y = 420.0;
                p.vx = 0.0;
                p.vy = 0.0;
            }
            let enemy_before = sim.projectiles.len();
            assert!(enemy_before >= 2, "Expected at least 2 enemy projectiles before Orb cast");

            // Mage 0 casts Orb + Dispel/Solidify (lands at index pi >= 2)
            sim.mages[0].aim_x = 820.0;
            sim.mages[0].aim_y = 420.0;
            sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::Orb, disruptor]);
            assert!(sim.cast_spell(0, 0));
            if let Some(last) = sim.projectiles.last_mut() {
                last.x = 820.0;
                last.y = 420.0;
                last.pulse_timer = 0.0; // Force immediate Orb pulse on very next tick!
            }

            // Stepping must never panic with `index out of bounds`
            for _ in 0..20 {
                sim.step();
            }
        }

        // 2. Multi-beam clash & removal in 1v1 (2+ active beams)
        {
            let mut sim = SimState::new(37202, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
            sim.mages[0].x = 760.0;
            sim.mages[0].y = 400.0;
            sim.mages[0].aim_x = 1240.0;
            sim.mages[0].aim_y = 400.0;
            sim.mages[0].mana = 200.0;
            sim.mages[1].x = 1000.0;
            sim.mages[1].y = 220.0;
            sim.mages[1].aim_x = 1000.0;
            sim.mages[1].aim_y = 620.0;
            sim.mages[1].mana = 200.0;

            sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::Beam, Rune::Fire, Rune::Dispel]);
            sim.mages[1].grimoire.slots[0] = SpellFormula::new(vec![Rune::Beam, Rune::Ice, Rune::Solidify]);
            assert!(sim.cast_spell(0, 0));
            assert!(sim.cast_spell(1, 0));
            assert!(sim.active_beams.len() >= 2);

            for _ in 0..35 {
                sim.step();
            }
            assert!(sim.beam_clashes >= 1, "1v1 crossing beams must clash without panic");
        }

        // 3. 4-Mage FFA multi-beam clash (4 crossing ActiveBeams + OnHit->Beam + Dispel/Solidify)
        {
            let mut sim = SimState::new(37203, ArenaMode::Ffa4, Biome::ShatteredSkyIslands);
            let coords = [
                (760.0, 400.0, 1240.0, 400.0),
                (1240.0, 400.0, 760.0, 400.0),
                (1000.0, 220.0, 1000.0, 620.0),
                (1000.0, 620.0, 1000.0, 220.0),
            ];
            let formulas = [
                vec![Rune::Beam, Rune::Amplify, Rune::Fire, Rune::Dispel],
                vec![Rune::Beam, Rune::Ice, Rune::Solidify],
                vec![Rune::Beam, Rune::Lightning, Rune::OnHit, Rune::Beam, Rune::Fire],
                vec![Rune::Beam, Rune::Amplify, Rune::Acid],
            ];
            for (idx, (&(x, y, ax, ay), f)) in coords.iter().zip(formulas.iter()).enumerate() {
                sim.mages[idx].x = x;
                sim.mages[idx].y = y;
                sim.mages[idx].aim_x = ax;
                sim.mages[idx].aim_y = ay;
                sim.mages[idx].mana = 200.0;
                sim.mages[idx].grimoire.slots[0] = SpellFormula::new(f.clone());
                assert!(sim.cast_spell(idx, 0));
            }
            assert!(sim.active_beams.len() >= 4, "All 4 FFA mages must spawn ActiveBeams");

            for _ in 0..45 {
                sim.step();
            }
            assert!(sim.beam_clashes >= 1, "4-Mage FFA crossing beams must clash and expire cleanly");
        }
    }

    #[test]
    fn test_invisible_arena_walls_prevent_offscreen_stuck() {
        // 1. Extreme impulse into left wall, right wall, and ceiling on GrandMageSpire
        {
            let mut sim = SimState::new(37301, ArenaMode::Duel1v1, Biome::GrandMageSpire);
            // Clear a strip near top-left and top-right so terrain doesn't block before the invisible walls
            let mut d = Vec::new();
            sim.terrain.carve_crater(60.0, 80.0, 90.0, 255, &mut d);
            sim.terrain.carve_crater(WORLD_W - 60.0, 80.0, 90.0, 255, &mut d);

            // Launch mage 0 hard into top-left corner (vx = -3000, vy = -3000)
            sim.mages[0].x = 80.0;
            sim.mages[0].y = 80.0;
            sim.mages[0].vx = -3000.0;
            sim.mages[0].vy = -3000.0;

            // Launch mage 1 hard into top-right corner (vx = +3000, vy = -3000)
            sim.mages[1].x = WORLD_W - 80.0;
            sim.mages[1].y = 80.0;
            sim.mages[1].vx = 3000.0;
            sim.mages[1].vy = -3000.0;

            for _ in 0..15 {
                sim.step();
                for m in &sim.mages {
                    assert!(m.alive);
                    assert!(
                        m.x >= BORDER_MARGIN && m.x <= WORLD_W - BORDER_MARGIN,
                        "Mage {} escaped horizontal walls: x={}",
                        m.id, m.x
                    );
                    assert!(
                        m.y >= BORDER_MARGIN && m.y <= sim.terrain.playable_max_y(),
                        "Mage {} escaped vertical bounds: y={}",
                        m.id, m.y
                    );
                }
            }

            // Verify both mages bounced inward and can freely move away from the walls
            let x0_before = sim.mages[0].x;
            let x1_before = sim.mages[1].x;
            for _ in 0..12 {
                let mut inps = [MageInput::default(); 2];
                inps[0].move_dir = 1;
                inps[1].move_dir = -1;
                sim.step_with_inputs(&inps);
            }
            assert!(
                sim.mages[0].x > x0_before + 15.0,
                "Mage 0 must move freely off left wall: before={x0_before}, after={}",
                sim.mages[0].x
            );
            assert!(
                sim.mages[1].x < x1_before - 15.0,
                "Mage 1 must move freely off right wall: before={x1_before}, after={}",
                sim.mages[1].x
            );
        }

        // 2. Warp, Portal, and SpiritWalk aimed outside map edges (-200, -200) and (WORLD_W + 200, -200)
        {
            let mut sim = SimState::new(37302, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
            // Warp toward (-200, -200)
            sim.mages[0].x = 220.0;
            sim.mages[0].y = 220.0;
            sim.mages[0].aim_x = -200.0;
            sim.mages[0].aim_y = -200.0;
            sim.mages[0].mana = 200.0;
            sim.mages[0].grimoire.slots[0] = SpellFormula::new(vec![Rune::SelfCast, Rune::Warp]);
            assert!(sim.cast_spell(0, 0));
            sim.step();
            assert!(sim.mages[0].x >= BORDER_MARGIN && sim.mages[0].x <= WORLD_W - BORDER_MARGIN);
            assert!(sim.mages[0].y >= BORDER_MARGIN);

            // Portal with out-of-bounds exit (WORLD_W + 200, -200)
            sim.portals.push(PortalPair {
                owner: 0,
                ax: sim.mages[0].x,
                ay: sim.mages[0].y,
                bx: WORLD_W + 200.0,
                by: -200.0,
                radius: 30.0,
                life: 4.0,
                max_life: 4.0,
                tier: 1,
            });
            sim.mages[0].statuses.portal_tp_cd = 0.0;
            sim.step();
            assert!(
                sim.mages[0].x >= BORDER_MARGIN && sim.mages[0].x <= WORLD_W - BORDER_MARGIN,
                "Portal exit must clamp inside arena X: x={}",
                sim.mages[0].x
            );
            assert!(
                sim.mages[0].y >= BORDER_MARGIN,
                "Portal exit must clamp below ceiling: y={}",
                sim.mages[0].y
            );

            // SpiritWalk expiring at extreme edge (-200, -200)
            sim.mages[1].x = -200.0;
            sim.mages[1].y = -200.0;
            sim.mages[1].vx = -3000.0;
            sim.mages[1].vy = -3000.0;
            sim.mages[1].statuses.spirit_walk_timer = FIXED_DT * 0.5;
            sim.step();
            assert!(
                sim.mages[1].x >= BORDER_MARGIN && sim.mages[1].x <= WORLD_W - BORDER_MARGIN,
                "SpiritWalk exit must clamp inside arena X: x={}",
                sim.mages[1].x
            );
            assert!(
                sim.mages[1].y >= BORDER_MARGIN,
                "SpiritWalk exit must clamp below ceiling: y={}",
                sim.mages[1].y
            );
        }

        // 3. Shattered Sky Islands: falling into the abyss below WORLD_H + 24 cleanly triggers Void KO
        {
            let mut sim = SimState::new(37303, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
            sim.mages[0].x = 400.0;
            sim.mages[0].y = WORLD_H + 30.0;
            sim.mages[0].vy = 400.0;
            sim.step();
            assert!(!sim.mages[0].alive, "Falling into abyss on Shattered Sky Islands must trigger Void KO");
            assert_eq!(sim.mages[0].hp, 0.0);
        }
    }

    #[test]
    fn test_void_ko_over_abyss_on_grand_mage_spire_and_all_biomes() {
        // 1. Grand Mage Spire: solid bedrock holds Mage 0; open side abyss lets Mage 1 fall freely to Void KO
        {
            let mut sim = SimState::new(37501, ArenaMode::Duel1v1, Biome::GrandMageSpire);
            sim.record_visual_events = true;

            // Mage 0 above solid central Bedrock (gx 100..700 => x 400..2800, top at gy=360 => y=1440)
            sim.mages[0].x = 1600.0;
            sim.mages[0].y = 1400.0;
            sim.mages[0].vx = 0.0;
            sim.mages[0].vy = 0.0;

            // Mage 1 over open left side abyss (x = 120 < 400, zero Bedrock beneath)
            sim.mages[1].x = 120.0;
            sim.mages[1].y = 1350.0;
            sim.mages[1].vx = 0.0;
            sim.mages[1].vy = 0.0;

            // Also drop a Golem and TerrainChunk over the same open side abyss
            sim.golems.push(GolemEntity {
                owner: 0,
                team: 0,
                x: 120.0,
                y: 1480.0,
                vx: 0.0,
                vy: 100.0,
                radius: 22.0,
                hp: 120.0,
                max_hp: 120.0,
                life: 10.0,
                max_life: 10.0,
                material: Material::Stone,
                grounded: false,
                attack_cd: 0.0,
                cast_seq: 0,
            tier: 1,
            });
            sim.boulders.push(TerrainChunk {
                x: 160.0,
                y: 1480.0,
                vx: 0.0,
                vy: 100.0,
                half_w: 14.0,
                half_h: 12.0,
                radius: 16.0,
                mass: 2.0,
                material: Material::Stone,
                angle: 0.0,
                ang_vel: 0.0,
                hp: 80.0,
                max_hp: 80.0,
                life: 10.0,
                on_ground_time: 0.0,
                owner: 0,
                is_magma: false,
                is_ice: false,
                is_hurled: false,
                portal_tp_cd: 0.0,
                    tier: 1,
                });

            let mut passed_playable_max_y = false;
            for _ in 0..120 {
                sim.step();
                if sim.mages[1].alive && sim.mages[1].y > sim.terrain.playable_max_y() + 10.0 {
                    passed_playable_max_y = true;
                }
                if !sim.mages[1].alive && sim.golems.is_empty() && sim.boulders.is_empty() {
                    break;
                }
            }

            assert!(
                sim.mages[0].alive && sim.mages[0].grounded && sim.mages[0].y < 1440.0,
                "Mage 0 must stand solidly on Bedrock on Grand Mage Spire: alive={}, grounded={}, y={}",
                sim.mages[0].alive, sim.mages[0].grounded, sim.mages[0].y
            );
            assert!(
                passed_playable_max_y,
                "Mage 1 over side abyss must fall past playable_max_y instead of floating on invisible floor"
            );
            assert!(
                !sim.mages[1].alive && sim.mages[1].hp == 0.0,
                "Mage 1 falling into side abyss on Grand Mage Spire must trigger Void KO: alive={}, y={}",
                sim.mages[1].alive, sim.mages[1].y
            );
            assert!(
                sim.combat_log.iter().any(|e| e.text.contains("VOID KO")),
                "Void KO must push a GUI event log entry when record_visual_events is true"
            );
            assert!(
                sim.golems.is_empty(),
                "Golem falling into side abyss below WORLD_H + 24 must despawn cleanly"
            );
            assert!(
                sim.boulders.is_empty(),
                "TerrainChunk falling into side abyss below WORLD_H + 24 must despawn cleanly"
            );
        }

        // 2. Universal Void KO on ALL 5 biomes (including living mages in SpiritWalk)
        for (bi, &biome) in Biome::ALL.iter().enumerate() {
            let mut sim = SimState::new(37510 + bi as u64, ArenaMode::Duel1v1, biome);
            sim.record_visual_events = true;
            sim.mages[0].x = 80.0;
            sim.mages[0].y = WORLD_H + 30.0;
            sim.mages[0].vy = 300.0;

            sim.mages[1].x = WORLD_W - 80.0;
            sim.mages[1].y = WORLD_H + 30.0;
            sim.mages[1].vy = 300.0;
            sim.mages[1].statuses.spirit_walk_timer = 2.0;

            sim.step();

            assert!(
                !sim.mages[0].alive && sim.mages[0].hp == 0.0,
                "Biome {:?}: normal mage below WORLD_H + 24 must get Void KO",
                biome
            );
            assert!(
                !sim.mages[1].alive && sim.mages[1].hp == 0.0,
                "Biome {:?}: SpiritWalk mage below WORLD_H + 24 must get Void KO",
                biome
            );
        }

        // 3. Invisible side walls (BORDER_MARGIN) and ceiling remain active and non-sticky
        {
            let mut sim = SimState::new(37520, ArenaMode::Duel1v1, Biome::GrandMageSpire);
            sim.mages[0].x = 50.0;
            sim.mages[0].y = 50.0;
            sim.mages[0].vx = -2500.0;
            sim.mages[0].vy = -2500.0;

            sim.mages[1].x = WORLD_W - 50.0;
            sim.mages[1].y = 50.0;
            sim.mages[1].vx = 2500.0;
            sim.mages[1].vy = -2500.0;

            for _ in 0..10 {
                sim.step();
                for m in &sim.mages {
                    assert!(m.alive);
                    assert!(m.x >= BORDER_MARGIN && m.x <= WORLD_W - BORDER_MARGIN);
                    assert!(m.y >= BORDER_MARGIN);
                }
            }
            let x0 = sim.mages[0].x;
            let x1 = sim.mages[1].x;
            for _ in 0..12 {
                let mut inps = [MageInput::default(); 2];
                inps[0].move_dir = 1;
                inps[1].move_dir = -1;
                sim.step_with_inputs(&inps);
            }
            assert!(sim.mages[0].x > x0 + 15.0, "Left wall must remain non-sticky");
            assert!(sim.mages[1].x < x1 - 15.0, "Right wall must remain non-sticky");
        }
    }
    #[test]
    fn test_v380_seven_biomes_symmetry_and_melting_glacier() {
        use crate::sim::{ArenaMode, Biome, Material, SimState, WORLD_W};

        assert_eq!(Biome::ALL.len(), 7, "RuneForge v3.8.0 must expose all 7 biomes");

        for &biome in &Biome::ALL {
            let sim = SimState::new(3807, ArenaMode::Ffa4, biome);
            assert_eq!(sim.mages.len(), 4);
            for (i, m) in sim.mages.iter().enumerate() {
                assert!(m.alive, "Mage {i} must spawn alive on {:?}", biome);
                assert!(
                    m.x > 60.0 && m.x < WORLD_W - 60.0,
                    "Mage {i} spawn X out of bounds on {:?}",
                    biome
                );
                assert!(
                    !sim.terrain.is_solid_world(m.x, m.y),
                    "Mage {i} spawned inside solid terrain on {:?}",
                    biome
                );
            }
        }

        // Frozen Glacier Citadel: verify Ice bridge presence, left-right symmetry, and melting under Fire
        let mut glacier = SimState::new(3808, ArenaMode::Duel1v1, Biome::FrozenGlacierCitadel);
        let ice_before = glacier.terrain.cells.iter().filter(|&&c| c == Material::Ice).count();
        assert!(ice_before > 200, "Frozen Glacier Citadel must contain substantial meltable Ice bridges, found {ice_before}");
        let mut sym_matches = 0usize;
        let mut sym_total = 0usize;
        for gy in 0..crate::sim::GRID_H {
            for gx in 0..(crate::sim::GRID_W / 2) {
                let l = glacier.terrain.get(gx, gy);
                let r = glacier.terrain.get(crate::sim::GRID_W - 1 - gx, gy);
                if l != Material::Empty || r != Material::Empty {
                    sym_total += 1;
                    if l == r {
                        sym_matches += 1;
                    }
                }
            }
        }
        assert!(
            sym_matches as f32 / sym_total.max(1) as f32 > 0.98,
            "Frozen Glacier Citadel must be Left<->Right symmetric ({sym_matches}/{sym_total})"
        );
        // Melt ice around an ice cell using lava/fire thermal pass
        if let Some(ice_idx) = glacier.terrain.cells.iter().position(|&c| c == Material::Ice) {
            let ix = (ice_idx % crate::sim::GRID_W) as f32 * CELL_SIZE + CELL_SIZE * 0.5;
            let iy = (ice_idx / crate::sim::GRID_W) as f32 * CELL_SIZE + CELL_SIZE * 0.5;
            let mut debris = Vec::new();
            glacier.terrain.carve_crater(ix, iy, 38.0, 200, &mut debris);
            let ice_after = glacier.terrain.cells.iter().filter(|&&c| c == Material::Ice).count();
            assert!(ice_after < ice_before, "Glacier ice bridges must be destructible/meltable");
        }

        // Obsidian Prism Sanctum: verify Metal columns & Bedrock anchors
        let sanctum = SimState::new(3809, ArenaMode::Duel1v1, Biome::ObsidianPrismSanctum);
        let metal_cnt = sanctum.terrain.cells.iter().filter(|&&c| c == Material::Metal).count();
        assert!(metal_cnt > 150, "Obsidian Prism Sanctum must contain vertical Metal columns, found {metal_cnt}");
    }

    #[test]
    fn test_v384_shield_protects_wall_slam_fluids_water_lightning_and_chunks() {
        // 1. Wall Slam absorbed by Shield (HP untouched while shield absorbs, shield drops)
        let mut sim = SimState::new(38401, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim.mages[1].x = 640.0;
        sim.mages[1].y = 940.0;
        sim.mages[1].statuses.shield_hp = 90.0;
        sim.mages[1].statuses.shield_timer = 4.0;
        sim.mages[1].shield_tier = 2;
        sim.mages[1].vx = -650.0;
        sim.mages[1].last_knockback_time = sim.time;
        sim.mages[1].last_hit_by = Some(0);
        let hp_before = sim.mages[1].hp;
        for _ in 0..5 {
            sim.step();
        }
        assert_eq!(sim.mages[1].hp, hp_before, "Active Shield must absorb Wall Slam without HP loss");
        assert!(sim.mages[1].statuses.shield_hp < 90.0, "Wall Slam must consume Shield HP");

        // 2. TerrainChunk kinetic impact absorbed by Shield (HP untouched, chunk bounces)
        let mut sim_c = SimState::new(38402, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim_c.mages[1].x = 1200.0;
        sim_c.mages[1].y = 900.0;
        sim_c.mages[1].statuses.shield_hp = 100.0;
        sim_c.mages[1].statuses.shield_timer = 4.0;
        sim_c.mages[1].shield_tier = 2;
        sim_c.boulders.push(TerrainChunk {
            x: 1150.0,
            y: 900.0,
            vx: 520.0,
            vy: 0.0,
            half_w: 16.0,
            half_h: 16.0,
            radius: 16.0,
            mass: 1.5,
            material: Material::Stone,
            angle: 0.0,
            ang_vel: 0.0,
            hp: 100.0,
            max_hp: 100.0,
            life: 4.0,
            on_ground_time: 0.0,
            owner: 0,
            is_magma: false,
            is_ice: false,
            is_hurled: true,
            portal_tp_cd: 0.0,
                    tier: 1,
                });
        let hp_c = sim_c.mages[1].hp;
        for _ in 0..8 {
            sim_c.step();
        }
        assert_eq!(sim_c.mages[1].hp, hp_c, "Active Shield must protect HP from hurled TerrainChunk");
        assert!(sim_c.mages[1].statuses.shield_hp < 100.0, "TerrainChunk must drain Shield HP");

        // 3. Water / Acid / Lava / Oil fluids + status isolation + knockback damping
        let mut sim_f = SimState::new(38403, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let (x1, y1) = (sim_f.mages[1].x, sim_f.mages[1].y);
        sim_f.mages[1].statuses.shield_hp = 120.0;
        sim_f.mages[1].statuses.shield_timer = 5.0;
        sim_f.mages[1].shield_tier = 4;
        for k in 0..18 {
            let off = (k as f32 - 9.0) * 0.6;
            sim_f.fields.spawn_particle(x1 + off, y1, 0.0, 0.0, 8.0, ParticleKind::Water, 0);
            sim_f.fields.spawn_particle(x1 + off, y1, 0.0, 0.0, 8.0, ParticleKind::Oil, 0);
            sim_f.fields.spawn_particle(x1 + off, y1, 0.0, 0.0, 8.0, ParticleKind::Acid, 0);
            sim_f.fields.spawn_particle(x1 + off, y1, 0.0, 0.0, 8.0, ParticleKind::Lava, 0);
        }
        let hp_f = sim_f.mages[1].hp;
        for _ in 0..20 {
            sim_f.step();
        }
        assert_eq!(sim_f.mages[1].hp, hp_f, "Active Shield must absorb Water/Oil/Acid/Lava without HP loss");
        assert!(sim_f.mages[1].statuses.shield_hp < 120.0, "Acid/Lava contact must drain Shield HP");
        assert_eq!(sim_f.mages[1].statuses.wet, 0.0, "Intact Shield must block Wet");
        assert_eq!(sim_f.mages[1].statuses.oiled, 0.0, "Intact Shield must block Oiled");
        assert_eq!(sim_f.mages[1].statuses.corroded, 0.0, "Intact Shield must block Acid/Corroded");
        assert!((sim_f.mages[1].shield_fluid_kb_mult() - 0.50).abs() < 1e-4, "4x Shield must cut fluid knockback by 50%");

        // 4. Water + Lightning conduction absorbed by Shield (HP untouched!)
        let mut sim_wl = SimState::new(38404, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let (wx, wy) = (sim_wl.mages[1].x, sim_wl.mages[1].y);
        sim_wl.mages[1].statuses.shield_hp = 120.0;
        sim_wl.mages[1].statuses.shield_timer = 5.0;
        sim_wl.mages[1].shield_tier = 3;
        for k in 0..16 {
            sim_wl.fields.spawn_particle(wx - 40.0 + k as f32 * 4.0, wy, 0.0, 0.0, 8.0, ParticleKind::Water, 0);
        }
        sim_wl.step();
        let hp_wl = sim_wl.mages[1].hp;
        let sh_wl = sim_wl.mages[1].statuses.shield_hp;
        let hits = sim_wl.trigger_lightning_strike(wx - 36.0, wy, 36.0, Some(0));
        assert!(hits >= 1, "Water + Lightning must conduct to target mage");
        assert_eq!(sim_wl.mages[1].hp, hp_wl, "Active Shield must absorb conducted Water+Lightning damage first");
        assert!(sim_wl.mages[1].statuses.shield_hp < sh_wl, "Conducted Water+Lightning must drain Shield HP");

        // 5. Honest bypasses: Sacrifice and Void KO still ignore Shield!
        let mut sim_b = SimState::new(38405, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim_b.mages[0].statuses.shield_hp = 150.0;
        sim_b.mages[0].statuses.shield_timer = 5.0;
        sim_b.mages[0].shield_tier = 4;
        sim_b.mages[0].mana = 150.0;
        let hp_sac_before = sim_b.mages[0].hp;
        let sac_t1 = 0.09 * sim_b.mages[0].max_hp();
        sim_b.mages[0].rune_buf.runes = vec![Rune::Bolt, Rune::Sacrifice, Rune::Fire];
        assert!(sim_b.apply_live_rune_action(0, 1, crate::runes::MAX_SPELL_RUNES), "Sacrifice cast should succeed");
        assert!((sim_b.mages[0].hp - (hp_sac_before - sac_t1)).abs() < 1e-2, "Sacrifice must ignore Shield");
        assert!((sim_b.mages[0].statuses.shield_hp - 150.0).abs() < 1e-3, "Sacrifice must not drain Shield");

        // Void KO ignores Shield
        sim_b.mages[1].statuses.shield_hp = 150.0;
        sim_b.mages[1].statuses.shield_timer = 5.0;
        sim_b.mages[1].shield_tier = 4;
        sim_b.mages[1].y = WORLD_H + 30.0;
        sim_b.step();
        assert!(!sim_b.mages[1].alive && sim_b.mages[1].hp == 0.0, "Void KO must still kill through Shield");
    }

    #[test]
    fn test_v460_headless_zero_visual_events_and_spellcraft_vfx() {
        use crate::runes::{Rune, MAX_SPELL_RUNES, RUNE_ACTION_POP};
        let act_of = |r: Rune| -> u8 { 3 + (r as u8) };
        let do_act = |sim: &mut SimState, act: u8| -> bool {
            sim.mages[0].rune_buf.channel_cd = 0;
            sim.apply_live_rune_action(0, act, MAX_SPELL_RUNES)
        };

        // 1. Headless mode MUST allocate/record ZERO visual events across Weave/POP/CLEAR/CAST/Warp/Damage/Heal/ShieldBreak
        let mut h = SimState::new(4601, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        assert!(!h.record_visual_events, "Headless SimState must default to record_visual_events = false");
        assert_eq!(h.visual_events.capacity(), 0, "Headless visual_events must not pre-allocate");
        h.mages[0].mana = 200.0;
        h.mages[0].hp = 200.0;
        assert!(do_act(&mut h, act_of(Rune::Bolt)));
        assert!(do_act(&mut h, act_of(Rune::Fire)));
        assert!(do_act(&mut h, RUNE_ACTION_POP));
        assert!(do_act(&mut h, 2)); // CLEAR
        assert!(do_act(&mut h, act_of(Rune::SelfCast)));
        assert!(do_act(&mut h, act_of(Rune::Heal)));
        assert!(do_act(&mut h, 1)); // CAST Heal
        h.mages[1].statuses.shield_hp = 25.0;
        h.mages[1].shield_tier = 3;
        h.apply_damage(1, Some(0), 60.0);
        assert!(h.visual_events.is_empty(), "Headless must emit ZERO visual events");
        assert_eq!(h.visual_events.capacity(), 0, "Headless must make ZERO visual_events allocations");

        // 2. GUI mode (record_visual_events = true) emits rich metadata for Weave, POP, CLEAR, CAST, Warp, ShieldBreak & Damage/Heal
        let mut g = SimState::new(4602, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        g.record_visual_events = true;
        g.mages[0].mana = 200.0;
        g.mages[0].hp = 200.0;
        assert!(do_act(&mut g, act_of(Rune::Bolt)));
        assert!(do_act(&mut g, act_of(Rune::Fire)));
        assert!(do_act(&mut g, act_of(Rune::Fire))); // T2 resonance
        assert!(g.visual_events.iter().any(|ev| matches!(
            ev,
            VisualEvent::RuneWeave { rune: Rune::Fire, buf_len: 3, tier: 2, .. }
        )), "Weave must emit RuneWeave with resonance tier=2 and buf_len=3");

        assert!(do_act(&mut g, RUNE_ACTION_POP));
        assert!(g.visual_events.iter().any(|ev| matches!(
            ev,
            VisualEvent::RunePop { rune: Rune::Fire, buf_len_after: 2, .. }
        )), "POP must emit RunePop with popped rune and buf_len_after=2");

        assert!(do_act(&mut g, 2)); // CLEAR
        assert!(g.visual_events.iter().any(|ev| matches!(
            ev,
            VisualEvent::SpellClear { count: 2, .. }
        )), "CANCEL/CLEAR must emit SpellClear with count=2");

        // CAST Self -> Heal x2
        assert!(do_act(&mut g, act_of(Rune::SelfCast)));
        assert!(do_act(&mut g, act_of(Rune::Heal)));
        assert!(do_act(&mut g, act_of(Rune::Heal)));
        assert!(do_act(&mut g, 1));
        assert!(g.visual_events.iter().any(|ev| matches!(
            ev,
            VisualEvent::SpellCast { rune_count: 3, max_tier: 2, .. }
        )), "CAST must emit SpellCast with rune_count=3 and max_tier=2");
        assert!(g.visual_events.iter().any(|ev| matches!(
            ev,
            VisualEvent::CombatNumber { kind: 1, amount, .. } if *amount >= 40.0
        )), "Heal must emit CombatNumber(kind=1) with healed amount");

        // Warp telemetry (to_x, to_y with dist >= 24px)
        g.mages[0].rune_buf.global_cd = 0.0;
        g.mages[0].mana = 200.0;
        let ox = g.mages[0].x;
        let oy = g.mages[0].y;
        g.mages[0].aim_x = (ox + 180.0).min(WORLD_W - 80.0);
        g.mages[0].aim_y = oy - 60.0;
        assert!(do_act(&mut g, act_of(Rune::SelfCast)));
        assert!(do_act(&mut g, act_of(Rune::Warp)));
        assert!(do_act(&mut g, 1));
        assert!(g.visual_events.iter().any(|ev| matches!(
            ev,
            VisualEvent::WarpAfterimage { x, y, to_x, to_y, .. } if (*to_x - *x).hypot(*to_y - *y) >= 24.0
        )), "Warp must emit WarpAfterimage with departure & arrival coords (dist >= 24px)");

        // ShieldBreak + ShieldAbsorb + Damage CombatNumber
        g.mages[1].statuses.shield_hp = 25.0;
        g.mages[1].shield_tier = 3;
        g.apply_damage(1, Some(0), 60.0);
        assert!(g.visual_events.iter().any(|ev| matches!(
            ev,
            VisualEvent::ShieldBreak { tier: 3, .. }
        )), "Breaking a T3 shield must emit ShieldBreak(tier=3)");
        assert!(g.visual_events.iter().any(|ev| matches!(
            ev,
            VisualEvent::CombatNumber { kind: 2, amount, .. } if (*amount - 25.0).abs() < 1.0
        )), "Shield absorption must emit CombatNumber(kind=2)");
        assert!(g.visual_events.iter().any(|ev| matches!(
            ev,
            VisualEvent::CombatNumber { kind: 0, amount, .. } if *amount > 0.5
        )), "Damage must emit CombatNumber(kind=0)");
    }

}
