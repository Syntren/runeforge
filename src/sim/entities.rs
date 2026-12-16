use crate::runes::{CompiledSpell, Grimoire, LiveRuneBuffer, Rune, SPELL_EMBED_DIM};
use crate::sim::terrain::{Material, WORLD_H, WORLD_W};
use serde::{Deserialize, Serialize};

pub const MAGE_MAX_HP: f32 = 425.0;
pub const MAGE_MAX_MANA: f32 = 150.0;
pub const MANA_REGEN_GROUND: f32 = 22.0;
pub const MANA_REGEN_AIR: f32 = 9.0;
pub const MAGE_RADIUS: f32 = 18.0;
pub const BORDER_MARGIN: f32 = 22.0;
pub const CURSOR_MAX_ANGULAR_SPEED: f32 = 7.5;
pub const CURSOR_MAX_RADIUS: f32 = 620.0;
pub const CURSOR_MAX_STEP_PER_TICK: f32 = 260.0;
pub const MAX_CHUNKS: usize = 48; // rad/s physical cursor inertia
pub const REWIND_HIST_LEN: usize = 150; // 2.5s @ 60 Hz zero-alloc ring buffer

#[derive(Debug, Clone, Copy, Default)]
pub struct RewindSample {
    pub x: f32,
    pub y: f32,
    pub hp: f32,
    pub mana: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StatusEffects {
    pub burning: f32,
    pub wet: f32,
    pub chilled: f32,
    pub frozen: f32,
    pub corroded: f32,
    pub silenced: f32,
    pub cleanse_immunity: f32,
    pub shield_hp: f32,
    pub shield_timer: f32,
    #[serde(default)]
    pub shield_cd: f32,
    #[serde(default)]
    pub shield_break_iframe: f32,
    pub reflect_timer: f32,
    #[serde(default)]
    pub reflect_cd: f32,
    #[serde(default)]
    pub dodge_timer: f32,
    #[serde(default)]
    pub cleanse_cd: f32,
    #[serde(default)]
    pub clear_cd: f32,
    #[serde(default)]
    pub mana_font_cd: f32,
    #[serde(default)]
    pub overcharge_timer: f32,
    #[serde(default)]
    pub overcharge_max_bonus: f32,
    #[serde(default)]
    pub leyline_max_bonus: f32,
    #[serde(default)]
    pub oiled: f32,
    #[serde(default)]
    pub jinx_timer: f32,
    #[serde(default)]
    pub magnetized_timer: f32,
    #[serde(default)]
    pub dispel_cd: f32,
    #[serde(default)]
    pub stasis_cd: f32,
    #[serde(default)]
    pub jinx_cd: f32,
    #[serde(default)]
    pub decoy_cd: f32,
    #[serde(default)]
    pub anchor_cd: f32,
    #[serde(default)]
    pub levitator_cd: f32,
    #[serde(default)]
    pub multiply_cd: f32,
    // v3.7.0 Mythic Rune timers & cooldowns
    #[serde(default)]
    pub obelisk_cd: f32,
    #[serde(default)]
    pub astral_echo_cd: f32,
    #[serde(default)]
    pub black_hole_cd: f32,
    #[serde(default)]
    pub maelstrom_cd: f32,
    #[serde(default)]
    pub world_slash_cd: f32,
    #[serde(default)]
    pub portal_cd: f32,
    #[serde(default)]
    pub rewind_cd: f32,
    #[serde(default)]
    pub mimic_cd: f32,
    #[serde(default)]
    pub spirit_walk_cd: f32,
    #[serde(default)]
    pub spirit_walk_timer: f32,
    #[serde(default)]
    pub domain_cd: f32,
    #[serde(default)]
    pub devour_cd: f32,
    #[serde(default)]
    pub devour_timer: f32,
    #[serde(default)]
    pub devour_stored_dmg: f32,
    #[serde(default)]
    pub devour_mana_gained: f32,
    #[serde(default)]
    pub devour_hp_gained: f32,
    #[serde(default)]
    pub chrono_haste_cd: f32,
    #[serde(default)]
    pub chrono_haste_timer: f32,
    #[serde(default)]
    pub golem_cd: f32,
    #[serde(default)]
    pub architect_cd: f32,
    #[serde(default)]
    pub solidify_cd: f32,
    #[serde(default)]
    pub portal_tp_cd: f32,
    // v3.9.0 Resonance runtime status timers & tiers
    #[serde(default)]
    pub shield_lockout: f32,
    #[serde(default)]
    pub mana_regen_slow: f32,
    #[serde(default)]
    pub sacrifice_haste: f32,
    #[serde(default)]
    pub cast_barrier_timer: f32,
    #[serde(default)]
    pub reflect_tier: u8,
    #[serde(default)]
    pub devour_tier: u8,
    #[serde(default)]
    pub chrono_haste_tier: u8,
    #[serde(default)]
    pub spirit_walk_tier: u8,
    // v4.0.0 World Runes statuses & cooldowns
    #[serde(default)]
    pub rooted: f32,
    #[serde(default)]
    pub rooted_by: i32,
    #[serde(default)]
    pub briar_cd: f32,
    #[serde(default)]
    pub soul_link_cd: f32,
    #[serde(default)]
    pub null_field_cd: f32,
}

impl StatusEffects {
    pub fn tick(&mut self, dt: f32) {
        let cd_dt = if self.chrono_haste_timer > 0.0 {
            let mult = match self.chrono_haste_tier {
                4.. => 2.6,
                2 | 3 => 2.2,
                _ => 2.0,
            };
            dt * mult
        } else {
            dt
        };
        self.burning = (self.burning - dt).max(0.0);
        self.wet = (self.wet - dt).max(0.0);
        self.chilled = (self.chilled - dt).max(0.0);
        self.frozen = (self.frozen - dt).max(0.0);
        self.corroded = (self.corroded - dt).max(0.0);
        self.silenced = (self.silenced - dt).max(0.0);
        self.oiled = (self.oiled - dt).max(0.0);
        self.jinx_timer = (self.jinx_timer - dt).max(0.0);
        self.magnetized_timer = (self.magnetized_timer - dt).max(0.0);
        self.cleanse_immunity = (self.cleanse_immunity - dt).max(0.0);
        self.shield_timer = (self.shield_timer - dt).max(0.0);
        if self.shield_timer <= 0.0 {
            self.shield_hp = 0.0;
        }
        self.shield_cd = (self.shield_cd - cd_dt).max(0.0);
        self.shield_break_iframe = (self.shield_break_iframe - dt).max(0.0);
        self.reflect_timer = (self.reflect_timer - dt).max(0.0);
        self.reflect_cd = (self.reflect_cd - cd_dt).max(0.0);
        self.dodge_timer = (self.dodge_timer - dt).max(0.0);
        self.cleanse_cd = (self.cleanse_cd - cd_dt).max(0.0);
        self.clear_cd = (self.clear_cd - cd_dt).max(0.0);
        self.mana_font_cd = (self.mana_font_cd - cd_dt).max(0.0);
        self.dispel_cd = (self.dispel_cd - cd_dt).max(0.0);
        self.stasis_cd = (self.stasis_cd - cd_dt).max(0.0);
        self.jinx_cd = (self.jinx_cd - cd_dt).max(0.0);
        self.decoy_cd = (self.decoy_cd - cd_dt).max(0.0);
        self.anchor_cd = (self.anchor_cd - cd_dt).max(0.0);
        self.levitator_cd = (self.levitator_cd - cd_dt).max(0.0);
        self.multiply_cd = (self.multiply_cd - cd_dt).max(0.0);
        self.obelisk_cd = (self.obelisk_cd - cd_dt).max(0.0);
        self.astral_echo_cd = (self.astral_echo_cd - cd_dt).max(0.0);
        self.black_hole_cd = (self.black_hole_cd - cd_dt).max(0.0);
        self.maelstrom_cd = (self.maelstrom_cd - cd_dt).max(0.0);
        self.world_slash_cd = (self.world_slash_cd - cd_dt).max(0.0);
        self.portal_cd = (self.portal_cd - cd_dt).max(0.0);
        self.rewind_cd = (self.rewind_cd - cd_dt).max(0.0);
        self.mimic_cd = (self.mimic_cd - cd_dt).max(0.0);
        self.spirit_walk_cd = (self.spirit_walk_cd - cd_dt).max(0.0);
        self.domain_cd = (self.domain_cd - cd_dt).max(0.0);
        self.devour_cd = (self.devour_cd - cd_dt).max(0.0);
        self.chrono_haste_cd = (self.chrono_haste_cd - cd_dt).max(0.0);
        self.chrono_haste_timer = (self.chrono_haste_timer - dt).max(0.0);
        self.golem_cd = (self.golem_cd - cd_dt).max(0.0);
        self.architect_cd = (self.architect_cd - cd_dt).max(0.0);
        self.solidify_cd = (self.solidify_cd - cd_dt).max(0.0);
        self.portal_tp_cd = (self.portal_tp_cd - dt).max(0.0);
        self.shield_lockout = (self.shield_lockout - dt).max(0.0);
        self.mana_regen_slow = (self.mana_regen_slow - dt).max(0.0);
        self.sacrifice_haste = (self.sacrifice_haste - dt).max(0.0);
        self.cast_barrier_timer = (self.cast_barrier_timer - dt).max(0.0);
        if self.reflect_timer <= 0.0 {
            self.reflect_tier = 0;
        }
        if self.chrono_haste_timer <= 0.0 {
            self.chrono_haste_tier = 0;
        }
        if self.spirit_walk_timer <= 0.0 {
            self.spirit_walk_tier = 0;
        }
        self.rooted = (self.rooted - dt).max(0.0);
        if self.rooted <= 0.0 {
            self.rooted_by = -1;
        }
        self.briar_cd = (self.briar_cd - cd_dt).max(0.0);
        self.soul_link_cd = (self.soul_link_cd - cd_dt).max(0.0);
        self.null_field_cd = (self.null_field_cd - cd_dt).max(0.0);
        self.overcharge_timer = (self.overcharge_timer - dt).max(0.0);
        if self.overcharge_timer <= 0.0 {
            self.overcharge_max_bonus = 0.0;
        }
    }

    #[inline]
    pub fn has_any_debuff(&self) -> bool {
        self.burning > 0.0
            || self.wet > 0.0
            || self.chilled > 0.0
            || self.frozen > 0.0
            || self.corroded > 0.0
            || self.silenced > 0.0
            || self.oiled > 0.0
            || self.jinx_timer > 0.0
            || self.magnetized_timer > 0.0
            || self.rooted > 0.0
    }

    pub fn cleanse(&mut self) {
        self.burning = 0.0;
        self.wet = 0.0;
        self.chilled = 0.0;
        self.frozen = 0.0;
        self.corroded = 0.0;
        self.silenced = 0.0;
        self.oiled = 0.0;
        self.jinx_timer = 0.0;
        self.magnetized_timer = 0.0;
        self.rooted = 0.0;
        self.rooted_by = -1;
        self.cleanse_immunity = 1.5;
    }
}


/// Live behavioral profile of a mage observed during the current match/series (ZERO hardcoded classes!).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OpponentStyleCounters {
    pub total_casts: u32,
    pub offensive_casts: u32,
    pub defensive_casts: u32,
    pub mobility_casts: u32,
    pub heal_casts: u32,
    pub reflect_shield_casts: u32,
    pub elem_counts: [u32; 5], // [Fire/Elec, Water/Ice, Earth/Shatter, Wind/Grav/Force, Acid/Arcane]
    pub airborne_ticks: u32,
    pub total_ticks: u32,
    pub avg_combat_dist: f32,
}

impl OpponentStyleCounters {
    pub fn record_cast(&mut self, comp: &CompiledSpell) {
        self.total_casts += 1;
        for seg in &comp.segments {
            for &ef in &seg.effects {
                match ef {
                    Rune::Fire | Rune::Lightning | Rune::Oil | Rune::Magnet => {
                        self.offensive_casts += 1;
                        self.elem_counts[0] += 1;
                    }
                    Rune::Water | Rune::Ice | Rune::FrostSpike => {
                        self.offensive_casts += 1;
                        self.elem_counts[1] += 1;
                    }
                    Rune::Earth | Rune::Shatter | Rune::Quake | Rune::Pulverize => {
                        self.offensive_casts += 1;
                        self.elem_counts[2] += 1;
                    }
                    Rune::Wind | Rune::GravityWell | Rune::ForcePush | Rune::Levitator => {
                        self.mobility_casts += 1;
                        self.elem_counts[3] += 1;
                    }
                    Rune::Acid | Rune::ManaDrain | Rune::Dispel | Rune::Jinx | Rune::Stasis => {
                        self.offensive_casts += 1;
                        self.elem_counts[4] += 1;
                    }
                    Rune::Heal | Rune::Siphon | Rune::Cleanse => {
                        self.heal_casts += 1;
                    }
                    Rune::Shield | Rune::Reflect | Rune::Smoke | Rune::Decoy => {
                        self.defensive_casts += 1;
                        self.reflect_shield_casts += 1;
                    }
                    Rune::Warp | Rune::Swap | Rune::Anchor | Rune::Portal | Rune::SpiritWalk | Rune::ChronoHaste => {
                        self.mobility_casts += 1;
                    }
                    Rune::BlackHole | Rune::Maelstrom | Rune::WorldSlash | Rune::Mimic | Rune::Domain | Rune::Golem => {
                        self.offensive_casts += 1;
                        self.elem_counts[4] += 1;
                    }
                    Rune::Rewind | Rune::Devour => {
                        self.heal_casts += 1;
                        self.defensive_casts += 1;
                    }
                    Rune::Architect | Rune::Solidify | Rune::Briar => {
                        self.defensive_casts += 1;
                        self.elem_counts[2] += 1;
                    }
                    Rune::SoulLink | Rune::Catalyst => {
                        self.offensive_casts += 1;
                        self.elem_counts[4] += 1;
                    }
                    Rune::NullField => {
                        self.defensive_casts += 1;
                        self.elem_counts[4] += 1;
                    }
                    _ => {}
                }
            }
        }
    }

    pub fn to_feature_vec(&self) -> [f32; 10] {
        let tc = (self.total_casts.max(1)) as f32;
        let tt = (self.total_ticks.max(1)) as f32;
        [
            self.offensive_casts as f32 / tc,
            self.defensive_casts as f32 / tc,
            self.mobility_casts as f32 / tc,
            self.heal_casts as f32 / tc,
            self.elem_counts[0] as f32 / tc,
            self.elem_counts[1] as f32 / tc,
            self.elem_counts[2] as f32 / tc,
            self.elem_counts[3] as f32 / tc,
            self.airborne_ticks as f32 / tt,
            (self.avg_combat_dist / 1000.0).clamp(0.0, 2.0),
        ]
    }
}

#[derive(Debug, Clone)]
pub struct MageState {
    pub id: usize,
    pub name: String,
    pub controller_label: String,
    pub is_sensei: bool,
    pub sensei_tier: u8,
    pub team: u8,
    pub alive: bool,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub aim_x: f32,
    pub aim_y: f32,
    pub aim_angle: f32,
    pub aim_dist: f32,
    pub hp: f32,
    pub max_hp_mult: f32,
    pub mana_regen_mult: f32,
    pub mana: f32,
    pub grounded: bool,
    pub on_ice: bool,
    pub jumps_left: u8,
    pub statuses: StatusEffects,
    pub grimoire: Grimoire,
    pub cached_embeds: [[f32; SPELL_EMBED_DIM]; 4],
    pub cached_mana_costs: [f32; 4],
    pub cooldowns: [f32; 4],
    pub rune_buf: LiveRuneBuffer,
    pub cast_history: Vec<String>,
    pub cast_history_embeds: [[f32; SPELL_EMBED_DIM]; 4],
    pub style_counters: OpponentStyleCounters,
    pub hand_glow: f32,
    pub color: [f32; 3],
    pub cape: [[f32; 2]; 6],
    pub cape_prev: [[f32; 2]; 6],
    // Combat telemetry for honest PPO reward & analytics
    pub damage_dealt: f32,
    pub damage_taken: f32,
    pub shield_tier: u8,
    pub heal_cd: f32,
    pub pop_cd: f32,
    pub pops_since_cast: u8,
    pub max_buf_len_since_cast: u8,
    pub total_pops: u32,
    pub non_deadlock_clears: u16,
    pub rune_cooldowns: [f32; crate::runes::Rune::COUNT],
    pub heal_casts: u32,
    pub healed_hp_total: f32,
    pub ally_healed_hp_total: f32,
    pub crystals_shattered: u32,
    pub kills: u32,
    pub reflects: u32,
    pub weaves: u32,
    pub manip_hits: u32,
    pub offensive_casts: u32,
    pub offensive_hits: u32,
    pub counted_hit_seq: u32,
    pub last_hit_by: Option<usize>,
    pub last_knockback_time: f32,
    // v4.0.0 Void-suicide prevention & Ring-Out credit tracking
    pub last_enemy_hit_time: f32,
    pub last_enemy_hit_by: i32,
    pub void_ko_remaining_hp: f32,
    pub void_self_suicide: bool,
    pub ringout_kills: u32,
    // Anti-oneshot per-cast / short-window burst compression (v3.4.1)
    pub burst_cast_seq: u32,
    pub burst_attacker: Option<usize>,
    pub burst_window_dmg: f32,
    pub burst_window_timer: f32,
    pub stuck_timer: f32,
    pub last_x: f32,
    pub unstuck_dir: i8,
    pub last_warp_time: f32,
    pub last_warp_dist: f32,
    pub shield_absorbed_enemy: f32,
    pub rewind_hist: [RewindSample; REWIND_HIST_LEN],
    pub rewind_head: u16,
    pub rewind_len: u16,
}

impl MageState {
    pub fn new(id: usize, team: u8, x: f32, y: f32, color: [f32; 3]) -> Self {
        let mut cape = [[x, y]; 6];
        for (i, node) in cape.iter_mut().enumerate() {
            node[0] = x - (i as f32) * 5.0;
            node[1] = y + (i as f32) * 5.0;
        }
        let mut m = Self {
            id,
            name: format!("Mage-{}", id + 1),
            controller_label: "[NN Gen 0]".to_string(),
            is_sensei: false,
            sensei_tier: 0,
            team,
            alive: true,
            x,
            y,
            vx: 0.0,
            vy: 0.0,
            aim_x: x + 160.0,
            aim_y: y,
            aim_angle: 0.0,
            aim_dist: 160.0,
            hp: MAGE_MAX_HP,
            max_hp_mult: 1.0,
            mana_regen_mult: 1.0,
            mana: MAGE_MAX_MANA,
            grounded: false,
            on_ice: false,
            jumps_left: 2,
            statuses: StatusEffects::default(),
            grimoire: Grimoire::default(),
            cached_embeds: [[0.0; SPELL_EMBED_DIM]; 4],
            cached_mana_costs: [15.0; 4],
            cooldowns: [0.0; 4],
            rune_buf: LiveRuneBuffer::default(),
            cast_history: Vec::with_capacity(4),
            cast_history_embeds: [[0.0; SPELL_EMBED_DIM]; 4],
            style_counters: OpponentStyleCounters::default(),
            hand_glow: 0.0,
            color,
            cape,
            cape_prev: cape,
            damage_dealt: 0.0,
            damage_taken: 0.0,
            shield_tier: 0,
            heal_cd: 0.0,
            pop_cd: 0.0,
            pops_since_cast: 0,
            max_buf_len_since_cast: 0,
            total_pops: 0,
            non_deadlock_clears: 0,
            rune_cooldowns: [0.0; crate::runes::Rune::COUNT],
            heal_casts: 0,
            healed_hp_total: 0.0,
            ally_healed_hp_total: 0.0,
            crystals_shattered: 0,
            kills: 0,
            reflects: 0,
            weaves: 0,
            manip_hits: 0,
            offensive_casts: 0,
            offensive_hits: 0,
            counted_hit_seq: 0,
            last_hit_by: None,
            last_knockback_time: -10.0,
            last_enemy_hit_time: -100.0,
            last_enemy_hit_by: -1,
            void_ko_remaining_hp: 0.0,
            void_self_suicide: false,
            ringout_kills: 0,
            burst_cast_seq: 0,
            burst_attacker: None,
            burst_window_dmg: 0.0,
            burst_window_timer: 0.0,
            stuck_timer: 0.0,
            last_x: x,
            unstuck_dir: 0,
            last_warp_time: -10.0,
            last_warp_dist: 0.0,
            shield_absorbed_enemy: 0.0,
            rewind_hist: [RewindSample { x, y, hp: MAGE_MAX_HP, mana: MAGE_MAX_MANA }; REWIND_HIST_LEN],
            rewind_head: 0,
            rewind_len: 0,
        };
        m.refresh_grimoire_cache();
        m
    }

    #[inline]
    pub fn max_hp(&self) -> f32 {
        MAGE_MAX_HP * self.max_hp_mult
    }

    /// External fluid/impact knockback multiplier while physical Shield is intact (v3.8.4):
    /// Tier 1 (1x): 0.65x (-35%), Tier 2: 0.60x (-40%), Tier 3: 0.55x (-45%), Tier 4: 0.50x (-50%).
    #[inline]
    pub fn shield_fluid_kb_mult(&self) -> f32 {
        if self.statuses.shield_hp <= 0.0 {
            1.0
        } else {
            match self.shield_tier {
                4 => 0.50,
                3 => 0.55,
                2 => 0.60,
                _ => 0.65,
            }
        }
    }

    /// Effective remaining cooldown (seconds) for a rune, combining rotational CD and special CDs (GUI helper).
    #[inline]
    pub fn effective_rune_cd(&self, r: crate::runes::Rune) -> f32 {
        use crate::runes::Rune;
        if matches!(r, Rune::SelfCast | Rune::Bolt) {
            return 0.0;
        }
        let rot = self.rune_cooldowns[r as usize];
        let sp = match r {
            Rune::Heal => self.heal_cd,
            Rune::Reflect => self.statuses.reflect_cd,
            Rune::Shield => self.statuses.shield_cd.max(self.statuses.shield_lockout),
            Rune::Cleanse => self.statuses.cleanse_cd,
            Rune::ManaFont => self.statuses.mana_font_cd,
            Rune::Dispel => self.statuses.dispel_cd,
            Rune::Stasis => self.statuses.stasis_cd,
            Rune::Jinx => self.statuses.jinx_cd,
            Rune::Decoy => self.statuses.decoy_cd,
            Rune::Anchor => self.statuses.anchor_cd,
            Rune::Levitator => self.statuses.levitator_cd,
            Rune::Multiply => self.statuses.multiply_cd,
            Rune::Obelisk => self.statuses.obelisk_cd,
            Rune::AstralEcho => self.statuses.astral_echo_cd,
            Rune::BlackHole => self.statuses.black_hole_cd,
            Rune::Maelstrom => self.statuses.maelstrom_cd,
            Rune::WorldSlash => self.statuses.world_slash_cd,
            Rune::Portal => self.statuses.portal_cd,
            Rune::Rewind => self.statuses.rewind_cd,
            Rune::Mimic => self.statuses.mimic_cd,
            Rune::SpiritWalk => self.statuses.spirit_walk_cd,
            Rune::Domain => self.statuses.domain_cd,
            Rune::Devour => self.statuses.devour_cd,
            Rune::ChronoHaste => self.statuses.chrono_haste_cd,
            Rune::Golem => self.statuses.golem_cd,
            Rune::Architect => self.statuses.architect_cd,
            Rune::Solidify => self.statuses.solidify_cd,
            Rune::Briar => self.statuses.briar_cd,
            Rune::SoulLink => self.statuses.soul_link_cd,
            Rune::NullField => self.statuses.null_field_cd,
            _ => 0.0,
        };
        rot.max(sp)
    }

    pub fn max_mana(&self) -> f32 {
        MAGE_MAX_MANA + self.statuses.overcharge_max_bonus + self.statuses.leyline_max_bonus
    }

    #[inline]
    pub fn record_rewind_sample(&mut self) {
        let idx = (self.rewind_head as usize) % REWIND_HIST_LEN;
        self.rewind_hist[idx] = RewindSample {
            x: self.x,
            y: self.y,
            hp: self.hp,
            mana: self.mana,
        };
        self.rewind_head = ((idx + 1) % REWIND_HIST_LEN) as u16;
        if (self.rewind_len as usize) < REWIND_HIST_LEN {
            self.rewind_len += 1;
        }
    }

    #[inline]
    pub fn rewind_sample_ago(&self, ticks_ago: usize) -> RewindSample {
        if self.rewind_len == 0 {
            return RewindSample { x: self.x, y: self.y, hp: self.hp, mana: self.mana };
        }
        let steps = ticks_ago.min((self.rewind_len as usize).saturating_sub(1));
        let idx = (self.rewind_head as usize + REWIND_HIST_LEN - 1 - steps) % REWIND_HIST_LEN;
        self.rewind_hist[idx]
    }

    pub fn set_grimoire(&mut self, grimoire: Grimoire) {
        self.grimoire = grimoire;
        self.refresh_grimoire_cache();
    }

    pub fn refresh_grimoire_cache(&mut self) {
        let compiled = self.grimoire.compile_all();
        for s in 0..4 {
            self.cached_embeds[s] = compiled[s].embedding;
            self.cached_mana_costs[s] = compiled[s].mana_cost;
        }
    }

    /// Direct bounded 2D cursor positioning (radius 20..=620 px, strictly clamped inside arena above bedrock).
    pub fn steer_cursor_toward(&mut self, target_x: f32, target_y: f32, dt: f32) {
        self.steer_cursor_toward_clamped(target_x, target_y, dt, WORLD_H - 96.0);
    }

    /// Direct bounded 2D cursor positioning with exact per-biome `max_y` ceiling above solid Bedrock.
    pub fn steer_cursor_toward_clamped(&mut self, target_x: f32, target_y: f32, _dt: f32, max_y: f32) {
        let clamp_max_y = max_y.clamp(24.0, WORLD_H - 24.0);
        let mut dx = target_x - self.x;
        let mut dy = target_y - self.y;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist < 20.0 {
            let ca = self.aim_angle.cos();
            let sa = self.aim_angle.sin();
            dx = ca * 20.0;
            dy = sa * 20.0;
        } else if dist > CURSOR_MAX_RADIUS {
            let s = CURSOR_MAX_RADIUS / dist;
            dx *= s;
            dy *= s;
        }
        let tx = (self.x + dx).clamp(24.0, WORLD_W - 24.0);
        let ty = (self.y + dy).clamp(24.0, clamp_max_y);

        let step_dx = tx - self.aim_x;
        let step_dy = ty - self.aim_y;
        let step_d = (step_dx * step_dx + step_dy * step_dy).sqrt();
        if step_d <= CURSOR_MAX_STEP_PER_TICK {
            self.aim_x = tx;
            self.aim_y = ty;
        } else {
            let k = CURSOR_MAX_STEP_PER_TICK / step_d;
            self.aim_x = (self.aim_x + step_dx * k).clamp(24.0, WORLD_W - 24.0);
            self.aim_y = (self.aim_y + step_dy * k).clamp(24.0, clamp_max_y);
        }

        // Enforce radius & arena bounds after step
        let rx = self.aim_x - self.x;
        let ry = self.aim_y - self.y;
        let rd = (rx * rx + ry * ry).sqrt();
        if rd > CURSOR_MAX_RADIUS {
            let s = CURSOR_MAX_RADIUS / rd;
            self.aim_x = (self.x + rx * s).clamp(24.0, WORLD_W - 24.0);
            self.aim_y = (self.y + ry * s).clamp(24.0, clamp_max_y);
        }
        let fx = self.aim_x - self.x;
        let fy = self.aim_y - self.y;
        let fd = (fx * fx + fy * fy).sqrt();
        if fd >= 1.0 {
            self.aim_angle = fy.atan2(fx);
            self.aim_dist = fd;
        }
    }

    /// Updates Verlet cloth cape nodes following the mage's body & wind.
    pub fn step_cape(&mut self, wind_x: f32, wind_y: f32, dt: f32) {
        self.cape[0] = [self.x, self.y - 6.0];
        self.cape_prev[0] = self.cape[0];
        for i in 1..self.cape.len() {
            let cur = self.cape[i];
            let prev = self.cape_prev[i];
            let vx = (cur[0] - prev[0]) * 0.92 + wind_x * 0.012 * dt;
            let vy = (cur[1] - prev[1]) * 0.92 + (420.0 + wind_y * 0.5) * dt * dt;
            self.cape_prev[i] = cur;
            self.cape[i] = [cur[0] + vx, cur[1] + vy];
        }
        let seg_len = 7.5_f32;
        for _ in 0..3 {
            for i in 1..self.cape.len() {
                let p0 = self.cape[i - 1];
                let p1 = self.cape[i];
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let dist = (dx * dx + dy * dy).sqrt().max(0.001);
                let diff = (dist - seg_len) / dist;
                self.cape[i][0] -= dx * diff;
                self.cape[i][1] -= dy * diff;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct TerrainChunk {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub half_w: f32,
    pub half_h: f32,
    pub radius: f32,
    pub mass: f32,
    pub material: Material,
    pub angle: f32,
    pub ang_vel: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub life: f32,
    pub on_ground_time: f32,
    pub owner: usize,
    pub is_magma: bool,
    pub is_ice: bool,
    pub is_hurled: bool,
    pub portal_tp_cd: f32,
    pub tier: u8,
}

pub type Boulder = TerrainChunk;

#[derive(Debug, Clone)]
pub struct GravityWell {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub strength: f32,
    pub life: f32,
    pub max_life: f32,
    pub owner: usize,
    pub tier: u8,
}

/// Destructible central Mana Crystal objective spawning once per match (v3.6.0).
#[derive(Debug, Clone)]
pub struct ArcaneCrystal {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub active: bool,
    pub pulse_phase: f32,
}
