use crate::rl::obs::{
    compute_critic_privileged_features, compute_step_reward,
    mirror_priv_critic, RewardSnapshot,
    SingleHandAction, PRIV_CRITIC_DIM,
};
use crate::rl::ppo::{PpoStats, RlConfig};
use crate::rl::checkpoint::{
    current_timestamp_label, load_checkpoint_any, save_checkpoint_rfv2, AdamStateData,
    CheckpointKind, CheckpointMeta, CheckpointPayload, FullLeaguePayload, SingleModelPayload,
    CHECKPOINT_VERSION_V3,
};
use crate::rl::ppo_v2::{
    compute_gae_segment, BcSampleV2, Bo3SeriesState, GuidedHint, SampledStepV2, SpatialGRUActorCritic,
    TransitionV2, CHECKPOINT_VERSION_V2, CRITIC_DIM_V2, GRU_DIM_V2,
};
use crate::rl::spatial::{
    build_spatial_observation_cached, build_spatial_observation_into, compute_live_action_mask,
    fill_arena_global_grid, LiveActionMask, SpatialObservation, GLOBAL_FLAT,
};
use crate::runes::{unique_mage_color, Grimoire, Rune, UniqueNameGen};
use crate::sim::{ArenaMode, Biome, MageInput, SimState, TimeOfDay, Weather, WORLD_W};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const LEAGUE_SIZE: usize = 4;
pub const ACTION_REPEAT: usize = 4;

pub const PERMANENT_AGENT_NAMES: [&str; 4] = ["Vaelor", "Nyxis", "Kaelen", "Sorin"];
pub const PERMANENT_AGENT_COLORS: [[f32; 3]; 4] = [
    [0.95, 0.34, 0.24], // Vaelor: Crimson Flame
    [0.18, 0.78, 0.98], // Nyxis: Electric Cyan
    [0.24, 0.88, 0.42], // Kaelen: Emerald Jade
    [0.76, 0.36, 0.98], // Sorin: Violet Amethyst
];
pub const AGENT_INIT_LRS: [f32; 4] = [2.4e-4, 3.0e-4, 3.6e-4, 2.0e-4];
pub const AGENT_INIT_ENTROPIES: [f32; 4] = [0.010, 0.016, 0.022, 0.028];

#[derive(Debug, Clone, Default)]
pub struct TrainStepProfile {
    pub sim_step_ms: f64,
    pub obs_spatial_ms: f64,
    pub policy_fwd_ms: f64,
    pub ppo_backward_ms: f64,
    pub sensei_eval_ms: f64,
    pub checkpoint_io_ms: f64,
    pub arena_steps: u64,
    pub agent_steps: u64,
}

impl TrainStepProfile {
    pub fn total_ms(&self) -> f64 {
        (self.sim_step_ms
            + self.obs_spatial_ms
            + self.policy_fwd_ms
            + self.ppo_backward_ms
            + self.sensei_eval_ms
            + self.checkpoint_io_ms)
            .max(1e-6)
    }

    pub fn print_summary(&self, label: &str) {
        let tot = self.total_ms();
        let arena_sps = self.arena_steps as f64 / (tot / 1000.0);
        let agent_sps = self.agent_steps as f64 / (tot / 1000.0);
        println!("\n--- Real --train End-to-End Profile ({label}) ---");
        println!(
            "  Throughput: {:.0} arena_steps/s | {:.0} agent_steps/s (total {:.1} ms)",
            arena_sps, agent_sps, tot
        );
        for (name, ms) in [
            ("sim_step", self.sim_step_ms),
            ("obs_and_spatial_grid", self.obs_spatial_ms),
            ("policy_forward_rollout", self.policy_fwd_ms),
            ("ppo_backward_and_optim", self.ppo_backward_ms),
            ("sensei_eval_overhead", self.sensei_eval_ms),
            ("checkpoint_compress_io", self.checkpoint_io_ms),
        ] {
            println!("  {:<26} {:>9.2} ms  ({:>5.1}%)", name, ms, (ms / tot) * 100.0);
        }
    }
}


pub const SENSEI_MAX_TIER: u8 = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum SenseiTier {
    T1Novice = 1,
    T2Apprentice = 2,
    T3Adept = 3,
    T4Battlemage = 4,
    T5Elementalist = 5,
    T6Tactician = 6,
    T7Archmage = 7,
    T8MythicWeaver = 8,
    T9Grandmaster = 9,
    T10Sovereign = 10,
}

impl SenseiTier {
    pub const ALL: [SenseiTier; 10] = [
        SenseiTier::T1Novice,
        SenseiTier::T2Apprentice,
        SenseiTier::T3Adept,
        SenseiTier::T4Battlemage,
        SenseiTier::T5Elementalist,
        SenseiTier::T6Tactician,
        SenseiTier::T7Archmage,
        SenseiTier::T8MythicWeaver,
        SenseiTier::T9Grandmaster,
        SenseiTier::T10Sovereign,
    ];

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => SenseiTier::T1Novice,
            2 => SenseiTier::T2Apprentice,
            3 => SenseiTier::T3Adept,
            4 => SenseiTier::T4Battlemage,
            5 => SenseiTier::T5Elementalist,
            6 => SenseiTier::T6Tactician,
            7 => SenseiTier::T7Archmage,
            8 => SenseiTier::T8MythicWeaver,
            9 => SenseiTier::T9Grandmaster,
            _ => SenseiTier::T10Sovereign,
        }
    }

    pub const fn title(self) -> &'static str {
        match self {
            SenseiTier::T1Novice => "Novice",
            SenseiTier::T2Apprentice => "Apprentice",
            SenseiTier::T3Adept => "Adept",
            SenseiTier::T4Battlemage => "Battlemage",
            SenseiTier::T5Elementalist => "Elementalist",
            SenseiTier::T6Tactician => "Tactician",
            SenseiTier::T7Archmage => "Archmage",
            SenseiTier::T8MythicWeaver => "Mythic Weaver",
            SenseiTier::T9Grandmaster => "Grandmaster",
            SenseiTier::T10Sovereign => "Sovereign",
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            SenseiTier::T1Novice => "Sensei T1 (Novice)",
            SenseiTier::T2Apprentice => "Sensei T2 (Apprentice)",
            SenseiTier::T3Adept => "Sensei T3 (Adept)",
            SenseiTier::T4Battlemage => "Sensei T4 (Battlemage)",
            SenseiTier::T5Elementalist => "Sensei T5 (Elementalist)",
            SenseiTier::T6Tactician => "Sensei T6 (Tactician)",
            SenseiTier::T7Archmage => "Sensei T7 (Archmage)",
            SenseiTier::T8MythicWeaver => "Sensei T8 (Mythic Weaver)",
            SenseiTier::T9Grandmaster => "Sensei T9 (Grandmaster)",
            SenseiTier::T10Sovereign => "Sensei T10 (Sovereign)",
        }
    }

    pub const fn badge_label(self) -> &'static str {
        match self {
            SenseiTier::T1Novice => "[SENSEI T1 — Novice]",
            SenseiTier::T2Apprentice => "[SENSEI T2 — Apprentice]",
            SenseiTier::T3Adept => "[SENSEI T3 — Adept]",
            SenseiTier::T4Battlemage => "[SENSEI T4 — Battlemage]",
            SenseiTier::T5Elementalist => "[SENSEI T5 — Elementalist]",
            SenseiTier::T6Tactician => "[SENSEI T6 — Tactician]",
            SenseiTier::T7Archmage => "[SENSEI T7 — Archmage]",
            SenseiTier::T8MythicWeaver => "[SENSEI T8 — Mythic Weaver]",
            SenseiTier::T9Grandmaster => "[SENSEI T9 — Grandmaster]",
            SenseiTier::T10Sovereign => "[SENSEI T10 — Sovereign]",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            SenseiTier::T1Novice => "T1",
            SenseiTier::T2Apprentice => "T2",
            SenseiTier::T3Adept => "T3",
            SenseiTier::T4Battlemage => "T4",
            SenseiTier::T5Elementalist => "T5",
            SenseiTier::T6Tactician => "T6",
            SenseiTier::T7Archmage => "T7",
            SenseiTier::T8MythicWeaver => "T8",
            SenseiTier::T9Grandmaster => "T9",
            SenseiTier::T10Sovereign => "T10",
        }
    }

    pub const fn max_runes(self) -> usize {
        match self {
            SenseiTier::T1Novice => 4,
            SenseiTier::T2Apprentice => 6,
            SenseiTier::T3Adept => 8,
            SenseiTier::T4Battlemage => 10,
            SenseiTier::T5Elementalist => 12,
            SenseiTier::T6Tactician => 14,
            SenseiTier::T7Archmage
            | SenseiTier::T8MythicWeaver
            | SenseiTier::T9Grandmaster
            | SenseiTier::T10Sovereign => 16,
        }
    }

    pub const fn ref_elo(self) -> f32 {
        match self {
            SenseiTier::T1Novice => 900.0,
            SenseiTier::T2Apprentice => 980.0,
            SenseiTier::T3Adept => 1060.0,
            SenseiTier::T4Battlemage => 1140.0,
            SenseiTier::T5Elementalist => 1220.0,
            SenseiTier::T6Tactician => 1300.0,
            SenseiTier::T7Archmage => 1380.0,
            SenseiTier::T8MythicWeaver => 1460.0,
            SenseiTier::T9Grandmaster => 1540.0,
            SenseiTier::T10Sovereign => 1650.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SenseiSetting {
    Auto,
    Fixed(SenseiTier),
}

impl Default for SenseiSetting {
    fn default() -> Self {
        SenseiSetting::Auto
    }
}

#[derive(Debug, Clone, Default)]
pub struct TierTelemetry {
    pub wait_per_match: f32,
    pub clear_per_match: f32,
    pub cast_off_per_match: f32,
    pub mean_ang_err_deg: f32,
    pub hit_rate: f32,
    pub warp_casts: u32,
    pub manip_casts: u32,
}

#[derive(Debug, Clone)]
pub struct EvalReport {
    pub matches: usize,
    pub sensei_wr_50: f32,
    pub draft_wr_14: f32,
    pub tier_wrs: [f32; 10],
    pub left_wr: f32,
    pub right_wr: f32,
    pub avg_spell_len: f32,
    pub active_runes_count: usize,
    pub agent_active_runes_count: usize,
    pub top_10_runes: Vec<(Rune, u32, f32)>,
    pub agent_top_10_runes: Vec<(Rune, u32, f32)>,
    pub mean_damage_dealt: f32,
    pub mean_damage_taken: f32,
    pub elo: f32,
    pub t1_tel: TierTelemetry,
    pub t2_tel: TierTelemetry,
    pub total_warp_casts: u32,
    pub total_manip_casts: u32,
    pub combat_heal_casts: u32,
    pub combat_shield_casts: u32,
    pub combat_cleanse_casts: u32,
    pub league_active_runes_count: usize,
    pub league_top_3: Vec<(String, Vec<(Rune, u32, f32)>)>,
    pub drill_wr_18: f32,
    pub drill_family_wrs: [f32; 3],
    pub drill_tier_wins: [[u8; 3]; 3],
    pub drill_loss_reasons: [u32; 3], // [Timeout, Died, Void]
    pub drill_heal_casts: u32,
    pub drill_shield_casts: u32,
    pub drill_warp_casts: u32,
    pub drill_cleanse_casts: u32,
}

impl EvalReport {
    pub fn print_report(&self, label: &str) {
        let top_str: Vec<String> = self
            .top_10_runes
            .iter()
            .map(|(r, c, pct)| format!("{}({}:{:.1}%)", r.name(), c, pct * 100.0))
            .collect();
        let ag_top_str: Vec<String> = self
            .agent_top_10_runes
            .iter()
            .map(|(r, c, pct)| format!("{}({}:{:.1}%)", r.name(), c, pct * 100.0))
            .collect();
        println!("\n=== RuneForge 50-Match Gauntlet Eval Suite (T1–T10) ({label}) ===");
        println!(
            "  SenseiWR_50      : {:.1}% (T1 {:.0}% T2 {:.0}% T3 {:.0}% T4 {:.0}% T5 {:.0}% | T6 {:.0}% T7 {:.0}% T8 {:.0}% T9 {:.0}% T10 {:.0}%)",
            self.sensei_wr_50 * 100.0,
            self.tier_wrs[0] * 100.0,
            self.tier_wrs[1] * 100.0,
            self.tier_wrs[2] * 100.0,
            self.tier_wrs[3] * 100.0,
            self.tier_wrs[4] * 100.0,
            self.tier_wrs[5] * 100.0,
            self.tier_wrs[6] * 100.0,
            self.tier_wrs[7] * 100.0,
            self.tier_wrs[8] * 100.0,
            self.tier_wrs[9] * 100.0,
        );
        println!(
            "  Combat Tactical (50m): Heal={} | Shield={} | Warp={} | Cleanse={}",
            self.combat_heal_casts,
            self.combat_shield_casts,
            self.total_warp_casts,
            self.combat_cleanse_casts,
        );
        println!(
            "  DraftWR_14       : {:.1}% (14m, 7 biomes × L/R vs T5/T8)",
            self.draft_wr_14 * 100.0,
        );
        println!(
            "  DrillBench_18    : {:.1}% (Move {:.1}% | Sustain {:.1}% | Abyss {:.1}% | M[{}/2,{}/2,{}/2] S[{}/2,{}/2,{}/2] A[{}/2,{}/2,{}/2])",
            self.drill_wr_18 * 100.0,
            self.drill_family_wrs[0] * 100.0,
            self.drill_family_wrs[1] * 100.0,
            self.drill_family_wrs[2] * 100.0,
            self.drill_tier_wins[0][0],
            self.drill_tier_wins[0][1],
            self.drill_tier_wins[0][2],
            self.drill_tier_wins[1][0],
            self.drill_tier_wins[1][1],
            self.drill_tier_wins[1][2],
            self.drill_tier_wins[2][0],
            self.drill_tier_wins[2][1],
            self.drill_tier_wins[2][2],
        );
        println!(
            "  Drill Details    : Heal:{} Shield:{} Warp:{} Cleanse:{} | Loss: Timeout={} Died={} Void={}",
            self.drill_heal_casts,
            self.drill_shield_casts,
            self.drill_warp_casts,
            self.drill_cleanse_casts,
            self.drill_loss_reasons[0],
            self.drill_loss_reasons[1],
            self.drill_loss_reasons[2],
        );
        println!(
            "  Left / Right WR  : Left {:.1}% | Right {:.1}%",
            self.left_wr * 100.0,
            self.right_wr * 100.0
        );
        println!("  Elo              : {:.1}", self.elo);
        println!(
            "  Mean Dmg Dealt/Tk: {:.1} / {:.1}",
            self.mean_damage_dealt, self.mean_damage_taken
        );
        println!(
            "  AvgSpellLen      : {:.2} | AgentActiveRunes (>1%): {}/{} (SimTotal {}/{})",
            self.avg_spell_len,
            self.agent_active_runes_count,
            Rune::COUNT,
            self.active_runes_count,
            Rune::COUNT
        );
        println!(
            "  Agent Top-10     : {}",
            if ag_top_str.is_empty() { "none".to_string() } else { ag_top_str.join(", ") }
        );
        println!(
            "  Sim Top-10       : {}",
            if top_str.is_empty() { "none".to_string() } else { top_str.join(", ") }
        );
        if !self.league_top_3.is_empty() {
            println!(
                "  LeagueActiveRunes (>1%): {}/{}",
                self.league_active_runes_count,
                Rune::COUNT
            );
            let league_parts: Vec<String> = self
                .league_top_3
                .iter()
                .map(|(name, top3)| {
                    let rstr = if top3.is_empty() {
                        "none".to_string()
                    } else {
                        top3.iter()
                            .map(|(r, _, pct)| format!("{}({:.0}%)", r.name(), pct * 100.0))
                            .collect::<Vec<_>>()
                            .join("/")
                    };
                    format!("{}: {}", name, rstr)
                })
                .collect();
            println!("  League Top-3     : {}", league_parts.join(" | "));
        }
        println!(
            "  T1 Telemetry (5m): aim_err={:.1}° | hit_rate={:.1}% | Wait={:.1}/m | CLEAR={:.2}/m | CAST_Off={:.1}/m | Warp={} | Manip={}",
            self.t1_tel.mean_ang_err_deg,
            self.t1_tel.hit_rate * 100.0,
            self.t1_tel.wait_per_match,
            self.t1_tel.clear_per_match,
            self.t1_tel.cast_off_per_match,
            self.t1_tel.warp_casts,
            self.t1_tel.manip_casts,
        );
        println!(
            "  T2 Telemetry (5m): aim_err={:.1}° | hit_rate={:.1}% | Wait={:.1}/m | CLEAR={:.2}/m | CAST_Off={:.1}/m | Warp={} | Manip={}",
            self.t2_tel.mean_ang_err_deg,
            self.t2_tel.hit_rate * 100.0,
            self.t2_tel.wait_per_match,
            self.t2_tel.clear_per_match,
            self.t2_tel.cast_off_per_match,
            self.t2_tel.warp_casts,
            self.t2_tel.manip_casts,
        );
        println!(
            "  Specials (50m)   : Warp_Casts={} | Manip_Casts={}",
            self.total_warp_casts, self.total_manip_casts
        );
    }
}

/// Explicit brain controller for each arena fighter (ZERO hidden fallback!).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FighterController {
    NeuralNet(usize),
    LoadedModel(usize),
    SenseiScript,
    SenseiTier(SenseiTier),
    HumanP1,
}

impl FighterController {
    pub fn badge(&self, league: &LeagueManager, loaded: &[ModelSnapshot]) -> String {
        match self {
            FighterController::NeuralNet(idx) => {
                if let Some(a) = league.agents.get(*idx) {
                    format!("[NN Gen {}]", a.generation.max(league.generation))
                } else {
                    "[NN Gen 0]".to_string()
                }
            }
            FighterController::LoadedModel(idx) => {
                if let Some(m) = loaded.get(*idx) {
                    format!("[NN Gen {} · {}]", m.generation, m.name)
                } else {
                    "[NN Gen 0]".to_string()
                }
            }
            FighterController::SenseiScript => SenseiTier::T5Elementalist.badge_label().to_string(),
            FighterController::SenseiTier(t) => t.badge_label().to_string(),
            FighterController::HumanP1 => "[Human P1]".to_string(),
        }
    }
}

/// Tactical categories for the 88/88-rune `SENSEI_SPELLBOOK`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpellCategory {
    FastPoke,
    CounterWater,
    CounterLava,
    CounterAcid,
    CounterChunk,
    CounterTurret,
    CounterDefense,
    ArenaControl,
    EfficientUlt,
    OverchargeUlt,
}

/// Static combat spell entry in `SENSEI_SPELLBOOK` (100% honest live rune recipe).
#[derive(Debug, Clone, Copy)]
pub struct SenseiSpellEntry {
    pub name: &'static str,
    pub category: SpellCategory,
    pub min_tier: u8,
    pub requires_overcharge: bool,
    pub runes: &'static [Rune],
}

/// Complete situational Sensei Spellbook covering ALL 84/84 runes (`Rune::ALL`, indices `0..83`),
/// organized by tactical role, physical counters, arena control, mana-efficient 14–16 rune ults,
/// and Overcharge 14–16 rune mythic ults.
pub const SENSEI_SPELLBOOK: &[SenseiSpellEntry] = &[
    // --- FastPoke (2–5 runes: relentless high-tempo pressure) ---
    SenseiSpellEntry { name: "Fire Bolt", category: SpellCategory::FastPoke, min_tier: 1, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Fire] },
    SenseiSpellEntry { name: "Ice Bolt", category: SpellCategory::FastPoke, min_tier: 1, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Ice] },
    SenseiSpellEntry { name: "Fire Orb", category: SpellCategory::FastPoke, min_tier: 1, requires_overcharge: false, runes: &[Rune::Orb, Rune::Fire] },
    SenseiSpellEntry { name: "Lightning Bolt", category: SpellCategory::FastPoke, min_tier: 1, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Lightning] },
    SenseiSpellEntry { name: "Swift Ice Bolt", category: SpellCategory::FastPoke, min_tier: 1, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Accelerate, Rune::Ice] },
    SenseiSpellEntry { name: "Storm Surge", category: SpellCategory::FastPoke, min_tier: 2, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Water, Rune::Lightning] },
    SenseiSpellEntry { name: "Napalm Bolt", category: SpellCategory::FastPoke, min_tier: 2, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Oil, Rune::Fire] },
    SenseiSpellEntry { name: "Frost Orb", category: SpellCategory::FastPoke, min_tier: 2, requires_overcharge: false, runes: &[Rune::Orb, Rune::Ice] },
    SenseiSpellEntry { name: "Split Flame", category: SpellCategory::FastPoke, min_tier: 3, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Split, Rune::Fire] },
    SenseiSpellEntry { name: "Ricochet Ice", category: SpellCategory::FastPoke, min_tier: 3, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Bounce, Rune::Ice] },
    SenseiSpellEntry { name: "Piercing Arc", category: SpellCategory::FastPoke, min_tier: 3, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Pierce, Rune::Lightning] },
    SenseiSpellEntry { name: "Seeker Flame", category: SpellCategory::FastPoke, min_tier: 3, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Homing, Rune::Fire] },
    SenseiSpellEntry { name: "Hyper Bolt", category: SpellCategory::FastPoke, min_tier: 3, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Accelerate, Rune::Lightning] },
    SenseiSpellEntry { name: "Chain Storm", category: SpellCategory::FastPoke, min_tier: 3, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Lightning, Rune::Chain, Rune::Ice] },
    SenseiSpellEntry { name: "Heavy Boulder", category: SpellCategory::FastPoke, min_tier: 4, requires_overcharge: false, runes: &[Rune::Bolt, Rune::HeavyArc, Rune::Earth] },
    SenseiSpellEntry { name: "Frost Spike", category: SpellCategory::FastPoke, min_tier: 4, requires_overcharge: false, runes: &[Rune::Bolt, Rune::FrostSpike] },
    SenseiSpellEntry { name: "Corrosive Gale", category: SpellCategory::FastPoke, min_tier: 4, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Acid, Rune::Wind] },
    SenseiSpellEntry { name: "Arc Beam", category: SpellCategory::FastPoke, min_tier: 4, requires_overcharge: false, runes: &[Rune::Beam, Rune::Amplify, Rune::Lightning] },
    SenseiSpellEntry { name: "Shock Touch", category: SpellCategory::FastPoke, min_tier: 4, requires_overcharge: false, runes: &[Rune::Touch, Rune::Amplify, Rune::Lightning] },
    SenseiSpellEntry { name: "Frost Boomerang", category: SpellCategory::FastPoke, min_tier: 5, requires_overcharge: false, runes: &[Rune::Boomerang, Rune::Pierce, Rune::Ice] },
    SenseiSpellEntry { name: "Arc Tether", category: SpellCategory::FastPoke, min_tier: 5, requires_overcharge: false, runes: &[Rune::Tether, Rune::Lightning] },
    SenseiSpellEntry { name: "Blast Nova", category: SpellCategory::FastPoke, min_tier: 5, requires_overcharge: false, runes: &[Rune::Nova, Rune::Fire, Rune::ForcePush] },
    SenseiSpellEntry { name: "Storm Orbit", category: SpellCategory::FastPoke, min_tier: 5, requires_overcharge: false, runes: &[Rune::Orbit, Rune::Ice, Rune::Lightning] },
    SenseiSpellEntry { name: "Phase Rail", category: SpellCategory::FastPoke, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Phase, Rune::Lightning] },
    SenseiSpellEntry { name: "Cluster Flame", category: SpellCategory::FastPoke, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Cluster, Rune::Fire] },
    SenseiSpellEntry { name: "Proximity Acid", category: SpellCategory::FastPoke, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Proximity, Rune::Acid] },
    SenseiSpellEntry { name: "Seeker Siphon", category: SpellCategory::FastPoke, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Homing, Rune::Siphon] },
    SenseiSpellEntry { name: "Swift Mana Drain", category: SpellCategory::FastPoke, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Accelerate, Rune::ManaDrain] },
    SenseiSpellEntry { name: "Blood Lightning", category: SpellCategory::FastPoke, min_tier: 6, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Sacrifice, Rune::Amplify, Rune::Lightning] },
    SenseiSpellEntry { name: "Abyss Swap", category: SpellCategory::FastPoke, min_tier: 6, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Swap] },
    SenseiSpellEntry { name: "Astral Echo Flame", category: SpellCategory::FastPoke, min_tier: 8, requires_overcharge: false, runes: &[Rune::Bolt, Rune::AstralEcho, Rune::Fire] },

    // --- CounterWater (freeze water to Ice, evaporate to Steam, cleanse Wet, blow away) ---
    SenseiSpellEntry { name: "Flash Freeze Water", category: SpellCategory::CounterWater, min_tier: 3, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Aoe, Rune::Ice] },
    SenseiSpellEntry { name: "Glacial Spike Freeze", category: SpellCategory::CounterWater, min_tier: 4, requires_overcharge: false, runes: &[Rune::Bolt, Rune::FrostSpike] },
    SenseiSpellEntry { name: "Steam Boil", category: SpellCategory::CounterWater, min_tier: 4, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Aoe, Rune::Fire] },
    SenseiSpellEntry { name: "Dry Cleanse", category: SpellCategory::CounterWater, min_tier: 4, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Cleanse] },
    SenseiSpellEntry { name: "Gale Dispersal", category: SpellCategory::CounterWater, min_tier: 5, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Wind] },
    SenseiSpellEntry { name: "Repel Wave", category: SpellCategory::CounterWater, min_tier: 5, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::ForcePush] },

    // --- CounterLava (solidify Lava -> Stone, push lava, warp/portal to high ground) ---
    SenseiSpellEntry { name: "Quench Lava", category: SpellCategory::CounterLava, min_tier: 3, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Aoe, Rune::Water] },
    SenseiSpellEntry { name: "Cryo Quench", category: SpellCategory::CounterLava, min_tier: 4, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Aoe, Rune::Ice] },
    SenseiSpellEntry { name: "Stone Bridge Spike", category: SpellCategory::CounterLava, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::FrostSpike] },
    SenseiSpellEntry { name: "High-Ground Warp", category: SpellCategory::CounterLava, min_tier: 4, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Warp] },
    SenseiSpellEntry { name: "Escape Portal", category: SpellCategory::CounterLava, min_tier: 6, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Portal] },

    // --- CounterAcid (neutralize with Water, Cleanse corrosion, Shield contact) ---
    SenseiSpellEntry { name: "Dilute Acid", category: SpellCategory::CounterAcid, min_tier: 3, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Aoe, Rune::Water] },
    SenseiSpellEntry { name: "Wash Off Acid", category: SpellCategory::CounterAcid, min_tier: 4, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Water] },
    SenseiSpellEntry { name: "Purge Acid", category: SpellCategory::CounterAcid, min_tier: 4, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Cleanse] },
    SenseiSpellEntry { name: "Acid Ward", category: SpellCategory::CounterAcid, min_tier: 4, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Shield] },

    // --- CounterChunk (deflect flying TerrainChunk back with owner switch, or shatter/devour mid-air) ---
    SenseiSpellEntry { name: "Force Deflect Chunk", category: SpellCategory::CounterChunk, min_tier: 4, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::ForcePush] },
    SenseiSpellEntry { name: "Mirror Reflect Chunk", category: SpellCategory::CounterChunk, min_tier: 4, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Reflect] },
    SenseiSpellEntry { name: "Repulse Bolt", category: SpellCategory::CounterChunk, min_tier: 4, requires_overcharge: false, runes: &[Rune::Bolt, Rune::ForcePush] },
    SenseiSpellEntry { name: "Gale Deflect", category: SpellCategory::CounterChunk, min_tier: 4, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Wind] },
    SenseiSpellEntry { name: "Mid-Air Shatter", category: SpellCategory::CounterChunk, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Shatter] },
    SenseiSpellEntry { name: "Chunk Pulverize", category: SpellCategory::CounterChunk, min_tier: 6, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Pulverize] },
    SenseiSpellEntry { name: "Chunk Devour", category: SpellCategory::CounterChunk, min_tier: 7, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Devour] },
    SenseiSpellEntry { name: "Chunk WorldSlash", category: SpellCategory::CounterChunk, min_tier: 8, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::WorldSlash] },

    // --- CounterTurret (Dispel enemy Zone/RuneTrap/Obelisk/Golem or demolish with Quake/Meteor/WorldSlash/BlackHole) ---
    SenseiSpellEntry { name: "Ranged Dispel", category: SpellCategory::CounterTurret, min_tier: 4, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Aoe, Rune::Dispel] },
    SenseiSpellEntry { name: "Close Dispel", category: SpellCategory::CounterTurret, min_tier: 4, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Dispel] },
    SenseiSpellEntry { name: "Turret Quake", category: SpellCategory::CounterTurret, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Aoe, Rune::Quake] },
    SenseiSpellEntry { name: "Turret Meteor", category: SpellCategory::CounterTurret, min_tier: 5, requires_overcharge: false, runes: &[Rune::Meteor, Rune::Aoe, Rune::Fire] },
    SenseiSpellEntry { name: "Turret WorldSlash", category: SpellCategory::CounterTurret, min_tier: 8, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::WorldSlash] },
    SenseiSpellEntry { name: "Turret BlackHole", category: SpellCategory::CounterTurret, min_tier: 8, requires_overcharge: false, runes: &[Rune::Zone, Rune::BlackHole] },

    // --- CounterDefense (sustain, beam clash, shield break, jinx, overcharge prep, 1x-4x Shield/Heal stacks) ---
    SenseiSpellEntry { name: "Quick Heal", category: SpellCategory::CounterDefense, min_tier: 2, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Heal] },
    SenseiSpellEntry { name: "Greater Heal 2x", category: SpellCategory::CounterDefense, min_tier: 3, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Heal, Rune::Heal] },
    SenseiSpellEntry { name: "Extended Heal", category: SpellCategory::CounterDefense, min_tier: 4, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Heal, Rune::Duration] },
    SenseiSpellEntry { name: "Purifying Renewal 3x", category: SpellCategory::CounterDefense, min_tier: 6, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Heal, Rune::Heal, Rune::Heal] },
    SenseiSpellEntry { name: "Sovereign Restoration 4x", category: SpellCategory::CounterDefense, min_tier: 9, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Heal, Rune::Heal, Rune::Heal, Rune::Heal] },
    SenseiSpellEntry { name: "Arcane Shield", category: SpellCategory::CounterDefense, min_tier: 2, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Shield] },
    SenseiSpellEntry { name: "Reinforced Ward 2x", category: SpellCategory::CounterDefense, min_tier: 3, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Shield, Rune::Shield] },
    SenseiSpellEntry { name: "Runic Aegis 3x", category: SpellCategory::CounterDefense, min_tier: 6, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Shield, Rune::Shield, Rune::Shield] },
    SenseiSpellEntry { name: "Imperial Bastion 4x", category: SpellCategory::CounterDefense, min_tier: 9, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Shield, Rune::Shield, Rune::Shield, Rune::Shield] },
    SenseiSpellEntry { name: "Spell Reflect", category: SpellCategory::CounterDefense, min_tier: 4, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Reflect] },
    SenseiSpellEntry { name: "Spell Redirect", category: SpellCategory::CounterDefense, min_tier: 5, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Redirect] },
    SenseiSpellEntry { name: "Illusion Decoy", category: SpellCategory::CounterDefense, min_tier: 5, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Decoy] },
    SenseiSpellEntry { name: "Recall Anchor", category: SpellCategory::CounterDefense, min_tier: 6, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Anchor] },
    SenseiSpellEntry { name: "Swift Jinx", category: SpellCategory::CounterDefense, min_tier: 6, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Accelerate, Rune::Jinx] },
    SenseiSpellEntry { name: "Time Stasis", category: SpellCategory::CounterDefense, min_tier: 7, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Stasis] },
    SenseiSpellEntry { name: "Time Rewind", category: SpellCategory::CounterDefense, min_tier: 7, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Rewind] },
    SenseiSpellEntry { name: "Spirit Phase", category: SpellCategory::CounterDefense, min_tier: 7, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::SpiritWalk] },
    SenseiSpellEntry { name: "Arcane Devour", category: SpellCategory::CounterDefense, min_tier: 7, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Devour] },
    SenseiSpellEntry { name: "Overcharge Font", category: SpellCategory::CounterDefense, min_tier: 7, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Amplify, Rune::ManaFont] },
    SenseiSpellEntry { name: "Chrono Haste", category: SpellCategory::CounterDefense, min_tier: 8, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::ChronoHaste] },
    SenseiSpellEntry { name: "Shield-Break Punish", category: SpellCategory::CounterDefense, min_tier: 9, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Acid, Rune::OnShieldBreak, Rune::Amplify, Rune::Lightning] },

    // --- ArenaControl (zones, traps, constructs, manipulators, mythic battlefield control) ---
    SenseiSpellEntry { name: "Shatter Zone", category: SpellCategory::ArenaControl, min_tier: 4, requires_overcharge: false, runes: &[Rune::Zone, Rune::Duration, Rune::Fire, Rune::Shatter] },
    SenseiSpellEntry { name: "Shock Trap", category: SpellCategory::ArenaControl, min_tier: 5, requires_overcharge: false, runes: &[Rune::RuneTrap, Rune::Proximity, Rune::Lightning, Rune::ForcePush] },
    SenseiSpellEntry { name: "Sticky Time-Bomb", category: SpellCategory::ArenaControl, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Sticky, Rune::Fire, Rune::Delay, Rune::Shatter] },
    SenseiSpellEntry { name: "Pulse Storm Zone", category: SpellCategory::ArenaControl, min_tier: 5, requires_overcharge: false, runes: &[Rune::Zone, Rune::Fire, Rune::Pulse, Rune::Lightning] },
    SenseiSpellEntry { name: "Gravity Acid Pit", category: SpellCategory::ArenaControl, min_tier: 5, requires_overcharge: false, runes: &[Rune::Zone, Rune::GravityWell, Rune::Acid] },
    SenseiSpellEntry { name: "Smoke Oil Screen", category: SpellCategory::ArenaControl, min_tier: 5, requires_overcharge: false, runes: &[Rune::Zone, Rune::Smoke, Rune::Oil] },
    SenseiSpellEntry { name: "Arc Prism", category: SpellCategory::ArenaControl, min_tier: 5, requires_overcharge: false, runes: &[Rune::Prism, Rune::Lightning] },
    SenseiSpellEntry { name: "Magnet Arc", category: SpellCategory::ArenaControl, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Magnet, Rune::Lightning] },
    SenseiSpellEntry { name: "Alchemical Hurl", category: SpellCategory::ArenaControl, min_tier: 5, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Gather, Rune::Transmute, Rune::Hurl] },
    SenseiSpellEntry { name: "Telekinetic Hurl", category: SpellCategory::ArenaControl, min_tier: 5, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Gather, Rune::Hurl] },
    SenseiSpellEntry { name: "Anti-Grav Lift", category: SpellCategory::ArenaControl, min_tier: 5, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Levitator] },
    SenseiSpellEntry { name: "Matter Multiply", category: SpellCategory::ArenaControl, min_tier: 5, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Multiply] },
    SenseiSpellEntry { name: "Frost-Storm Obelisk", category: SpellCategory::ArenaControl, min_tier: 8, requires_overcharge: false, runes: &[Rune::Obelisk, Rune::Lightning, Rune::Ice] },
    SenseiSpellEntry { name: "Stone Golem", category: SpellCategory::ArenaControl, min_tier: 8, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Golem] },
    SenseiSpellEntry { name: "Storm Domain", category: SpellCategory::ArenaControl, min_tier: 8, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Domain, Rune::Lightning] },
    SenseiSpellEntry { name: "Fire Maelstrom", category: SpellCategory::ArenaControl, min_tier: 8, requires_overcharge: false, runes: &[Rune::Zone, Rune::Fire, Rune::Maelstrom] },
    SenseiSpellEntry { name: "Fortress Architect", category: SpellCategory::ArenaControl, min_tier: 8, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Architect] },
    SenseiSpellEntry { name: "Fluid Solidify", category: SpellCategory::ArenaControl, min_tier: 8, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Solidify] },
    SenseiSpellEntry { name: "Spell Mimic", category: SpellCategory::ArenaControl, min_tier: 8, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Mimic] },

    // --- EfficientUlt (14–16 runes, compiled_cost <= 94 MP, castable WITHOUT Overcharge!) ---
    SenseiSpellEntry {
        name: "16R Elemental Tempest (No-Sac)",
        category: SpellCategory::EfficientUlt,
        min_tier: 7,
        requires_overcharge: false,
        runes: &[
            Rune::Bolt, Rune::HeavyArc, Rune::Wind,
            Rune::OnHit, Rune::Bounce, Rune::Water,
            Rune::Delay, Rune::Sticky, Rune::Oil, Rune::Fire,
            Rune::OnExpire, Rune::Ice,
            Rune::Chain, Rune::Proximity, Rune::Acid, Rune::ForcePush,
        ],
    },
    SenseiSpellEntry {
        name: "14R Frost-Storm Cascade (No-Sac)",
        category: SpellCategory::EfficientUlt,
        min_tier: 7,
        requires_overcharge: false,
        runes: &[
            Rune::Bolt, Rune::Accelerate, Rune::Fire,
            Rune::OnHit, Rune::Bounce, Rune::Ice,
            Rune::Delay, Rune::Wind,
            Rune::OnExpire, Rune::Water,
            Rune::Chain, Rune::HeavyArc, Rune::Oil, Rune::Lightning,
        ],
    },
    SenseiSpellEntry {
        name: "16R Glacial Lightning Barrage",
        category: SpellCategory::EfficientUlt,
        min_tier: 8,
        requires_overcharge: false,
        runes: &[
            Rune::Bolt, Rune::Sacrifice, Rune::Accelerate, Rune::Fire,
            Rune::OnHit, Rune::Sacrifice, Rune::Aoe, Rune::Ice,
            Rune::Delay, Rune::Wind,
            Rune::OnExpire, Rune::FrostSpike,
            Rune::Chain, Rune::Bounce, Rune::Water, Rune::Lightning,
        ],
    },
    SenseiSpellEntry {
        name: "16R Tectonic Shatter Barrage",
        category: SpellCategory::EfficientUlt,
        min_tier: 8,
        requires_overcharge: false,
        runes: &[
            Rune::Bolt, Rune::Sacrifice, Rune::Pierce, Rune::Oil,
            Rune::OnHit, Rune::Sacrifice, Rune::HeavyArc, Rune::Fire,
            Rune::Delay, Rune::ForcePush,
            Rune::OnExpire, Rune::Acid,
            Rune::OnHit, Rune::Bounce, Rune::Earth, Rune::Shatter,
        ],
    },
    SenseiSpellEntry {
        name: "15R Dimensional WorldSlash Cascade",
        category: SpellCategory::EfficientUlt,
        min_tier: 9,
        requires_overcharge: false,
        runes: &[
            Rune::Bolt, Rune::Sacrifice, Rune::Homing, Rune::Water,
            Rune::OnHit, Rune::Sacrifice, Rune::Aoe, Rune::Lightning,
            Rune::Delay, Rune::Wind,
            Rune::OnExpire, Rune::Ice,
            Rune::OnHit, Rune::WorldSlash, Rune::ForcePush,
        ],
    },

    // --- OverchargeUlt (15–16 runes, 120–140 MP, cast right after Overcharge ManaFont!) ---
    SenseiSpellEntry {
        name: "16R Sovereign Cataclysm",
        category: SpellCategory::OverchargeUlt,
        min_tier: 8,
        requires_overcharge: true,
        runes: &[
            Rune::Bolt, Rune::Accelerate, Rune::AstralEcho, Rune::Fire,
            Rune::OnHit, Rune::Aoe, Rune::Lightning,
            Rune::Chain, Rune::Ice, Rune::Wind,
            Rune::OnExpire, Rune::Zone, Rune::BlackHole,
            Rune::Delay, Rune::WorldSlash, Rune::ForcePush,
        ],
    },
    SenseiSpellEntry {
        name: "16R Astral Maelstrom Sovereign",
        category: SpellCategory::OverchargeUlt,
        min_tier: 9,
        requires_overcharge: true,
        runes: &[
            Rune::Bolt, Rune::Accelerate, Rune::Fire,
            Rune::OnHit, Rune::Split, Rune::Lightning,
            Rune::OnExpire, Rune::Zone, Rune::Maelstrom,
            Rune::Delay, Rune::FrostSpike, Rune::Ice,
            Rune::OnHit, Rune::Cluster, Rune::Shatter, Rune::Quake,
        ],
    },
    SenseiSpellEntry {
        name: "15R Gravity Annihilation",
        category: SpellCategory::OverchargeUlt,
        min_tier: 9,
        requires_overcharge: true,
        runes: &[
            Rune::Bolt, Rune::Homing, Rune::Pierce, Rune::Water,
            Rune::OnHit, Rune::Bounce, Rune::Lightning,
            Rune::OnExpire, Rune::GravityWell, Rune::Acid,
            Rune::Delay, Rune::Aoe, Rune::Bounce, Rune::Shatter, Rune::ForcePush,
        ],
    },

    // --- v4.0.0 New Physical Runes (85..88: Briar, SoulLink, NullField, Catalyst, 1x–4x Resonance) ---
    SenseiSpellEntry { name: "Briar Snare", category: SpellCategory::ArenaControl, min_tier: 2, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Briar] },
    SenseiSpellEntry { name: "Briar Wildfire", category: SpellCategory::ArenaControl, min_tier: 4, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Briar, Rune::OnHit, Rune::Fire] },
    SenseiSpellEntry { name: "Briar Barrier 2x", category: SpellCategory::ArenaControl, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Briar, Rune::Briar] },
    SenseiSpellEntry { name: "Ancient Bramble 4x", category: SpellCategory::ArenaControl, min_tier: 9, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Briar, Rune::Briar, Rune::Briar, Rune::Briar] },
    SenseiSpellEntry { name: "Soul Link Tether", category: SpellCategory::FastPoke, min_tier: 3, requires_overcharge: false, runes: &[Rune::Bolt, Rune::SoulLink] },
    SenseiSpellEntry { name: "Karmic Bind 2x", category: SpellCategory::FastPoke, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::SoulLink, Rune::SoulLink] },
    SenseiSpellEntry { name: "Karmic Chain 4x", category: SpellCategory::ArenaControl, min_tier: 9, requires_overcharge: false, runes: &[Rune::Bolt, Rune::SoulLink, Rune::SoulLink, Rune::SoulLink, Rune::SoulLink] },
    SenseiSpellEntry { name: "Null Field Dome", category: SpellCategory::CounterDefense, min_tier: 4, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::NullField] },
    SenseiSpellEntry { name: "Null Silence 2x", category: SpellCategory::CounterDefense, min_tier: 6, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::NullField, Rune::NullField] },
    SenseiSpellEntry { name: "Absolute Null 4x", category: SpellCategory::CounterDefense, min_tier: 9, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::NullField, Rune::NullField, Rune::NullField, Rune::NullField] },
    SenseiSpellEntry { name: "Catalyst Detonate", category: SpellCategory::FastPoke, min_tier: 3, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Catalyst] },
    SenseiSpellEntry { name: "Flame Catalyst", category: SpellCategory::FastPoke, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Fire, Rune::OnHit, Rune::Catalyst] },
    SenseiSpellEntry { name: "Chain Catalyst 3x", category: SpellCategory::FastPoke, min_tier: 7, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Catalyst, Rune::Catalyst, Rune::Catalyst] },
    SenseiSpellEntry { name: "Resonant Cataclysm 4x", category: SpellCategory::FastPoke, min_tier: 9, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Catalyst, Rune::Catalyst, Rune::Catalyst, Rune::Catalyst] },

    // --- v3.9.0 Progressive Rune Resonance (`2×` T3–T5, `3×` T6–T8, `4×` T9–T10) ---
    // T3–T5: Empowered 2× Resonance (fast, lethal, mana-efficient)
    SenseiSpellEntry { name: "Empowered Flame 2x", category: SpellCategory::FastPoke, min_tier: 3, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Fire, Rune::Fire] },
    SenseiSpellEntry { name: "Empowered Frost 2x", category: SpellCategory::FastPoke, min_tier: 4, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Ice, Rune::Ice] },
    SenseiSpellEntry { name: "Empowered Homing Flame 2x", category: SpellCategory::FastPoke, min_tier: 4, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Homing, Rune::Fire, Rune::Fire] },
    SenseiSpellEntry { name: "Empowered Swift Lightning 2x", category: SpellCategory::FastPoke, min_tier: 5, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Accelerate, Rune::Lightning, Rune::Lightning] },
    SenseiSpellEntry { name: "Empowered Arc Beam 2x", category: SpellCategory::FastPoke, min_tier: 6, requires_overcharge: false, runes: &[Rune::Beam, Rune::Beam, Rune::Lightning] },
    SenseiSpellEntry { name: "Phase Blink 2x", category: SpellCategory::CounterDefense, min_tier: 6, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Warp, Rune::Warp] },
    SenseiSpellEntry { name: "Twin Dispel 2x", category: SpellCategory::CounterTurret, min_tier: 6, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Dispel, Rune::Dispel] },
    SenseiSpellEntry { name: "Twin Meteor 2x", category: SpellCategory::ArenaControl, min_tier: 6, requires_overcharge: false, runes: &[Rune::Meteor, Rune::Meteor, Rune::Fire] },
    SenseiSpellEntry { name: "Twin Split Arc 2x", category: SpellCategory::FastPoke, min_tier: 6, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Split, Rune::Split, Rune::Lightning] },
    SenseiSpellEntry { name: "Empowered Acid Orb 2x", category: SpellCategory::FastPoke, min_tier: 6, requires_overcharge: false, runes: &[Rune::Orb, Rune::Orb, Rune::Acid] },

    // T6–T8: Awakened 3× Resonance
    SenseiSpellEntry { name: "Blue Fire Lance 3x", category: SpellCategory::FastPoke, min_tier: 6, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Fire, Rune::Fire, Rune::Fire] },
    SenseiSpellEntry { name: "Diamond Frost Spear 3x", category: SpellCategory::FastPoke, min_tier: 6, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Ice, Rune::Ice, Rune::Ice] },
    SenseiSpellEntry { name: "Rift Dash 3x", category: SpellCategory::CounterDefense, min_tier: 6, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Warp, Rune::Warp, Rune::Warp] },
    SenseiSpellEntry { name: "Hyper Beam 3x", category: SpellCategory::FastPoke, min_tier: 7, requires_overcharge: false, runes: &[Rune::Beam, Rune::Beam, Rune::Beam, Rune::Lightning] },
    SenseiSpellEntry { name: "Shatter Dispel 3x", category: SpellCategory::CounterTurret, min_tier: 7, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Dispel, Rune::Dispel, Rune::Dispel] },
    SenseiSpellEntry { name: "Awakened Portal 3x", category: SpellCategory::ArenaControl, min_tier: 8, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Portal, Rune::Portal, Rune::Portal] },
    SenseiSpellEntry { name: "Titan Golem 3x", category: SpellCategory::ArenaControl, min_tier: 8, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Golem, Rune::Golem, Rune::Golem] },

    // T9–T10: Ascended 4× Resonance & 14–16 Rune Resonance Grandmaster Ultimates
    SenseiSpellEntry { name: "Starfire Lance 4x", category: SpellCategory::FastPoke, min_tier: 9, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Fire, Rune::Fire, Rune::Fire, Rune::Fire] },
    SenseiSpellEntry { name: "Astral Singularity Warp 4x", category: SpellCategory::CounterDefense, min_tier: 9, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Warp, Rune::Warp, Rune::Warp, Rune::Warp] },
    SenseiSpellEntry { name: "Storm God Bolt 4x", category: SpellCategory::FastPoke, min_tier: 9, requires_overcharge: false, runes: &[Rune::Bolt, Rune::Lightning, Rune::Lightning, Rune::Lightning, Rune::Lightning] },
    SenseiSpellEntry { name: "Astral Hyperbeam 4x", category: SpellCategory::FastPoke, min_tier: 10, requires_overcharge: false, runes: &[Rune::Beam, Rune::Beam, Rune::Beam, Rune::Beam, Rune::Lightning, Rune::Lightning] },
    SenseiSpellEntry { name: "Colossus Golem 4x", category: SpellCategory::ArenaControl, min_tier: 10, requires_overcharge: false, runes: &[Rune::SelfCast, Rune::Golem, Rune::Golem, Rune::Golem, Rune::Golem] },
    SenseiSpellEntry {
        name: "16R Ascended Starfire Cataclysm",
        category: SpellCategory::EfficientUlt,
        min_tier: 9,
        requires_overcharge: false,
        runes: &[
            Rune::Bolt, Rune::Sacrifice, Rune::Fire, Rune::Fire, Rune::Fire,
            Rune::OnHit, Rune::Sacrifice, Rune::Ice, Rune::Ice,
            Rune::Delay, Rune::Wind, Rune::Wind,
            Rune::Chain, Rune::Lightning, Rune::Lightning, Rune::ForcePush,
        ],
    },
    SenseiSpellEntry {
        name: "16R Sovereign Resonance Apocalypse",
        category: SpellCategory::OverchargeUlt,
        min_tier: 10,
        requires_overcharge: true,
        runes: &[
            Rune::Bolt, Rune::Bolt, Rune::Bolt, Rune::Fire, Rune::Fire, Rune::Fire,
            Rune::OnHit, Rune::Lightning, Rune::Lightning, Rune::Lightning,
            Rune::Delay, Rune::Wind, Rune::Ice,
            Rune::OnExpire, Rune::Shatter, Rune::ForcePush,
        ],
    },
];

/// Mask-aware recipe stepper checking `compute_live_action_mask` (cooldowns, Sacrifice HP cap, Jinx, POP).
/// Never hits `CLEAR` mid-weave unless `urgent_switch` is true and casting is impossible!
#[inline]
fn step_live_recipe_masked(
    buf: &crate::runes::LiveRuneBuffer,
    mask: &[bool; crate::runes::RUNE_ACTION_COUNT],
    recipe: &[Rune],
    urgent_switch: bool,
) -> u8 {
    let cur = &buf.runes;
    if cur.len() <= recipe.len() && cur.iter().zip(recipe.iter()).all(|(a, b)| a == b) {
        if cur.len() == recipe.len() {
            return if mask[1] { 1 } else { 0 };
        }
        let act = (recipe[cur.len()] as usize) + 3;
        if mask[act] {
            return act as u8;
        }
        // Waiting on 2-tick channel_cd while weaving -> Idle (0) rather than aborting!
        if buf.channel_cd > 0 {
            return 0;
        }
        // Next rune is genuinely blocked (CD or mana cap): cast valid prefix if possible!
        return if mask[1] { 1 } else if mask[crate::runes::RUNE_ACTION_POP as usize] { crate::runes::RUNE_ACTION_POP } else { 0 };
    }
    if !urgent_switch && mask[1] && !cur.is_empty() {
        // Already have a complete, castable spell in the buffer: fire it (1 tick) instead of trashing it with CLEAR!
        1
    } else if urgent_switch && mask[2] {
        2
    } else if mask[crate::runes::RUNE_ACTION_POP as usize] && cur.len() >= 2 {
        crate::runes::RUNE_ACTION_POP
    } else if mask[2] {
        2
    } else {
        0
    }
}

/// Find a committed spell in `SENSEI_SPELLBOOK` whose prefix matches the current non-empty buffer
/// so higher-tier Senseis finish weaving multi-rune combos & 14–16 rune ults without self-interruption!
#[inline]
fn find_committed_spell(
    sim: &SimState,
    _me: &crate::sim::MageState,
    cur: &[Rune],
    tier_u8: u8,
    tier_max_len: usize,
    has_overcharge: bool,
    mask: &[bool; crate::runes::RUNE_ACTION_COUNT],
    channel_cd: u8,
) -> Option<&'static [Rune]> {
    if cur.is_empty() {
        return None;
    }
    // Prefer continuing an active 14–16 rune Ult (prefer OverchargeUlt & longest 16-rune match first!)
    if tier_u8 >= 7 && cur.len() >= 2 {
        let mut best: Option<(&'static [Rune], usize)> = None;
        for entry in SENSEI_SPELLBOOK {
            if !matches!(entry.category, SpellCategory::EfficientUlt | SpellCategory::OverchargeUlt) {
                continue;
            }
            if entry.min_tier > tier_u8 || entry.runes.len() > tier_max_len {
                continue;
            }
            if entry.requires_overcharge && !has_overcharge {
                continue;
            }
            if entry.runes.iter().any(|&r| sim.round_banned_mask[r as usize]) {
                continue;
            }
            if cur.len() <= entry.runes.len() && cur.iter().zip(entry.runes.iter()).all(|(a, b)| a == b) {
                let ok = if cur.len() == entry.runes.len() {
                    true
                } else {
                    let next_act = (entry.runes[cur.len()] as usize) + 3;
                    mask[next_act] || channel_cd > 0
                };
                if ok {
                    let score = entry.runes.len() + if entry.requires_overcharge { 20 } else { 0 };
                    if best.map_or(true, |(_, bs)| score > bs) {
                        best = Some((entry.runes, score));
                    }
                }
            }
        }
        if let Some((runes, _)) = best {
            return Some(runes);
        }
    }
    None
}

/// v4.3.0 Draft- and rotational-CD-aware Sensei recipe executor:
/// Filters recipes against `sim.round_banned_mask` and `me.rune_cooldowns`, falling back to an
/// open `SENSEI_SPELLBOOK` entry or a fast valid `[Bolt, (Mod), Effect]` / `[SelfCast, Arcane]`
/// synthesis so Sensei T1-T10 never deadlocks in Arena-Draft or under rotational CDs.
fn step_sensei_recipe_with_fallback(
    sim: &SimState,
    me: &crate::sim::MageState,
    mage_id: usize,
    mask: &[bool; crate::runes::RUNE_ACTION_COUNT],
    tier_u8: u8,
    tier_max_len: usize,
    has_overcharge: bool,
    has_los: bool,
    recipe: Option<&[Rune]>,
    urgent_switch: bool,
) -> u8 {
    let rune_open = |r: Rune| -> bool {
        !sim.round_banned_mask[r as usize]
            && (matches!(r, Rune::SelfCast | Rune::Bolt) || me.rune_cooldowns[r as usize] <= 0.0)
    };
    let recipe_open = |rec: &[Rune]| -> bool {
        if rec.is_empty() || rec.len() > tier_max_len {
            return false;
        }
        if !rec.iter().all(|&r| rune_open(r)) {
            return false;
        }
        if crate::runes::estimate_mana_with_extra(rec, None) > me.max_mana() {
            return false;
        }
        if me.rune_buf.runes.is_empty() && me.rune_buf.channel_cd == 0 && !mask[(rec[0] as usize) + 3] {
            return false;
        }
        true
    };

    let Some(primary) = recipe else {
        return 0;
    };

    if recipe_open(primary) {
        let mut ra = step_live_recipe_masked(&me.rune_buf, mask, primary, urgent_switch);
        if !mask[ra as usize] {
            ra = if mask[1] { 1 } else { 0 };
        }
        return ra;
    }

    // If buffer already holds a legal castable spell, fire it right away!
    if !me.rune_buf.runes.is_empty() && mask[1] {
        return 1;
    }

    // 0. For T5+, prefer high-DPS damaging rotation combos over utility spellbook entries when primary is on CD
    let rot_seed = (sim.tick / 90)
        .wrapping_add((mage_id as u64).wrapping_mul(17))
        .wrapping_add(sim.seed & 0xFF) as usize;
    if tier_u8 >= 5 {
        const FAST_DPS_LOS: &[&[Rune]] = &[
            &[Rune::Bolt, Rune::Homing, Rune::Lightning, Rune::Lightning],
            &[Rune::Bolt, Rune::Accelerate, Rune::Fire, Rune::Fire],
            &[Rune::Bolt, Rune::Pierce, Rune::FrostSpike, Rune::FrostSpike],
            &[Rune::Bolt, Rune::Amplify, Rune::Ice, Rune::Ice],
            &[Rune::Bolt, Rune::Homing, Rune::Acid, Rune::Acid],
            &[Rune::Bolt, Rune::Accelerate, Rune::Siphon, Rune::Siphon],
            &[Rune::Bolt, Rune::Fire, Rune::Fire, Rune::Fire],
            &[Rune::Bolt, Rune::Lightning, Rune::Lightning, Rune::Lightning],
            &[Rune::Bolt, Rune::Ice, Rune::Ice, Rune::Ice],
            &[Rune::Bolt, Rune::FrostSpike, Rune::FrostSpike],
            &[Rune::Bolt, Rune::Acid, Rune::Acid],
            &[Rune::Bolt, Rune::Siphon, Rune::Siphon],
            &[Rune::Bolt, Rune::Fire],
            &[Rune::Bolt, Rune::Lightning],
            &[Rune::Bolt, Rune::Ice],
        ];
        const FAST_DPS_NOLOS: &[&[Rune]] = &[
            &[Rune::Bolt, Rune::Phase, Rune::Accelerate, Rune::Ice],
            &[Rune::Bolt, Rune::Phase, Rune::Fire],
            &[Rune::Bolt, Rune::Phase, Rune::Lightning],
            &[Rune::Bolt, Rune::Phase, Rune::FrostSpike],
            &[Rune::Bolt, Rune::Phase, Rune::Acid],
            &[Rune::Bolt, Rune::Phase, Rune::Ice],
        ];
        let rot_list = if has_los { FAST_DPS_LOS } else { FAST_DPS_NOLOS };
        // First check if current non-empty buffer already prefixes one of these
        if !me.rune_buf.runes.is_empty() {
            for &rec in rot_list {
                if rec.starts_with(&me.rune_buf.runes)
                    && recipe_open(rec)
                    && crate::runes::estimate_mana_with_extra(rec, None) <= me.mana + 6.0
                {
                    let mut ra = step_live_recipe_masked(&me.rune_buf, mask, rec, urgent_switch);
                    if !mask[ra as usize] {
                        ra = if mask[1] { 1 } else { 0 };
                    }
                    return ra;
                }
            }
        }
        for &rec in rot_list {
            if recipe_open(rec) && crate::runes::estimate_mana_with_extra(rec, None) <= me.mana + 6.0 {
                let mut ra = step_live_recipe_masked(&me.rune_buf, mask, rec, urgent_switch);
                if !mask[ra as usize] {
                    ra = if mask[1] { 1 } else { 0 };
                }
                return ra;
            }
        }
        // When behind a wall (!has_los) and Phase/Zone are merely on their short rotational CD (not banned),
        // conserve mana instead of firing useless bolts into solid walls or Meteors into indoor ceilings.
        if !has_los && (!sim.round_banned_mask[Rune::Phase as usize] || !sim.round_banned_mask[Rune::Zone as usize]) {
            return 0;
        }
    }

    // 1. Search SENSEI_SPELLBOOK for a legal, unbanned, off-CD spell appropriate for this tier.
    //    Prefer fast, affordable offensive spells (len <= 5, cost <= me.mana) so high tiers keep
    //    high DPS cadence under rotational CDs instead of stalling on 14-rune ults.
    let mut chosen_sb: Option<&'static [Rune]> = None;
    let mut best_priority = 0u8;
    let mut matches_found = 0usize;
    let hp_frac = me.hp / me.max_hp();
    let cur_buf = &me.rune_buf.runes;
    for entry in SENSEI_SPELLBOOK {
        if entry.min_tier > tier_u8 || entry.runes.len() > tier_max_len {
            continue;
        }
        if entry.requires_overcharge && !has_overcharge {
            continue;
        }
        if matches!(entry.category, SpellCategory::EfficientUlt | SpellCategory::OverchargeUlt) {
            continue;
        }
        if entry.runes.contains(&Rune::Sacrifice) && hp_frac < 0.70 {
            continue;
        }
        if !recipe_open(entry.runes) {
            continue;
        }
        let est_mana = crate::runes::estimate_mana_with_extra(entry.runes, None);
        if est_mana > me.mana.max(30.0) {
            continue;
        }
        let is_self_only = entry.runes.first() == Some(&Rune::SelfCast);
        if is_self_only && hp_frac >= 0.65 {
            continue;
        }
        let prefix_match = !cur_buf.is_empty() && entry.runes.starts_with(cur_buf);
        let fast_lethal = !is_self_only && entry.runes.len() <= 5 && est_mana <= me.mana + 4.0;
        let high_tier_fast = fast_lethal && tier_u8 >= 5 && entry.runes.len() >= 3;
        let priority = if prefix_match && fast_lethal {
            5
        } else if prefix_match {
            4
        } else if high_tier_fast {
            3
        } else if fast_lethal {
            2
        } else {
            1
        };
        if priority > best_priority {
            best_priority = priority;
            matches_found = 1;
            chosen_sb = Some(entry.runes);
        } else if priority == best_priority {
            matches_found += 1;
            if chosen_sb.is_none() || (rot_seed % matches_found == 0) {
                chosen_sb = Some(entry.runes);
            }
        }
    }
    if let Some(sb_rec) = chosen_sb {
        let mut ra = step_live_recipe_masked(&me.rune_buf, mask, sb_rec, urgent_switch);
        if !mask[ra as usize] {
            ra = if mask[1] { 1 } else { 0 };
        }
        return ra;
    }

    // 2. Fast synthesized valid fallback from currently open runes (Bolt/Self + open Effect/Modifier)
    let mut open_effects: [Rune; 48] = [Rune::Fire; 48];
    let mut eff_cnt = 0usize;
    for &r in &Rune::ALL {
        if eff_cnt >= open_effects.len() {
            break;
        }
        if matches!(
            r.category(),
            crate::runes::RuneCategory::Elemental | crate::runes::RuneCategory::Manipulation
        ) && rune_open(r)
        {
            open_effects[eff_cnt] = r;
            eff_cnt += 1;
        }
    }
    if eff_cnt > 0 {
        let eff = open_effects[rot_seed % eff_cnt];
        let mut open_mod: Option<Rune> = None;
        if tier_max_len >= 3 && me.mana >= 28.0 {
            let mut mods_seen = 0usize;
            for &r in &Rune::ALL {
                if r.category() == crate::runes::RuneCategory::Modifier
                    && r != Rune::Sacrifice
                    && rune_open(r)
                {
                    mods_seen += 1;
                    if open_mod.is_none() || (rot_seed % mods_seen == 0) {
                        open_mod = Some(r);
                    }
                }
            }
        }
        let synth_buf: [Rune; 3] = if let Some(md) = open_mod {
            [Rune::Bolt, md, eff]
        } else {
            [Rune::Bolt, eff, Rune::Fire]
        };
        let synth_slice = if open_mod.is_some() { &synth_buf[..3] } else { &synth_buf[..2] };
        let mut ra = step_live_recipe_masked(&me.rune_buf, mask, synth_slice, urgent_switch);
        if !mask[ra as usize] {
            ra = if mask[1] { 1 } else { 0 };
        }
        return ra;
    }

    // 3. Last-resort open Arcane self-cast if all Elemental/Manipulation runes are somehow on CD
    for &r in &Rune::ALL {
        if r.category() == crate::runes::RuneCategory::Arcane && rune_open(r) && mask[(r as usize) + 3] {
            let synth = [Rune::SelfCast, r];
            let mut ra = step_live_recipe_masked(&me.rune_buf, mask, &synth, urgent_switch);
            if !mask[ra as usize] {
                ra = if mask[1] { 1 } else { 0 };
            }
            return ra;
        }
    }

    if mask[1] { 1 } else { 0 }
}

/// Point-to-segment squared distance helper for ActiveBeam telegraph & ray dodge.
#[inline]
fn dist_sq_point_to_seg(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> (f32, f32, f32) {
    let sx = x1 - x0;
    let sy = y1 - y0;
    let l2 = sx * sx + sy * sy;
    if l2 <= 1.0 {
        let dx = px - x0;
        let dy = py - y0;
        return (dx * dx + dy * dy, dx, dy);
    }
    let t = (((px - x0) * sx + (py - y0) * sy) / l2).clamp(0.0, 1.0);
    let cx = x0 + t * sx;
    let cy = y0 + t * sy;
    let dx = px - cx;
    let dy = py - cy;
    (dx * dx + dy * dy, dx, dy)
}

/// 10-Tier Sighted Dynamic Sensei (`T1 Novice` -> `T10 Sovereign`, v3.8.2):
/// 100% honest (only standard move/jump/aim + 88 live rune actions, strictly validated against `compute_live_action_mask`),
/// with physical counters (Water/Lava/Acid/TerrainChunk/Zone), commit-window anti-thrash, monotonic `T1 < ... < T10`
/// difficulty curve, and real 14–16 rune Efficient + Overcharge Ults on `T7–T10`.
pub fn sensei_action_tier(sim: &SimState, mage_id: usize, tier: SenseiTier) -> SingleHandAction {
    let Some(me) = sim.mages.get(mage_id) else {
        return SingleHandAction::default();
    };
    if !me.alive {
        return SingleHandAction::default();
    }

    let t = tier.as_u8();
    let live_mask = crate::rl::spatial::compute_live_action_mask(sim, mage_id);
    let mask = &live_mask.rune;

    // 1. Target acquisition (nearest living enemy)
    let mut best_d2 = f32::MAX;
    let mut target_id = None;
    for m in &sim.mages {
        if !m.alive || m.id == mage_id || (sim.mode.is_team_mode() && m.team == me.team) {
            continue;
        }
        let d2 = (m.x - me.x).powi(2) + (m.y - me.y).powi(2);
        if d2 < best_d2 {
            best_d2 = d2;
            target_id = Some(m.id);
        }
    }

    let (
        raw_tx,
        raw_ty,
        tvx,
        tvy,
        enemy_wet,
        enemy_oiled,
        enemy_frozen,
        enemy_on_ice,
        enemy_telegraph_beam,
        enemy_shield_active,
        enemy_buf_len,
        enemy_force_threat,
    ) = if let Some(tid) = target_id {
        let e = &sim.mages[tid];
        let beam_tel = e.rune_buf.runes.contains(&Rune::Beam);
        let force_tel = e.rune_buf.runes.contains(&Rune::ForcePush)
            || e.rune_buf.runes.contains(&Rune::Wind)
            || e.rune_buf.runes.contains(&Rune::Maelstrom);
        (
            e.x,
            e.y,
            e.vx,
            e.vy,
            e.statuses.wet > 0.0,
            e.statuses.oiled > 0.0,
            e.statuses.frozen > 0.0 || e.statuses.chilled > 0.0,
            e.on_ice,
            beam_tel,
            e.statuses.shield_hp > 18.0,
            e.rune_buf.runes.len(),
            force_tel,
        )
    } else {
        (WORLD_W * 0.5, 800.0, 0.0, 0.0, false, false, false, false, false, false, 0, false)
    };

    // Tier-scaled aim precision & velocity lead prediction (strictly monotonic T1..T10)
    let (mut tx, mut ty) = (raw_tx, raw_ty);
    if t == 1 {
        let wob = ((sim.tick as f32) * 0.17 + (mage_id as f32) * 1.9).sin() * 115.0;
        let wob_y = ((sim.tick as f32) * 0.13 + (mage_id as f32) * 2.7).cos() * 85.0;
        tx += wob;
        ty += wob_y;
    } else if t == 2 {
        let wob = ((sim.tick as f32) * 0.19 + (mage_id as f32) * 1.3).sin() * 42.0;
        let wob_y = ((sim.tick as f32) * 0.15 + (mage_id as f32) * 2.1).cos() * 28.0;
        tx += wob;
        ty += wob_y;
    } else if t == 3 {
        let wob = ((sim.tick as f32) * 0.21 + (mage_id as f32) * 1.1).sin() * 14.0;
        tx += wob;
    } else {
        let dist_raw = ((tx - me.x).powi(2) + (ty - me.y).powi(2)).sqrt();
        let lead_scale = match t {
            4 => 0.45,
            5 => 0.62,
            6 => 0.78,
            7 => 0.86,
            8 => 0.92,
            9 => 0.98,
            _ => 1.0, // T10 exact velocity lead prediction
        };
        let lead_t = ((dist_raw / 760.0) * lead_scale).clamp(0.03, 0.46);
        tx = (tx + tvx * lead_t).clamp(40.0, WORLD_W - 40.0);
        ty = (ty + tvy * lead_t * 0.68).clamp(40.0, crate::sim::WORLD_H - 110.0);
    }

    let dx = tx - me.x;
    let dy = ty - me.y;
    let dist = (dx * dx + dy * dy).sqrt().max(1.0);
    let has_los = sim.terrain.has_line_of_sight(me.x, me.y, raw_tx, raw_ty)
        && !crate::rl::spatial::is_smoke_occluded(&sim.fields, me.x, me.y, raw_tx, raw_ty);

    // 2. Terrain, Abyss & Biome Sensors
    let abyss_here = sim.terrain.has_abyss_below(me.x, me.y);
    let abyss_left = sim.terrain.has_abyss_below(me.x - 42.0, me.y);
    let abyss_right = sim.terrain.has_abyss_below(me.x + 42.0, me.y);
    let abyss_far_left = sim.terrain.has_abyss_below(me.x - 108.0, me.y);
    let abyss_far_right = sim.terrain.has_abyss_below(me.x + 108.0, me.y);

    let enemy_abyss_left = sim.terrain.has_abyss_below(raw_tx - 52.0, raw_ty);
    let enemy_abyss_right = sim.terrain.has_abyss_below(raw_tx + 52.0, raw_ty);
    let enemy_near_abyss = enemy_abyss_left || enemy_abyss_right || sim.terrain.has_abyss_below(raw_tx, raw_ty);

    // 3. Threat Scanning: Fluids (Water/Lava/Acid), Turrets (Zone/RuneTrap/Obelisk/Golem), Chunks, Projectiles, Beams, Vortexes
    let (fx, fy) = crate::sim::ElementalFields::field_coords(me.x, me.y);
    let fidx = fy * crate::sim::FIELD_W + fx;
    let in_lava = sim.fields.lava_density[fidx] > 0;
    let in_acid = sim.fields.acid_density[fidx] > 0;
    let in_water = sim.fields.water_density[fidx] >= 2;
    let in_lava_acid = in_lava || in_acid;

    let mut near_water_pos: Option<(f32, f32)> = None;
    let mut near_lava_pos: Option<(f32, f32)> = None;
    let mut near_acid_pos: Option<(f32, f32)> = None;
    let mut near_water = 0usize;
    let mut enemy_near_water = 0usize;
    let mut enemy_near_lava = 0usize;
    let mut enemy_near_acid = 0usize;
    let mut near_matter = 0usize;
    if t >= 3 {
        let pcnt = sim.fields.particle_count();
        let step = if pcnt > 180 { 2 } else { 1 };
        let mut i = 0;
        let mut best_wd2 = 135.0_f32 * 135.0;
        let mut best_ld2 = 155.0_f32 * 155.0;
        let mut best_ad2 = 145.0_f32 * 145.0;
        while i < pcnt {
            let px = sim.fields.px[i];
            let py = sim.fields.py[i];
            let d2 = (px - me.x).powi(2) + (py - me.y).powi(2);
            if d2 < 210.0 * 210.0 {
                near_matter += step;
                let owner = sim.fields.powner[i];
                let is_enemy_fluid = owner >= 0 && owner != mage_id as i8;
                match sim.fields.pkind[i] {
                    crate::sim::ParticleKind::Water => {
                        if owner != mage_id as i8 {
                            near_water += step;
                        }
                        if is_enemy_fluid {
                            enemy_near_water += step;
                            if d2 < best_wd2 {
                                best_wd2 = d2;
                                near_water_pos = Some((px, py));
                            }
                        }
                    }
                    crate::sim::ParticleKind::Lava => {
                        if is_enemy_fluid {
                            enemy_near_lava += step;
                            if d2 < best_ld2 {
                                best_ld2 = d2;
                                near_lava_pos = Some((px, py));
                            }
                        } else if in_lava && d2 < best_ld2 {
                            best_ld2 = d2;
                            near_lava_pos = Some((px, py));
                        }
                    }
                    crate::sim::ParticleKind::Acid => {
                        if is_enemy_fluid {
                            enemy_near_acid += step;
                            if d2 < best_ad2 {
                                best_ad2 = d2;
                                near_acid_pos = Some((px, py));
                            }
                        } else if in_acid && d2 < best_ad2 {
                            best_ad2 = d2;
                            near_acid_pos = Some((px, py));
                        }
                    }
                    _ => {}
                }
            }
            i += step;
        }
    }

    // Enemy-spawned fluids always trigger immediate counter; neutral biome fluids only trigger when actually standing in them (throttled),
    // and never waste mana cleansing/fighting endless biome water in SunkenFloodedTemple unless the enemy is flooding water.
    let is_water_biome = sim.biome == Biome::SunkenFloodedTemple;
    let water_threat = enemy_near_water >= 4
        || (me.statuses.wet > 0.0 && me.statuses.cleanse_cd <= 0.0 && !is_water_biome)
        || (in_water && !is_water_biome && (sim.tick / 45) % 4 == 0 && near_water_pos.is_some());
    let lava_threat = enemy_near_lava >= 3 || (in_lava && (sim.tick / 30) % 2 == 0);
    let acid_threat = enemy_near_acid >= 3 || me.statuses.corroded > 0.0 || (in_acid && (sim.tick / 30) % 2 == 0);

    // Scan enemy Zones, RuneTraps, Obelisks, Golems & Domains with exact target position!
    let mut in_enemy_zone = false;
    let mut zone_escape_dx = 0.0_f32;
    let mut enemy_turret_pos: Option<(f32, f32, f32)> = None; // (x, y, d2)
    for z in &sim.zones {
        if z.owner == mage_id {
            continue;
        }
        let zx = me.x - z.x;
        let zy = me.y - z.y;
        let zd2 = zx * zx + zy * zy;
        if !z.is_barrier && !z.is_leyline && zd2 < (z.radius + 28.0).powi(2) {
            in_enemy_zone = true;
            zone_escape_dx += if zx.abs() > 1.0 { zx.signum() } else { (WORLD_W * 0.5 - me.x).signum() };
        }
        let z_threat_r = (z.radius + 150.0).max(220.0);
        if zd2 < z_threat_r * z_threat_r {
            if enemy_turret_pos.map_or(true, |(_, _, bd2)| zd2 < bd2) {
                enemy_turret_pos = Some((z.x, z.y, zd2));
            }
        }
    }
    for ob in &sim.obelisks {
        if ob.owner != mage_id && ob.hp > 0.0 {
            let d2 = (ob.x - me.x).powi(2) + (ob.y - me.y).powi(2);
            if d2 < 540.0 * 540.0 && enemy_turret_pos.map_or(true, |(_, _, bd2)| d2 < bd2) {
                enemy_turret_pos = Some((ob.x, ob.y, d2));
            }
        }
    }
    for g in &sim.golems {
        if g.owner != mage_id && g.hp > 0.0 {
            let d2 = (g.x - me.x).powi(2) + (g.y - me.y).powi(2);
            if d2 < 440.0 * 440.0 && enemy_turret_pos.map_or(true, |(_, _, bd2)| d2 < bd2) {
                enemy_turret_pos = Some((g.x, g.y, d2));
            }
        }
    }
    let enemy_has_domain = sim.domains.iter().any(|d| d.owner != mage_id);
    let in_hazard = t >= 2 && (in_lava_acid || (t >= 3 && in_enemy_zone));

    // Scan hostile projectiles & RuneTraps
    let mut incoming_proj = false;
    let mut urgent_proj = false;
    let mut heavy_proj = false;
    let mut dodge_perp_x = 0.0_f32;
    let mut dodge_perp_y = 0.0_f32;
    let mut closest_threat_d2 = f32::MAX;
    for p in &sim.projectiles {
        if p.owner == mage_id {
            continue;
        }
        let to_x = me.x - p.x;
        let to_y = me.y - p.y;
        let d2 = to_x * to_x + to_y * to_y;
        if p.kind == crate::sim::ProjectileKind::RuneTrap && d2 < 380.0 * 380.0 {
            if enemy_turret_pos.map_or(true, |(_, _, bd2)| d2 < bd2) {
                enemy_turret_pos = Some((p.x, p.y, d2));
            }
        }
        if d2 >= 320.0 * 320.0 || d2 <= 1.0 {
            continue;
        }
        let spd = (p.vx * p.vx + p.vy * p.vy).sqrt();
        if spd < 25.0 {
            continue;
        }
        let align = (to_x * p.vx + to_y * p.vy) / (d2.sqrt() * spd);
        if align > 0.42 {
            incoming_proj = true;
            let is_heavy = p.radius >= 11.0 || p.mass >= 2.0 || matches!(p.segment.delivery, Some(Rune::Meteor | Rune::Orb)) || p.segment.effects.contains(&Rune::WorldSlash);
            if is_heavy && d2 < 165.0 * 165.0 && align > 0.55 {
                heavy_proj = true;
            }
            if d2 < 175.0 * 175.0 && align > 0.55 {
                urgent_proj = true;
            }
            if d2 < closest_threat_d2 {
                closest_threat_d2 = d2;
                let cross = p.vx * to_y - p.vy * to_x;
                let sgn = if cross >= 0.0 { 1.0 } else { -1.0 };
                dodge_perp_x = (-p.vy / spd) * sgn;
                dodge_perp_y = (p.vx / spd) * sgn;
            }
        }
    }

    // Scan flying enemy TerrainChunks with exact position for ForcePush/Reflect/Wind/Shatter/Pulverize/Devour counter!
    let mut incoming_chunk = false;
    let mut urgent_chunk = false;
    let mut incoming_chunk_pos: Option<(f32, f32, f32)> = None;
    for b in &sim.boulders {
        if b.owner == mage_id {
            continue;
        }
        let to_x = me.x - b.x;
        let to_y = me.y - b.y;
        let d2 = to_x * to_x + to_y * to_y;
        if d2 >= 260.0 * 260.0 || d2 <= 1.0 {
            continue;
        }
        let spd = (b.vx * b.vx + b.vy * b.vy).sqrt();
        if spd > 100.0 {
            let align = (to_x * b.vx + to_y * b.vy) / (d2.sqrt() * spd);
            if align > 0.35 || d2 < 130.0 * 130.0 {
                incoming_chunk = true;
                if d2 < 175.0 * 175.0 {
                    urgent_chunk = true;
                }
                if incoming_chunk_pos.map_or(true, |(_, _, bd2)| d2 < bd2) {
                    incoming_chunk_pos = Some((b.x, b.y, d2));
                }
            }
        }
    }

    // Scan ActiveBeam telegraphs & active rays
    let mut active_beam_threat = false;
    let mut beam_dodge_x = 0.0_f32;
    let mut beam_dodge_y = -0.7_f32;
    for b in &sim.active_beams {
        if b.owner == mage_id || (b.telegraph_left <= 0.0 && b.active_left <= 0.0) {
            continue;
        }
        let (bd2, perp_x, perp_y) = dist_sq_point_to_seg(me.x, me.y, b.x0, b.y0, b.x1, b.y1);
        if bd2 < 68.0 * 68.0 {
            active_beam_threat = true;
            let l = (perp_x * perp_x + perp_y * perp_y).sqrt().max(1.0);
            beam_dodge_x = perp_x / l;
            beam_dodge_y = if perp_y.abs() > 0.15 { perp_y / l } else { -0.85 };
            break;
        }
    }
    let beam_telegraphed = active_beam_threat || enemy_telegraph_beam;

    // Scan BlackHole & Maelstrom gravitational pull
    let mut in_vortex = false;
    let mut vortex_escape_x = 0.0_f32;
    for bh in &sim.black_holes {
        if bh.owner == mage_id {
            continue;
        }
        let d2 = (me.x - bh.x).powi(2) + (me.y - bh.y).powi(2);
        if d2 < 275.0 * 275.0 {
            in_vortex = true;
            vortex_escape_x += if me.x >= bh.x { 1.0 } else { -1.0 };
        }
    }
    for ms in &sim.maelstroms {
        if ms.owner == mage_id {
            continue;
        }
        let d2 = (me.x - ms.x).powi(2) + (me.y - ms.y).powi(2);
        if d2 < 240.0 * 240.0 {
            in_vortex = true;
            vortex_escape_x += if me.x >= ms.x { 1.0 } else { -1.0 };
        }
    }

    let threatened = incoming_proj || incoming_chunk || active_beam_threat || in_vortex;
    let lethal_threat = ((urgent_proj || active_beam_threat) && (me.hp / me.max_hp() < 0.30)) || (urgent_chunk && incoming_chunk_pos.map_or(false, |(_, _, d2)| d2 < 145.0 * 145.0));

    // 4. Advanced Movement, 7-Map Navigation, Anti-Stuck & Tiered Active Dodging
    let mut move_dir = 1u8;
    let mut jump = 0u8;

    let opt_min = if t >= 7 && me.hp < me.max_hp() * 0.38 { 290.0 } else { 185.0 };
    let opt_max = if t >= 6 { 400.0 } else { 460.0 };

    if me.x < 260.0 {
        move_dir = 2;
    } else if me.x > WORLD_W - 260.0 {
        move_dir = 0;
    } else if !has_los {
        if me.stuck_timer > 0.95 {
            move_dir = if dx > 0.0 { 0 } else { 2 };
        } else {
            move_dir = if dx > 0.0 { 2 } else { 0 };
        }
    } else if dist > opt_max {
        move_dir = if dx > 0.0 { 2 } else { 0 };
    } else if dist < opt_min {
        move_dir = if dx > 0.0 { 0 } else { 2 };
    } else if t >= 5 {
        let strafe_phase = ((sim.tick / 24) + (mage_id as u64)) % 3;
        move_dir = match strafe_phase {
            0 => 0,
            1 => 2,
            _ => 1,
        };
    }

    if t >= 3 {
        if in_enemy_zone && zone_escape_dx.abs() > 0.01 {
            move_dir = if zone_escape_dx > 0.0 { 2 } else { 0 };
            if me.jumps_left > 0 {
                jump = 1;
            }
        } else if in_lava_acid && me.jumps_left > 0 {
            jump = 1;
            move_dir = if WORLD_W * 0.5 > me.x { 2 } else { 0 };
        } else if in_water && me.jumps_left > 0 && (sim.tick % 12 < 8) {
            jump = 1;
        }
    }
    if t >= 7 && in_vortex {
        move_dir = if vortex_escape_x >= 0.0 { 2 } else { 0 };
        if me.jumps_left > 0 {
            jump = 1;
        }
    }
    if t >= 6 && active_beam_threat {
        move_dir = if beam_dodge_x >= 0.0 { 2 } else { 0 };
        if me.jumps_left > 0 && beam_dodge_y < 0.2 {
            jump = 1;
        }
    } else if t >= 3 && (urgent_proj || urgent_chunk || (t >= 7 && incoming_proj)) {
        if dodge_perp_x.abs() > 0.2 {
            move_dir = if dodge_perp_x > 0.0 { 2 } else { 0 };
        }
        if me.jumps_left > 0 && (dodge_perp_y < -0.15 || urgent_proj || urgent_chunk) && !(me.on_ice && (abyss_far_left || abyss_far_right)) {
            jump = 1;
        }
    }

    if t >= 7 && enemy_force_threat {
        let near_edge_l = sim.terrain.has_abyss_below(me.x - 90.0, me.y);
        let near_edge_r = sim.terrain.has_abyss_below(me.x + 90.0, me.y);
        if near_edge_l && !near_edge_r {
            move_dir = 2;
        } else if near_edge_r && !near_edge_l {
            move_dir = 0;
        }
    }

    let dir_sign_pre = (move_dir as f32) - 1.0;
    if t >= 3 && me.jumps_left > 0 {
        let high_ground_biome = matches!(
            sim.biome,
            Biome::GrandMageSpire
                | Biome::ShatteredSkyIslands
                | Biome::FrozenGlacierCitadel
                | Biome::ObsidianPrismSanctum
        );
        let plat_above_ahead = dir_sign_pre != 0.0
            && !sim.terrain.is_solid_world(me.x, me.y - 44.0)
            && sim.terrain.is_solid_world(me.x + dir_sign_pre * 54.0, me.y - 46.0);
        if (high_ground_biome && plat_above_ahead && (dy < -40.0 || t >= 5))
            || (!has_los && dy < -45.0)
            || dy < -150.0
        {
            jump = 1;
        }
    }

    // Abyss avoidance & chasm jumping (T2+)
    if t >= 2 {
        if abyss_here {
            let solid_l = !abyss_left || !abyss_far_left;
            let solid_r = !abyss_right || !abyss_far_right;
            if solid_l && !solid_r {
                move_dir = 0;
            } else if solid_r && !solid_l {
                move_dir = 2;
            } else {
                move_dir = if WORLD_W * 0.5 >= me.x { 2 } else { 0 };
            }
            if me.jumps_left > 0 {
                jump = 1;
            }
        } else if move_dir == 0 && (abyss_left || (t >= 4 && (me.on_ice || me.vx < -140.0) && abyss_far_left)) {
            if t >= 3 && !abyss_far_left && !me.on_ice && dx < -40.0 && me.jumps_left > 0 && me.grounded {
                jump = 1;
            } else {
                move_dir = if !abyss_right && !abyss_far_right { 2 } else { 1 };
            }
        } else if move_dir == 2 && (abyss_right || (t >= 4 && (me.on_ice || me.vx > 140.0) && abyss_far_right)) {
            if t >= 3 && !abyss_far_right && !me.on_ice && dx > 40.0 && me.jumps_left > 0 && me.grounded {
                jump = 1;
            } else {
                move_dir = if !abyss_left && !abyss_far_left { 0 } else { 1 };
            }
        }
    }

    let dir_sign = (move_dir as f32) - 1.0;
    let wall_ahead = dir_sign != 0.0 && sim.terrain.is_solid_world(me.x + dir_sign * 34.0, me.y);
    if wall_ahead && me.jumps_left > 0 {
        jump = 1;
    }

    let wall_left = sim.terrain.is_solid_world(me.x - 28.0, me.y);
    let wall_right = sim.terrain.is_solid_world(me.x + 28.0, me.y);
    let trapped_in_pit = wall_left && wall_right && me.grounded;
    let stuck_thresh = (1.15 - (t.saturating_sub(3) as f32) * 0.08).clamp(0.55, 1.15);
    let is_stuck = t >= 3 && (me.stuck_timer >= stuck_thresh || (trapped_in_pit && me.stuck_timer >= stuck_thresh * 0.55));
    if is_stuck && me.jumps_left > 0 {
        jump = 1;
    }

    // 5. Aim vector & Spellcraft Capabilities
    let mut aim_dx = (dx / crate::sim::CURSOR_MAX_RADIUS).clamp(-1.0, 1.0);
    let mut aim_dy = (dy / crate::sim::CURSOR_MAX_RADIUS).clamp(-1.0, 1.0);
    let aim_at = |px: f32, py: f32| -> (f32, f32) {
        (
            ((px - me.x) / crate::sim::CURSOR_MAX_RADIUS).clamp(-1.0, 1.0),
            ((py - me.y) / crate::sim::CURSOR_MAX_RADIUS).clamp(-1.0, 1.0),
        )
    };
    // Instant/hitscan aim (for Zone & Beam which have ~0 travel time — avoids over-leading a strafing enemy!)
    let instant_tx = (raw_tx + tvx * 0.07).clamp(40.0, WORLD_W - 40.0);
    let instant_ty = (raw_ty + tvy * 0.05).clamp(40.0, crate::sim::WORLD_H - 110.0);
    let (instant_aim_dx, instant_aim_dy) = aim_at(instant_tx, instant_ty);
    let tier_max_len = sim.max_live_buffer_len.min(tier.max_runes());

    // Instant POP (action 87) on mana deadlock OR CD/condition-blocked buffer (e.g. [SelfCast, Cleanse] after wet expires!)
    let est_cost = me.rune_buf.estimated_mana();
    let buf_has_blocked_rune = me.rune_buf.runes.len() >= 2
        && !mask[1]
        && me.rune_buf.channel_cd == 0
        && est_cost <= me.mana
        && (
            (me.rune_buf.runes.contains(&Rune::Cleanse) && (me.statuses.cleanse_cd > 0.0 || !me.statuses.has_any_debuff()))
            || (me.rune_buf.runes.contains(&Rune::Heal) && (me.heal_cd > 0.0 || me.hp >= me.max_hp() - 10.0))
            || (me.rune_buf.runes.contains(&Rune::Shield) && (me.statuses.shield_cd > 0.0 || me.statuses.shield_hp > 10.0))
            || (me.rune_buf.runes.contains(&Rune::Reflect) && (me.statuses.reflect_cd > 0.0 || me.statuses.reflect_timer > 0.0))
            || (me.rune_buf.runes.contains(&Rune::Dispel) && me.statuses.dispel_cd > 0.0)
        );
    if (t >= 7 && !me.rune_buf.runes.is_empty() && est_cost > me.max_mana())
        || (t >= 4 && buf_has_blocked_rune)
    {
        let fix_act = if mask[crate::runes::RUNE_ACTION_POP as usize] {
            crate::runes::RUNE_ACTION_POP
        } else if mask[2] {
            2
        } else {
            0
        };
        if fix_act != 0 {
            return SingleHandAction {
                aim_dx,
                aim_dy,
                move_dir,
                jump,
                rune_act: fix_act,
                is_live_rune_act: true,
            };
        }
    }

    // Hard Warp anti-loop & cooldown (v3.8.3):
    // >= 1.2s CD after a successful Warp; 2.5s lockout if previous Warp moved < 40px.
    let rune_open = |r: Rune| -> bool {
        !sim.round_banned_mask[r as usize]
            && (matches!(r, Rune::SelfCast | Rune::Bolt) || me.rune_cooldowns[r as usize] <= 0.0)
    };
    let warp_dt = sim.time - me.last_warp_time;
    let warp_fizzled_recently = me.last_warp_time >= 0.0 && me.last_warp_dist < 40.0 && warp_dt < 2.5;
    let can_sensei_warp = !warp_fizzled_recently
        && (me.last_warp_time < 0.0 || warp_dt >= 1.2)
        && rune_open(Rune::Warp);

    // Explicit verified open-air landing spot selector for Warp:
    // Checks full mage AABB clearance, no Lava/Acid, floor below (not open abyss), dist >= 110px,
    // and prefers spots outside enemy Zones. Returns None if no safe landing exists.
    let find_safe_warp_target = |prefer_x: f32, prefer_y: f32| -> Option<(f32, f32)> {
        let safe_max_y = sim.safe_mage_max_y();
        let min_x = crate::sim::BORDER_MARGIN + 36.0;
        let max_x = WORLD_W - crate::sim::BORDER_MARGIN - 36.0;
        let min_y = crate::sim::BORDER_MARGIN + 36.0;
        let max_y = (safe_max_y - 24.0).max(min_y + 20.0);

        let base_dx = if prefer_x.abs() > 0.12 {
            prefer_x
        } else if me.x > WORLD_W * 0.5 {
            -0.65
        } else {
            0.65
        };
        let base_dy = prefer_y.clamp(-0.92, -0.25);
        let blen = (base_dx * base_dx + base_dy * base_dy).sqrt().max(1e-4);
        let bdx = base_dx / blen;
        let bdy = base_dy / blen;
        let base_ang = bdy.atan2(bdx);

        let to_center_ang = (-0.55_f32).atan2((WORLD_W * 0.5 - me.x).signum() * 0.75);
        let angles = [
            base_ang,
            base_ang - 0.35,
            base_ang + 0.35,
            base_ang - 0.72,
            base_ang + 0.72,
            to_center_ang,
            -std::f32::consts::FRAC_PI_2,
            -std::f32::consts::FRAC_PI_2 - 0.55,
            -std::f32::consts::FRAC_PI_2 + 0.55,
        ];
        let radii = [240.0_f32, 340.0, 460.0, 560.0, 170.0, 130.0];
        let mut fallback_in_zone: Option<(f32, f32)> = None;

        for &r in &radii {
            for &ang in &angles {
                let wx = (me.x + ang.cos() * r).clamp(min_x, max_x);
                let wy = (me.y + ang.sin() * r).clamp(min_y, max_y);
                let d_me = ((wx - me.x).powi(2) + (wy - me.y).powi(2)).sqrt();
                if d_me < 110.0 || d_me > crate::sim::CURSOR_MAX_RADIUS - 16.0 {
                    continue;
                }
                if !sim.terrain.is_aabb_clear(wx, wy, crate::sim::MAGE_RADIUS * 0.95, crate::sim::MAGE_RADIUS * 0.95) {
                    continue;
                }
                if sim.terrain.has_abyss_below(wx, wy) {
                    continue;
                }
                let (wfx, wfy) = crate::sim::ElementalFields::field_coords(wx, wy);
                let wfidx = wfy * crate::sim::FIELD_W + wfx;
                if sim.fields.lava_density[wfidx] > 0 || sim.fields.acid_density[wfidx] > 0 {
                    continue;
                }
                let in_ez = sim.zones.iter().any(|z| {
                    z.owner != mage_id
                        && !z.is_barrier
                        && !z.is_leyline
                        && ((wx - z.x).powi(2) + (wy - z.y).powi(2)) < (z.radius + 42.0).powi(2)
                });
                if !in_ez {
                    return Some((wx, wy));
                } else if fallback_in_zone.is_none() {
                    fallback_in_zone = Some((wx, wy));
                }
            }
        }
        fallback_in_zone
    };

    // Never press CAST (1) for Self->Warp until the cursor has travelled >= 90px from mage AND near (wx, wy)!
    let step_warp_with_cursor_gate = |wx: f32, wy: f32, urgent: bool| -> (f32, f32, u8) {
        let (adx, ady) = aim_at(wx, wy);
        let mut act = step_live_recipe_masked(&me.rune_buf, mask, &[Rune::SelfCast, Rune::Warp], urgent);
        if act == 1 {
            let cur_dist_me = ((me.aim_x - me.x).powi(2) + (me.aim_y - me.y).powi(2)).sqrt();
            let cur_dist_tgt = ((me.aim_x - wx).powi(2) + (me.aim_y - wy).powi(2)).sqrt();
            let cur_safe_air = !sim.terrain.is_solid_world(me.aim_x, me.aim_y)
                && !sim.terrain.has_abyss_below(me.aim_x, me.aim_y);
            if cur_dist_me < 90.0 || (cur_dist_tgt > 220.0 && !cur_safe_air) {
                act = 0; // Hold CAST 1 tick while cursor moves at 260 px/tick
            }
        }
        (adx, ady, act)
    };

    // --- T1 (Novice, MaxRunes 4): intentionally slow beginner with aim wobble & no dodging/sustain ---
    if t == 1 {
        let phase1 = ((sim.tick / 110) + (mage_id as u64)) % 4;
        let idle_pause = me.rune_buf.runes.is_empty() && ((sim.tick / 5 + mage_id as u64) % 14) < 10;
        let recipe: Option<&[Rune]> = if idle_pause {
            None
        } else if !has_los {
            if dist < 440.0 && me.mana > 26.0 { Some(&[Rune::Bolt, Rune::Shatter]) } else { None }
        } else {
            match phase1 {
                0 => Some(&[Rune::Bolt, Rune::Fire]),
                1 => Some(&[Rune::Bolt, Rune::Ice]),
                2 => Some(&[Rune::Orb, Rune::Fire]),
                _ => Some(&[Rune::Bolt, Rune::Lightning]),
            }
        };
        let rune_act = step_sensei_recipe_with_fallback(
            sim, me, mage_id, mask, t, tier_max_len, false, has_los, recipe, false,
        );
        return SingleHandAction { aim_dx, aim_dy, move_dir, jump, rune_act, is_live_rune_act: true };
    }

    let hp_frac = me.hp / me.max_hp();
    let can_shield = me.statuses.shield_hp <= 10.0 && me.statuses.shield_cd <= 0.0 && rune_open(Rune::Shield);
    let can_heal = me.heal_cd <= 0.0 && me.hp < me.max_hp() - 10.0 && rune_open(Rune::Heal);
    let can_reflect = me.statuses.reflect_timer <= 0.05 && me.statuses.reflect_cd <= 0.0 && rune_open(Rune::Reflect);
    let can_cleanse = me.statuses.cleanse_cd <= 0.0 && me.statuses.has_any_debuff() && rune_open(Rune::Cleanse);
    let can_mana_font = me.statuses.mana_font_cd <= 0.0 && me.statuses.overcharge_timer <= 0.0 && rune_open(Rune::ManaFont);
    let can_dispel = me.statuses.dispel_cd <= 0.0 && rune_open(Rune::Dispel);
    let can_jinx = me.statuses.jinx_cd <= 0.0 && rune_open(Rune::Jinx);
    let can_decoy = me.statuses.decoy_cd <= 0.0 && !sim.decoys.iter().any(|d| d.owner == mage_id) && rune_open(Rune::Decoy);
    let can_anchor = me.statuses.anchor_cd <= 0.0 && rune_open(Rune::Anchor);
    let can_levitator = me.statuses.levitator_cd <= 0.0 && rune_open(Rune::Levitator);
    let can_multiply = me.statuses.multiply_cd <= 0.0 && rune_open(Rune::Multiply);
    let can_obelisk = me.statuses.obelisk_cd <= 0.0 && !sim.obelisks.iter().any(|o| o.owner == mage_id && o.hp > 0.0) && rune_open(Rune::Obelisk);
    let can_astral_echo = me.statuses.astral_echo_cd <= 0.0 && !sim.astral_echoes.iter().any(|a| a.owner == mage_id) && rune_open(Rune::AstralEcho);
    let can_black_hole = me.statuses.black_hole_cd <= 0.0 && !sim.black_holes.iter().any(|b| b.owner == mage_id) && rune_open(Rune::BlackHole);
    let can_maelstrom = me.statuses.maelstrom_cd <= 0.0 && !sim.maelstroms.iter().any(|m| m.owner == mage_id) && rune_open(Rune::Maelstrom);
    let can_world_slash = me.statuses.world_slash_cd <= 0.0 && rune_open(Rune::WorldSlash);
    let can_portal = me.statuses.portal_cd <= 0.0 && !sim.portals.iter().any(|p| p.owner == mage_id) && rune_open(Rune::Portal);
    let can_rewind = me.statuses.rewind_cd <= 0.0 && rune_open(Rune::Rewind);
    let can_mimic = me.statuses.mimic_cd <= 0.0 && sim.has_enemy_mimic_spell(mage_id) && rune_open(Rune::Mimic);
    let can_spirit_walk = me.statuses.spirit_walk_cd <= 0.0 && me.statuses.spirit_walk_timer <= 0.0 && rune_open(Rune::SpiritWalk);
    let can_domain = me.statuses.domain_cd <= 0.0 && !sim.domains.iter().any(|d| d.owner == mage_id) && rune_open(Rune::Domain);
    let can_devour = me.statuses.devour_cd <= 0.0 && me.statuses.devour_timer <= 0.0 && rune_open(Rune::Devour);
    let can_chrono_haste = me.statuses.chrono_haste_cd <= 0.0 && me.statuses.chrono_haste_timer <= 0.0 && rune_open(Rune::ChronoHaste);
    let can_golem = me.statuses.golem_cd <= 0.0 && !sim.golems.iter().any(|g| g.owner == mage_id && g.hp > 0.0) && rune_open(Rune::Golem);
    let can_architect = me.statuses.architect_cd <= 0.0 && rune_open(Rune::Architect);
    let can_solidify = me.statuses.solidify_cd <= 0.0 && rune_open(Rune::Solidify);
    let rewind_hp_gain = (me.rewind_sample_ago(149).hp - me.hp).max(0.0) * 0.65;

    // --- T2 (Apprentice, MaxRunes 6): moderate pauses, basic Heal/Shield & 2-3 rune combos ---
    if t == 2 {
        let phase2 = ((sim.tick / 100) + (mage_id as u64)) % 4;
        let idle_pause = me.rune_buf.runes.is_empty() && ((sim.tick / 7 + mage_id as u64) % 10) < 3;
        let recipe: Option<&[Rune]> = if can_heal && hp_frac < 0.45 && !in_hazard && me.mana > 18.0 {
            Some(&[Rune::SelfCast, Rune::Heal])
        } else if can_shield && hp_frac < 0.50 && me.mana > 40.0 {
            Some(&[Rune::SelfCast, Rune::Shield])
        } else if idle_pause {
            None
        } else if !has_los {
            if me.mana > 25.0 { Some(&[Rune::Bolt, Rune::Shatter]) } else { None }
        } else if enemy_oiled {
            Some(&[Rune::Bolt, Rune::Fire])
        } else if enemy_wet {
            Some(&[Rune::Bolt, Rune::Lightning])
        } else if phase2 == 0 && tier_max_len >= 3 {
            Some(&[Rune::Bolt, Rune::Water, Rune::Lightning])
        } else if phase2 == 1 && tier_max_len >= 3 {
            Some(&[Rune::Bolt, Rune::Oil, Rune::Fire])
        } else if phase2 == 2 {
            Some(&[Rune::Orb, Rune::Ice])
        } else {
            Some(&[Rune::Bolt, Rune::Fire])
        };
        let rune_act = step_sensei_recipe_with_fallback(
            sim, me, mage_id, mask, t, tier_max_len, false, has_los, recipe, false,
        );
        return SingleHandAction { aim_dx, aim_dy, move_dir, jump, rune_act, is_live_rune_act: true };
    }

    // --- T5+ Emergency Abyss-Fall Warp Rescue ---
    if t >= 5 && can_sensei_warp && abyss_here && me.vy > 105.0 && me.jumps_left == 0 && me.mana >= 20.0 {
        if let Some((wx, wy)) = find_safe_warp_target((WORLD_W * 0.5 - me.x).signum() * 0.65, -0.75) {
            let (adx, ady, act) = step_warp_with_cursor_gate(wx, wy, true);
            return SingleHandAction { aim_dx: adx, aim_dy: ady, move_dir, jump, rune_act: act, is_live_rune_act: true };
        }
    }

    // --- T3+ Stuck Recovery (with Warp anti-loop & Quake/Shatter/ForcePush fallback) ---
    if is_stuck {
        if can_sensei_warp && me.mana > 22.0 {
            if let Some((wx, wy)) = find_safe_warp_target((WORLD_W * 0.5 - me.x).signum() * 0.55, -0.70) {
                let (adx, ady, act) = step_warp_with_cursor_gate(wx, wy, true);
                return SingleHandAction { aim_dx: adx, aim_dy: ady, move_dir, jump, rune_act: act, is_live_rune_act: true };
            }
        }
        let stuck_recipe: Option<&[Rune]> = if t >= 7 && can_spirit_walk && me.mana > 24.0 {
            Some(&[Rune::SelfCast, Rune::SpiritWalk])
        } else if me.mana > 20.0 {
            // Blast surrounding terrain/pit walls open when Warp is on cooldown or blocked
            let wall_aim_x = me.x + if wall_right { 80.0 } else if wall_left { -80.0 } else { (WORLD_W * 0.5 - me.x).signum() * 80.0 };
            let (ax, ay) = aim_at(wall_aim_x, me.y - 20.0);
            aim_dx = ax;
            aim_dy = ay;
            if (sim.tick / 30) % 2 == 0 {
                Some(&[Rune::Bolt, Rune::Quake])
            } else {
                Some(&[Rune::Bolt, Rune::Shatter])
            }
        } else if me.mana > 15.0 {
            Some(&[Rune::Bolt, Rune::Shatter])
        } else {
            None
        };
        if stuck_recipe.is_some() {
            let act = step_sensei_recipe_with_fallback(
                sim, me, mage_id, mask, t, tier_max_len, false, has_los, stuck_recipe, true,
            );
            return SingleHandAction { aim_dx, aim_dy, move_dir, jump, rune_act: act, is_live_rune_act: true };
        }
    }

    // --- COMMIT WINDOW (v3.8.3): NEVER interrupt an in-progress 14–16 rune Ult unless truly lethal or standing in hazard early! ---
    let has_overcharge = me.statuses.overcharge_timer > 0.25 && me.max_mana() >= 150.0;

    // v3.8.4: Tier-progressive 1x-4x Shield & Heal recipe selectors for Sensei T3-T10
    const SHIELD_1X: &[Rune] = &[Rune::SelfCast, Rune::Shield];
    const SHIELD_2X: &[Rune] = &[Rune::SelfCast, Rune::Shield, Rune::Shield];
    const SHIELD_3X: &[Rune] = &[Rune::SelfCast, Rune::Shield, Rune::Shield, Rune::Shield];
    const SHIELD_4X: &[Rune] = &[Rune::SelfCast, Rune::Shield, Rune::Shield, Rune::Shield, Rune::Shield];
    const HEAL_1X: &[Rune] = &[Rune::SelfCast, Rune::Heal];
    const HEAL_2X: &[Rune] = &[Rune::SelfCast, Rune::Heal, Rune::Heal];
    const HEAL_3X: &[Rune] = &[Rune::SelfCast, Rune::Heal, Rune::Heal, Rune::Heal];
    const HEAL_4X: &[Rune] = &[Rune::SelfCast, Rune::Heal, Rune::Heal, Rune::Heal, Rune::Heal];

    let pick_shield_stack = |heavy_burst: bool| -> Option<&'static [Rune]> {
        if !can_shield || me.mana < 18.0 {
            return None;
        }
        if t >= 9 {
            let urgent_now = urgent_proj || urgent_chunk || in_enemy_zone;
            let want_4x = !urgent_now
                && (has_overcharge || (hp_frac < 0.45 && heavy_burst));
            if want_4x && tier_max_len >= 5 && me.mana >= 60.0 {
                return Some(SHIELD_4X);
            }
            if !urgent_now
                && (heavy_burst || incoming_chunk || water_threat || hp_frac < 0.55)
                && tier_max_len >= 4
                && me.mana >= 46.0
            {
                return Some(SHIELD_3X);
            }
            if tier_max_len >= 3 && me.mana >= 32.0 {
                return Some(SHIELD_2X);
            }
            return Some(SHIELD_1X);
        }
        if t >= 6 {
            if (heavy_burst || incoming_chunk || water_threat || in_enemy_zone || hp_frac < 0.45)
                && tier_max_len >= 4
                && me.mana >= 46.0
            {
                return Some(SHIELD_3X);
            }
            if tier_max_len >= 3 && me.mana >= 32.0 {
                return Some(SHIELD_2X);
            }
            return Some(SHIELD_1X);
        }
        if t >= 3 {
            if (heavy_burst || hp_frac < 0.55) && tier_max_len >= 3 && me.mana >= 32.0 {
                return Some(SHIELD_2X);
            }
            return Some(SHIELD_1X);
        }
        Some(SHIELD_1X)
    };

    let pick_heal_stack = || -> Option<&'static [Rune]> {
        if !can_heal || me.mana < 16.0 {
            return None;
        }
        let has_cleanseable_debuff =
            me.statuses.wet > 0.0 || me.statuses.burning > 0.0 || me.statuses.corroded > 0.0;
        if t >= 9 {
            let urgent_now = urgent_proj || urgent_chunk || in_enemy_zone;
            if !urgent_now && hp_frac < 0.35 && tier_max_len >= 5 && me.mana >= 52.0 {
                return Some(HEAL_4X);
            }
            if (hp_frac < 0.52 || (hp_frac < 0.65 && has_cleanseable_debuff))
                && tier_max_len >= 4
                && me.mana >= 40.0
            {
                return Some(HEAL_3X);
            }
            if tier_max_len >= 3 && me.mana >= 28.0 {
                return Some(HEAL_2X);
            }
            return Some(HEAL_1X);
        }
        if t >= 6 {
            if (hp_frac < 0.45 || (hp_frac < 0.60 && has_cleanseable_debuff))
                && tier_max_len >= 4
                && me.mana >= 40.0
            {
                return Some(HEAL_3X);
            }
            if tier_max_len >= 3 && me.mana >= 28.0 {
                return Some(HEAL_2X);
            }
            return Some(HEAL_1X);
        }
        if t >= 3 {
            if hp_frac < 0.55 && tier_max_len >= 3 && me.mana >= 28.0 {
                return Some(HEAL_2X);
            }
            return Some(HEAL_1X);
        }
        Some(HEAL_1X)
    };
    // v3.9.1: Safe-window gate for T9–T10 3x–4x Resonance & 14–16R Ults:
    // Require active Shield OR spacing >= 260 px AND no active enemy Zone / close projectile / lethal hazard.
    let safe_window_t9 = (me.statuses.shield_hp >= 25.0 || dist >= 260.0)
        && !in_enemy_zone
        && !in_lava_acid
        && !urgent_proj
        && !urgent_chunk
        && !active_beam_threat
        && closest_threat_d2 >= 210.0 * 210.0;

    // T9–T10: Under ManaFont Overcharge with high mana in a safe window, raise 4x Imperial Bastion before channeling 15–16R Ult!
    let weaving_bastion = me.rune_buf.runes.is_empty()
        || (me.rune_buf.runes.len() <= SHIELD_4X.len() && SHIELD_4X.starts_with(&me.rune_buf.runes));
    if t >= 9 && safe_window_t9 && has_overcharge && can_shield && me.mana >= 135.0 && hp_frac < 0.78 && weaving_bastion {
        if let Some(bastion) = pick_shield_stack(true) {
            let act = step_live_recipe_masked(&me.rune_buf, mask, bastion, false);
            if act != 0 || me.rune_buf.channel_cd > 0 {
                return SingleHandAction { aim_dx, aim_dy, move_dir, jump, rune_act: act, is_live_rune_act: true };
            }
        }
    }
    let hazard_interrupt = (in_enemy_zone || in_lava_acid) && me.rune_buf.runes.len() < 11;
    if !me.rune_buf.runes.is_empty() && !lethal_threat && !hazard_interrupt {
        if let Some(committed) = find_committed_spell(
            sim,
            me,
            &me.rune_buf.runes,
            t,
            tier_max_len,
            has_overcharge,
            mask,
            me.rune_buf.channel_cd,
        ) {
            let act = step_live_recipe_masked(&me.rune_buf, mask, committed, false);
            return SingleHandAction { aim_dx, aim_dy, move_dir, jump, rune_act: act, is_live_rune_act: true };
        }
        // Also: if we already have a ready-to-cast offensive buffer (>= 2 runes) and no lethal threat,
        // cast it right away if we're not matching a longer ult, instead of wasting it with CLEAR!
    }

    let own_prism = sim.prisms.iter().find(|p| p.owner == mage_id).map(|p| (p.x, p.y));
    let near_chunks = if t >= 5 {
        sim.boulders.iter().filter(|b| (b.x - me.x).powi(2) + (b.y - me.y).powi(2) < 220.0 * 220.0).count()
    } else {
        0
    };
    let phase = ((sim.tick / 120) + (mage_id as u64) * 3 + (sim.seed & 7)) % 16;

    // --- TWO-PHASE OVERCHARGE & EFFICIENT 14–16 RUNE ULT ENGINE (T7–T10) ---
    // Phase B1: Overcharge is active -> IMMEDIATELY weave & cast a real 15–16 rune OverchargeUlt (zero mana stall)!
    if t >= 7 && tier_max_len >= 15 && has_overcharge && !wall_ahead && !in_enemy_zone && !in_lava_acid && !in_water && !urgent_proj && !urgent_chunk && !active_beam_threat && dist <= 780.0 && (if t >= 9 { safe_window_t9 } else { dist >= 180.0 || me.statuses.shield_hp >= 30.0 }) && hp_frac >= 0.42 && !lethal_threat && me.mana >= 72.0 {
        let oc_ults: &[&[Rune]] = &[
            SENSEI_SPELLBOOK[SENSEI_SPELLBOOK.len() - 3].runes, // 16R Sovereign Cataclysm
            SENSEI_SPELLBOOK[SENSEI_SPELLBOOK.len() - 2].runes, // 16R Astral Maelstrom Sovereign
            SENSEI_SPELLBOOK[SENSEI_SPELLBOOK.len() - 1].runes, // 15R Gravity Annihilation
        ];
        // Pick an OverchargeUlt whose CD-gated runes (BlackHole/Maelstrom/AstralEcho/WorldSlash) are available!
        let pick_start = ((sim.tick / 240) as usize + mage_id) % oc_ults.len();
        let mut chosen_oc: Option<&[Rune]> = None;
        for k in 0..oc_ults.len() {
            let cand = oc_ults[(pick_start + k) % oc_ults.len()];
            if cand.len() <= tier_max_len {
                let blocked = cand.iter().any(|&r| {
                    sim.round_banned_mask[r as usize]
                        || (r == Rune::BlackHole && !can_black_hole)
                        || (r == Rune::Maelstrom && !can_maelstrom)
                        || (r == Rune::AstralEcho && !can_astral_echo)
                        || (r == Rune::WorldSlash && !can_world_slash)
                });
                if !blocked {
                    chosen_oc = Some(cand);
                    break;
                }
            }
        }
        // Fallback to 16R No-Sacrifice EfficientUlt only if all its runes are open
        let eff_ult = SENSEI_SPELLBOOK[SENSEI_SPELLBOOK.len() - 8].runes;
        let chosen_ult = chosen_oc.or_else(|| {
            if eff_ult.len() <= tier_max_len && eff_ult.iter().all(|&r| !sim.round_banned_mask[r as usize]) {
                Some(eff_ult)
            } else {
                None
            }
        });
        if let Some(ult_rec) = chosen_ult {
            let act = step_live_recipe_masked(&me.rune_buf, mask, ult_rec, false);
            if act != 0 || me.rune_buf.channel_cd > 0 {
                return SingleHandAction { aim_dx, aim_dy, move_dir, jump, rune_act: act, is_live_rune_act: true };
            }
        }
    }

    // --- Priority Decision Tree (Counters -> Sustains -> Ults -> Arena Control -> Relentless FastPoke) ---
    let mut urgent_switch = false;
    let recipe: Option<&[Rune]> = if t >= 9 && hp_frac < 0.35 && ((can_rewind && rewind_hp_gain >= 45.0 && me.mana >= 24.0) || (can_heal && me.mana >= 16.0)) {
        // Critical low HP (<35%): high-value Rewind (>=45 HP) or 3x-4x Sovereign Restoration Heal!
        urgent_switch = !mask[1];
        if can_rewind && rewind_hp_gain >= 45.0 && me.mana >= 24.0 {
            Some(&[Rune::SelfCast, Rune::Rewind])
        } else {
            pick_heal_stack()
        }
    } else if t >= 4 && incoming_chunk && me.mana >= 16.0 {
        // PHYSICAL COUNTER: Flying enemy TerrainChunk -> ForcePush/Reflect/Wind deflect back, or Shatter/Pulverize/Devour!
        urgent_switch = urgent_chunk && t >= 6;
        if let Some((cx, cy, cd2)) = incoming_chunk_pos {
            if can_reflect && cd2 < 155.0 * 155.0 && me.mana >= 18.0 {
                // Aim at enemy so reflected boulder flies straight back at them!
                Some(&[Rune::SelfCast, Rune::Reflect])
            } else if cd2 < 155.0 * 155.0 && me.mana >= 16.0 {
                // SelfCast ForcePush deflects nearby chunk directly toward aim (enemy)!
                Some(&[Rune::SelfCast, Rune::ForcePush])
            } else if t >= 7 && can_devour && cd2 < 145.0 * 145.0 && me.mana >= 22.0 {
                let (ax, ay) = aim_at(cx, cy);
                aim_dx = ax;
                aim_dy = ay;
                Some(&[Rune::SelfCast, Rune::Devour])
            } else if t >= 6 && cd2 < 165.0 * 165.0 && me.mana >= 16.0 && phase % 3 == 0 {
                Some(&[Rune::SelfCast, Rune::Pulverize])
            } else if t >= 5 && me.mana >= 22.0 && phase % 2 == 0 {
                let (ax, ay) = aim_at(cx, cy);
                aim_dx = ax;
                aim_dy = ay;
                Some(&[Rune::Bolt, Rune::Shatter])
            } else {
                let (ax, ay) = aim_at(cx, cy);
                aim_dx = ax;
                aim_dy = ay;
                Some(&[Rune::Bolt, Rune::Wind])
            }
        } else {
            Some(&[Rune::SelfCast, Rune::ForcePush])
        }
    } else if t >= 4 && beam_telegraphed && me.mana >= 22.0 && (active_beam_threat || (has_los && dist < 660.0 && me.mana >= 34.0)) {
        // Active Beam Clash (offense) or urgent beam evade (never spam Warp on uncast enemy buffer!)
        urgent_switch = active_beam_threat && t >= 6;
        if has_los && dist < 680.0 && me.mana >= 34.0 && (t >= 7 || phase % 2 == 0) {
            Some(&[Rune::Beam, Rune::Amplify, Rune::Lightning])
        } else if can_devour && me.mana >= 22.0 {
            Some(&[Rune::SelfCast, Rune::Devour])
        } else if active_beam_threat && can_sensei_warp && me.mana >= 22.0 {
            if let Some((wx, wy)) = find_safe_warp_target(beam_dodge_x * 0.75, -0.58) {
                let (adx, ady, act) = step_warp_with_cursor_gate(wx, wy, true);
                return SingleHandAction { aim_dx: adx, aim_dy: ady, move_dir, jump, rune_act: act, is_live_rune_act: true };
            }
            pick_shield_stack(true)
        } else {
            None
        }
    } else if t >= 4 && heavy_proj && (can_devour || can_reflect || (closest_threat_d2 < 120.0 * 120.0 && (sim.tick / 20) % 2 == 0)) && me.mana >= 20.0 {
        // Close heavy enemy projectile -> Devour / Reflect / timed Redirect (NEVER spam cooldown-less Redirect/Warp!)
        urgent_switch = urgent_proj && t >= 6 && (can_devour || can_reflect);
        if can_devour && me.mana >= 22.0 {
            Some(&[Rune::SelfCast, Rune::Devour])
        } else if can_reflect && me.mana >= 18.0 {
            Some(&[Rune::SelfCast, Rune::Reflect])
        } else if t >= 7 && closest_threat_d2 < 120.0 * 120.0 && me.mana >= 20.0 {
            Some(&[Rune::SelfCast, Rune::Redirect])
        } else {
            None
        }
    } else if t >= 6 && in_enemy_zone && me.mana >= 16.0 && (can_dispel || (can_sensei_warp && hp_frac < 0.72) || (can_shield && hp_frac < 0.68)) {
        // ACTIVE ANTI-ZONE (v3.8.3): Destroy enemy Zone with Dispel, Warp to safe high ground when hurt, or pop Shield!
        // Never waste a completed offensive spell (mask[1]) with CLEAR; fire it first.
        urgent_switch = !mask[1];
        if can_dispel && me.mana >= 16.0 {
            Some(&[Rune::SelfCast, Rune::Dispel])
        } else if can_sensei_warp && hp_frac < 0.72 && me.mana >= 16.0 {
            let esc_x = if zone_escape_dx.abs() > 0.1 { zone_escape_dx.signum() * 0.75 } else { (WORLD_W * 0.5 - me.x).signum() * 0.65 };
            if let Some((wx, wy)) = find_safe_warp_target(esc_x, -0.62) {
                let (adx, ady, act) = step_warp_with_cursor_gate(wx, wy, !mask[1]);
                return SingleHandAction { aim_dx: adx, aim_dy: ady, move_dir, jump, rune_act: act, is_live_rune_act: true };
            }
            pick_shield_stack(true)
        } else if can_shield && hp_frac < 0.68 && me.mana >= 18.0 {
            pick_shield_stack(true)
        } else {
            None
        }
    } else if t >= 3 && lava_threat && me.mana >= 16.0 {
        // PHYSICAL COUNTER: Lava -> Water/Ice/FrostSpike to solidify into Stone, or Warp to high ground!
        if let Some((lx, ly)) = near_lava_pos {
            let (ax, ay) = aim_at(lx, ly);
            aim_dx = ax;
            aim_dy = ay;
            if t >= 5 && phase % 3 == 0 && me.mana >= 20.0 {
                Some(&[Rune::Bolt, Rune::FrostSpike])
            } else if tier_max_len >= 3 && me.mana >= 24.0 {
                Some(&[Rune::Bolt, Rune::Aoe, Rune::Water])
            } else {
                Some(&[Rune::Bolt, Rune::Water])
            }
        } else if can_sensei_warp && me.mana >= 20.0 {
            if let Some((wx, wy)) = find_safe_warp_target(0.0, -0.72) {
                let (adx, ady, act) = step_warp_with_cursor_gate(wx, wy, true);
                return SingleHandAction { aim_dx: adx, aim_dy: ady, move_dir, jump, rune_act: act, is_live_rune_act: true };
            }
            pick_shield_stack(true)
        } else if can_shield && me.mana >= 28.0 {
            pick_shield_stack(true)
        } else {
            None
        }
    } else if t >= 3 && acid_threat && me.mana >= 16.0 {
        // PHYSICAL COUNTER: Acid -> Cleanse corrosion, Water to neutralize, or Shield!
        if can_cleanse && me.statuses.corroded > 0.0 && me.mana >= 15.0 {
            Some(&[Rune::SelfCast, Rune::Cleanse])
        } else if let Some((ax_p, ay_p)) = near_acid_pos {
            let (ax, ay) = aim_at(ax_p, ay_p);
            aim_dx = ax;
            aim_dy = ay;
            if tier_max_len >= 3 && me.mana >= 24.0 {
                Some(&[Rune::Bolt, Rune::Aoe, Rune::Water])
            } else {
                Some(&[Rune::Bolt, Rune::Water])
            }
        } else if can_shield && me.mana >= 28.0 {
            pick_shield_stack(true)
        } else {
            Some(&[Rune::SelfCast, Rune::Water])
        }
    } else if t >= 4 && enemy_turret_pos.is_some() && me.mana >= 20.0 && (can_dispel || (t >= 5 && t <= 7 && phase % 3 == 0)) {
        // PHYSICAL COUNTER: Enemy Zone / RuneTrap / Obelisk / Golem -> Aim directly at turret & Dispel / demolish!
        let (tx_z, ty_z, td2) = enemy_turret_pos.unwrap();
        let (ax, ay) = aim_at(tx_z, ty_z);
        aim_dx = ax;
        aim_dy = ay;
        if can_dispel {
            if td2 < 130.0 * 130.0 {
                Some(&[Rune::SelfCast, Rune::Dispel])
            } else if tier_max_len >= 3 && me.mana >= 28.0 {
                Some(&[Rune::Bolt, Rune::Aoe, Rune::Dispel])
            } else {
                Some(&[Rune::Bolt, Rune::Dispel])
            }
        } else if t >= 8 && can_world_slash && td2 < 400.0 * 400.0 && me.mana >= 24.0 {
            Some(&[Rune::SelfCast, Rune::WorldSlash])
        } else if tier_max_len >= 3 && me.mana >= 28.0 {
            Some(&[Rune::Bolt, Rune::Aoe, Rune::Quake])
        } else {
            Some(&[Rune::Meteor, Rune::Aoe, Rune::Fire])
        }
    } else if t >= 3 && water_threat && me.mana >= 16.0 && (
        (can_cleanse && me.statuses.wet > 0.0 && (t <= 5 || t >= 9 || hp_frac < 0.55))
        || (t <= 5 && enemy_near_water >= 4)
        || (t >= 6 && enemy_near_water >= 10 && near_water_pos.map_or(false, |(wx_p, wy_p)| (wx_p - me.x).powi(2) + (wy_p - me.y).powi(2) < 95.0 * 95.0) && !in_enemy_zone && (sim.tick % 90) < 18)
    ) {
        // PHYSICAL COUNTER: Water / Wet -> Cleanse wet status, or freeze/evaporate dense enemy water floods!
        if can_cleanse && me.statuses.wet > 0.0 && me.mana >= 15.0 {
            Some(&[Rune::SelfCast, Rune::Cleanse])
        } else if let Some((wx_p, wy_p)) = near_water_pos {
            let (ax, ay) = aim_at(wx_p, wy_p);
            aim_dx = ax;
            aim_dy = ay;
            if phase % 3 == 0 && me.mana >= 24.0 && tier_max_len >= 3 {
                Some(&[Rune::Bolt, Rune::Aoe, Rune::Ice])
            } else if phase % 3 == 1 && me.mana >= 24.0 && tier_max_len >= 3 {
                Some(&[Rune::Bolt, Rune::Aoe, Rune::Fire])
            } else {
                Some(&[Rune::Bolt, Rune::FrostSpike])
            }
        } else {
            Some(&[Rune::SelfCast, Rune::Wind])
        }
    } else if t >= 4 && can_cleanse && (me.statuses.oiled > 0.0 || me.statuses.burning >= 2.5 || (me.statuses.burning > 0.0 && hp_frac < 0.55)) && me.mana >= 18.0 {
        Some(&[Rune::SelfCast, Rune::Cleanse])
    } else if t >= 7 && in_vortex && can_sensei_warp && me.mana >= 18.0 {
        if let Some((wx, wy)) = find_safe_warp_target(vortex_escape_x * 0.65, -0.60) {
            let (adx, ady, act) = step_warp_with_cursor_gate(wx, wy, true);
            return SingleHandAction { aim_dx: adx, aim_dy: ady, move_dir, jump, rune_act: act, is_live_rune_act: true };
        }
        pick_shield_stack(true)
    } else if t >= 5 && can_dispel && (enemy_shield_active || enemy_has_domain) && dist < 480.0 && me.mana >= 24.0 {
        if dist < 125.0 {
            Some(&[Rune::SelfCast, Rune::Dispel])
        } else if tier_max_len >= 3 && me.mana >= 28.0 {
            Some(&[Rune::Bolt, Rune::Aoe, Rune::Dispel])
        } else {
            Some(&[Rune::Bolt, Rune::Dispel])
        }
    } else if t >= 9 && enemy_shield_active && has_los && tier_max_len >= 5 && me.mana >= 34.0 {
        Some(&[Rune::Bolt, Rune::Acid, Rune::OnShieldBreak, Rune::Amplify, Rune::Lightning])
    } else if t >= 6 && can_jinx && enemy_buf_len >= 5 && has_los && me.mana >= 20.0 {
        if tier_max_len >= 3 {
            Some(&[Rune::Bolt, Rune::Accelerate, Rune::Jinx])
        } else {
            Some(&[Rune::Bolt, Rune::Jinx])
        }
    } else if t >= 3 && can_shield && me.mana >= 20.0 && (
        (hp_frac < (if t >= 7 { 0.66 } else { 0.55 }) && (in_enemy_zone || urgent_proj || urgent_chunk || active_beam_threat || me.statuses.wet > 0.0))
        || (hp_frac < (if t >= 6 { 0.45 } else { 0.42 }) && (threatened || in_hazard))
    ) {
        let heavy = in_enemy_zone || urgent_proj || urgent_chunk || active_beam_threat || water_threat || me.statuses.wet > 0.0;
        pick_shield_stack(heavy)
    } else if can_heal && hp_frac < (if t >= 7 { 0.62 } else if t >= 6 { 0.52 } else { 0.48 }) && !urgent_proj && !urgent_chunk && !in_lava_acid && !in_enemy_zone && me.mana >= 16.0 {
        pick_heal_stack()
    } else if t >= 9 && !safe_window_t9 && dist < 245.0 && can_sensei_warp && hp_frac < 0.54 && me.mana >= 20.0 {
        // v3.9.1 T9–T10 under close direct pressure: instant tactical Warp to regain spacing!
        let esc_x = (me.x - raw_tx).signum() * 0.72;
        if let Some((wx, wy)) = find_safe_warp_target(esc_x, -0.58) {
            let (adx, ady, act) = step_warp_with_cursor_gate(wx, wy, !mask[1]);
            return SingleHandAction { aim_dx: adx, aim_dy: ady, move_dir, jump, rune_act: act, is_live_rune_act: true };
        }
        if can_shield && me.mana >= 28.0 { pick_shield_stack(true) } else { Some(&[Rune::Bolt, Rune::Accelerate, Rune::Lightning]) }
    } else if t >= 7 && tier_max_len >= 14 && can_mana_font && !in_enemy_zone && !in_lava_acid && !urgent_proj && !urgent_chunk && !active_beam_threat && (if t >= 9 { safe_window_t9 } else { dist >= 230.0 || me.statuses.shield_hp >= 30.0 }) && me.mana >= 50.0 && hp_frac >= 0.55 && (sim.tick >= 40) && ((sim.tick / 280 + mage_id as u64) % 3 == 0) {
        // TWO-PHASE OVERCHARGE ULT — Phase A: Cast SelfCast -> Amplify -> ManaFont (only in a safe advantage window!)
        if tier_max_len >= 3 {
            Some(&[Rune::SelfCast, Rune::Amplify, Rune::ManaFont])
        } else {
            Some(&[Rune::SelfCast, Rune::ManaFont])
        }
    } else if t >= 7 && tier_max_len >= 14 && !incoming_chunk && !in_enemy_zone && !in_lava_acid && !urgent_proj && !active_beam_threat && dist <= 580.0 && (if t >= 9 { safe_window_t9 } else { dist >= 230.0 || me.statuses.shield_hp >= 30.0 }) && me.mana >= 68.0 && hp_frac >= 0.55 && has_los && ((sim.tick / 280 + mage_id as u64) % 3 == 2) {
        // MANA-EFFICIENT 14–16 RUNE ULT (NO Overcharge needed! Starts at >=74 MP so CAST fires immediately on rune #16!)
        let base_i = SENSEI_SPELLBOOK.len() - 8; // 5 EfficientUlts right before 3 OverchargeUlts
        // Always prefer No-Sacrifice 16R/14R EfficientUlts (indices 0 & 1) so T7-T10 never gift self-damage HP
        let idx = ((sim.tick / 300) as usize + mage_id) % 2;
        let cand = &SENSEI_SPELLBOOK[base_i + idx];
        if cand.min_tier <= t
            && cand.runes.len() <= tier_max_len
            && !cand.runes.contains(&Rune::Sacrifice)
            && (can_world_slash || !cand.runes.contains(&Rune::WorldSlash))
        {
            Some(cand.runes)
        } else {
            let fallback = if tier_max_len >= 16 { SENSEI_SPELLBOOK[base_i].runes } else { SENSEI_SPELLBOOK[base_i + 1].runes };
            Some(fallback)
        }
    } else if !has_los {
        let safe_wet = in_water || me.statuses.wet > 0.0;
        if let Some((px, py)) = own_prism {
            if me.mana >= 24.0 {
                let (ax, ay) = aim_at(px, py);
                aim_dx = ax;
                aim_dy = ay;
                Some(&[Rune::Beam, Rune::Fire])
            } else {
                None
            }
        } else if t >= 6 && dist <= 590.0 && me.mana >= 25.0 && rune_open(Rune::Zone) {
            // Instant through-wall Zone pressure on enemy exact position (T6–T10) with exact mana-gated costs (zero stall!)
            aim_dx = instant_aim_dx;
            aim_dy = instant_aim_dy;
            if t >= 8 && tier_max_len >= 4 && me.mana >= 56.0 && phase % 2 == 0 {
                Some(&[Rune::Zone, Rune::Water, Rune::Amplify, Rune::Lightning])
            } else if tier_max_len >= 3 && me.mana >= 44.0 && phase % 3 == 1 {
                Some(&[Rune::Zone, Rune::Amplify, Rune::Lightning])
            } else if tier_max_len >= 3 && me.mana >= 39.0 && phase % 2 == 0 {
                Some(&[Rune::Zone, Rune::Water, Rune::Lightning])
            } else if tier_max_len >= 3 && me.mana >= 35.0 && phase % 2 == 1 {
                Some(&[Rune::Zone, Rune::Oil, Rune::Fire])
            } else if me.mana >= 30.0 {
                Some(&[Rune::Zone, Rune::Lightning])
            } else {
                Some(&[Rune::Zone, Rune::Fire])
            }
        } else if t >= 5 && tier_max_len >= 4 && (t >= 7 || dist < 740.0) {
            if dist > 420.0 {
                aim_dy = (aim_dy - (dist / 3600.0).min(0.12)).clamp(-1.0, 1.0);
            }
            if safe_wet {
                // Ice passes through walls with Phase and never fizzles or self-shocks in water
                if me.mana >= 30.0 { Some(&[Rune::Bolt, Rune::Phase, Rune::Accelerate, Rune::Ice]) } else { None }
            } else {
                if me.mana >= 30.0 { Some(&[Rune::Bolt, Rune::Phase, Rune::Accelerate, Rune::Fire]) } else { None }
            }
        } else if t >= 4 && tier_max_len >= 3 && dist < 680.0 && me.mana >= 28.0 {
            Some(&[Rune::Bolt, Rune::Phase, Rune::Fire])
        } else if !wall_ahead && dist < 520.0 && me.mana >= 22.0 {
            Some(&[Rune::Bolt, Rune::Shatter])
        } else {
            None
        }
    } else if t >= 6 && enemy_near_abyss && dist < 500.0 && me.mana >= 22.0 {
        if dist < 190.0 {
            Some(&[Rune::Nova, Rune::Fire, Rune::ForcePush])
        } else if t >= 8 && can_maelstrom && me.mana >= 36.0 && phase % 3 == 0 {
            Some(&[Rune::Zone, Rune::Fire, Rune::Maelstrom])
        } else if tier_max_len >= 3 && me.mana >= 26.0 {
            Some(&[Rune::Bolt, Rune::Amplify, Rune::ForcePush])
        } else {
            Some(&[Rune::Bolt, Rune::ForcePush])
        }
    } else if t >= 5 && enemy_on_ice && sim.biome == Biome::FrozenGlacierCitadel && me.mana >= 22.0 {
        aim_dy = (aim_dy + 0.08).clamp(-1.0, 1.0);
        if tier_max_len >= 3 && me.mana >= 34.0 && phase % 2 == 0 {
            Some(&[Rune::Meteor, Rune::Aoe, Rune::Fire])
        } else {
            Some(&[Rune::Bolt, Rune::Fire])
        }
    } else if enemy_oiled && me.mana >= 18.0 {
        Some(&[Rune::Bolt, Rune::Fire])
    } else if enemy_wet && me.mana >= 22.0 {
        if t >= 6 && dist <= 590.0 && tier_max_len >= 3 && me.mana >= 44.0 {
            aim_dx = instant_aim_dx;
            aim_dy = instant_aim_dy;
            Some(&[Rune::Zone, Rune::Amplify, Rune::Lightning])
        } else if tier_max_len >= 3 && me.mana >= 50.0 {
            aim_dx = instant_aim_dx;
            aim_dy = instant_aim_dy;
            Some(&[Rune::Beam, Rune::Amplify, Rune::Lightning])
        } else if t >= 6 && dist <= 590.0 && me.mana >= 28.0 {
            aim_dx = instant_aim_dx;
            aim_dy = instant_aim_dy;
            Some(&[Rune::Zone, Rune::Lightning])
        } else {
            Some(&[Rune::Bolt, Rune::Lightning])
        }
    } else if enemy_frozen && t >= 5 && me.mana >= 22.0 {
        if t >= 6 && phase % 2 == 1 { Some(&[Rune::Bolt, Rune::Catalyst]) } else { Some(&[Rune::Bolt, Rune::Shatter]) }
    } else if t >= 5 && has_los && dist < 520.0 && me.mana >= 24.0
        && sim.mages.iter().any(|e| e.alive && e.id != mage_id && !(sim.mode.is_team_mode() && e.team == me.team) && (e.statuses.burning > 0.6 || e.statuses.rooted > 0.3) && (e.x - raw_tx).abs() < 48.0)
    {
        if t >= 7 && tier_max_len >= 3 && me.mana >= 34.0 {
            Some(&[Rune::Bolt, Rune::Catalyst, Rune::Catalyst])
        } else {
            Some(&[Rune::Bolt, Rune::Catalyst])
        }
    } else if t >= 4 && active_beam_threat && me.statuses.null_field_cd <= 0.0 && me.mana >= 28.0 && phase % 2 == 0 {
        if t >= 7 && tier_max_len >= 3 && me.mana >= 38.0 {
            Some(&[Rune::SelfCast, Rune::NullField, Rune::NullField])
        } else {
            Some(&[Rune::SelfCast, Rune::NullField])
        }
    } else if t >= 6 && has_los && dist < 360.0 && me.statuses.soul_link_cd <= 0.0 && me.mana >= 28.0 && phase == 5 {
        Some(&[Rune::Bolt, Rune::SoulLink])
    } else if t >= 6 && has_los && dist < 400.0 && me.statuses.briar_cd <= 0.0 && me.mana >= 28.0 && phase == 6 {
        if tier_max_len >= 4 && me.mana >= 34.0 {
            Some(&[Rune::Bolt, Rune::Briar, Rune::OnHit, Rune::Fire])
        } else {
            Some(&[Rune::Bolt, Rune::Briar])
        }
    } else if t >= 8 && can_world_slash && dist < 410.0 && me.mana >= 26.0 && phase % 3 == 0 {
        Some(&[Rune::SelfCast, Rune::WorldSlash])
    } else if t >= 8 && can_black_hole && dist < 480.0 && me.mana >= 42.0 && phase == 2 {
        Some(&[Rune::Zone, Rune::BlackHole])
    } else if t >= 8 && can_astral_echo && tier_max_len >= 3 && me.mana >= 32.0 && phase == 3 {
        Some(&[Rune::Bolt, Rune::AstralEcho, Rune::Fire])
    } else if t >= 8 && can_chrono_haste && me.mana >= 108.0 && hp_frac > 0.75 && phase == 1 {
        Some(&[Rune::SelfCast, Rune::ChronoHaste])
    } else if t >= 8 && can_domain && me.mana >= 108.0 && hp_frac > 0.75 && dist < 360.0 && phase == 4 {
        Some(&[Rune::SelfCast, Rune::Domain, Rune::Lightning])
    } else if t >= 8 && can_golem && me.mana >= 108.0 && hp_frac > 0.78 && phase == 6 {
        Some(&[Rune::SelfCast, Rune::Golem])
    } else if t >= 8 && can_obelisk && tier_max_len >= 3 && me.mana >= 108.0 && hp_frac > 0.75 && phase == 8 {
        Some(&[Rune::Obelisk, Rune::Lightning, Rune::Ice])
    } else if t >= 8 && can_maelstrom && dist > 260.0 && dist <= 590.0 && me.mana >= 68.0 && phase == 9 {
        aim_dx = instant_aim_dx;
        aim_dy = instant_aim_dy;
        Some(&[Rune::Zone, Rune::Fire, Rune::Maelstrom])
    } else if t >= 8 && can_mimic && me.mana >= 95.0 && hp_frac > 0.70 && phase == 11 {
        Some(&[Rune::SelfCast, Rune::Mimic])
    } else if t >= 8 && can_solidify && near_matter >= 16 && me.mana >= 105.0 && hp_frac > 0.75 && phase == 12 {
        Some(&[Rune::SelfCast, Rune::Solidify])
    } else if t >= 8 && can_architect && incoming_proj && !in_hazard && me.mana >= 95.0 && phase == 13 {
        Some(&[Rune::SelfCast, Rune::Architect])
    } else if t >= 6 && can_portal && dist > 620.0 && me.mana >= 108.0 && hp_frac > 0.75 && phase == 14 {
        Some(&[Rune::SelfCast, Rune::Portal])
    } else if t >= 6 && can_anchor && hp_frac > 0.88 && me.mana >= 115.0 && phase == 15 {
        Some(&[Rune::SelfCast, Rune::Anchor])
    } else if t >= 5 && sim.biome == Biome::ObsidianPrismSanctum && own_prism.is_none() && me.mana >= 26.0 && phase % 5 == 0 {
        aim_dy = (aim_dy - 0.16).clamp(-1.0, 1.0);
        Some(&[Rune::Prism, Rune::Lightning])
    } else if t >= 5 && own_prism.is_some() && phase % 4 == 3 && me.mana >= 26.0 {
        let (px, py) = own_prism.unwrap();
        let (ax, ay) = aim_at(px, py);
        aim_dx = ax;
        aim_dy = ay;
        Some(&[Rune::Beam, Rune::Lightning])
    } else if t >= 5 && near_water >= 8 && tier_max_len >= 4 && me.mana >= 24.0 && phase == 7 {
        Some(&[Rune::SelfCast, Rune::Gather, Rune::Transmute, Rune::Hurl])
    } else if t >= 5 && can_multiply && near_matter >= 12 && phase == 10 && me.mana >= 20.0 {
        Some(&[Rune::SelfCast, Rune::Multiply])
    } else if t >= 5 && (near_matter >= 8 || near_chunks >= 1) && phase == 13 && me.mana >= 18.0 {
        Some(&[Rune::SelfCast, Rune::Gather, Rune::Hurl])
    } else if t >= 5 && can_levitator && dist < 340.0 && phase == 14 && me.mana >= 22.0 {
        Some(&[Rune::SelfCast, Rune::Levitator])
    } else if t >= 5 && can_decoy && threatened && hp_frac < 0.55 && me.mana >= 22.0 {
        Some(&[Rune::SelfCast, Rune::Decoy])
    } else if hp_frac < (if t >= 6 { 0.36 } else { 0.55 }) && (t <= 5 || phase % 4 == 0) && me.mana >= 24.0 {
        if tier_max_len >= 3 {
            Some(&[Rune::Bolt, Rune::Homing, Rune::Siphon])
        } else {
            Some(&[Rune::Bolt, Rune::Siphon])
        }
    } else if t == 3 {
        // T3 Adept: light idle pause (10%), solid 3–4 rune combos
        if me.rune_buf.runes.is_empty() && ((sim.tick / 8 + mage_id as u64) % 10) == 0 {
            None
        } else if tier_max_len >= 4 && phase % 4 == 0 && me.mana >= 28.0 {
            Some(&[Rune::Bolt, Rune::Lightning, Rune::Chain, Rune::Ice])
        } else if tier_max_len >= 3 && phase % 4 == 1 {
            Some(&[Rune::Bolt, Rune::Bounce, Rune::Ice])
        } else if tier_max_len >= 3 && phase % 4 == 2 {
            Some(&[Rune::Bolt, Rune::Split, Rune::Fire])
        } else {
            Some(&[Rune::Bolt, Rune::Fire])
        }
    } else {
        // RELENTLESS HIGH-TEMPO FASTPOKE & ARENA CONTROL (T6–T10 NEVER stall on Wait with mana!)
        let poke_idx = ((sim.tick / 75) + (mage_id as u64) * 5 + (sim.seed & 15)) % 12;
        let mid_tier_pause = t <= 5 && me.rune_buf.runes.is_empty() && ((sim.tick / 6 + mage_id as u64) % (if t == 4 { 5 } else { 7 })) == 0;
        if mid_tier_pause {
            None
        } else if me.mana < 26.0 {
            if poke_idx % 2 == 0 {
                Some(&[Rune::Bolt, Rune::Fire])
            } else {
                Some(&[Rune::Bolt, Rune::FrostSpike])
            }
        } else if dist < 115.0 && tier_max_len >= 3 && me.mana >= 32.0 {
            Some(&[Rune::Touch, Rune::Amplify, Rune::Lightning])
        } else if t >= 6 {
            // High-tier lethal accuracy rotation (T6–T10): 0.30s GCD Homing/Accelerate Bolts core + tactical Zone & Beam bursts
            let use_zone = dist <= 520.0;
            let in_beam_range = dist <= 720.0;
            match poke_idx {
                0 if use_zone && t >= 8 && tier_max_len >= 4 && me.mana >= 58.0 => {
                    aim_dx = instant_aim_dx;
                    aim_dy = instant_aim_dy;
                    Some(&[Rune::Zone, Rune::Water, Rune::Amplify, Rune::Lightning])
                }
                1 if t >= 9 && safe_window_t9 && tier_max_len >= 5 && me.mana >= 58.0 => Some(&[Rune::Bolt, Rune::Lightning, Rune::Lightning, Rune::Lightning, Rune::Lightning]),
                1 if tier_max_len >= 3 && me.mana >= 28.0 => Some(&[Rune::Bolt, Rune::Accelerate, Rune::Lightning]),
                2 if t >= 9 && safe_window_t9 && tier_max_len >= 5 && me.mana >= 56.0 => Some(&[Rune::Bolt, Rune::Fire, Rune::Fire, Rune::Fire, Rune::Fire]),
                2 if (t < 9 || safe_window_t9) && tier_max_len >= 4 && me.mana >= 44.0 => Some(&[Rune::Bolt, Rune::Fire, Rune::Fire, Rune::Fire]),
                2 if tier_max_len >= 3 && me.mana >= 28.0 => Some(&[Rune::Bolt, Rune::Accelerate, Rune::Fire]),
                3 if (t < 9 || safe_window_t9) && tier_max_len >= 4 && me.mana >= 42.0 => Some(&[Rune::Bolt, Rune::Ice, Rune::Ice, Rune::Ice]),
                3 if tier_max_len >= 3 && me.mana >= 28.0 => Some(&[Rune::Bolt, Rune::Homing, Rune::FrostSpike]),
                4 if use_zone && tier_max_len >= 3 && me.mana >= 40.0 => {
                    aim_dx = instant_aim_dx;
                    aim_dy = instant_aim_dy;
                    Some(&[Rune::Zone, Rune::Water, Rune::Lightning])
                }
                5 if tier_max_len >= 3 && me.mana >= 32.0 => Some(&[Rune::Bolt, Rune::Water, Rune::Lightning]),
                6 if tier_max_len >= 3 && me.mana >= 32.0 => Some(&[Rune::Bolt, Rune::Oil, Rune::Fire]),
                7 if in_beam_range && tier_max_len >= 3 && me.mana >= 50.0 => {
                    aim_dx = instant_aim_dx;
                    aim_dy = instant_aim_dy;
                    Some(&[Rune::Beam, Rune::Amplify, Rune::Lightning])
                }
                8 if use_zone && tier_max_len >= 3 && me.mana >= 35.0 => {
                    aim_dx = instant_aim_dx;
                    aim_dy = instant_aim_dy;
                    Some(&[Rune::Zone, Rune::Oil, Rune::Fire])
                }
                9 if tier_max_len >= 4 && me.mana >= 42.0 => Some(&[Rune::Bolt, Rune::Lightning, Rune::Chain, Rune::Ice]),
                10 if tier_max_len >= 3 && me.mana >= 30.0 => Some(&[Rune::Bolt, Rune::Homing, Rune::Lightning]),
                _ => Some(&[Rune::Bolt, Rune::Accelerate, Rune::Fire]),
            }
        } else {
            match poke_idx {
                1 if t >= 5 && tier_max_len >= 3 && me.mana >= 34.0 => Some(&[Rune::Bolt, Rune::Lightning, Rune::Lightning]),
                1 if tier_max_len >= 3 && me.mana >= 28.0 => Some(&[Rune::Bolt, Rune::Accelerate, Rune::Lightning]),
                2 if tier_max_len >= 4 && me.mana >= 38.0 => Some(&[Rune::Bolt, Rune::Homing, Rune::Fire, Rune::Fire]),
                3 if tier_max_len >= 3 && me.mana >= 32.0 => Some(&[Rune::Bolt, Rune::Fire, Rune::Fire]),
                4 if t >= 5 && tier_max_len >= 3 && me.mana >= 32.0 => Some(&[Rune::Bolt, Rune::Ice, Rune::Ice]),
                5 if t >= 5 && tier_max_len >= 3 && me.mana >= 30.0 => Some(&[Rune::Bolt, Rune::Water, Rune::Lightning]),
                6 if t >= 5 && tier_max_len >= 3 && me.mana >= 30.0 => Some(&[Rune::Bolt, Rune::Oil, Rune::Fire]),
                8 if tier_max_len >= 3 && me.mana >= 28.0 => Some(&[Rune::Bolt, Rune::Split, Rune::Fire]),
                9 if t >= 5 && tier_max_len >= 4 && me.mana >= 40.0 => Some(&[Rune::Bolt, Rune::Lightning, Rune::Chain, Rune::Ice]),
                10 if t >= 5 && tier_max_len >= 3 && me.mana >= 30.0 => Some(&[Rune::Bolt, Rune::Homing, Rune::Lightning]),
                _ => Some(&[Rune::Bolt, Rune::FrostSpike]),
            }
        }
    };

    let rune_act = step_sensei_recipe_with_fallback(
        sim,
        me,
        mage_id,
        mask,
        t,
        tier_max_len,
        has_overcharge,
        has_los,
        recipe,
        urgent_switch,
    );

    SingleHandAction {
        aim_dx,
        aim_dy,
        move_dir,
        jump,
        rune_act,
        is_live_rune_act: true,
    }
}

/// Default Sensei helper (T5 Elementalist).
pub fn sensei_action(sim: &SimState, mage_id: usize) -> SingleHandAction {
    sensei_action_tier(sim, mage_id, SenseiTier::T5Elementalist)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeagueAgent {
    pub id: usize,
    pub name: String,
    pub color: [f32; 3],
    pub generation: u32,
    pub elo: f32,
    pub wins: u32,
    pub matches: u32,
    pub total_weaves: u32,
    pub grimoire: Grimoire,
    pub rl_cfg: RlConfig,
    pub policy: SpatialGRUActorCritic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSnapshot {
    pub format_version: u32,
    pub name: String,
    pub saved_at: String,
    pub generation: u32,
    pub elo: f32,
    pub total_steps: u64,
    pub sensei_pretrained: bool,
    pub grimoire: Grimoire,
    pub policy: SpatialGRUActorCritic,
    #[serde(skip)]
    pub file_path: Option<PathBuf>,
}

impl ModelSnapshot {
    pub fn save_to_path<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| format!("serialize: {e}"))?;
        crate::rl::checkpoint::atomic_write_bytes(path, json.as_bytes())
    }

    pub fn load_from_path<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = std::fs::read_to_string(&path).map_err(|e| format!("read: {e}"))?;
        let mut snap: Self = serde_json::from_str(&data).map_err(|e| format!("parse: {e}"))?;
        if snap.format_version != CHECKPOINT_VERSION_V2 {
            return Err(format!("Unsupported model version {} (RuneForge v2.0 requires v2)", snap.format_version));
        }
        snap.policy.reset_adam();
        snap.file_path = Some(path.as_ref().to_path_buf());
        Ok(snap)
    }
}

pub fn scan_models_dir<P: AsRef<Path>>(dir: P) -> Vec<ModelSnapshot> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name.ends_with(".rfmodel") || name.ends_with(".rfmodel.json") || name.ends_with(".json") {
                if let Ok(snap) = ModelSnapshot::load_from_path(&path) {
                    out.push(snap);
                }
            }
        }
    }
    out.sort_by(|a, b| b.elo.total_cmp(&a.elo));
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HallOfFameEntry {
    pub generation: u32,
    pub name: String,
    pub elo: f32,
    pub grimoire: Grimoire,
    #[serde(default)]
    pub policy: Option<SpatialGRUActorCritic>,
}

#[derive(Debug, Clone)]
pub struct TournamentMatch {
    pub round_name: String,
    pub a_id: usize,
    pub b_id: usize,
    pub biome: Biome,
    pub winner_id: Option<usize>,
    pub loser_id: Option<usize>,
    pub damage_a: f32,
    pub damage_b: f32,
    pub weaves_a: u32,
    pub weaves_b: u32,
}

#[derive(Debug, Clone)]
pub struct LiveTournament {
    pub active: bool,
    pub matches: Vec<TournamentMatch>,
    pub current_match: usize,
    pub pause_timer: f32,
    pub champion_id: Option<usize>,
    pub runner_up_id: Option<usize>,
    pub third_place_id: Option<usize>,
    pub rotate_all_biomes: bool,
    pub locked_biome: Biome,
    pub biome_queue: Vec<Biome>,
    pub last_biome: Option<Biome>,
    pub biome_rng_seed: u64,
}

impl LiveTournament {
    pub fn start_from_league(league: &LeagueManager) -> Self {
        Self::start_from_league_with_maps(
            league,
            true,
            Biome::GrandMageSpire,
            (league.generation as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ league.total_sim_ticks ^ 0x5A17_93F1,
        )
    }

    pub fn start_from_league_with_maps(
        league: &LeagueManager,
        rotate_all_biomes: bool,
        locked_biome: Biome,
        seed: u64,
    ) -> Self {
        let mut order: Vec<usize> = (0..league.agents.len()).collect();
        order.sort_by(|&a, &b| league.agents[b].elo.total_cmp(&league.agents[a].elo));
        while order.len() < 4 {
            order.push(order.len() % league.agents.len().max(1));
        }
        let mut t = Self {
            active: true,
            matches: Vec::with_capacity(4),
            current_match: 0,
            pause_timer: 0.0,
            champion_id: None,
            runner_up_id: None,
            third_place_id: None,
            rotate_all_biomes,
            locked_biome,
            biome_queue: Vec::with_capacity(Biome::ALL.len()),
            last_biome: None,
            biome_rng_seed: seed.wrapping_add(1),
        };
        let b0 = t.draw_next_biome();
        let b1 = t.draw_next_biome();
        // Default 4-Mage Bracket (Semifinals -> 3rd Place Match -> Grand Final) for LEAGUE_SIZE = 4!
        t.matches.push(TournamentMatch {
            round_name: "Semifinal 1/2".into(),
            a_id: order[0],
            b_id: order[3],
            biome: b0,
            winner_id: None,
            loser_id: None,
            damage_a: 0.0,
            damage_b: 0.0,
            weaves_a: 0,
            weaves_b: 0,
        });
        t.matches.push(TournamentMatch {
            round_name: "Semifinal 2/2".into(),
            a_id: order[1],
            b_id: order[2],
            biome: b1,
            winner_id: None,
            loser_id: None,
            damage_a: 0.0,
            damage_b: 0.0,
            weaves_a: 0,
            weaves_b: 0,
        });
        t
    }

    /// Draws the next biome from a shuffled 5-biome bag without consecutive repeats (or returns `locked_biome`).
    pub fn draw_next_biome(&mut self) -> Biome {
        if !self.rotate_all_biomes {
            self.last_biome = Some(self.locked_biome);
            return self.locked_biome;
        }
        if self.biome_queue.is_empty() {
            let mut bag = Biome::ALL.to_vec();
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(self.biome_rng_seed);
            self.biome_rng_seed = self.biome_rng_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            for i in (1..bag.len()).rev() {
                let j = rng.gen_range(0..=i);
                bag.swap(i, j);
            }
            // Since we pop from the back, ensure bag.last() != self.last_biome so two consecutive rounds never repeat.
            if let Some(prev) = self.last_biome {
                if bag.last().copied() == Some(prev) && bag.len() >= 2 {
                    let last = bag.len() - 1;
                    bag.swap(0, last);
                }
            }
            self.biome_queue = bag;
        }
        let next = self.biome_queue.pop().unwrap_or(Biome::GrandMageSpire);
        self.last_biome = Some(next);
        next
    }

    /// Advances to the next map for a new Bo3 round inside the current match.
    pub fn next_round_biome(&mut self) -> Biome {
        let b = self.draw_next_biome();
        if let Some(m) = self.matches.get_mut(self.current_match) {
            m.biome = b;
        }
        b
    }

    pub fn record_match_result(
        &mut self,
        winner_is_a: bool,
        damage_a: f32,
        damage_b: f32,
        weaves_a: u32,
        weaves_b: u32,
    ) {
        if self.current_match >= self.matches.len() {
            return;
        }
        let m = &mut self.matches[self.current_match];
        let (win, lose) = if winner_is_a {
            (m.a_id, m.b_id)
        } else {
            (m.b_id, m.a_id)
        };
        m.winner_id = Some(win);
        m.loser_id = Some(lose);
        m.damage_a = damage_a;
        m.damage_b = damage_b;
        m.weaves_a = weaves_a;
        m.weaves_b = weaves_b;

        if self.current_match == 1 && self.matches.len() == 2 {
            let s0_win = self.matches[0].winner_id.unwrap();
            let s1_win = self.matches[1].winner_id.unwrap();
            let s0_lose = self.matches[0].loser_id.unwrap();
            let s1_lose = self.matches[1].loser_id.unwrap();
            let b_third = self.draw_next_biome();
            let b_final = self.draw_next_biome();
            self.matches.push(TournamentMatch {
                round_name: "3rd Place Match".into(),
                a_id: s0_lose,
                b_id: s1_lose,
                biome: b_third,
                winner_id: None,
                loser_id: None,
                damage_a: 0.0,
                damage_b: 0.0,
                weaves_a: 0,
                weaves_b: 0,
            });
            self.matches.push(TournamentMatch {
                round_name: "GRAND FINAL".into(),
                a_id: s0_win,
                b_id: s1_win,
                biome: b_final,
                winner_id: None,
                loser_id: None,
                damage_a: 0.0,
                damage_b: 0.0,
                weaves_a: 0,
                weaves_b: 0,
            });
        } else if self.current_match == 2 && self.matches.len() == 4 {
            self.third_place_id = Some(win);
        } else if self.current_match == 3 && self.matches.len() == 4 {
            self.champion_id = Some(win);
            self.runner_up_id = Some(lose);
            self.active = false;
        }
        self.pause_timer = 2.5;
    }

    pub fn advance_to_next_match(&mut self) -> bool {
        if self.current_match + 1 < self.matches.len() {
            self.current_match += 1;
            self.pause_timer = 0.0;
            true
        } else {
            self.active = false;
            false
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrainMode {
    All,
    Bo3_1v1,
    Ffa4,
    VsSensei,
    Boss3v1,
    Drills,
}

impl TrainMode {
    pub const fn label(self) -> &'static str {
        match self {
            TrainMode::All => "All Modes (Mix)",
            TrainMode::Bo3_1v1 => "1v1 Bo3",
            TrainMode::Ffa4 => "4-Mage FFA",
            TrainMode::VsSensei => "vs Sensei",
            TrainMode::Boss3v1 => "3v1 Boss",
            TrainMode::Drills => "3-Tier Drills",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CurriculumOverride {
    Auto,
    Fixed(usize),
}

impl CurriculumOverride {
    pub const fn label(self) -> &'static str {
        match self {
            CurriculumOverride::Auto => "Auto (Elo)",
            CurriculumOverride::Fixed(3) => "Fixed 3 Runes",
            CurriculumOverride::Fixed(4) => "Fixed 4 Runes",
            CurriculumOverride::Fixed(5) => "Fixed 5 Runes",
            CurriculumOverride::Fixed(8) => "Fixed 8 Runes",
            CurriculumOverride::Fixed(12) => "Fixed 12 Runes",
            CurriculumOverride::Fixed(16) => "Fixed 16 Runes",
            CurriculumOverride::Fixed(_) => "Fixed",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TrainMetricPoint {
    pub update: u64,
    pub mean_reward: f32,
    pub policy_loss: f32,
    pub winrate_vs_sensei: f32,
    pub mean_spell_len: f32,
}

#[derive(Debug, Clone, Copy)]
pub enum OppPool {
    LiveSelfPlay,
    HallOfFame(usize),
    Sensei(SenseiTier),
    Drill(crate::sim::DrillKind, u8),
}

/// Persistent parallel training arena preserved across PPO updates (resets ONLY on `sim.round_over`!).
pub struct PersistentTrainEnv {
    pub sim: SimState,
    pub mode: ArenaMode,
    pub opp: OppPool,
    pub ids: [usize; 4],
    pub h: [[f32; GRU_DIM_V2]; 4],
    pub h_critic: [[f32; CRITIC_DIM_V2]; 4],
    pub round_rune_counts: [[u8; crate::rl::spatial::RUNE_VOCAB_SIZE]; 4],
    pub round_clear_counts: [u8; 4],
    pub rng: Xoshiro256PlusPlus,
    pub round_ticks: usize,
}

impl std::fmt::Debug for PersistentTrainEnv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersistentTrainEnv")
            .field("mode", &self.mode)
            .field("opp", &self.opp)
            .field("ids", &self.ids)
            .field("round_ticks", &self.round_ticks)
            .finish()
    }
}

impl Clone for PersistentTrainEnv {
    fn clone(&self) -> Self {
        let mut sim = SimState::new(self.sim.seed, self.mode, self.sim.biome);
        sim.max_live_buffer_len = self.sim.max_live_buffer_len;
        Self {
            sim,
            mode: self.mode,
            opp: self.opp,
            ids: self.ids,
            h: self.h,
            h_critic: self.h_critic,
            round_rune_counts: [[0; crate::rl::spatial::RUNE_VOCAB_SIZE]; 4],
            round_clear_counts: [0; 4],
            rng: self.rng.clone(),
            round_ticks: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LeagueManager {
    pub agents: Vec<LeagueAgent>,
    pub hall_of_fame: Vec<HallOfFameEntry>,
    pub generation: u32,
    pub total_env_steps: u64,
    pub total_sim_ticks: u64,
    pub ppo_updates: u64,
    pub active_checkpoint_name: String,
    pub sensei_pretrained: bool,
    pub elo_history: Vec<(u32, f32, f32)>,
    pub weave_totals: [u32; 6],
    pub rune_usage_totals: [u32; Rune::COUNT],
    pub rounds_played_by_mode: [u64; 4],
    pub rounds_played_by_biome: [u64; 7],
    pub draft_rounds_played: u64,
    pub drills_enabled: bool,
    pub drill_rounds_by_kind: [u64; 3],
    pub drill_tiers: [u8; 3],
    pub drill_family_emas: [f32; 3],
    pub drill_family_games: [u32; 3],
    pub total_rounds_played: u64,
    pub total_pops: u64,
    pub total_live_spell_len: u64,
    pub total_live_casts: u64,
    pub bo3_r1_wins: u32,
    pub bo3_r1_games: u32,
    pub bo3_adapt_wins: u32,
    pub bo3_adapt_games: u32,
    pub last_ppo_stats: PpoStats,
    pub train_mode: TrainMode,
    pub curriculum_override: CurriculumOverride,
    pub global_lr: f32,
    pub global_entropy_coef: f32,
    pub train_history: Vec<TrainMetricPoint>,
    pub last_sensei_winrate: f32,
    pub sensei_tier: u8,
    pub sensei_setting: SenseiSetting,
    pub last_sensei_wr_left: f32,
    pub last_sensei_wr_right: f32,
    pub best_sensei_winrate: f32,
    pub best_elo: f32,
    pub best_guard_policies: Vec<Option<SpatialGRUActorCritic>>,
    pub best_agent_elos: Vec<f32>,
    pub clones_detected_warning: bool,
    pub last_profile: TrainStepProfile,
    pub persistent_envs: Vec<PersistentTrainEnv>,
    pub persistent_train_mode: TrainMode,
    /// AlphaStar PFSP EMA winrate matrix: pfsp_wr_agents[agent][opp_agent] in [0, 1]
    pub pfsp_wr_agents: Vec<Vec<f32>>,
    /// AlphaStar PFSP EMA winrate matrix vs Hall of Fame: pfsp_wr_hof[agent][hof_idx] in [0, 1]
    pub pfsp_wr_hof: Vec<Vec<f32>>,
    pub name_gen: UniqueNameGen,
    pub rng: Xoshiro256PlusPlus,
    rollout_scratch: RolloutScratch,
}

#[derive(Debug)]
struct ArenaRolloutScratch {
    slot_trajs: [Vec<TransitionV2>; 4],
    slot_aids: [Vec<usize>; 4],
    slot_mirror_trajs: [Vec<(usize, usize, TransitionV2)>; 4],
    mirror_on: [bool; 4],
    obs: [SpatialObservation; 4],
    privs: [[f32; PRIV_CRITIC_DIM]; 4],
    masks: [LiveActionMask; 4],
    guided: [GuidedHint; 4],
    snaps: [RewardSnapshot; 4],
    inputs: [MageInput; 4],
    h_prev: [[f32; GRU_DIM_V2]; 4],
    h_prev_critic: [[f32; CRITIC_DIM_V2]; 4],
    sampled: [Option<SampledStepV2>; 4],
    was_alive: [bool; 4],
    is_live_pol: [bool; 4],
    elo_events: Vec<(usize, Option<usize>, Option<usize>, f32, bool, f32, f32)>,
    weave_counts: [u32; 6],
    rune_usage: [u32; Rune::COUNT],
    spell_len_sum: u64,
    spell_casts: u64,
    mage_weaves: [u32; 4],
    sensei_games: usize,
    sensei_wins: usize,
    rounds_by_mode: [u64; 4],
    rounds_by_biome: [u64; 7],
    draft_rounds: u64,
    drill_rounds_by_kind: [u64; 3],
    drill_events: Vec<(usize, u8, bool)>,
    total_rounds: u64,
    pops: u64,
    env_steps: u64,
    agent_steps: u64,
    sim_ms: f64,
    obs_ms: f64,
    fwd_ms: f64,
}

impl ArenaRolloutScratch {
    fn with_capacity(decision_steps: usize) -> Self {
        Self {
            slot_trajs: [
                Vec::with_capacity(decision_steps),
                Vec::with_capacity(decision_steps),
                Vec::with_capacity(decision_steps),
                Vec::with_capacity(decision_steps),
            ],
            slot_aids: [
                Vec::with_capacity(decision_steps),
                Vec::with_capacity(decision_steps),
                Vec::with_capacity(decision_steps),
                Vec::with_capacity(decision_steps),
            ],
            slot_mirror_trajs: [
                Vec::with_capacity(decision_steps),
                Vec::with_capacity(decision_steps),
                Vec::with_capacity(decision_steps),
                Vec::with_capacity(decision_steps),
            ],
            mirror_on: [false; 4],
            obs: std::array::from_fn(|_| SpatialObservation::default()),
            privs: [[0.0; PRIV_CRITIC_DIM]; 4],
            masks: [LiveActionMask::default(); 4],
            guided: [GuidedHint::default(); 4],
            snaps: [RewardSnapshot::default(); 4],
            inputs: [MageInput::default(); 4],
            h_prev: [[0.0; GRU_DIM_V2]; 4],
            h_prev_critic: [[0.0; CRITIC_DIM_V2]; 4],
            sampled: [None, None, None, None],
            was_alive: [false; 4],
            is_live_pol: [false; 4],
            elo_events: Vec::with_capacity(16),
            weave_counts: [0; 6],
            rune_usage: [0; Rune::COUNT],
            spell_len_sum: 0,
            spell_casts: 0,
            mage_weaves: [0; 4],
            sensei_games: 0,
            sensei_wins: 0,
            rounds_by_mode: [0; 4],
            rounds_by_biome: [0; 7],
            draft_rounds: 0,
            drill_rounds_by_kind: [0; 3],
            drill_events: Vec::with_capacity(8),
            total_rounds: 0,
            pops: 0,
            env_steps: 0,
            agent_steps: 0,
            sim_ms: 0.0,
            obs_ms: 0.0,
            fwd_ms: 0.0,
        }
    }

    fn reset(&mut self) {
        for s in 0..4 {
            self.slot_trajs[s].clear();
            self.slot_aids[s].clear();
            self.slot_mirror_trajs[s].clear();
            self.mirror_on[s] = false;
            self.sampled[s] = None;
            self.was_alive[s] = false;
            self.is_live_pol[s] = false;
        }
        self.elo_events.clear();
        self.weave_counts = [0; 6];
        self.rune_usage = [0; Rune::COUNT];
        self.spell_len_sum = 0;
        self.spell_casts = 0;
        self.mage_weaves = [0; 4];
        self.sensei_games = 0;
        self.sensei_wins = 0;
        self.rounds_by_mode = [0; 4];
        self.rounds_by_biome = [0; 7];
        self.draft_rounds = 0;
        self.drill_rounds_by_kind = [0; 3];
        self.drill_events.clear();
        self.total_rounds = 0;
        self.pops = 0;
        self.env_steps = 0;
        self.agent_steps = 0;
        self.sim_ms = 0.0;
        self.obs_ms = 0.0;
        self.fwd_ms = 0.0;
    }
}

#[derive(Debug, Default)]
struct PolGatherScratch {
    priv_v: Vec<[f32; PRIV_CRITIC_DIM]>,
    ha_v: Vec<[f32; GRU_DIM_V2]>,
    hc_v: Vec<[f32; CRITIC_DIM_V2]>,
    mask_v: Vec<LiveActionMask>,
    guided_v: Vec<GuidedHint>,
    steps: Vec<SampledStepV2>,
}

#[derive(Debug, Default)]
struct RolloutScratch {
    arena_states: Vec<ArenaRolloutScratch>,
    pol_rngs: Vec<Xoshiro256PlusPlus>,
    by_pol: Vec<Vec<(usize, usize)>>,
    pol_scratches: Vec<PolGatherScratch>,
    per_agent: Vec<Vec<TransitionV2>>,
    per_agent_mirror: Vec<Vec<TransitionV2>>,
}

impl Clone for RolloutScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}


/// v4.7.3 Generation-based annealing schedule for Drill-Only Tactical Guided Rollouts.
/// Strictly tied to checkpoint-saved `generation` (`--resume` compatible!):
/// - `gen <= 1500`: 1.0 (full tactical Zero-Support breakthrough on fresh starts)
/// - `1500 < gen < 4500`: smooth linear decay `1.0 -> 0.0` (weans policy off crutch so skills internalize)
/// - `gen >= 4500`: 0.0 (100% pure on-policy PPO everywhere, zero long-horizon crutch or CLEAR poisoning)
pub(crate) fn guided_exploration_scale(generation: u32) -> f64 {
    if generation <= 1500 {
        1.0
    } else if generation >= 4500 {
        0.14
    } else {
        0.14 + 0.86 * ((4500 - generation) as f64 / 3000.0)
    }
}

pub(crate) fn compute_guided_exploration_hint(
    env: &mut PersistentTrainEnv,
    slot: usize,
    mask: &LiveActionMask,
    generation: u32,
) -> GuidedHint {
    let mut hint = GuidedHint::default();
    let scale = guided_exploration_scale(generation);
    if scale <= 0.0 {
        return hint;
    }
    // v4.7.3: Drill-Only Tactical Guided Rollouts (Sustain & Abyss ONLY — Movement uses Gravity-Safe Geodesic BFS shaping
    // without forced move overrides, eliminating negative-advantage movement poisoning and L/R tie-break bias!)
    if slot != 0
        || !matches!(
            env.opp,
            OppPool::Drill(crate::sim::DrillKind::Sustain | crate::sim::DrillKind::AbyssRescue, _)
        )
        || slot >= env.sim.mages.len()
        || !env.sim.mages[slot].alive
    {
        return hint;
    }

    let me = &env.sim.mages[slot];
    let buf = &me.rune_buf.runes;
    let act_self = 3 + Rune::SelfCast as u8;
    let act_heal = 3 + Rune::Heal as u8;
    let act_shield = 3 + Rune::Shield as u8;
    let act_cleanse = 3 + Rune::Cleanse as u8;
    let act_warp = 3 + Rune::Warp as u8;

    let over_abyss = env.sim.terrain.has_abyss_below(me.x, me.y);
    let abyss_crisis = over_abyss && !me.grounded && (me.vy > 20.0 || me.y > 700.0);

    let incoming_threat = env.sim.active_beams.iter().any(|bm| bm.owner != slot)
        || env.sim.boulders.iter().any(|b| {
            b.owner != slot
                && (b.x - me.x).powi(2) + (b.y - me.y).powi(2) < 340.0 * 340.0
        })
        || env.sim.projectiles.iter().any(|p| {
            if p.owner == slot {
                return false;
            }
            let dx = me.x - p.x;
            let dy = me.y - p.y;
            let d2 = dx * dx + dy * dy;
            d2 < 440.0 * 440.0 && (dx * p.vx + dy * p.vy) > 0.0
        });
    let shield_crisis = incoming_threat
        && me.statuses.shield_hp < 15.0
        && me.statuses.shield_cd <= 0.0
        && me.mana >= 20.0;
    let cleanse_crisis = me.statuses.has_any_debuff()
        && me.statuses.cleanse_cd <= 0.0
        && me.mana >= 18.0;
    let heal_crisis = me.hp < me.max_hp() * 0.62 && me.heal_cd <= 0.0 && me.mana >= 24.0;

    let (target_rune, init_p, aim_override) = if abyss_crisis {
        let safe_dx = (WORLD_W * 0.5 - me.x).clamp(-360.0, 360.0);
        (Some((Rune::Warp, act_warp)), 0.35_f64 * scale, Some((safe_dx, -260.0_f32)))
    } else if shield_crisis {
        (Some((Rune::Shield, act_shield)), 0.36_f64 * scale, None)
    } else if cleanse_crisis {
        (Some((Rune::Cleanse, act_cleanse)), 0.22_f64 * scale, None)
    } else if heal_crisis {
        (Some((Rune::Heal, act_heal)), 0.20_f64 * scale, None)
    } else {
        (None, 0.0, None)
    };

    if let Some((rune_enum, rune_act_id)) = target_rune {
        let follow_p = (0.80_f64 * scale.sqrt()).clamp(0.0, 0.80);
        let cast_p = (0.90_f64 * scale.sqrt()).clamp(0.0, 0.90);
        if buf.is_empty() {
            if mask.rune[act_self as usize] && mask.rune[rune_act_id as usize] && env.rng.gen_bool(init_p.clamp(0.0, 1.0)) {
                hint.rune_act = Some(act_self);
            }
        } else if buf.len() == 1 && buf[0] == Rune::SelfCast {
            if mask.rune[rune_act_id as usize] && env.rng.gen_bool(follow_p) {
                hint.rune_act = Some(rune_act_id);
            }
        } else if buf.contains(&rune_enum) {
            if mask.rune[1] && env.rng.gen_bool(cast_p) {
                hint.rune_act = Some(1);
                hint.aim_target = aim_override;
            }
        }
    }
    hint
}

impl LeagueManager {
    pub fn new(pop_size: usize, seed: u64) -> Self {
        let rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut name_gen = UniqueNameGen::default();
        let pop = pop_size.max(LEAGUE_SIZE);
        let mut agents = Vec::with_capacity(pop);
        for i in 0..pop {
            let mut agent_rng = Xoshiro256PlusPlus::seed_from_u64(
                seed ^ ((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let g = Grimoire::random_free(&mut agent_rng, 3);
            let name = if i < PERMANENT_AGENT_NAMES.len() {
                let _ = name_gen.next_unique();
                PERMANENT_AGENT_NAMES[i].to_string()
            } else {
                name_gen.next_unique()
            };
            let color = if i < PERMANENT_AGENT_COLORS.len() {
                PERMANENT_AGENT_COLORS[i]
            } else {
                unique_mage_color(i)
            };
            let mut rl_cfg = RlConfig::default();
            rl_cfg.lr = AGENT_INIT_LRS[i % AGENT_INIT_LRS.len()];
            rl_cfg.entropy_coef = AGENT_INIT_ENTROPIES[i % AGENT_INIT_ENTROPIES.len()];
            agents.push(LeagueAgent {
                id: i,
                name,
                color,
                generation: 1,
                elo: 1000.0,
                wins: 0,
                matches: 0,
                total_weaves: 0,
                grimoire: g,
                rl_cfg,
                policy: SpatialGRUActorCritic::new(&mut agent_rng),
            });
        }
        Self {
            agents,
            hall_of_fame: Vec::new(),
            generation: 0,
            total_env_steps: 0,
            total_sim_ticks: 0,
            ppo_updates: 0,
            active_checkpoint_name: "new_session".to_string(),
            sensei_pretrained: false,
            elo_history: vec![(0, 1000.0, 1000.0)],
            weave_totals: [0; 6],
            rune_usage_totals: [0; Rune::COUNT],
            rounds_played_by_mode: [0; 4],
            rounds_played_by_biome: [0; 7],
            draft_rounds_played: 0,
            drills_enabled: true,
            drill_rounds_by_kind: [0; 3],
            drill_tiers: [1; 3],
            drill_family_emas: [0.35; 3],
            drill_family_games: [0; 3],
            total_rounds_played: 0,
            total_pops: 0,
            total_live_spell_len: 0,
            total_live_casts: 0,
            bo3_r1_wins: 0,
            bo3_r1_games: 0,
            bo3_adapt_wins: 0,
            bo3_adapt_games: 0,
            last_ppo_stats: PpoStats::default(),
            train_mode: TrainMode::All,
            curriculum_override: CurriculumOverride::Auto,
            global_lr: 3e-4,
            global_entropy_coef: 0.015,
            train_history: Vec::new(),
            last_sensei_winrate: 0.0,
            sensei_tier: 1,
            sensei_setting: SenseiSetting::Auto,
            last_sensei_wr_left: 0.0,
            last_sensei_wr_right: 0.0,
            best_sensei_winrate: 0.0,
            best_elo: 1000.0,
            best_guard_policies: vec![None; pop],
            best_agent_elos: vec![1000.0; pop],
            clones_detected_warning: false,
            last_profile: TrainStepProfile::default(),
            persistent_envs: Vec::new(),
            persistent_train_mode: TrainMode::All,
            pfsp_wr_agents: vec![vec![0.5_f32; pop]; pop],
            pfsp_wr_hof: vec![Vec::new(); pop],
            name_gen,
            rng,
            rollout_scratch: RolloutScratch::default(),
        }
    }

    pub fn status_label(&self) -> String {
        if self.generation == 0 && !self.sensei_pretrained {
            "Untrained (Gen 1)".to_string()
        } else if self.sensei_pretrained && self.generation <= 1 {
            format!("Sensei Pretrained ({:.1}k steps)", self.total_env_steps as f64 / 1000.0)
        } else {
            format!(
                "Trained (Gen {}, {:.1}k steps)",
                self.generation,
                self.total_env_steps as f64 / 1000.0
            )
        }
    }

    pub fn curriculum_max_runes(&self) -> usize {
        if let CurriculumOverride::Fixed(n) = self.curriculum_override {
            return n.clamp(2, crate::runes::MAX_SPELL_RUNES);
        }
        let top_elo = self
            .agents
            .iter()
            .map(|a| a.elo)
            .fold(1000.0_f32, f32::max);
        let tier_runes = SenseiTier::from_u8(self.sensei_tier.clamp(1, SENSEI_MAX_TIER)).max_runes();
        let fallback_runes = if top_elo >= 1240.0 || self.ppo_updates >= 340 {
            16
        } else if top_elo >= 1140.0 || self.ppo_updates >= 200 {
            12
        } else if top_elo >= 1050.0 || self.ppo_updates >= 90 {
            8
        } else {
            4
        };
        tier_runes.max(fallback_runes)
    }

    pub fn top_agent_index(&self) -> usize {
        self.agents
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.elo.total_cmp(&b.elo))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// Returns agent indices sorted from highest Elo to lowest Elo.
    pub fn sorted_agent_indices(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.agents.len()).collect();
        order.sort_by(|&a, &b| self.agents[b].elo.total_cmp(&self.agents[a].elo));
        order
    }

    /// Inspects loaded league for legacy clone monoculture (duplicate base names like
    /// "Kaelen 526 / 543 / 547" or near-identical weights). Immediately restores the 4
    /// permanent unique names & contrasting colors, and flags `clones_detected_warning`.
    pub fn detect_and_clean_clones(&mut self) -> bool {
        let mut base_names = std::collections::HashSet::new();
        let mut dup_names = false;
        for a in &self.agents {
            let base = a.name.split_whitespace().next().unwrap_or("").to_lowercase();
            if !base_names.insert(base) {
                dup_names = true;
            }
        }
        let mut similar_weights = false;
        'outer: for i in 0..self.agents.len() {
            for j in (i + 1)..self.agents.len() {
                let wa = &self.agents[i].policy.fc_fused.w;
                let wb = &self.agents[j].policy.fc_fused.w;
                if wa.len() >= 4 && wb.len() >= 4 {
                    let diff: f32 = (0..4).map(|k| (wa[k] - wb[k]).abs()).sum();
                    if diff < 1e-4 {
                        similar_weights = true;
                        break 'outer;
                    }
                }
            }
        }
        if dup_names || similar_weights {
            for (i, a) in self.agents.iter_mut().enumerate() {
                a.id = i;
                if i < PERMANENT_AGENT_NAMES.len() {
                    a.name = PERMANENT_AGENT_NAMES[i].to_string();
                    a.color = PERMANENT_AGENT_COLORS[i];
                }
            }
            self.clones_detected_warning = true;
            true
        } else {
            self.clones_detected_warning = false;
            false
        }
    }

    /// Diversifies legacy cloned slots 1..N with gentle orthogonal weight perturbation,
    /// distinct lr/entropy profiles, and fresh AdamW moments while preserving Slot 0 intact.
    pub fn diversify_clones(&mut self) {
        for i in 1..self.agents.len() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(
                self.rng.gen::<u64>() ^ ((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let scale = 0.035_f32;
            let perturb = |slice: &mut [f32], r: &mut Xoshiro256PlusPlus| {
                for v in slice.iter_mut() {
                    let n: f32 = r.gen_range(-1.0..1.0);
                    *v += n * scale;
                }
            };
            let pol = &mut self.agents[i].policy;
            perturb(&mut pol.enc.local_conv.w, &mut rng);
            perturb(&mut pol.fc_fused.w, &mut rng);
            perturb(&mut pol.swi_gate.w, &mut rng);
            perturb(&mut pol.gru1.w_z.w, &mut rng);
            perturb(&mut pol.gru1.w_n.w, &mut rng);
            perturb(&mut pol.gru2.w_z.w, &mut rng);
            perturb(&mut pol.gru2.w_n.w, &mut rng);
            perturb(&mut pol.head_rune.w, &mut rng);
            pol.reset_adam();

            self.agents[i].rl_cfg.lr = AGENT_INIT_LRS[i % AGENT_INIT_LRS.len()];
            self.agents[i].rl_cfg.entropy_coef = AGENT_INIT_ENTROPIES[i % AGENT_INIT_ENTROPIES.len()];
            if i < self.best_guard_policies.len() {
                self.best_guard_policies[i] = Some(self.agents[i].policy.clone());
            }
        }
        self.clones_detected_warning = false;
    }

    pub fn apply_global_hyperparams(&mut self) {
        let base_lr = self.global_lr.clamp(1e-5, 3e-3);
        let base_ent = self.global_entropy_coef.clamp(0.0, 0.1);
        let lr_spread = [0.85_f32, 1.0, 1.15, 0.72];
        let ent_spread = [0.68_f32, 1.0, 1.32, 1.68];
        for (i, a) in self.agents.iter_mut().enumerate() {
            a.rl_cfg.lr = (base_lr * lr_spread[i % 4]).clamp(1e-5, 3e-3);
            a.rl_cfg.entropy_coef = (base_ent * ent_spread[i % 4]).clamp(0.002, 0.1);
        }
    }

    pub fn top_used_runes(&self, k: usize) -> Vec<(Rune, u32)> {
        let mut pairs: Vec<(Rune, u32)> = Rune::ALL
            .iter()
            .enumerate()
            .map(|(i, &r)| (r, self.rune_usage_totals[i]))
            .filter(|(_, c)| *c > 0)
            .collect();
        pairs.sort_by(|a, b| b.1.cmp(&a.1));
        pairs.truncate(k);
        pairs
    }

    /// Swaps spawn positions so slot 0 starts on the RIGHT side (50/50 Left/Right symmetry!).
    pub(crate) fn swap_spawn_sides(sim: &mut SimState) {
        if sim.mages.len() >= 2 {
            let (x0, y0, a0, ax0) = (sim.mages[0].x, sim.mages[0].y, sim.mages[0].aim_angle, sim.mages[0].aim_x);
            let (x1, y1, a1, ax1) = (sim.mages[1].x, sim.mages[1].y, sim.mages[1].aim_angle, sim.mages[1].aim_x);
            sim.mages[0].x = x1;
            sim.mages[0].y = y1;
            sim.mages[0].aim_angle = a1;
            sim.mages[0].aim_x = ax1;
            sim.mages[1].x = x0;
            sim.mages[1].y = y0;
            sim.mages[1].aim_angle = a0;
            sim.mages[1].aim_x = ax0;
            for p in &mut sim.mages[0].cape {
                *p = [x1, y1];
            }
            for p in &mut sim.mages[1].cape {
                *p = [x0, y0];
            }
        }
        if sim.mages.len() >= 4 {
            let (x2, y2, a2, ax2) = (sim.mages[2].x, sim.mages[2].y, sim.mages[2].aim_angle, sim.mages[2].aim_x);
            let (x3, y3, a3, ax3) = (sim.mages[3].x, sim.mages[3].y, sim.mages[3].aim_angle, sim.mages[3].aim_x);
            sim.mages[2].x = x3;
            sim.mages[2].y = y3;
            sim.mages[2].aim_angle = a3;
            sim.mages[2].aim_x = ax3;
            sim.mages[3].x = x2;
            sim.mages[3].y = y2;
            sim.mages[3].aim_angle = a2;
            sim.mages[3].aim_x = ax2;
            for p in &mut sim.mages[2].cape {
                *p = [x3, y3];
            }
            for p in &mut sim.mages[3].cape {
                *p = [x2, y2];
            }
        }
    }

    /// Evaluates top agent symmetrically from BOTH Left (50%) and Right (50%) spawns vs Sighted Sensei v2.
    /// Returns `(total_wr, left_wr, right_wr)`.
    pub fn evaluate_vs_sensei_split(&mut self, matches: usize) -> (f32, f32, f32) {
        let n = matches.max(2);
        let top_idx = self.top_agent_index();
        let max_len = self.curriculum_max_runes();
        let policy = self.agents[top_idx].policy.clone();
        let seeds: Vec<(u64, Biome, bool)> = (0..n)
            .map(|m| (self.rng.gen(), Biome::ALL[m % Biome::ALL.len()], m % 2 == 1))
            .collect();

        let outcomes: Vec<(bool, bool)> = seeds
            .into_par_iter()
            .map(|(seed, biome, spawn_right)| {
                let mut sim = SimState::new(seed, ArenaMode::Duel1v1, biome);
                sim.max_live_buffer_len = max_len;
                if spawn_right {
                    Self::swap_spawn_sides(&mut sim);
                }
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x517C_C1B7);
                let mut h = [0.0_f32; GRU_DIM_V2];
                let mut obs = SpatialObservation::default();
                let mut inputs = [MageInput::default(); 2];
                for tick in 0..1200 {
                    if sim.round_over {
                        break;
                    }
                    if tick % ACTION_REPEAT == 0 {
                        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
                        let mask = compute_live_action_mask(&sim, 0);
                        let (act0, hn) = policy.act_eval(&obs, &h, &mask, &mut rng);
                        h = hn;
                        inputs[0] = act0.to_mage_input(sim.mages[0].x, sim.mages[0].y);
                        let act1 = sensei_action_tier(&sim, 1, SenseiTier::from_u8(self.sensei_tier));
                        inputs[1] = act1.to_mage_input(sim.mages[1].x, sim.mages[1].y);
                    } else {
                        for s in 0..2 {
                            inputs[s].rune_action = 0;
                            inputs[s].jump = false;
                        }
                    }
                    sim.step_with_inputs(&inputs);
                }
                let won = if let Some(wt) = sim.winner_team {
                    wt == sim.mages[0].team
                } else {
                    sim.mages[0].hp > sim.mages[1].hp + 1.0
                        || ((sim.mages[0].hp - sim.mages[1].hp).abs() <= 1.0
                            && sim.mages[0].damage_dealt > sim.mages[1].damage_dealt)
                };
                (spawn_right, won)
            })
            .collect();

        let (mut l_w, mut l_g, mut r_w, mut r_g) = (0usize, 0usize, 0usize, 0usize);
        for (is_r, won) in outcomes {
            if is_r {
                r_g += 1;
                if won { r_w += 1; }
            } else {
                l_g += 1;
                if won { l_w += 1; }
            }
        }
        let l_wr = if l_g > 0 { l_w as f32 / l_g as f32 } else { 0.0 };
        let r_wr = if r_g > 0 { r_w as f32 / r_g as f32 } else { 0.0 };
        let tot_wr = (l_w + r_w) as f32 / (l_g + r_g).max(1) as f32;
        self.last_sensei_winrate = tot_wr;
        self.last_sensei_wr_left = l_wr;
        self.last_sensei_wr_right = r_wr;
        (tot_wr, l_wr, r_wr)
    }

    pub fn evaluate_vs_sensei(&mut self, matches: usize) -> f32 {
        self.evaluate_vs_sensei_split(matches).0
    }
    /// Deterministic 50-Match Gauntlet Eval Suite: 5 matches per tier (T1..=T10; 25L + 25R across all 7 biomes).
    pub fn evaluate_policy_30_matches(
        policy: &SpatialGRUActorCritic,
        max_runes: usize,
        elo: f32,
    ) -> EvalReport {
        let mut tasks: Vec<(usize, SenseiTier, Biome, bool)> = Vec::with_capacity(50);
        for (ti, &tier) in SenseiTier::ALL.iter().enumerate() {
            for m in 0..5 {
                let idx = ti * 5 + m;
                tasks.push((idx, tier, Biome::ALL[idx % Biome::ALL.len()], idx % 2 == 1));
            }
        }

        struct MatchEvalRes {
            ti: usize,
            is_r: bool,
            won: bool,
            dd: f32,
            dt: f32,
            ru: [u32; Rune::COUNT],
            ag_ru: [u32; Rune::COUNT],
            sl: u64,
            sc: u64,
            wait_cnt: u32,
            clear_cnt: u32,
            cast_off_cnt: u32,
            ang_err_sum: f32,
            ang_err_cnt: u32,
            off_casts: u32,
            off_hits: u32,
            warp_casts: u32,
            manip_casts: u32,
            heal_casts: u32,
            shield_casts: u32,
            cleanse_casts: u32,
        }

        let results: Vec<MatchEvalRes> = tasks
            .into_par_iter()
            .map(|(m, tier, biome, spawn_right)| {
                let seed = 0xE7A1_0000_u64.wrapping_add(m as u64 * 7919);
                let mut sim = SimState::new(seed, ArenaMode::Duel1v1, biome);
                sim.max_live_buffer_len = max_runes;
                if spawn_right {
                    Self::swap_spawn_sides(&mut sim);
                }
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x517C_C1B7);
                let mut h = [0.0_f32; GRU_DIM_V2];
                let mut obs = SpatialObservation::default();
                let mut inputs = [MageInput::default(); 2];
                let mut ag_ru = [0u32; Rune::COUNT];
                let mut wait_cnt = 0u32;
                let mut clear_cnt = 0u32;
                let mut cast_off_cnt = 0u32;
                let mut ang_err_sum = 0.0_f32;
                let mut ang_err_cnt = 0u32;
                let mut warp_casts = 0u32;
                let mut manip_casts = 0u32;
                let mut heal_casts = 0u32;
                let mut shield_casts = 0u32;
                let mut cleanse_casts = 0u32;
                let mut ag_slen = 0u64;
                let mut ag_scasts = 0u64;

                for tick in 0..1500 {
                    if sim.round_over {
                        break;
                    }
                    if tick % ACTION_REPEAT == 0 {
                        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
                        let mask = compute_live_action_mask(&sim, 0);
                        let (act0, hn) = policy.act_eval(&obs, &h, &mask, &mut rng);
                        h = hn;
                        let inp0 = act0.to_mage_input(sim.mages[0].x, sim.mages[0].y);
                        if act0.rune_act == 0 {
                            wait_cnt += 1;
                        } else if act0.rune_act == 2 && !sim.mages[0].rune_buf.runes.is_empty() && sim.mages[0].statuses.clear_cd <= 0.0 {
                            clear_cnt += 1;
                        } else if act0.rune_act == 1 && mask.rune[1] {
                            let buf = &sim.mages[0].rune_buf.runes;
                            ag_slen += buf.len() as u64;
                            ag_scasts += 1;
                            for &r in buf {
                                ag_ru[r as usize] += 1;
                            }
                            if buf.contains(&Rune::Warp) {
                                warp_casts += 1;
                            }
                            if buf.contains(&Rune::Heal) {
                                heal_casts += 1;
                            }
                            if buf.contains(&Rune::Shield) {
                                shield_casts += 1;
                            }
                            if buf.contains(&Rune::Cleanse) {
                                cleanse_casts += 1;
                            }
                            if buf.iter().any(|r| matches!(r, Rune::Gather | Rune::Hurl | Rune::Transmute | Rune::Redirect)) {
                                manip_casts += 1;
                            }
                            if crate::rl::is_directional_cast(1, buf) {
                                cast_off_cnt += 1;
                                if sim.mages[1].alive {
                                    let ex = sim.mages[1].x - sim.mages[0].x;
                                    let ey = sim.mages[1].y - sim.mages[0].y;
                                    let ax = inp0.aim_target_x - sim.mages[0].x;
                                    let ay = inp0.aim_target_y - sim.mages[0].y;
                                    let el = (ex * ex + ey * ey).sqrt();
                                    let al = (ax * ax + ay * ay).sqrt();
                                    if el > 1.0 && al > 1.0 {
                                        let cos_a = ((ex * ax + ey * ay) / (el * al)).clamp(-1.0, 1.0);
                                        ang_err_sum += cos_a.acos().to_degrees();
                                        ang_err_cnt += 1;
                                    }
                                }
                            }
                        }
                        inputs[0] = inp0;
                        let act1 = sensei_action_tier(&sim, 1, tier);
                        inputs[1] = act1.to_mage_input(sim.mages[1].x, sim.mages[1].y);
                    } else {
                        for s in 0..2 {
                            inputs[s].rune_action = 0;
                            inputs[s].jump = false;
                        }
                    }
                    sim.step_with_inputs(&inputs);
                }
                let won = if let Some(wt) = sim.winner_team {
                    wt == sim.mages[0].team
                } else {
                    sim.mages[0].hp > sim.mages[1].hp + 1.0
                        || ((sim.mages[0].hp - sim.mages[1].hp).abs() <= 1.0
                            && sim.mages[0].damage_dealt > sim.mages[1].damage_dealt)
                };
                MatchEvalRes {
                    ti: (tier as usize) - 1,
                    is_r: spawn_right,
                    won,
                    dd: sim.mages[0].damage_dealt,
                    dt: sim.mages[0].damage_taken,
                    ru: sim.rune_usage_counts,
                    ag_ru,
                    sl: ag_slen,
                    sc: ag_scasts,
                    wait_cnt,
                    clear_cnt,
                    cast_off_cnt,
                    ang_err_sum,
                    ang_err_cnt,
                    off_casts: sim.mages[0].offensive_casts,
                    off_hits: sim.mages[0].offensive_hits,
                    warp_casts,
                    manip_casts,
                    heal_casts,
                    shield_casts,
                    cleanse_casts,
                }
            })
            .collect();

        let (mut l_w, mut r_w) = (0usize, 0usize);
        let mut tier_wins = [0usize; 10];
        let (mut dmg_dealt, mut dmg_taken) = (0.0_f32, 0.0_f32);
        let mut rune_totals = [0u32; Rune::COUNT];
        let mut ag_rune_totals = [0u32; Rune::COUNT];
        let (mut slen, mut scasts) = (0u64, 0u64);
        let mut wait_by_t = [0u32; 10];
        let mut clear_by_t = [0u32; 10];
        let mut cast_off_by_t = [0u32; 10];
        let mut ang_sum_by_t = [0.0_f32; 10];
        let mut ang_cnt_by_t = [0u32; 10];
        let mut ocast_by_t = [0u32; 10];
        let mut ohit_by_t = [0u32; 10];
        let mut warp_by_t = [0u32; 10];
        let mut manip_by_t = [0u32; 10];
        let (mut combat_heal_casts, mut combat_shield_casts, mut combat_cleanse_casts) = (0u32, 0u32, 0u32);

        for r in results {
            let ti = r.ti.min(9);
            if r.won {
                tier_wins[ti] += 1;
                if r.is_r { r_w += 1; } else { l_w += 1; }
            }
            dmg_dealt += r.dd;
            dmg_taken += r.dt;
            for k in 0..Rune::COUNT {
                rune_totals[k] += r.ru[k];
                ag_rune_totals[k] += r.ag_ru[k];
            }
            slen += r.sl;
            scasts += r.sc;
            wait_by_t[ti] += r.wait_cnt;
            clear_by_t[ti] += r.clear_cnt;
            cast_off_by_t[ti] += r.cast_off_cnt;
            ang_sum_by_t[ti] += r.ang_err_sum;
            ang_cnt_by_t[ti] += r.ang_err_cnt;
            ocast_by_t[ti] += r.off_casts;
            ohit_by_t[ti] += r.off_hits;
            warp_by_t[ti] += r.warp_casts;
            manip_by_t[ti] += r.manip_casts;
            combat_heal_casts += r.heal_casts;
            combat_shield_casts += r.shield_casts;
            combat_cleanse_casts += r.cleanse_casts;
        }
        let mk_tel = |ti: usize| -> TierTelemetry {
            TierTelemetry {
                wait_per_match: wait_by_t[ti] as f32 / 5.0,
                clear_per_match: clear_by_t[ti] as f32 / 5.0,
                cast_off_per_match: cast_off_by_t[ti] as f32 / 5.0,
                mean_ang_err_deg: if ang_cnt_by_t[ti] > 0 { ang_sum_by_t[ti] / ang_cnt_by_t[ti] as f32 } else { 0.0 },
                hit_rate: if ocast_by_t[ti] > 0 { ohit_by_t[ti] as f32 / ocast_by_t[ti] as f32 } else { 0.0 },
                warp_casts: warp_by_t[ti],
                manip_casts: manip_by_t[ti],
            }
        };
        let build_top = |counts: &[u32; Rune::COUNT]| -> (usize, Vec<(Rune, u32, f32)>) {
            let tot: u32 = counts.iter().sum();
            let mut list: Vec<(Rune, u32, f32)> = Rune::ALL
                .iter()
                .enumerate()
                .map(|(i, &r)| {
                    let c = counts[i];
                    let pct = if tot > 0 { c as f32 / tot as f32 } else { 0.0 };
                    (r, c, pct)
                })
                .filter(|(_, c, _)| *c > 0)
                .collect();
            list.sort_by(|a, b| b.1.cmp(&a.1));
            let active = list.iter().filter(|(_, _, pct)| *pct >= 0.01).count();
            list.truncate(10);
            (active, list)
        };
        let (active_runes_count, rune_list) = build_top(&rune_totals);
        let (agent_active_runes_count, ag_rune_list) = build_top(&ag_rune_totals);
        let mut tier_wrs = [0.0_f32; 10];
        for i in 0..10 {
            tier_wrs[i] = tier_wins[i] as f32 / 5.0;
        }

        // v4.3.0 DraftWR_14: 14 deterministic Arena-Draft matches (7 biomes x Left/Right vs T5/T8)
        let draft_wins: usize = (0..14usize)
            .into_par_iter()
            .map(|di| {
                let biome = Biome::ALL[di / 2];
                let is_right = di % 2 == 1;
                let tier = if (di / 2) % 2 == 0 {
                    SenseiTier::T5Elementalist
                } else {
                    SenseiTier::from_u8(8)
                };
                let seed = 0xD4AF_4300_u64 + (di as u64) * 53;
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x5EED_4301);
                let mut draft_rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xD4AF_9001);
                let mut sim = SimState::new(seed, ArenaMode::Duel1v1, biome);
                sim.max_live_buffer_len = max_runes;
                sim.enable_arena_draft(&mut draft_rng);
                if is_right {
                    Self::swap_spawn_sides(&mut sim);
                }
                let mut h = [0.0_f32; GRU_DIM_V2];
                let mut obs = SpatialObservation::default();
                for _ in 0..450 {
                    if sim.round_over {
                        break;
                    }
                    build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
                    let mask0 = compute_live_action_mask(&sim, 0);
                    let (act0, hn) = policy.act_eval(&obs, &h, &mask0, &mut rng);
                    h = hn;
                    let act1 = sensei_action_tier(&sim, 1, tier);
                    let mut in0 = act0.to_mage_input(sim.mages[0].x, sim.mages[0].y);
                    let mut in1 = act1.to_mage_input(sim.mages[1].x, sim.mages[1].y);
                    for rep in 0..ACTION_REPEAT {
                        if rep > 0 {
                            in0.rune_action = 0;
                            in0.jump = false;
                            in1.rune_action = 0;
                            in1.jump = false;
                        }
                        sim.step_with_inputs(&[in0, in1]);
                        if sim.round_over {
                            break;
                        }
                    }
                }
                if sim.winner_team == Some(sim.mages[0].team) {
                    1usize
                } else if sim.winner_team.is_none()
                    && sim.mages[0].hp / sim.mages[0].max_hp()
                        > sim.mages[1].hp / sim.mages[1].max_hp() + 0.02
                {
                    1usize
                } else {
                    0usize
                }
            })
            .sum();

        // v4.5.0 DrillBench_18: 18 deterministic drill matches (3 families x 3 tiers x Left/Right)
        // Tuple: (fam_idx, tier_idx, won, loss_reason_opt[0=Timeout,1=Died,2=Void], heals, shields, warps, cleanses)
        let drill_results: Vec<(usize, usize, usize, Option<usize>, u32, u32, u32, u32)> = (0..18usize)
            .into_par_iter()
            .map(|di| {
                let fam_idx = di / 6;
                let kind = crate::sim::DrillKind::ALL[fam_idx];
                let tier = ((di % 6) / 2 + 1) as u8;
                let tier_idx = (tier as usize).saturating_sub(1).min(2);
                let mirror_right = (di % 2) == 1;
                let biome = Biome::ALL[di % Biome::ALL.len()];
                let seed = 0xD411_4500_u64 + (di as u64) * 71;
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x5EED_4501);
                let cfg = crate::sim::DrillConfig { kind, tier, mirror_right };
                let mut sim = crate::sim::setup_drill_sim(seed, biome, cfg);
                sim.max_live_buffer_len = max_runes;
                let mut h = [0.0_f32; GRU_DIM_V2];
                let mut obs = SpatialObservation::default();
                let mut heals = 0u32;
                let mut shields = 0u32;
                let mut warps = 0u32;
                let mut cleanses = 0u32;
                let opp_tier = match (kind, tier) {
                    (crate::sim::DrillKind::Movement, _) => SenseiTier::T2Apprentice,
                    (crate::sim::DrillKind::Sustain, 2) => SenseiTier::T4Battlemage,
                    (crate::sim::DrillKind::Sustain, 3) => SenseiTier::from_u8(8),
                    (crate::sim::DrillKind::AbyssRescue, 2) => SenseiTier::T5Elementalist,
                    (crate::sim::DrillKind::AbyssRescue, 3) => SenseiTier::from_u8(8),
                    _ => SenseiTier::T3Adept,
                };
                for _ in 0..380 {
                    if sim.round_over {
                        break;
                    }
                    build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
                    let mask0 = compute_live_action_mask(&sim, 0);
                    let (act0, hn) = policy.act_eval(&obs, &h, &mask0, &mut rng);
                    h = hn;
                    if act0.rune_act == 1 && mask0.rune[1] {
                        let buf = &sim.mages[0].rune_buf.runes;
                        if buf.contains(&Rune::Heal) { heals += 1; }
                        if buf.contains(&Rune::Shield) { shields += 1; }
                        if buf.contains(&Rune::Warp) { warps += 1; }
                        if buf.contains(&Rune::Cleanse) { cleanses += 1; }
                    }
                    let act1 = crate::sim::drill_opponent_action(&sim, 1)
                        .unwrap_or_else(|| sensei_action_tier(&sim, 1, opp_tier));
                    let mut in0 = act0.to_mage_input(sim.mages[0].x, sim.mages[0].y);
                    let mut in1 = act1.to_mage_input(sim.mages[1].x, sim.mages[1].y);
                    for rep in 0..ACTION_REPEAT {
                        if rep > 0 {
                            in0.rune_action = 0;
                            in0.jump = false;
                            in1.rune_action = 0;
                            in1.jump = false;
                        }
                        sim.step_with_inputs(&[in0, in1]);
                        if sim.round_over {
                            break;
                        }
                    }
                }
                let won = if sim.winner_team == Some(sim.mages[0].team) { 1usize } else { 0usize };
                let loss_reason = if won == 1 {
                    None
                } else if !sim.mages[0].alive && sim.mages[0].void_ko_remaining_hp > 0.0 {
                    Some(2usize) // Void
                } else if !sim.mages[0].alive {
                    Some(1usize) // Died
                } else {
                    Some(0usize) // Timeout
                };
                (fam_idx, tier_idx, won, loss_reason, heals, shields, warps, cleanses)
            })
            .collect();
        let mut drill_fam_wins = [0usize; 3];
        let mut drill_tier_wins = [[0u8; 3]; 3];
        let mut drill_loss_reasons = [0u32; 3];
        let mut drill_heal_casts = 0u32;
        let mut drill_shield_casts = 0u32;
        let mut drill_warp_casts = 0u32;
        let mut drill_cleanse_casts = 0u32;
        for (fi, ti, w, loss_r, hc, sc, wc, cc) in drill_results {
            drill_fam_wins[fi] += w;
            drill_tier_wins[fi][ti] = drill_tier_wins[fi][ti].saturating_add(w as u8);
            if let Some(lr) = loss_r {
                drill_loss_reasons[lr] += 1;
            }
            drill_heal_casts += hc;
            drill_shield_casts += sc;
            drill_warp_casts += wc;
            drill_cleanse_casts += cc;
        }
        let drill_total_wins: usize = drill_fam_wins.iter().sum();

        EvalReport {
            matches: 50,
            sensei_wr_50: (l_w + r_w) as f32 / 50.0,
            draft_wr_14: draft_wins as f32 / 14.0,
            tier_wrs,
            left_wr: l_w as f32 / 25.0,
            right_wr: r_w as f32 / 25.0,
            avg_spell_len: if scasts > 0 { slen as f32 / scasts as f32 } else { 0.0 },
            active_runes_count,
            agent_active_runes_count,
            top_10_runes: rune_list,
            agent_top_10_runes: ag_rune_list,
            mean_damage_dealt: dmg_dealt / 50.0,
            mean_damage_taken: dmg_taken / 50.0,
            elo,
            t1_tel: mk_tel(0),
            t2_tel: mk_tel(1),
            total_warp_casts: warp_by_t.iter().sum(),
            total_manip_casts: manip_by_t.iter().sum(),
            combat_heal_casts,
            combat_shield_casts,
            combat_cleanse_casts,
            league_active_runes_count: agent_active_runes_count,
            league_top_3: Vec::new(),
            drill_wr_18: drill_total_wins as f32 / 18.0,
            drill_family_wrs: [
                drill_fam_wins[0] as f32 / 6.0,
                drill_fam_wins[1] as f32 / 6.0,
                drill_fam_wins[2] as f32 / 6.0,
            ],
            drill_tier_wins,
            drill_loss_reasons,
            drill_heal_casts,
            drill_shield_casts,
            drill_warp_casts,
            drill_cleanse_casts,
        }
    }

    /// Evaluates the top agent across the full 50-match T1-T10 gauntlet AND runs a fast uniform
    /// 10-match-per-agent parallel diversity sweep across all 4 agents to measure
    /// `LeagueActiveRunes (>1%)` and `Archetype Top-3` for Vaelor, Nyxis, Kaelen, and Sorin.
    pub fn evaluate_top_30_matches(&self) -> EvalReport {
        let top = self.top_agent_index();
        let max_len = self.curriculum_max_runes();
        let mut report = Self::evaluate_policy_30_matches(
            &self.agents[top].policy,
            max_len,
            self.agents[top].elo,
        );
        if self.agents.is_empty() {
            return report;
        }
        // Uniform 10-match-per-agent sweep (T1..T10, alternating Left/Right, rotating all 7 biomes)
        let n_agents = self.agents.len().min(4);
        let jobs: Vec<(usize, usize)> = (0..n_agents)
            .flat_map(|ai| (0..10usize).map(move |ti| (ai, ti)))
            .collect();
        let per_job: Vec<(usize, [u32; Rune::COUNT])> = jobs
            .into_par_iter()
            .map(|(ai, ti)| {
                let pol = &self.agents[ai].policy;
                let tier = SenseiTier::from_u8((ti + 1) as u8);
                let biome = Biome::ALL[(ti + ai) % Biome::ALL.len()];
                let is_right = (ti + ai) % 2 == 1;
                let seed = 0x4200_0000_u64 + (ai as u64) * 1000 + (ti as u64) * 37;
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA4C4_4201);
                let mut sim = SimState::new(seed, ArenaMode::Duel1v1, biome);
                sim.max_live_buffer_len = max_len;
                if is_right {
                    Self::swap_spawn_sides(&mut sim);
                }
                let mut h = [0.0_f32; GRU_DIM_V2];
                let mut obs = SpatialObservation::default();
                let mut ag_ru = [0u32; Rune::COUNT];
                for _ in 0..450 {
                    if sim.round_over {
                        break;
                    }
                    build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
                    let mask0 = compute_live_action_mask(&sim, 0);
                    let (act0, hn) = pol.act_eval(&obs, &h, &mask0, &mut rng);
                    h = hn;
                    let act1 = sensei_action_tier(&sim, 1, tier);
                    let mut in0 = act0.to_mage_input(sim.mages[0].x, sim.mages[0].y);
                    let mut in1 = act1.to_mage_input(sim.mages[1].x, sim.mages[1].y);
                    if act0.rune_act == 1 && mask0.rune[1] {
                        for &r in &sim.mages[0].rune_buf.runes {
                            ag_ru[r as usize] += 1;
                        }
                    }
                    for rep in 0..ACTION_REPEAT {
                        if rep > 0 {
                            in0.rune_action = 0;
                            in0.jump = false;
                            in1.rune_action = 0;
                            in1.jump = false;
                        }
                        sim.step_with_inputs(&[in0, in1]);
                        if sim.round_over {
                            break;
                        }
                    }
                }
                (ai, ag_ru)
            })
            .collect();

        let mut per_agent_counts = vec![[0u32; Rune::COUNT]; n_agents];
        let mut league_totals = [0u32; Rune::COUNT];
        for (ai, ru) in per_job {
            for k in 0..Rune::COUNT {
                per_agent_counts[ai][k] += ru[k];
                league_totals[k] += ru[k];
            }
        }
        let ltot: u32 = league_totals.iter().sum();
        report.league_active_runes_count = if ltot > 0 {
            league_totals
                .iter()
                .filter(|&&c| (c as f32 / ltot as f32) >= 0.01)
                .count()
        } else {
            0
        };
        report.league_top_3 = (0..n_agents)
            .map(|ai| {
                let tot: u32 = per_agent_counts[ai].iter().sum();
                let mut list: Vec<(Rune, u32, f32)> = Rune::ALL
                    .iter()
                    .enumerate()
                    .map(|(k, &r)| {
                        let c = per_agent_counts[ai][k];
                        let pct = if tot > 0 { c as f32 / tot as f32 } else { 0.0 };
                        (r, c, pct)
                    })
                    .filter(|(_, c, _)| *c > 0)
                    .collect();
                list.sort_by(|a, b| b.1.cmp(&a.1));
                list.truncate(3);
                (self.agents[ai].name.clone(), list)
            })
            .collect();
        report
    }


    pub fn save_single_model_rfv2<P: AsRef<Path>>(
        &self,
        agent_idx: usize,
        name: &str,
        description: &str,
        path: P,
    ) -> Result<CheckpointMeta, String> {
        let idx = agent_idx.min(self.agents.len().saturating_sub(1));
        let ag = &self.agents[idx];
        let meta = CheckpointMeta {
            format_version: CHECKPOINT_VERSION_V3,
            kind: CheckpointKind::SingleModel,
            name: name.to_string(),
            description: description.to_string(),
            saved_at: current_timestamp_label(),
            generation: self.generation,
            total_env_steps: self.total_env_steps,
            total_sim_ticks: self.total_sim_ticks,
            sensei_tier: self.sensei_tier,
            ppo_updates: self.ppo_updates,
            elo: ag.elo,
            curriculum_max_runes: self.curriculum_max_runes(),
            sensei_pretrained: self.sensei_pretrained,
            agent_count: 1,
            grimoire_preview: ag.grimoire.slots[0].display_formula(),
            file_path: Some(path.as_ref().to_path_buf()),
            file_size_bytes: 0,
        };
        let adam = ag.policy.pack_adam_state();
        let payload = CheckpointPayload::SingleModel(SingleModelPayload {
            meta: meta.clone(),
            agent: ag.clone(),
            adam,
        });
        save_checkpoint_rfv2(path, &meta, &payload)?;
        Ok(meta)
    }

    pub fn save_full_league_rfv2<P: AsRef<Path>>(
        &self,
        name: &str,
        description: &str,
        path: P,
    ) -> Result<CheckpointMeta, String> {
        let top_idx = self.top_agent_index();
        let top_ag = &self.agents[top_idx];
        let meta = CheckpointMeta {
            format_version: CHECKPOINT_VERSION_V3,
            kind: CheckpointKind::FullLeague,
            name: name.to_string(),
            description: description.to_string(),
            saved_at: current_timestamp_label(),
            generation: self.generation,
            total_env_steps: self.total_env_steps,
            total_sim_ticks: self.total_sim_ticks,
            sensei_tier: self.sensei_tier,
            ppo_updates: self.ppo_updates,
            elo: top_ag.elo,
            curriculum_max_runes: self.curriculum_max_runes(),
            sensei_pretrained: self.sensei_pretrained,
            agent_count: self.agents.len(),
            grimoire_preview: top_ag.grimoire.slots[0].display_formula(),
            file_path: Some(path.as_ref().to_path_buf()),
            file_size_bytes: 0,
        };
        let adam_states: Vec<AdamStateData> = self
            .agents
            .iter()
            .map(|a| a.policy.pack_adam_state())
            .collect();
        let payload = CheckpointPayload::FullLeague(FullLeaguePayload {
            meta: meta.clone(),
            agents: self.agents.clone(),
            adam_states,
            hall_of_fame: self.hall_of_fame.clone(),
            elo_history: self.elo_history.clone(),
            weave_totals: self.weave_totals,
            rune_usage_totals: self.rune_usage_totals.to_vec(),
            total_live_spell_len: self.total_live_spell_len,
            total_live_casts: self.total_live_casts,
            bo3_r1_wins: self.bo3_r1_wins,
            bo3_r1_games: self.bo3_r1_games,
            bo3_adapt_wins: self.bo3_adapt_wins,
            bo3_adapt_games: self.bo3_adapt_games,
            train_history: self.train_history.clone(),
            train_mode: self.train_mode,
            curriculum_override: self.curriculum_override,
            global_lr: self.global_lr,
            global_entropy_coef: self.global_entropy_coef,
            last_sensei_winrate: self.last_sensei_winrate,
            sensei_tier: self.sensei_tier,
        });
        save_checkpoint_rfv2(path, &meta, &payload)?;
        Ok(meta)
    }

    /// Loads either a SingleModel or FullLeague checkpoint directly into the active PPO trainer.
    /// Restores weights, AdamW optimizer state (unless reset_optimizer=true), Gen, steps, and curriculum.
    pub fn load_and_resume_from_path<P: AsRef<Path>>(
        &mut self,
        path: P,
        reset_optimizer: bool,
    ) -> Result<CheckpointMeta, String> {
        let path_ref = path.as_ref();
        let fname = path_ref
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("checkpoint.rfv2")
            .to_string();
        match load_checkpoint_any(path_ref)? {
            CheckpointPayload::SingleModel(mut sp) => {
                sp.agent.policy.unpack_adam_state(sp.adam, reset_optimizer);
                // Load SingleModel into Slot 0 and keep Slots 1..3 as independent sparring agents (ZERO clones!)
                let pop = self.agents.len().max(LEAGUE_SIZE);
                let mut new_agents = Vec::with_capacity(pop);
                let mut slot0 = sp.agent.clone();
                slot0.id = 0;
                slot0.color = PERMANENT_AGENT_COLORS[0];
                let slot0_name = slot0.name.clone();
                new_agents.push(slot0);

                for i in 1..pop {
                    let mut sp_rng = Xoshiro256PlusPlus::seed_from_u64(
                        self.rng.gen::<u64>() ^ ((i as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03)),
                    );
                    let mut name = PERMANENT_AGENT_NAMES[i % PERMANENT_AGENT_NAMES.len()].to_string();
                    if name == slot0_name {
                        name = format!("{} Prime", PERMANENT_AGENT_NAMES[(i + 1) % PERMANENT_AGENT_NAMES.len()]);
                    }
                    let mut rl_cfg = RlConfig::default();
                    rl_cfg.lr = AGENT_INIT_LRS[i % AGENT_INIT_LRS.len()];
                    rl_cfg.entropy_coef = AGENT_INIT_ENTROPIES[i % AGENT_INIT_ENTROPIES.len()];
                    new_agents.push(LeagueAgent {
                        id: i,
                        name,
                        color: PERMANENT_AGENT_COLORS[i % PERMANENT_AGENT_COLORS.len()],
                        generation: sp.meta.generation,
                        elo: 1000.0,
                        wins: 0,
                        matches: 0,
                        total_weaves: 0,
                        grimoire: Grimoire::random_free(&mut sp_rng, 3),
                        rl_cfg,
                        policy: SpatialGRUActorCritic::new(&mut sp_rng),
                    });
                }
                self.agents = new_agents;
                self.clones_detected_warning = false;
                self.best_guard_policies = self.agents.iter().map(|a| Some(a.policy.clone())).collect();
                self.best_agent_elos = self.agents.iter().map(|a| a.elo).collect();
                self.hall_of_fame.push(HallOfFameEntry {
                    generation: sp.meta.generation,
                    name: format!("{} (Sparring)", sp.agent.name),
                    elo: sp.meta.elo,
                    grimoire: sp.agent.grimoire.clone(),
                    policy: Some(sp.agent.policy.clone()),
                });
                self.generation = sp.meta.generation;
                self.total_env_steps = sp.meta.total_env_steps;
                self.total_sim_ticks = sp.meta.total_sim_ticks;
                self.sensei_tier = sp.meta.sensei_tier.clamp(1, SENSEI_MAX_TIER);
                self.ppo_updates = sp.meta.ppo_updates;
                self.sensei_pretrained = sp.meta.sensei_pretrained;
                self.active_checkpoint_name = fname;
                self.global_lr = sp.agent.rl_cfg.lr;
                self.global_entropy_coef = sp.agent.rl_cfg.entropy_coef;
                self.drill_tiers = [1; 3];
                self.drill_family_emas = [0.35; 3];
                self.drill_family_games = [0; 3];
                self.persistent_envs.clear();
                Ok(sp.meta)
            }
            CheckpointPayload::FullLeague(mut lp) => {
                for (ag, adam) in lp.agents.iter_mut().zip(lp.adam_states.into_iter()) {
                    ag.policy.unpack_adam_state(adam, reset_optimizer);
                }
                self.agents = lp.agents;
                self.detect_and_clean_clones();
                self.best_guard_policies = self.agents.iter().map(|a| Some(a.policy.clone())).collect();
                self.best_agent_elos = self.agents.iter().map(|a| a.elo).collect();
                self.hall_of_fame = lp.hall_of_fame;
                self.generation = lp.meta.generation;
                self.total_env_steps = lp.meta.total_env_steps;
                self.total_sim_ticks = lp.meta.total_sim_ticks;
                self.sensei_tier = lp.sensei_tier.clamp(1, SENSEI_MAX_TIER);
                self.ppo_updates = lp.meta.ppo_updates;
                self.sensei_pretrained = lp.meta.sensei_pretrained;
                self.elo_history = lp.elo_history;
                self.weave_totals = lp.weave_totals;
                self.rune_usage_totals = [0; Rune::COUNT];
                for (i, &v) in lp.rune_usage_totals.iter().take(Rune::COUNT).enumerate() {
                    self.rune_usage_totals[i] = v;
                }
                self.total_live_spell_len = lp.total_live_spell_len;
                self.total_live_casts = lp.total_live_casts;
                self.bo3_r1_wins = lp.bo3_r1_wins;
                self.bo3_r1_games = lp.bo3_r1_games;
                self.bo3_adapt_wins = lp.bo3_adapt_wins;
                self.bo3_adapt_games = lp.bo3_adapt_games;
                self.train_history = lp.train_history;
                self.train_mode = lp.train_mode;
                self.curriculum_override = lp.curriculum_override;
                self.global_lr = lp.global_lr;
                self.global_entropy_coef = lp.global_entropy_coef;
                self.last_sensei_winrate = lp.last_sensei_winrate;
                self.active_checkpoint_name = fname;
                self.drill_tiers = [1; 3];
                self.drill_family_emas = [0.35; 3];
                self.drill_family_games = [0; 3];
                self.persistent_envs.clear();
                Ok(lp.meta)
            }
        }
    }

    /// Atomically saves single clean `models/autosave_latest.rfv2` (LZ4 compressed, <15ms).
    pub fn autosave_default(&self) -> Result<(), String> {
        let _ = std::fs::create_dir_all("models");
        self.save_full_league_rfv2(
            "autosave_latest",
            "Automatic league checkpoint (4 active agents)",
            "models/autosave_latest.rfv2",
        )?;
        Ok(())
    }

    /// Exports `models/best_champion.rfv2` only when a new Eval Suite record is achieved.
    pub fn save_best_champion(&self, wr30: f32) -> Result<(), String> {
        let _ = std::fs::create_dir_all("models");
        let best_idx = self.top_agent_index();
        self.save_single_model_rfv2(
            best_idx,
            &format!("best_champion ({})", self.agents[best_idx].name),
            &format!("Best Eval Suite champion (SenseiWR_50 {:.1}%)", wr30 * 100.0),
            "models/best_champion.rfv2",
        )?;
        Ok(())
    }

    /// Real Supervised Behavioral Cloning (Imitation Learning) from Sighted Sensei v2:
    /// Collects demonstrations symmetrically from BOTH Left & Right sides across all 5 biomes,
    /// trains via Cross-Entropy (discrete heads) + MSE (aim + value), updates best guard checkpoint!
    pub fn run_sensei_bc_pretrain(
        &mut self,
        target_samples: usize,
        epochs: usize,
    ) -> (f32, f32, f32, f32, f32) {
        let target_samples = target_samples.max(512);
        let max_len = self.curriculum_max_runes();
        // v4.3.0 100% Universal BC Pretraining (T1-T10, all 88/88 runes):
        // ~40% of BC episodes run in Arena-Draft mode + 60% full 88-rune pool (all with rotational CDs).
        let workers = 8usize;
        let per_worker = (target_samples / workers).max(64);
        let seeds: Vec<u64> = (0..workers).map(|_| self.rng.gen()).collect();
        let all_samples: Vec<BcSampleV2> = seeds
            .into_par_iter()
            .enumerate()
            .flat_map(|(wi, seed)| {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA11C_E001);
                let mut out = Vec::with_capacity(per_worker);
                let mut ep_idx = wi;
                let mut obs = SpatialObservation::default();
                let mut pooled = [0.0_f32; crate::rl::SPATIAL_POOL_DIM];
                while out.len() < per_worker {
                    let biome = Biome::ALL[ep_idx % Biome::ALL.len()];
                    let is_drill_ep = (ep_idx % 7) == 0;
                    let mut sim = if is_drill_ep {
                        let d_idx = ep_idx / 7;
                        let cfg = crate::sim::DrillConfig {
                            kind: crate::sim::DrillKind::ALL[d_idx % 3],
                            tier: (1 + ((d_idx / 3) % 3)) as u8,
                            mirror_right: (d_idx % 2) == 1,
                        };
                        let mut s = crate::sim::setup_drill_sim(rng.gen(), biome, cfg);
                        s.max_live_buffer_len = max_len;
                        s
                    } else {
                        let mode = if ep_idx % 4 == 3 {
                            ArenaMode::Ffa4
                        } else {
                            ArenaMode::Duel1v1
                        };
                        let mut s = SimState::new(rng.gen(), mode, biome);
                        s.max_live_buffer_len = max_len;
                        if ep_idx % 5 < 2 {
                            s.enable_arena_draft(&mut rng);
                        }
                        if ep_idx % 2 == 1 {
                            Self::swap_spawn_sides(&mut s);
                        }
                        s
                    };
                    let n_slots = sim.mages.len();
                    let mut inputs = [MageInput::default(); 4];
                    let mut ep_buf: Vec<(BcSampleV2, BcSampleV2, f32)> = Vec::with_capacity(240);

                    for _ in 0..240 {
                        if sim.round_over || out.len() + ep_buf.len() * 2 >= per_worker {
                            break;
                        }
                        let snap0 = RewardSnapshot::from_sim(&sim, 0);
                        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
                        crate::rl::pool_spatial_features(&obs, &mut pooled);
                        let priv0 = compute_critic_privileged_features(&sim, 0);
                        let mask0 = compute_live_action_mask(&sim, 0);
                        let bc_tier = SenseiTier::from_u8((1 + (ep_idx % 10)) as u8);
                        sim.max_live_buffer_len = bc_tier.max_runes().max(max_len);
                        let act0 = if is_drill_ep {
                            crate::sim::drill_bc_teacher_action(&sim, 0)
                                .unwrap_or_else(|| sensei_action_tier(&sim, 0, bc_tier))
                        } else {
                            sensei_action_tier(&sim, 0, bc_tier)
                        };
                        inputs[0] = act0.to_mage_input(sim.mages[0].x, sim.mages[0].y);
                        for s in 1..n_slots {
                            let a = if is_drill_ep {
                                crate::sim::drill_opponent_action(&sim, s)
                                    .unwrap_or_else(|| sensei_action_tier(&sim, s, bc_tier))
                            } else {
                                sensei_action_tier(&sim, s, bc_tier)
                            };
                            inputs[s] = a.to_mage_input(sim.mages[s].x, sim.mages[s].y);
                        }
                        for rep in 0..ACTION_REPEAT {
                            if rep > 0 {
                                for s in 0..n_slots {
                                    inputs[s].rune_action = 0;
                                    inputs[s].jump = false;
                                }
                            }
                            sim.step_with_inputs(&inputs[..n_slots]);
                            if sim.round_over {
                                break;
                            }
                        }
                        let cur0 = RewardSnapshot::from_sim(&sim, 0);
                        let won = sim.winner_team == Some(sim.mages[0].team);
                        let draw = sim.round_over && sim.winner_team.is_none();
                        let r = compute_step_reward(&snap0, &cur0, sim.round_over, won, draw);
                        let orig = BcSampleV2 {
                            spatial_pool: pooled,
                            scalar: obs.scalar,
                            rune_buf_ids: obs.rune_buf_ids,
                            rune_state: obs.rune_state,
                            priv_critic: priv0,
                            h_prev: [0.0; GRU_DIM_V2],
                            mask: mask0,
                            target_action: act0,
                            target_return: 0.0,
                        };
                        let obs_m = crate::rl::mirror_spatial_obs(&obs);
                        let mut pooled_m = [0.0_f32; crate::rl::SPATIAL_POOL_DIM];
                        crate::rl::pool_spatial_features(&obs_m, &mut pooled_m);
                        let mirr = BcSampleV2 {
                            spatial_pool: pooled_m,
                            scalar: obs_m.scalar,
                            rune_buf_ids: obs_m.rune_buf_ids,
                            rune_state: obs_m.rune_state,
                            priv_critic: mirror_priv_critic(priv0),
                            h_prev: [0.0; GRU_DIM_V2],
                            mask: mask0,
                            target_action: crate::rl::mirror_action(act0),
                            target_return: 0.0,
                        };
                        ep_buf.push((orig, mirr, r));
                    }
                    let mut g = 0.0_f32;
                    for (orig, mirr, r) in ep_buf.iter_mut().rev() {
                        g = *r + 0.99 * g;
                        orig.target_return = g;
                        mirr.target_return = g;
                    }
                    for (orig, mirr, _) in ep_buf {
                        out.push(orig);
                        out.push(mirr);
                    }
                    ep_idx += 1;
                }
                out
            })
            .collect();

        let total_collected = all_samples.len();
        self.total_env_steps += total_collected as u64;
        self.total_sim_ticks += (total_collected / 2 * ACTION_REPEAT) as u64;

        let agent_seeds: Vec<u64> = (0..self.agents.len()).map(|_| self.rng.gen()).collect();
        let ep_cnt = epochs.max(1);
        let bc_stats: Vec<(f32, f32)> = self
            .agents
            .par_iter_mut()
            .enumerate()
            .map(|(i, ag)| {
                let mut local_rng = Xoshiro256PlusPlus::seed_from_u64(agent_seeds[i]);
                let lr_i = 1.5e-3 * [0.90_f32, 1.0, 1.12, 0.82][i % 4];
                let res = ag.policy.bc_supervised_update(&all_samples, lr_i, ep_cnt, 128, &mut local_rng);
                ag.policy.reset_adam();
                res
            })
            .collect();
        let (bc_loss, bc_acc) = bc_stats[0];
        self.global_lr = 1.0e-4;
        self.global_entropy_coef = 0.006;
        self.apply_global_hyperparams();

        // Seed Hall of Fame with Agent 0's BC checkpoint & personal best guards for all 4 agents
        self.hall_of_fame.push(HallOfFameEntry {
            generation: self.generation,
            name: format!("{} (BC Seed)", self.agents[0].name),
            elo: 1050.0,
            grimoire: self.agents[0].grimoire.clone(),
            policy: Some(self.agents[0].policy.clone()),
        });
        self.best_guard_policies = self.agents.iter().map(|a| Some(a.policy.clone())).collect();
        self.best_agent_elos = self.agents.iter().map(|a| a.elo).collect();
        self.sensei_pretrained = true;
        self.last_ppo_stats.policy_loss = bc_loss;

        let (wr_tot, wr_l, wr_r) = self.evaluate_vs_sensei_split(8);
        if wr_tot >= self.best_sensei_winrate {
            self.best_sensei_winrate = wr_tot;
        }
        (bc_loss, bc_acc, wr_tot, wr_l, wr_r)
    }

    pub fn run_sensei_warmup(&mut self, episodes: usize, steps_per_ep: usize) {
        let samples = (episodes * steps_per_ep).max(1200);
        self.run_sensei_bc_pretrain(samples, 5);
    }

    pub fn fast_sim_1v1(&mut self, a_id: usize, b_id: usize, biome: Biome) -> (bool, f32, f32, u32, u32) {
        let max_len = self.curriculum_max_runes();
        let mut ser_a = Bo3SeriesState::new(b_id);
        let mut ser_b = Bo3SeriesState::new(a_id);
        let (mut tot_da, mut tot_db, mut tot_wa, mut tot_wb) = (0.0_f32, 0.0_f32, 0u32, 0u32);
        let mut obs = SpatialObservation::default();

        while !ser_a.is_series_over() {
            let seed = self.rng.gen();
            let mut sim = SimState::new(seed, ArenaMode::Duel1v1, biome);
            sim.max_live_buffer_len = max_len;
            let mut inputs = [MageInput::default(); 2];
            for _ in 0..1800 {
                if sim.round_over {
                    break;
                }
                for slot in 0..2 {
                    let (aid, ser) = if slot == 0 {
                        (a_id, &mut ser_a)
                    } else {
                        (b_id, &mut ser_b)
                    };
                    build_spatial_observation_into(
                        &sim,
                        slot,
                        ser.round_boundary_flag,
                        ser.my_wins,
                        ser.opp_wins,
                        &mut obs,
                    );
                    ser.round_boundary_flag = false;
                    let mask = compute_live_action_mask(&sim, slot);
                    let (act, _, _, hn, _) = self.agents[aid].policy.sample_action(
                        &obs,
                        &ser.h_state,
                        &mask,
                        &mut self.rng,
                    );
                    ser.h_state = hn;
                    inputs[slot] = act.to_mage_input(sim.mages[slot].x, sim.mages[slot].y);
                }
                sim.step_with_inputs(&inputs);
            }
            let a_won_round = if let Some(wt) = sim.winner_team {
                wt == sim.mages[0].team
            } else {
                sim.mages[0].hp >= sim.mages[1].hp
            };
            if ser_a.round_num == 1 {
                self.bo3_r1_games += 1;
                if a_won_round {
                    self.bo3_r1_wins += 1;
                }
            } else {
                self.bo3_adapt_games += 1;
                if a_won_round {
                    self.bo3_adapt_wins += 1;
                }
            }
            ser_a.on_round_end(a_won_round);
            ser_b.on_round_end(!a_won_round);
            tot_da += sim.mages[0].damage_dealt;
            tot_db += sim.mages[1].damage_dealt;
            tot_wa += sim.mages[0].weaves;
            tot_wb += sim.mages[1].weaves;
        }
        (ser_a.my_wins >= ser_b.my_wins, tot_da, tot_db, tot_wa, tot_wb)
    }

    #[allow(dead_code)]
    pub(crate) fn adaptive_drill_arenas_for(drill_tiers: [u8; 3], drill_family_emas: [f32; 3]) -> usize {
        Self::adaptive_drill_arenas_for_gen(drill_tiers, drill_family_emas, 0)
    }

    /// v4.7.3 Anti-Lock Adaptive Drill Ratio (tied to saved `generation` for `--resume` parity):
    /// - Never lets a single struggling family lock 3/16 arenas forever when >= 2 families are healthy.
    /// - Caps mature runs (`gen >= 3000`) at <= 2/16 (and 1/16 once >= 2 families are mastered at `gen >= 6000`).
    pub(crate) fn adaptive_drill_arenas_for_gen(
        drill_tiers: [u8; 3],
        drill_family_emas: [f32; 3],
        generation: u32,
    ) -> usize {
        if drill_tiers.iter().all(|&t| t >= 3) && drill_family_emas.iter().all(|&w| w >= 0.75) {
            return 1;
        }
        let n_strong = drill_family_emas.iter().filter(|&&w| w >= 0.65).count();
        if generation >= 4500 {
            return 1;
        }
        if n_strong >= 2 || generation >= 2200 {
            return 2;
        }
        let mean_wr = (drill_family_emas[0] + drill_family_emas[1] + drill_family_emas[2]) / 3.0;
        if mean_wr < 0.70 { 3 } else { 2 }
    }

    #[allow(dead_code)]
    pub(crate) fn pick_opp_pool(
        tmode: TrainMode,
        arena_idx: usize,
        has_hof: bool,
        hof_len: usize,
        sensei_setting: SenseiSetting,
        sensei_tier: u8,
        drills_enabled: bool,
        rng: &mut Xoshiro256PlusPlus,
    ) -> (ArenaMode, OppPool) {
        Self::pick_opp_pool_with_drills(
            tmode,
            arena_idx,
            has_hof,
            hof_len,
            sensei_setting,
            sensei_tier,
            drills_enabled,
            [1; 3],
            [0.35; 3],
            rng,
        )
    }

    pub(crate) fn pick_opp_pool_with_drills(
        tmode: TrainMode,
        arena_idx: usize,
        has_hof: bool,
        hof_len: usize,
        sensei_setting: SenseiSetting,
        sensei_tier: u8,
        drills_enabled: bool,
        drill_tiers: [u8; 3],
        drill_family_emas: [f32; 3],
        rng: &mut Xoshiro256PlusPlus,
    ) -> (ArenaMode, OppPool) {
        Self::pick_opp_pool_with_drills_gen(
            tmode,
            arena_idx,
            has_hof,
            hof_len,
            sensei_setting,
            sensei_tier,
            drills_enabled,
            drill_tiers,
            drill_family_emas,
            0,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pick_opp_pool_with_drills_gen(
        tmode: TrainMode,
        arena_idx: usize,
        has_hof: bool,
        hof_len: usize,
        sensei_setting: SenseiSetting,
        sensei_tier: u8,
        drills_enabled: bool,
        drill_tiers: [u8; 3],
        drill_family_emas: [f32; 3],
        generation: u32,
        rng: &mut Xoshiro256PlusPlus,
    ) -> (ArenaMode, OppPool) {
        let pick_drill = |r: &mut Xoshiro256PlusPlus| -> OppPool {
            // v4.7.3: Floor effective EMA at 0.30 in PFSP so one struggling family cannot monopolize all drill slots
            let capped_emas = [
                drill_family_emas[0].max(0.20),
                drill_family_emas[1].max(0.20),
                drill_family_emas[2].max(0.20),
            ];
            let fam_idx = Self::pfsp_sample_idx(&capped_emas, None, r).min(2);
            let kind = crate::sim::DrillKind::ALL[fam_idx];
            let max_tier = drill_tiers[kind.index()].clamp(1, 3);
            let tier = if max_tier > 1 && r.gen_bool(0.20) {
                r.gen_range(1..max_tier)
            } else {
                max_tier
            };
            OppPool::Drill(kind, tier)
        };
        let pick_sensei = |r: &mut Xoshiro256PlusPlus| -> OppPool {
            match sensei_setting {
                SenseiSetting::Fixed(t) => OppPool::Sensei(t),
                SenseiSetting::Auto => {
                    let cur_u8 = sensei_tier.clamp(1, SENSEI_MAX_TIER);
                    // v4.2.0 Anti-forgetting: guaranteed >= 15% (18%) fast T1-T3 rush replay even at T8-T10!
                    if cur_u8 >= 4 {
                        let roll: f32 = r.gen();
                        if roll < 0.18 {
                            OppPool::Sensei(SenseiTier::from_u8(r.gen_range(1..=3)))
                        } else if roll < 0.48 {
                            let low = cur_u8.saturating_sub(4).max(1);
                            OppPool::Sensei(SenseiTier::from_u8(r.gen_range(low..cur_u8)))
                        } else {
                            OppPool::Sensei(SenseiTier::from_u8(cur_u8))
                        }
                    } else if cur_u8 > 1 && r.gen_bool(0.38) {
                        OppPool::Sensei(SenseiTier::from_u8(r.gen_range(1..cur_u8)))
                    } else {
                        OppPool::Sensei(SenseiTier::from_u8(cur_u8))
                    }
                }
            }
        };
        match tmode {
            TrainMode::All => {
                // v4.7.1 Adaptive Drill Ratio (1/16, 2/16, or 3/16 from 1v1 pool, keeping 4x 2v2, 2x FFA, 3x 3v1):
                let drill_arenas = if drills_enabled {
                    Self::adaptive_drill_arenas_for_gen(drill_tiers, drill_family_emas, generation)
                } else {
                    0
                };
                let a16 = arena_idx % 16;
                if drills_enabled && a16 >= 16 - drill_arenas {
                    return (ArenaMode::Duel1v1, pick_drill(rng));
                }
                let m = match drill_arenas {
                    3 => match a16 {
                        0..=3 => ArenaMode::Duel1v1,
                        4..=7 => ArenaMode::Team2v2,
                        8..=9 => ArenaMode::Ffa4,
                        _ => ArenaMode::Boss3v1,
                    },
                    2 => match a16 {
                        0..=4 => ArenaMode::Duel1v1,
                        5..=8 => ArenaMode::Team2v2,
                        9..=10 => ArenaMode::Ffa4,
                        _ => ArenaMode::Boss3v1,
                    },
                    1 => match a16 {
                        0..=5 => ArenaMode::Duel1v1,
                        6..=9 => ArenaMode::Team2v2,
                        10..=11 => ArenaMode::Ffa4,
                        _ => ArenaMode::Boss3v1,
                    },
                    _ => match a16 {
                        0..=5 => ArenaMode::Duel1v1,
                        6..=9 => ArenaMode::Team2v2,
                        10..=12 => ArenaMode::Ffa4,
                        _ => ArenaMode::Boss3v1,
                    },
                };
                let roll: f32 = rng.gen();
                let o = if m == ArenaMode::Ffa4 {
                    if roll < 0.35 { pick_sensei(rng) } else { OppPool::LiveSelfPlay }
                } else if m == ArenaMode::Boss3v1 {
                    if roll < 0.35 {
                        pick_sensei(rng)
                    } else if roll < 0.60 && has_hof {
                        OppPool::HallOfFame(rng.gen_range(0..hof_len))
                    } else {
                        OppPool::LiveSelfPlay
                    }
                } else if m == ArenaMode::Duel1v1 {
                    if roll < 0.50 {
                        pick_sensei(rng)
                    } else if roll < 0.70 && has_hof {
                        OppPool::HallOfFame(rng.gen_range(0..hof_len))
                    } else {
                        OppPool::LiveSelfPlay
                    }
                } else if roll < 0.40 {
                    pick_sensei(rng)
                } else if roll < 0.65 && has_hof {
                    OppPool::HallOfFame(rng.gen_range(0..hof_len))
                } else {
                    OppPool::LiveSelfPlay
                };
                (m, o)
            }
            TrainMode::Bo3_1v1 => {
                let roll: f32 = rng.gen();
                let o = if roll < 0.25 {
                    pick_sensei(rng)
                } else if roll < 0.55 && has_hof {
                    OppPool::HallOfFame(rng.gen_range(0..hof_len))
                } else {
                    OppPool::LiveSelfPlay
                };
                (ArenaMode::Duel1v1, o)
            }
            TrainMode::Ffa4 => (ArenaMode::Ffa4, OppPool::LiveSelfPlay),
            TrainMode::VsSensei => (ArenaMode::Duel1v1, pick_sensei(rng)),
            TrainMode::Boss3v1 => {
                let roll: f32 = rng.gen();
                let o = if roll < 0.35 {
                    pick_sensei(rng)
                } else if roll < 0.60 && has_hof {
                    OppPool::HallOfFame(rng.gen_range(0..hof_len))
                } else {
                    OppPool::LiveSelfPlay
                };
                (ArenaMode::Boss3v1, o)
            }
            TrainMode::Drills => {
                let kind = crate::sim::DrillKind::ALL[arena_idx % 3];
                let tier = ((arena_idx / 3) % 3 + 1) as u8;
                (ArenaMode::Duel1v1, OppPool::Drill(kind, tier))
            }
        }
    }

    /// AlphaStar PFSP opponent sampler: 15% uniform anti-forgetting tail,
    /// 85% hard-opponent squared loss priority `p(i) ∝ (1 - wr_i)^2`.
    pub fn pfsp_sample_idx(
        wrs: &[f32],
        exclude: Option<usize>,
        rng: &mut Xoshiro256PlusPlus,
    ) -> usize {
        let n = wrs.len();
        if n == 0 {
            return 0;
        }
        let mut eligible_cnt = 0usize;
        for i in 0..n {
            if Some(i) != exclude {
                eligible_cnt += 1;
            }
        }
        if eligible_cnt == 0 {
            return 0;
        }
        // 15% uniform anti-forgetting tail across all eligible opponents
        if rng.gen_bool(0.15) {
            let pick = rng.gen_range(0..eligible_cnt);
            let mut seen = 0usize;
            for i in 0..n {
                if Some(i) != exclude {
                    if seen == pick {
                        return i;
                    }
                    seen += 1;
                }
            }
        }
        let mut total_w = 0.0_f32;
        for (i, &wr) in wrs.iter().enumerate() {
            if Some(i) != exclude {
                let d = 1.0 - wr.clamp(0.05, 0.95);
                total_w += d * d;
            }
        }
        if total_w <= 1e-8 {
            return (0..n).find(|&i| Some(i) != exclude).unwrap_or(0);
        }
        let mut r = rng.gen::<f32>() * total_w;
        let mut last = 0usize;
        for (i, &wr) in wrs.iter().enumerate() {
            if Some(i) != exclude {
                last = i;
                let d = 1.0 - wr.clamp(0.05, 0.95);
                r -= d * d;
                if r <= 0.0 {
                    return i;
                }
            }
        }
        last
    }

    fn pfsp_pick_fighter_ids(
        pop: usize,
        pfsp_agents: &[Vec<f32>],
        rng: &mut Xoshiro256PlusPlus,
    ) -> [usize; 4] {
        let a0 = rng.gen_range(0..pop);
        let a1 = if a0 < pfsp_agents.len() && pfsp_agents[a0].len() == pop {
            Self::pfsp_sample_idx(&pfsp_agents[a0], Some(a0), rng)
        } else {
            (a0 + 1) % pop
        };
        let mut rest: Vec<usize> = (0..pop).filter(|&i| i != a0 && i != a1).collect();
        for i in (1..rest.len()).rev() {
            let j = rng.gen_range(0..=i);
            rest.swap(i, j);
        }
        let a2 = rest.first().copied().unwrap_or(a0);
        let a3 = rest.get(1).copied().unwrap_or(a1);
        [a0, a1, a2, a3]
    }

    pub fn pfsp_record_result(
        &mut self,
        a_id: usize,
        opp_agent: Option<usize>,
        opp_hof: Option<usize>,
        a_won: bool,
    ) {
        const ALPHA: f32 = 0.15;
        let s = if a_won { 1.0_f32 } else { 0.0_f32 };
        if let Some(b_id) = opp_agent {
            if a_id < self.pfsp_wr_agents.len() && b_id < self.pfsp_wr_agents[a_id].len() {
                self.pfsp_wr_agents[a_id][b_id] = (1.0 - ALPHA) * self.pfsp_wr_agents[a_id][b_id] + ALPHA * s;
            }
            if b_id < self.pfsp_wr_agents.len() && a_id < self.pfsp_wr_agents[b_id].len() {
                self.pfsp_wr_agents[b_id][a_id] = (1.0 - ALPHA) * self.pfsp_wr_agents[b_id][a_id] + ALPHA * (1.0 - s);
            }
        } else if let Some(hi) = opp_hof {
            if a_id < self.pfsp_wr_hof.len() && hi < self.pfsp_wr_hof[a_id].len() {
                self.pfsp_wr_hof[a_id][hi] = (1.0 - ALPHA) * self.pfsp_wr_hof[a_id][hi] + ALPHA * s;
            }
        }
    }

    #[allow(dead_code)]
    fn shuffle_fighter_ids(pop: usize, rng: &mut Xoshiro256PlusPlus) -> [usize; 4] {
        let mut perm: Vec<usize> = (0..pop).collect();
        for i in (1..perm.len()).rev() {
            let j = rng.gen_range(0..=i);
            perm.swap(i, j);
        }
        let mut ids = [0usize; 4];
        for k in 0..4 {
            ids[k] = perm[k % perm.len()];
        }
        ids
    }

    pub fn run_parallel_training_round(&mut self, num_arenas: usize, steps_per_arena: usize) {
        let pop = self.agents.len();
        let max_len = self.curriculum_max_runes();
        let tmode = self.train_mode;
        let drills_enabled = self.drills_enabled;
        let drill_tiers = self.drill_tiers;
        let drill_family_emas = self.drill_family_emas;
        let cur_gen = self.generation;
        let sensei_setting = self.sensei_setting;
        let sensei_tier = self.sensei_tier;

        let hof_policies: Vec<(f32, &SpatialGRUActorCritic)> = self
            .hall_of_fame
            .iter()
            .filter_map(|e| e.policy.as_ref().map(|p| (e.elo, p)))
            .collect();
        let has_hof = !hof_policies.is_empty();
        if self.pfsp_wr_agents.len() != pop {
            self.pfsp_wr_agents = vec![vec![0.5_f32; pop]; pop];
        }
        if self.pfsp_wr_hof.len() != pop {
            self.pfsp_wr_hof = vec![vec![0.5_f32; hof_policies.len()]; pop];
        } else {
            for row in &mut self.pfsp_wr_hof {
                row.resize(hof_policies.len(), 0.5_f32);
            }
        }
        let pfsp_agents_snap = self.pfsp_wr_agents.clone();
        let pfsp_hof_snap = self.pfsp_wr_hof.clone();

        // Initialize persistent training arenas once per session/mode; across updates they continue seamlessly!
        if self.persistent_envs.len() != num_arenas || self.persistent_train_mode != tmode {
            self.persistent_envs.clear();
            self.persistent_envs.reserve(num_arenas);
            const ALL_TIMES: [TimeOfDay; 3] = [TimeOfDay::Day, TimeOfDay::Dusk, TimeOfDay::Night];
            const ALL_WEATHERS: [Weather; 4] = [Weather::Clear, Weather::Rain, Weather::Windstorm, Weather::Ashfall];
            for a in 0..num_arenas {
                let seed: u64 = self.rng.gen();
                let mut local_rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x9E37_79B9);
                let ids = Self::pfsp_pick_fighter_ids(pop, &pfsp_agents_snap, &mut local_rng);
                let biome = Biome::ALL[a % Biome::ALL.len()];
                let drills_enabled = self.drills_enabled;
                let (mode, mut opp) = Self::pick_opp_pool_with_drills_gen(
                    tmode,
                    a,
                    has_hof,
                    hof_policies.len(),
                    sensei_setting,
                    sensei_tier,
                    drills_enabled,
                    drill_tiers,
                    drill_family_emas,
                    self.generation,
                    &mut local_rng,
                );
                if matches!(opp, OppPool::HallOfFame(_)) && has_hof {
                    let hi = Self::pfsp_sample_idx(&pfsp_hof_snap[ids[0]], None, &mut local_rng);
                    opp = OppPool::HallOfFame(hi);
                }
                let sim = if let OppPool::Drill(kind, tier) = opp {
                    let cfg = crate::sim::DrillConfig {
                        kind,
                        tier,
                        mirror_right: local_rng.gen_bool(0.5),
                    };
                    let mut ds = crate::sim::setup_drill_sim(seed, biome, cfg);
                    ds.time_of_day = ALL_TIMES[a % ALL_TIMES.len()];
                    ds.weather = ALL_WEATHERS[(a / 2) % ALL_WEATHERS.len()];
                    ds.max_live_buffer_len = max_len;
                    ds
                } else {
                    let mut ns = SimState::new(seed, mode, biome);
                    ns.time_of_day = ALL_TIMES[a % ALL_TIMES.len()];
                    ns.weather = ALL_WEATHERS[(a / 2) % ALL_WEATHERS.len()];
                    ns.max_live_buffer_len = max_len;
                    if local_rng.gen_bool(0.45) {
                        ns.enable_arena_draft(&mut local_rng);
                    }
                    if local_rng.gen_bool(0.5) {
                        Self::swap_spawn_sides(&mut ns);
                    }
                    ns
                };
                self.persistent_envs.push(PersistentTrainEnv {
                    sim,
                    mode,
                    opp,
                    ids,
                    h: [[0.0_f32; GRU_DIM_V2]; 4],
                    h_critic: [[0.0_f32; CRITIC_DIM_V2]; 4],
                    round_rune_counts: [[0; crate::rl::spatial::RUNE_VOCAB_SIZE]; 4],
                    round_clear_counts: [0; 4],
                    rng: local_rng,
                    round_ticks: 0,
                });
            }
            self.persistent_train_mode = tmode;
        } else {
            for env in &mut self.persistent_envs {
                env.sim.max_live_buffer_len = max_len;
                if let OppPool::HallOfFame(hi) = env.opp {
                    if !has_hof {
                        env.opp = OppPool::LiveSelfPlay;
                    } else if hi >= hof_policies.len() {
                        env.opp = OppPool::HallOfFame(hi % hof_policies.len());
                    }
                }
            }
        }

        let policies: Vec<&SpatialGRUActorCritic> = self.agents.iter().map(|a| &a.policy).collect();
        let agent_gammas: Vec<f32> = self.agents.iter().map(|a| a.rl_cfg.gamma).collect();
        let agent_lambdas: Vec<f32> = self.agents.iter().map(|a| a.rl_cfg.gae_lambda).collect();

        let decision_steps = (steps_per_arena / ACTION_REPEAT).max(16);
        let n_envs = self.persistent_envs.len();

        let is_ext_opp_fn = |mode: ArenaMode, opp: OppPool, slot: usize| -> bool {
            match mode {
                ArenaMode::Duel1v1 => slot == 1 && !matches!(opp, OppPool::LiveSelfPlay),
                ArenaMode::Team2v2 => slot >= 2 && !matches!(opp, OppPool::LiveSelfPlay),
                ArenaMode::Ffa4 => slot == 3 && matches!(opp, OppPool::Sensei(_)),
                ArenaMode::Boss3v1 => slot >= 1 && !matches!(opp, OppPool::LiveSelfPlay),
                _ => false,
            }
        };

        let mut scratch = std::mem::take(&mut self.rollout_scratch);
        if scratch.arena_states.len() != n_envs {
            scratch.arena_states = (0..n_envs)
                .map(|_| ArenaRolloutScratch::with_capacity(decision_steps))
                .collect();
        } else {
            for st in &mut scratch.arena_states {
                st.reset();
            }
        }
        scratch.pol_rngs.resize_with(pop, || Xoshiro256PlusPlus::seed_from_u64(0));
        for r in &mut scratch.pol_rngs {
            *r = Xoshiro256PlusPlus::seed_from_u64(self.rng.gen());
        }
        if scratch.by_pol.len() != pop {
            scratch.by_pol = vec![Vec::with_capacity(n_envs * 2); pop];
        }
        if scratch.pol_scratches.len() != pop {
            scratch.pol_scratches = (0..pop)
                .map(|_| PolGatherScratch {
                    priv_v: Vec::with_capacity(n_envs * 2),
                    ha_v: Vec::with_capacity(n_envs * 2),
                    hc_v: Vec::with_capacity(n_envs * 2),
                    mask_v: Vec::with_capacity(n_envs * 2),
                    guided_v: Vec::with_capacity(n_envs * 2),
                    steps: Vec::with_capacity(n_envs * 2),
                })
                .collect();
        }
        if scratch.per_agent.len() != pop {
            scratch.per_agent = vec![Vec::with_capacity(decision_steps * n_envs * 2); pop];
        } else {
            for batch in &mut scratch.per_agent {
                batch.clear();
            }
        }
        if scratch.per_agent_mirror.len() != pop {
            scratch.per_agent_mirror = vec![Vec::with_capacity(decision_steps * n_envs); pop];
        } else {
            for batch in &mut scratch.per_agent_mirror {
                batch.clear();
            }
        }
        let mut batch_fwd_sum_ms = 0.0_f64;

        let t_rollout_wall = std::time::Instant::now();
        for step_i in 0..decision_steps {
            // Phase 1: Parallel Observation + Mask + External Opponent evaluation across 16 arenas
            self.persistent_envs
                .par_iter_mut()
                .zip(scratch.arena_states.par_iter_mut())
                .enumerate()
                .for_each(|(arena_idx, (env, st))| {
                    let n_slots = env.sim.mages.len().min(4);
                    for slot in 0..4 {
                        st.was_alive[slot] = false;
                        st.is_live_pol[slot] = false;
                        st.inputs[slot] = MageInput::default();
                        st.sampled[slot] = None;
                    }
                    let mut cached_global = [0.0_f32; GLOBAL_FLAT];
                    let mut global_ready = false;
                    for slot in 0..n_slots {
                        if !env.sim.mages[slot].alive {
                            continue;
                        }
                        st.was_alive[slot] = true;
                        st.snaps[slot] = RewardSnapshot::from_sim(&env.sim, slot);
                        st.h_prev[slot] = env.h[slot];
                        st.h_prev_critic[slot] = env.h_critic[slot];
                        if is_ext_opp_fn(env.mode, env.opp, slot) {
                            match env.opp {
                                OppPool::Sensei(tier) => {
                                    let tf = std::time::Instant::now();
                                    let act = sensei_action_tier(&env.sim, slot, tier);
                                    st.inputs[slot] = act.to_mage_input(
                                        env.sim.mages[slot].x,
                                        env.sim.mages[slot].y,
                                    );
                                    st.fwd_ms += tf.elapsed().as_secs_f64() * 1000.0;
                                }
                                OppPool::HallOfFame(hi) => {
                                    let to = std::time::Instant::now();
                                    if !global_ready {
                                        fill_arena_global_grid(&env.sim, &mut cached_global);
                                        global_ready = true;
                                    }
                                    build_spatial_observation_cached(&env.sim, slot, false, 0, 0, &cached_global, &mut st.obs[slot]);
                                    let m = compute_live_action_mask(&env.sim, slot);
                                    st.obs_ms += to.elapsed().as_secs_f64() * 1000.0;
                                    let tf = std::time::Instant::now();
                                    let (act, _, _, h_new, _) = hof_policies[hi].1.sample_action(
                                        &st.obs[slot],
                                        &st.h_prev[slot],
                                        &m,
                                        &mut env.rng,
                                    );
                                    st.fwd_ms += tf.elapsed().as_secs_f64() * 1000.0;
                                    env.h[slot] = h_new;
                                    st.inputs[slot] = act.to_mage_input(
                                        env.sim.mages[slot].x,
                                        env.sim.mages[slot].y,
                                    );
                                }
                                OppPool::Drill(kind, tier) => {
                                    let tf = std::time::Instant::now();
                                    let opp_tier = match (kind, tier) {
                                        (crate::sim::DrillKind::Movement, _) => SenseiTier::T2Apprentice,
                                        (crate::sim::DrillKind::Sustain, 2) => SenseiTier::T4Battlemage,
                                        (crate::sim::DrillKind::Sustain, 3) => SenseiTier::from_u8(8),
                                        (crate::sim::DrillKind::AbyssRescue, 2) => SenseiTier::T5Elementalist,
                                        (crate::sim::DrillKind::AbyssRescue, 3) => SenseiTier::from_u8(8),
                                        _ => SenseiTier::T3Adept,
                                    };
                                    let act = crate::sim::drill_opponent_action(&env.sim, slot)
                                        .unwrap_or_else(|| sensei_action_tier(&env.sim, slot, opp_tier));
                                    st.inputs[slot] = act.to_mage_input(
                                        env.sim.mages[slot].x,
                                        env.sim.mages[slot].y,
                                    );
                                    st.fwd_ms += tf.elapsed().as_secs_f64() * 1000.0;
                                }
                                OppPool::LiveSelfPlay => {}
                            }
                            continue;
                        }
                        let to = std::time::Instant::now();
                        if !global_ready {
                            fill_arena_global_grid(&env.sim, &mut cached_global);
                            global_ready = true;
                        }
                        build_spatial_observation_cached(&env.sim, slot, false, 0, 0, &cached_global, &mut st.obs[slot]);
                        st.privs[slot] = compute_critic_privileged_features(&env.sim, slot);
                        st.masks[slot] = compute_live_action_mask(&env.sim, slot);
                        st.guided[slot] = compute_guided_exploration_hint(env, slot, &st.masks[slot], cur_gen);
                        st.obs_ms += to.elapsed().as_secs_f64() * 1000.0;
                        let allow_mirror_env = env.sim.drill.is_none()
                            || matches!(env.sim.drill.as_ref().map(|d| d.cfg.kind), Some(crate::sim::DrillKind::Movement));
                        if allow_mirror_env
                            && (arena_idx % 2) == ((cur_gen as usize) % 2)
                            && env.round_ticks == 0
                        {
                            st.mirror_on[slot] = true;
                        }
                        st.is_live_pol[slot] = true;
                    }
                });

            // Phase 2: Gather live observations per Policy ID & run batched faer GEMM in parallel across all 4 policies
            for list in &mut scratch.by_pol {
                list.clear();
            }
            for ai in 0..n_envs {
                let st = &scratch.arena_states[ai];
                let env = &self.persistent_envs[ai];
                let n_slots = env.sim.mages.len().min(4);
                for slot in 0..n_slots {
                    if st.is_live_pol[slot] {
                        scratch.by_pol[env.ids[slot]].push((ai, slot));
                    }
                }
            }

            let env_ref = &self.persistent_envs;
            let state_ref = &scratch.arena_states;
            let pol_outputs: Vec<(usize, f64)> = policies
                .par_iter()
                .zip(scratch.pol_rngs.par_iter_mut())
                .zip(scratch.by_pol.par_iter())
                .zip(scratch.pol_scratches.par_iter_mut())
                .enumerate()
                .map(|(pid, (((pol, rng), jobs), gs))| {
                    if jobs.is_empty() {
                        gs.steps.clear();
                        return (pid, 0.0);
                    }
                    let tf = std::time::Instant::now();
                    let m = jobs.len();
                    gs.priv_v.clear();
                    gs.ha_v.clear();
                    gs.hc_v.clear();
                    gs.mask_v.clear();
                    gs.guided_v.clear();
                    for &(ai, slot) in jobs {
                        let st = &state_ref[ai];
                        gs.priv_v.push(st.privs[slot]);
                        gs.ha_v.push(st.h_prev[slot]);
                        gs.hc_v.push(st.h_prev_critic[slot]);
                        gs.mask_v.push(st.masks[slot]);
                        gs.guided_v.push(st.guided[slot]);
                    }
                    if m <= 64 {
                        let (a0, s0) = jobs[0];
                        let mut obs_arr = [&state_ref[a0].obs[s0]; 64];
                        let mut buf_arr = [env_ref[a0].sim.mages[s0].rune_buf.runes.as_slice(); 64];
                        for (i, &(ai, slot)) in jobs.iter().enumerate() {
                            obs_arr[i] = &state_ref[ai].obs[slot];
                            buf_arr[i] = env_ref[ai].sim.mages[slot].rune_buf.runes.as_slice();
                        }
                        pol.sample_actions_batch_priv_guided(
                            &obs_arr[..m],
                            &gs.priv_v,
                            &gs.ha_v,
                            &gs.hc_v,
                            &gs.mask_v,
                            &buf_arr[..m],
                            &gs.guided_v,
                            rng,
                            &mut gs.steps,
                        );
                    } else {
                        let mut obs_refs = Vec::with_capacity(m);
                        let mut buf_v = Vec::with_capacity(m);
                        for &(ai, slot) in jobs {
                            obs_refs.push(&state_ref[ai].obs[slot]);
                            buf_v.push(env_ref[ai].sim.mages[slot].rune_buf.runes.as_slice());
                        }
                        pol.sample_actions_batch_priv_guided(
                            &obs_refs,
                            &gs.priv_v,
                            &gs.ha_v,
                            &gs.hc_v,
                            &gs.mask_v,
                            &buf_v,
                            &gs.guided_v,
                            rng,
                            &mut gs.steps,
                        );
                    }
                    (pid, tf.elapsed().as_secs_f64() * 1000.0)
                })
                .collect();

            for (pid, ms) in pol_outputs {
                batch_fwd_sum_ms += ms;
                for ((ai, slot), step) in scratch.by_pol[pid]
                    .iter()
                    .copied()
                    .zip(scratch.pol_scratches[pid].steps.drain(..))
                {
                    let env = &mut self.persistent_envs[ai];
                    let st = &mut scratch.arena_states[ai];
                    env.h[slot] = step.h_actor;
                    env.h_critic[slot] = step.h_critic;
                    st.inputs[slot] = step
                        .action
                        .to_mage_input(env.sim.mages[slot].x, env.sim.mages[slot].y);
                    st.sampled[slot] = Some(step);
                }
            }

            // Phase 3: Parallel Physics Step + Rewards + Truncation Bootstrapping across 16 arenas
            let is_last_step = step_i + 1 == decision_steps;
            self.persistent_envs
                .par_iter_mut()
                .zip(scratch.arena_states.par_iter_mut())
                .enumerate()
                .for_each(|(arena_idx, (env, st))| {
                    let n_slots = env.sim.mages.len().min(4);
                    let ts = std::time::Instant::now();
                    for rep in 0..ACTION_REPEAT {
                        if rep > 0 {
                            for slot in 0..n_slots {
                                st.inputs[slot].rune_action = 0;
                                st.inputs[slot].jump = false;
                            }
                        }
                        env.sim.step_with_inputs(&st.inputs[..n_slots]);
                        st.env_steps += 1;
                        st.agent_steps += n_slots as u64;
                        env.round_ticks += 1;
                        if env.sim.round_over {
                            break;
                        }
                    }
                    st.sim_ms += ts.elapsed().as_secs_f64() * 1000.0;

                    let round_ended = env.sim.round_over;
                    let mut boot_global = [0.0_f32; GLOBAL_FLAT];
                    let mut boot_global_ready = false;
                    for slot in 0..n_slots {
                        if !st.was_alive[slot] || is_ext_opp_fn(env.mode, env.opp, slot) {
                            continue;
                        }
                        let Some(step) = st.sampled[slot].take() else {
                            continue;
                        };
                        let cur = RewardSnapshot::from_sim(&env.sim, slot);
                        let won = env.sim.winner_team == Some(env.sim.mages[slot].team);
                        let draw = round_ended && env.sim.winner_team.is_none();
                        let mut reward = compute_step_reward(&st.snaps[slot], &cur, round_ended, won, draw);
                        if st.snaps[slot].alive && cur.alive {
                            let d_healed_extra = (cur.healed_hp_total - st.snaps[slot].healed_hp_total).max(0.0);
                            reward += d_healed_extra * 0.001;
                            let d_shield_extra = (cur.shield_absorbed_enemy - st.snaps[slot].shield_absorbed_enemy).max(0.0);
                            if d_shield_extra > 0.0 {
                                reward += (d_shield_extra * 0.020).min(0.35);
                            }
                            if st.snaps[slot].over_abyss
                                && !cur.over_abyss
                                && cur.last_warp_time > st.snaps[slot].last_warp_time + 0.01
                                && (st.snaps[slot].recent_enemy_hit_3s || st.snaps[slot].in_abyss_drill)
                            {
                                reward += 0.15;
                            }
                        }
                        if cur.total_pops > st.snaps[slot].total_pops {
                            st.pops += (cur.total_pops - st.snaps[slot].total_pops) as u64;
                        }
                        let cast_succeeded = cur.total_casts > st.snaps[slot].total_casts;
                        reward += crate::rl::obs::apply_cast_rune_novelty(
                            &mut env.round_rune_counts[slot],
                            cast_succeeded,
                            &st.obs[slot].rune_buf_ids,
                        );
                        let terminated = round_ended || !cur.alive;
                        let truncated = is_last_step && !terminated;
                        let bootstrap_value = if truncated {
                            let to = std::time::Instant::now();
                            let mut boot_obs = SpatialObservation::default();
                            if !boot_global_ready {
                                fill_arena_global_grid(&env.sim, &mut boot_global);
                                boot_global_ready = true;
                            }
                            build_spatial_observation_cached(&env.sim, slot, false, 0, 0, &boot_global, &mut boot_obs);
                            let boot_priv = compute_critic_privileged_features(&env.sim, slot);
                            st.obs_ms += to.elapsed().as_secs_f64() * 1000.0;
                            let tf = std::time::Instant::now();
                            let bv = policies[env.ids[slot]].critic_value_priv(
                                &boot_obs,
                                &boot_priv,
                                &env.h_critic[slot],
                            );
                            st.fwd_ms += tf.elapsed().as_secs_f64() * 1000.0;
                            bv
                        } else {
                            0.0
                        };
                        let step_dmg_signal = (((cur.damage_dealt - st.snaps[slot].damage_dealt)
                            - (cur.damage_taken - st.snaps[slot].damage_taken))
                            / 50.0)
                            .clamp(-1.5, 1.5);
                        st.slot_aids[slot].push(env.ids[slot]);
                        st.slot_trajs[slot].push(TransitionV2 {
                            spatial_pool: step.spatial_pool,
                            scalar: st.obs[slot].scalar,
                            rune_buf_ids: st.obs[slot].rune_buf_ids,
                            rune_state: st.obs[slot].rune_state,
                            priv_critic: st.privs[slot],
                            h_prev: st.h_prev[slot],
                            h_prev_critic: st.h_prev_critic[slot],
                            mask: st.masks[slot],
                            action: step.action,
                            log_prob: step.log_prob,
                            value: step.value,
                            reward,
                            done: terminated,
                            terminated,
                            truncated,
                            bootstrap_value,
                            aim_active: step.aim_active,
                            aim_mode: step.aim_mode,
                            aim_ang_bin: step.aim_ang_bin,
                            aim_dist_bin: step.aim_dist_bin,
                            advantage: 0.0,
                            ret: 0.0,
                            precomputed_gae: false,
                            step_dmg_signal,
                        });
                        if st.mirror_on[slot] {
                            let orig_idx = st.slot_trajs[slot].len() - 1;
                            let obs_m = crate::rl::mirror_spatial_obs(&st.obs[slot]);
                            let mut sp_m = [0.0_f32; crate::rl::SPATIAL_POOL_DIM];
                            crate::rl::pool_spatial_features(&obs_m, &mut sp_m);
                            let act_m = crate::rl::mirror_action(step.action);
                            let ang_m = crate::rl::mirror_discrete_polar_bin(step.aim_mode, step.aim_ang_bin);
                            st.slot_mirror_trajs[slot].push((
                                orig_idx,
                                env.ids[slot],
                                TransitionV2 {
                                    spatial_pool: sp_m,
                                    scalar: obs_m.scalar,
                                    rune_buf_ids: obs_m.rune_buf_ids,
                                    rune_state: obs_m.rune_state,
                                    priv_critic: mirror_priv_critic(st.privs[slot]),
                                    h_prev: [0.0_f32; GRU_DIM_V2],
                                    h_prev_critic: [0.0_f32; CRITIC_DIM_V2],
                                    mask: st.masks[slot],
                                    action: act_m,
                                    log_prob: step.log_prob,
                                    value: step.value,
                                    reward,
                                    done: terminated,
                                    terminated,
                                    truncated,
                                    bootstrap_value,
                                    aim_active: step.aim_active,
                                    aim_mode: step.aim_mode,
                                    aim_ang_bin: ang_m,
                                    aim_dist_bin: step.aim_dist_bin,
                                    advantage: 0.0,
                                    ret: 0.0,
                                    precomputed_gae: true,
                                    step_dmg_signal,
                                },
                            ));
                            if terminated || truncated {
                                st.mirror_on[slot] = false;
                            }
                        }
                    }

                    if round_ended {
                        for k in 0..6 {
                            st.weave_counts[k] += env.sim.weave_counts[k];
                        }
                        for k in 0..Rune::COUNT {
                            st.rune_usage[k] += env.sim.rune_usage_counts[k];
                        }
                        st.spell_len_sum += env.sim.total_live_spell_len;
                        st.spell_casts += env.sim.total_live_casts;
                        for s in 0..n_slots {
                            st.mage_weaves[s] += env.sim.mages[s].weaves;
                        }

                        if n_slots >= 2 {
                            let hp0 = env.sim.mages[0].hp;
                            let hp1 = env.sim.mages[1].hp;
                            let dmg0 = env.sim.mages[0].damage_dealt;
                            let dmg1 = env.sim.mages[1].damage_dealt;
                            let team0_won = if let Some(wt) = env.sim.winner_team {
                                wt == env.sim.mages[0].team
                            } else if matches!(env.opp, OppPool::Drill(_, _)) {
                                // Exp 12: Drill timeout is an objective failure (prevents 425-vs-1 HP dummy fake promotions)
                                false
                            } else {
                                (hp0 - hp1) + (dmg0 - dmg1) * 0.5 > 0.0
                            };
                            let is_3v1 = env.mode == ArenaMode::Boss3v1;
                            // Handicap for Solo (team 0) in 3v1 so numerical disadvantage does not skew league Elo
                            let handicap = if is_3v1 { -180.0_f32 } else { 0.0_f32 };
                            let k_fac = if is_3v1 { 10.0_f32 } else { 20.0_f32 };
                            match env.opp {
                                OppPool::Sensei(tier) => {
                                    if !is_3v1 {
                                        st.sensei_games += 1;
                                        if team0_won {
                                            st.sensei_wins += 1;
                                        }
                                    }
                                    st.elo_events.push((env.ids[0], None, None, tier.ref_elo(), team0_won, handicap, k_fac));
                                }
                                OppPool::HallOfFame(hi) => {
                                    st.elo_events.push((env.ids[0], None, Some(hi), hof_policies[hi].0, team0_won, handicap, k_fac));
                                }
                                OppPool::LiveSelfPlay => {
                                    st.elo_events.push((env.ids[0], Some(env.ids[1]), None, 0.0, team0_won, handicap, k_fac));
                                }
                                OppPool::Drill(kind, tier) => {
                                    st.drill_rounds_by_kind[kind.index()] += 1;
                                    st.drill_events.push((kind.index(), tier, team0_won));
                                }
                            }
                        }

                        let mode_idx = match env.mode {
                            ArenaMode::Duel1v1 => 0,
                            ArenaMode::Team2v2 => 1,
                            ArenaMode::Ffa4 => 2,
                            ArenaMode::Boss3v1 => 3,
                            _ => 2,
                        };
                        st.rounds_by_mode[mode_idx] += 1;
                        st.rounds_by_biome[env.sim.biome.index()] += 1;
                        st.total_rounds += 1;
                        if env.sim.draft_mode {
                            st.draft_rounds += 1;
                        }

                        let next_seed: u64 = env.rng.gen();
                        let cur_b = env.sim.biome.index();
                        let next_b = (cur_b + 1 + env.rng.gen_range(0..(Biome::ALL.len() - 1))) % Biome::ALL.len();
                        let next_biome = Biome::ALL[next_b];
                        let next_ids = Self::pfsp_pick_fighter_ids(pop, &pfsp_agents_snap, &mut env.rng);
                        let (next_mode, mut next_opp) = Self::pick_opp_pool_with_drills_gen(
                            tmode,
                            arena_idx,
                            has_hof,
                            hof_policies.len(),
                            sensei_setting,
                            sensei_tier,
                            drills_enabled,
                            drill_tiers,
                            drill_family_emas,
                            cur_gen,
                            &mut env.rng,
                        );
                        if matches!(next_opp, OppPool::HallOfFame(_)) && has_hof {
                            let hi = Self::pfsp_sample_idx(&pfsp_hof_snap[next_ids[0]], None, &mut env.rng);
                            next_opp = OppPool::HallOfFame(hi);
                        }
                        env.mode = next_mode;
                        env.opp = next_opp;
                        env.ids = next_ids;
                        const ALL_TIMES: [TimeOfDay; 3] = [TimeOfDay::Day, TimeOfDay::Dusk, TimeOfDay::Night];
                        const ALL_WEATHERS: [Weather; 4] = [Weather::Clear, Weather::Rain, Weather::Windstorm, Weather::Ashfall];
                        if let OppPool::Drill(kind, tier) = env.opp {
                            let cfg = crate::sim::DrillConfig {
                                kind,
                                tier,
                                mirror_right: env.rng.gen_bool(0.5),
                            };
                            env.sim = crate::sim::setup_drill_sim(next_seed, next_biome, cfg);
                            env.sim.time_of_day = ALL_TIMES[env.rng.gen_range(0..ALL_TIMES.len())];
                            env.sim.weather = ALL_WEATHERS[env.rng.gen_range(0..ALL_WEATHERS.len())];
                            env.sim.max_live_buffer_len = max_len;
                        } else {
                            env.sim = SimState::new(next_seed, env.mode, next_biome);
                            env.sim.time_of_day = ALL_TIMES[env.rng.gen_range(0..ALL_TIMES.len())];
                            env.sim.weather = ALL_WEATHERS[env.rng.gen_range(0..ALL_WEATHERS.len())];
                            env.sim.max_live_buffer_len = max_len;
                            if env.rng.gen_bool(0.45) {
                                env.sim.enable_arena_draft(&mut env.rng);
                            }
                            if env.rng.gen_bool(0.5) {
                                Self::swap_spawn_sides(&mut env.sim);
                            }
                        }
                        env.h = [[0.0_f32; GRU_DIM_V2]; 4];
                        env.h_critic = [[0.0_f32; CRITIC_DIM_V2]; 4];
                        env.round_rune_counts = [[0; crate::rl::spatial::RUNE_VOCAB_SIZE]; 4];
                        env.round_clear_counts = [0; 4];
                        env.round_ticks = 0;
                    }
                });
        }

        // Exact GAE in-place separately per `(env, slot)` BEFORE merging across arenas or agents!
        scratch.arena_states.par_iter_mut().for_each(|st| {
            for slot in 0..4 {
                let traj = &mut st.slot_trajs[slot];
                let aids = &st.slot_aids[slot];
                if traj.is_empty() {
                    continue;
                }
                let mut seg_start = 0usize;
                while seg_start < traj.len() {
                    let aid = aids[seg_start];
                    let mut seg_end = seg_start + 1;
                    while seg_end < traj.len()
                        && aids[seg_end] == aid
                        && !traj[seg_end - 1].terminated
                        && !traj[seg_end - 1].truncated
                    {
                        seg_end += 1;
                    }
                    compute_gae_segment(
                        &mut traj[seg_start..seg_end],
                        agent_gammas[aid],
                        agent_lambdas[aid],
                    );
                    seg_start = seg_end;
                }
                let mtraj = &mut st.slot_mirror_trajs[slot];
                if !mtraj.is_empty() {
                    for (orig_idx, _maid, tr_m) in mtraj.iter_mut() {
                        tr_m.advantage = traj[*orig_idx].advantage;
                        tr_m.ret = traj[*orig_idx].ret;
                        tr_m.precomputed_gae = true;
                    }
                    if let Some((_, _, last_m)) = mtraj.last_mut() {
                        if !last_m.done {
                            last_m.truncated = true;
                        }
                    }
                }
            }
        });

        let rollout_wall_ms = t_rollout_wall.elapsed().as_secs_f64() * 1000.0;
        let mut reward_sum = 0.0_f32;
        let mut reward_cnt = 0usize;
        let mut sensei_games = 0usize;
        let mut sensei_wins = 0usize;
        let (mut sum_sim_ms, mut sum_obs_ms, mut sum_fwd_ms) = (0.0_f64, 0.0_f64, batch_fwd_sum_ms);
        let (mut round_arena_steps, mut round_agent_steps) = (0u64, 0u64);

        for (arena_idx, st) in scratch.arena_states.iter_mut().enumerate() {
            let env_ids = self.persistent_envs[arena_idx].ids;
            self.total_env_steps += st.env_steps;
            self.total_sim_ticks += st.env_steps;
            round_arena_steps += st.env_steps;
            round_agent_steps += st.agent_steps;
            sum_sim_ms += st.sim_ms;
            sum_obs_ms += st.obs_ms;
            sum_fwd_ms += st.fwd_ms;
            sensei_games += st.sensei_games;
            sensei_wins += st.sensei_wins;
            for k in 0..4 {
                self.rounds_played_by_mode[k] += st.rounds_by_mode[k];
            }
            for k in 0..7 {
                self.rounds_played_by_biome[k] += st.rounds_by_biome[k];
            }
            self.draft_rounds_played += st.draft_rounds;
            for dk in 0..3 {
                self.drill_rounds_by_kind[dk] += st.drill_rounds_by_kind[dk];
            }
            for (fam, tier, won) in st.drill_events.drain(..) {
                let cur_t = self.drill_tiers[fam].clamp(1, 3);
                if tier == cur_t {
                    self.drill_family_games[fam] = self.drill_family_games[fam].saturating_add(1);
                    let s = if won { 1.0_f32 } else { 0.0_f32 };
                    self.drill_family_emas[fam] = 0.88 * self.drill_family_emas[fam] + 0.12 * s;
                    if cur_t < 3 && self.drill_family_games[fam] >= 10 && self.drill_family_emas[fam] >= 0.75 {
                        let prom_wr = self.drill_family_emas[fam] * 100.0;
                        self.drill_tiers[fam] = cur_t + 1;
                        self.drill_family_emas[fam] = 0.35;
                        self.drill_family_games[fam] = 0;
                        println!(
                            "[DrillLadder] Promoted {} drill to T{} (EMA WR {:.1}%)",
                            crate::sim::DrillKind::ALL[fam].short_name(),
                            self.drill_tiers[fam],
                            prom_wr
                        );
                    }
                }
            }
            self.total_rounds_played += st.total_rounds;
            self.total_pops += st.pops;
            for k in 0..6 {
                self.weave_totals[k] += st.weave_counts[k];
            }
            for k in 0..Rune::COUNT {
                self.rune_usage_totals[k] += st.rune_usage[k];
            }
            self.total_live_spell_len += st.spell_len_sum;
            self.total_live_casts += st.spell_casts;
            for s in 0..4 {
                self.agents[env_ids[s]].total_weaves += st.mage_weaves[s];
            }

            // Apply all real match Elo & PFSP winrate matrix updates (Live Self-Play, vs Sensei, vs Hall of Fame!)
            for (a_id, opt_b, opt_hof, ext_elo, a_won, handicap, k_fac) in st.elo_events.drain(..) {
                self.pfsp_record_result(a_id, opt_b, opt_hof, a_won);
                self.agents[a_id].matches += 1;
                if a_won {
                    self.agents[a_id].wins += 1;
                }
                if let Some(b_id) = opt_b {
                    if b_id != a_id {
                        self.agents[b_id].matches += 1;
                        if !a_won {
                            self.agents[b_id].wins += 1;
                        }
                        let ra = self.agents[a_id].elo;
                        let rb = self.agents[b_id].elo;
                        let ea = 1.0 / (1.0 + 10.0_f32.powf((rb - (ra + handicap)) / 400.0));
                        let sa = if a_won { 1.0 } else { 0.0 };
                        let delta = k_fac * (sa - ea);
                        self.agents[a_id].elo = (ra + delta).max(600.0);
                        self.agents[b_id].elo = (rb - delta).max(600.0);
                    }
                } else {
                    let ra = self.agents[a_id].elo;
                    let ea = 1.0 / (1.0 + 10.0_f32.powf((ext_elo - (ra + handicap)) / 400.0));
                    let sa = if a_won { 1.0 } else { 0.0 };
                    self.agents[a_id].elo = (ra + k_fac * (sa - ea)).max(600.0);
                }
            }

            for slot in 0..4 {
                for (aid, tr) in st.slot_aids[slot].drain(..).zip(st.slot_trajs[slot].drain(..)) {
                    reward_sum += tr.reward;
                    reward_cnt += 1;
                    scratch.per_agent[aid].push(tr);
                }
                for (_orig_idx, maid, tr_m) in st.slot_mirror_trajs[slot].drain(..) {
                    scratch.per_agent_mirror[maid].push(tr_m);
                }
            }
        }

        let mut pl_sum = 0.0_f32;
        let mut vl_sum = 0.0_f32;
        let mut ent_sum = 0.0_f32;
        let mut gn_sum = 0.0_f32;
        let mut upd_cnt = 0usize;

        let t_ppo = std::time::Instant::now();
        let ppo_results: Vec<Option<PpoStats>> = self
            .agents
            .par_iter_mut()
            .zip(scratch.per_agent.par_iter_mut())
            .zip(scratch.per_agent_mirror.par_iter_mut())
            .map(|((ag, batch), mirr_batch)| {
                let res = if batch.len() >= 16 {
                    if !mirr_batch.is_empty() {
                        ag.policy.recompute_mirrored_segments(mirr_batch);
                        batch.extend(mirr_batch.drain(..));
                    }
                    let mut cfg = ag.rl_cfg.clone();
                    cfg.epochs = 2;
                    cfg.minibatch_size = 512;
                    Some(ag.policy.ppo_update_faer_hierarchical(batch, &cfg))
                } else {
                    mirr_batch.clear();
                    None
                };
                batch.clear();
                res
            })
            .collect();
        self.rollout_scratch = scratch;
        for st in ppo_results.into_iter().flatten() {
            pl_sum += st.policy_loss;
            vl_sum += st.value_loss;
            ent_sum += st.entropy;
            gn_sum += st.grad_norm;
            upd_cnt += 1;
        }
        let ppo_wall_ms = t_ppo.elapsed().as_secs_f64() * 1000.0;
        if upd_cnt > 0 {
            let u = upd_cnt as f32;
            self.last_ppo_stats = PpoStats {
                policy_loss: pl_sum / u,
                value_loss: vl_sum / u,
                entropy: ent_sum / u,
                grad_norm: gn_sum / u,
            };
        }

        self.generation += 1;
        self.ppo_updates += 1;
        for a in &mut self.agents {
            a.generation = self.generation;
        }
        if self.generation % 4 == 0 {
            self.pbt_evolve_step();
        }
        // Personal per-agent best snapshot tracking (each agent rolls back ONLY to its own best weights!)
        if self.best_guard_policies.len() < self.agents.len() {
            self.best_guard_policies.resize(self.agents.len(), None);
        }
        if self.best_agent_elos.len() < self.agents.len() {
            self.best_agent_elos.resize(self.agents.len(), 1000.0);
        }
        for i in 0..self.agents.len() {
            if self.agents[i].elo > self.best_agent_elos[i] + 15.0 || self.best_guard_policies[i].is_none() {
                self.best_agent_elos[i] = self.agents[i].elo;
                self.best_guard_policies[i] = Some(self.agents[i].policy.clone());
            }
        }

        if sensei_games > 0 {
            let wr = sensei_wins as f32 / sensei_games as f32;
            self.last_sensei_winrate = wr;
            if wr > self.best_sensei_winrate {
                self.best_sensei_winrate = wr;
                for i in 0..self.agents.len() {
                    self.best_guard_policies[i] = Some(self.agents[i].policy.clone());
                }
            }
        }

        let top_idx = self.top_agent_index();
        let top_elo = self.agents[top_idx].elo;
        if top_elo > self.best_elo + 20.0 {
            self.best_elo = top_elo;
        }
        let mut eval_wall_ms = 0.0_f64;
        if self.ppo_updates % 30 == 0 && self.sensei_pretrained {
            let te = std::time::Instant::now();
            let (wr_tot, wr_l, wr_r) = self.evaluate_vs_sensei_split(12);
            eval_wall_ms = te.elapsed().as_secs_f64() * 1000.0;
            if wr_tot >= self.best_sensei_winrate {
                self.best_sensei_winrate = wr_tot;
                self.best_guard_policies[top_idx] = Some(self.agents[top_idx].policy.clone());
            }
            let (min_upd_next, req_wr, req_side_wr) = match self.sensei_tier {
                1 => (20, 0.65, 0.50),
                2 => (45, 0.67, 0.55),
                3 => (80, 0.70, 0.58),
                4 => (120, 0.70, 0.60),
                5 => (170, 0.72, 0.60),
                6 => (230, 0.72, 0.62),
                7 => (300, 0.74, 0.64),
                8 => (380, 0.75, 0.65),
                _ => (480, 0.76, 0.66),
            };
            if self.sensei_setting == SenseiSetting::Auto
                && self.sensei_tier < SENSEI_MAX_TIER
                && self.ppo_updates >= min_upd_next
                && wr_tot >= req_wr
                && wr_l >= req_side_wr
                && wr_r >= req_side_wr
            {
                self.sensei_tier += 1;
                self.best_sensei_winrate = 0.0;
                println!(
                    "[Ladder] Promoted training tier to Sensei T{} (WR {:.1}% | L {:.1}% | R {:.1}%)",
                    self.sensei_tier,
                    wr_tot * 100.0,
                    wr_l * 100.0,
                    wr_r * 100.0
                );
            }
        }

        let mean_reward = if reward_cnt > 0 {
            reward_sum / reward_cnt as f32
        } else {
            0.0
        };
        let mean_spell_len = if self.total_live_casts > 0 {
            self.total_live_spell_len as f32 / self.total_live_casts as f32
        } else {
            0.0
        };
        self.train_history.push(TrainMetricPoint {
            update: self.ppo_updates,
            mean_reward,
            policy_loss: self.last_ppo_stats.policy_loss,
            winrate_vs_sensei: self.last_sensei_winrate,
            mean_spell_len,
        });
        if self.train_history.len() > 240 {
            self.train_history.remove(0);
        }

        let avg_elo = self.agents.iter().map(|a| a.elo).sum::<f32>() / (self.agents.len() as f32);
        self.elo_history.push((self.generation, top_elo, avg_elo));
        let cpu_tot = (sum_sim_ms + sum_obs_ms + sum_fwd_ms).max(1e-6);
        self.last_profile = TrainStepProfile {
            sim_step_ms: rollout_wall_ms * (sum_sim_ms / cpu_tot),
            obs_spatial_ms: rollout_wall_ms * (sum_obs_ms / cpu_tot),
            policy_fwd_ms: rollout_wall_ms * (sum_fwd_ms / cpu_tot),
            ppo_backward_ms: ppo_wall_ms,
            sensei_eval_ms: eval_wall_ms,
            checkpoint_io_ms: 0.0,
            arena_steps: round_arena_steps,
            agent_steps: round_agent_steps,
        };
    }

    #[allow(dead_code)]
    fn update_multiagent_elo(&mut self, ids: &[usize; 4], winner_slot: usize) {
        let k_factor = 18.0_f32;
        let win_id = ids[winner_slot];
        let r_win = self.agents[win_id].elo;
        let mut delta_win = 0.0_f32;
        for (s, &oid) in ids.iter().enumerate() {
            if s == winner_slot || oid == win_id {
                continue;
            }
            let r_opp = self.agents[oid].elo;
            let expected = 1.0 / (1.0 + 10.0_f32.powf((r_opp - r_win) / 400.0));
            let d = k_factor * (1.0 - expected);
            delta_win += d;
            self.agents[oid].elo = (self.agents[oid].elo - d * 0.5).max(600.0);
        }
        self.agents[win_id].elo += delta_win * 0.5;
    }

    pub fn pbt_evolve_step(&mut self) {
        let mut order: Vec<usize> = (0..self.agents.len()).collect();
        order.sort_by(|&a, &b| self.agents[b].elo.total_cmp(&self.agents[a].elo));

        let best_id = order[0];
        let best = &self.agents[best_id];
        self.hall_of_fame.push(HallOfFameEntry {
            generation: self.generation,
            name: best.name.clone(),
            elo: best.elo,
            grimoire: best.grimoire.clone(),
            policy: Some(best.policy.clone()),
        });
        for row in &mut self.pfsp_wr_hof {
            row.push(0.5_f32);
        }
        if self.hall_of_fame.len() > 24 {
            self.hall_of_fame.remove(0);
            for row in &mut self.pfsp_wr_hof {
                if !row.is_empty() {
                    row.remove(0);
                }
            }
        }

        // Hyperparameters-ONLY PBT (v2.2.1): NEVER copy neural weights or overwrite agent names!
        // Each of the 4 permanent agent lines keeps its own independent weights, name, and color.
        let best_lr = self.agents[best_id].rl_cfg.lr;
        let best_ent = self.agents[best_id].rl_cfg.entropy_coef;
        let tune_count = (self.agents.len() / 2).max(1);
        for k in 0..tune_count {
            let weak_id = order[self.agents.len() - 1 - k];
            if weak_id == best_id {
                continue;
            }
            let lr_mult = if self.rng.gen_bool(0.5) { 1.18 } else { 0.84 };
            let ent_mult = if self.rng.gen_bool(0.5) { 1.15 } else { 0.88 };
            let blended_lr = 0.5 * self.agents[weak_id].rl_cfg.lr + 0.5 * best_lr;
            let blended_ent = 0.5 * self.agents[weak_id].rl_cfg.entropy_coef + 0.5 * best_ent;
            self.agents[weak_id].rl_cfg.lr = (blended_lr * lr_mult).clamp(5e-5, 4.5e-4);
            self.agents[weak_id].rl_cfg.entropy_coef = (blended_ent * ent_mult).clamp(0.004, 0.0085);
        }
    }
}


/// Result of a deterministic 42-match 1v1 head-to-head sparring arena between two policies
/// (7 biomes x 6 matches: 3 Left + 3 Right per biome, seed=42, ACTION_REPEAT=4, act_eval).
#[derive(Debug, Clone)]
pub struct ArenaReport {
    pub name_a: String,
    pub name_b: String,
    pub matches: usize,
    pub a_wins: usize,
    pub b_wins: usize,
    pub a_left_wins: usize,
    pub a_right_wins: usize,
    pub a_wr: f32,
    pub a_left_wr: f32,
    pub a_right_wr: f32,
    pub mean_dmg_a: f32,
    pub mean_dmg_b: f32,
    pub avg_spell_len_a: f32,
    pub avg_spell_len_b: f32,
    pub active_runes_a: usize,
    pub active_runes_b: usize,
    pub biome_a_wins: [usize; 7],
}

impl ArenaReport {
    pub fn print_report(&self, elapsed_secs: f64) {
        println!(
            "\n=== RuneForge 42-Match 1v1 Arena: {} vs {} ({:.2}s) ===",
            self.name_a, self.name_b, elapsed_secs
        );
        println!(
            "  A_WR% (L/R)      : {:.1}% ({}/{}) | Left {:.1}% ({}/21) | Right {:.1}% ({}/21)",
            self.a_wr * 100.0,
            self.a_wins,
            self.matches,
            self.a_left_wr * 100.0,
            self.a_left_wins,
            self.a_right_wr * 100.0,
            self.a_right_wins
        );
        println!(
            "  Mean Dmg A/B     : {:.1} / {:.1}",
            self.mean_dmg_a, self.mean_dmg_b
        );
        println!(
            "  AvgSpellLen A/B  : {:.2} / {:.2}",
            self.avg_spell_len_a, self.avg_spell_len_b
        );
        println!(
            "  ActiveRunes A/B  : {}/{} / {}/{}",
            self.active_runes_a,
            Rune::COUNT,
            self.active_runes_b,
            Rune::COUNT
        );
        println!(
            "  By Biome (A/6)   : Spire {} | Magma {} | Temple {} | Sky {} | Vault {} | Glacier {} | Sanctum {}",
            self.biome_a_wins[0],
            self.biome_a_wins[1],
            self.biome_a_wins[2],
            self.biome_a_wins[3],
            self.biome_a_wins[4],
            self.biome_a_wins[5],
            self.biome_a_wins[6],
        );
    }
}

/// Trait abstracting deterministic evaluation-time inference (`act_eval`) for `--arena` sparring,
/// allowing seamless cross-version duels (e.g. v49 vs legacy v48 checkpoints).
pub trait ArenaEvalPolicy: Sync {
    fn arena_hidden_dim(&self) -> usize;
    fn arena_act_eval<R: Rng>(
        &self,
        sim: &SimState,
        mage_id: usize,
        obs: &SpatialObservation,
        h_prev: &[f32],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (SingleHandAction, Vec<f32>);
}

impl ArenaEvalPolicy for SpatialGRUActorCritic {
    fn arena_hidden_dim(&self) -> usize {
        GRU_DIM_V2
    }
    fn arena_act_eval<R: Rng>(
        &self,
        _sim: &SimState,
        _mage_id: usize,
        obs: &SpatialObservation,
        h_prev: &[f32],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (SingleHandAction, Vec<f32>) {
        let mut arr = [0.0_f32; GRU_DIM_V2];
        let n = h_prev.len().min(GRU_DIM_V2);
        arr[..n].copy_from_slice(&h_prev[..n]);
        let (act, h_new) = self.act_eval(obs, &arr, mask, rng);
        (act, h_new.to_vec())
    }
}

impl ArenaEvalPolicy for crate::rl::v50_compat::V50SpatialGRUActorCritic {
    fn arena_hidden_dim(&self) -> usize {
        crate::rl::v50_compat::V50_GRU_DIM
    }
    fn arena_act_eval<R: Rng>(
        &self,
        sim: &SimState,
        mage_id: usize,
        _obs: &SpatialObservation,
        h_prev: &[f32],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (SingleHandAction, Vec<f32>) {
        self.act_eval_from_sim(sim, mage_id, h_prev, mask, rng)
    }
}

impl ArenaEvalPolicy for crate::rl::v49_compat::V49SpatialGRUActorCritic {
    fn arena_hidden_dim(&self) -> usize {
        crate::rl::v49_compat::V49_GRU_DIM
    }
    fn arena_act_eval<R: Rng>(
        &self,
        sim: &SimState,
        mage_id: usize,
        _obs: &SpatialObservation,
        h_prev: &[f32],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (SingleHandAction, Vec<f32>) {
        self.act_eval_from_sim(sim, mage_id, h_prev, mask, rng)
    }
}

#[derive(Debug, Clone)]
pub enum ArenaPolicy {
    Current(Box<SpatialGRUActorCritic>),
    LegacyV50(Box<crate::rl::v50_compat::V50SpatialGRUActorCritic>),
    LegacyV49(Box<crate::rl::v49_compat::V49SpatialGRUActorCritic>),
}

impl ArenaEvalPolicy for ArenaPolicy {
    fn arena_hidden_dim(&self) -> usize {
        match self {
            ArenaPolicy::Current(p) => p.arena_hidden_dim(),
            ArenaPolicy::LegacyV50(p) => p.arena_hidden_dim(),
            ArenaPolicy::LegacyV49(p) => p.arena_hidden_dim(),
        }
    }
    fn arena_act_eval<R: Rng>(
        &self,
        sim: &SimState,
        mage_id: usize,
        obs: &SpatialObservation,
        h_prev: &[f32],
        mask: &LiveActionMask,
        rng: &mut R,
    ) -> (SingleHandAction, Vec<f32>) {
        match self {
            ArenaPolicy::Current(p) => p.arena_act_eval(sim, mage_id, obs, h_prev, mask, rng),
            ArenaPolicy::LegacyV50(p) => p.arena_act_eval(sim, mage_id, obs, h_prev, mask, rng),
            ArenaPolicy::LegacyV49(p) => p.arena_act_eval(sim, mage_id, obs, h_prev, mask, rng),
        }
    }
}

/// Runs 42 deterministic 1v1 matches (7 biomes x 6 matches: 3 Left + 3 Right for A, seed=42).
pub fn evaluate_arena_1v1<A: ArenaEvalPolicy, B: ArenaEvalPolicy>(
    policy_a: &A,
    name_a: &str,
    policy_b: &B,
    name_b: &str,
    max_runes: usize,
) -> ArenaReport {
    let mut tasks: Vec<(usize, usize, Biome, bool)> = Vec::with_capacity(42);
    for (bi, &biome) in Biome::ALL.iter().enumerate() {
        for m in 0..6 {
            let idx = bi * 6 + m;
            tasks.push((idx, bi, biome, m >= 3));
        }
    }

    struct ArenaMatchRes {
        bi: usize,
        a_right: bool,
        a_won: bool,
        dmg_a: f32,
        dmg_b: f32,
        sl_a: u64,
        sc_a: u64,
        sl_b: u64,
        sc_b: u64,
        ru_a: [u32; Rune::COUNT],
        ru_b: [u32; Rune::COUNT],
    }

    let results: Vec<ArenaMatchRes> = tasks
        .into_par_iter()
        .map(|(idx, bi, biome, a_right)| {
            let pair_idx = bi * 3 + (idx % 3);
            let seed = 42_u64.wrapping_add((pair_idx as u64).wrapping_mul(7919));
            let mut sim = SimState::new(seed, ArenaMode::Duel1v1, biome);
            sim.max_live_buffer_len = max_runes;
            if a_right {
                LeagueManager::swap_spawn_sides(&mut sim);
            }
            let mut rng_a = Xoshiro256PlusPlus::seed_from_u64(seed ^ if a_right { 0xB0B_5EED } else { 0xA11CE_5EED });
            let mut rng_b = Xoshiro256PlusPlus::seed_from_u64(seed ^ if a_right { 0xA11CE_5EED } else { 0xB0B_5EED });
            let mut h_a = vec![0.0_f32; policy_a.arena_hidden_dim()];
            let mut h_b = vec![0.0_f32; policy_b.arena_hidden_dim()];
            let mut obs_a = SpatialObservation::default();
            let mut obs_b = SpatialObservation::default();
            let mut inputs = [MageInput::default(); 2];
            let mut ru_a = [0u32; Rune::COUNT];
            let mut ru_b = [0u32; Rune::COUNT];
            let (mut sl_a, mut sc_a, mut sl_b, mut sc_b) = (0u64, 0u64, 0u64, 0u64);

            for tick in 0..1500 {
                if sim.round_over {
                    break;
                }
                if tick % ACTION_REPEAT == 0 {
                    build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs_a);
                    let mask_a = compute_live_action_mask(&sim, 0);
                    let (act_a, h_an) = policy_a.arena_act_eval(&sim, 0, &obs_a, &h_a, &mask_a, &mut rng_a);
                    h_a = h_an;
                    if act_a.rune_act == 1 && mask_a.rune[1] {
                        let buf = &sim.mages[0].rune_buf.runes;
                        sl_a += buf.len() as u64;
                        sc_a += 1;
                        for &r in buf {
                            ru_a[r as usize] += 1;
                        }
                    }
                    inputs[0] = act_a.to_mage_input(sim.mages[0].x, sim.mages[0].y);

                    build_spatial_observation_into(&sim, 1, false, 0, 0, &mut obs_b);
                    let mask_b = compute_live_action_mask(&sim, 1);
                    let (act_b, h_bn) = policy_b.arena_act_eval(&sim, 1, &obs_b, &h_b, &mask_b, &mut rng_b);
                    h_b = h_bn;
                    if act_b.rune_act == 1 && mask_b.rune[1] {
                        let buf = &sim.mages[1].rune_buf.runes;
                        sl_b += buf.len() as u64;
                        sc_b += 1;
                        for &r in buf {
                            ru_b[r as usize] += 1;
                        }
                    }
                    inputs[1] = act_b.to_mage_input(sim.mages[1].x, sim.mages[1].y);
                } else {
                    for s in 0..2 {
                        inputs[s].rune_action = 0;
                        inputs[s].jump = false;
                    }
                }
                sim.step_with_inputs(&inputs);
            }

            let a_won = if let Some(wt) = sim.winner_team {
                wt == sim.mages[0].team
            } else {
                sim.mages[0].hp > sim.mages[1].hp + 1.0
                    || ((sim.mages[0].hp - sim.mages[1].hp).abs() <= 1.0
                        && sim.mages[0].damage_dealt > sim.mages[1].damage_dealt)
            };

            ArenaMatchRes {
                bi,
                a_right,
                a_won,
                dmg_a: sim.mages[0].damage_dealt,
                dmg_b: sim.mages[1].damage_dealt,
                sl_a,
                sc_a,
                sl_b,
                sc_b,
                ru_a,
                ru_b,
            }
        })
        .collect();

    let (mut a_l, mut a_r) = (0usize, 0usize);
    let mut biome_a_wins = [0usize; 7];
    let (mut dmg_a, mut dmg_b) = (0.0_f32, 0.0_f32);
    let (mut sl_a, mut sc_a, mut sl_b, mut sc_b) = (0u64, 0u64, 0u64, 0u64);
    let mut ru_a = [0u32; Rune::COUNT];
    let mut ru_b = [0u32; Rune::COUNT];
    for r in results {
        if r.a_won {
            biome_a_wins[r.bi] += 1;
            if r.a_right { a_r += 1; } else { a_l += 1; }
        }
        dmg_a += r.dmg_a;
        dmg_b += r.dmg_b;
        sl_a += r.sl_a;
        sc_a += r.sc_a;
        sl_b += r.sl_b;
        sc_b += r.sc_b;
        for k in 0..Rune::COUNT {
            ru_a[k] += r.ru_a[k];
            ru_b[k] += r.ru_b[k];
        }
    }
    let count_active = |counts: &[u32; Rune::COUNT]| -> usize {
        let tot: u32 = counts.iter().sum();
        if tot == 0 { return 0; }
        counts.iter().filter(|&&c| (c as f32 / tot as f32) >= 0.01).count()
    };
    let a_wins = a_l + a_r;
    ArenaReport {
        name_a: name_a.to_string(),
        name_b: name_b.to_string(),
        matches: 42,
        a_wins,
        b_wins: 42 - a_wins,
        a_left_wins: a_l,
        a_right_wins: a_r,
        a_wr: a_wins as f32 / 42.0,
        a_left_wr: a_l as f32 / 21.0,
        a_right_wr: a_r as f32 / 21.0,
        mean_dmg_a: dmg_a / 42.0,
        mean_dmg_b: dmg_b / 42.0,
        avg_spell_len_a: if sc_a > 0 { sl_a as f32 / sc_a as f32 } else { 0.0 },
        avg_spell_len_b: if sc_b > 0 { sl_b as f32 / sc_b as f32 } else { 0.0 },
        active_runes_a: count_active(&ru_a),
        active_runes_b: count_active(&ru_b),
        biome_a_wins,
    }
}

#[cfg(test)]
mod v390_resonance_tests {
    use super::*;
    use crate::runes::{
        compile_spell, valid_rune_mask, LiveRuneBuffer, Rune, RuneCategory, MAX_RESONANCE_TIER,
    };
    use crate::sim::{ArenaMode, Biome, SimState, MAX_CHUNKS};
    use crate::sim::fields::MAX_PARTICLES;

    #[test]
    fn test_v390_all_84_runes_resonance_1x_to_4x_mask_compile_and_exec() {
        assert_eq!(Rune::ALL.len(), 88);
        assert_eq!(Rune::COUNT, 88);
        assert_eq!(MAX_RESONANCE_TIER, 4);

        for &r in &Rune::ALL {
            let mut prev_cost = -1.0_f32;
            for tier in 1..=4usize {
                let mut seq: Vec<Rune> = Vec::new();
                match r.category() {
                    RuneCategory::Delivery => {
                        for _ in 0..tier {
                            seq.push(r);
                        }
                        seq.push(Rune::Fire);
                    }
                    RuneCategory::Modifier => {
                        seq.push(Rune::Bolt);
                        for _ in 0..tier {
                            seq.push(r);
                        }
                        seq.push(Rune::Fire);
                    }
                    RuneCategory::Trigger => {
                        seq.push(Rune::Bolt);
                        seq.push(Rune::Fire);
                        for _ in 0..tier {
                            seq.push(r);
                        }
                        seq.push(Rune::Ice);
                    }
                    RuneCategory::Elemental | RuneCategory::Arcane | RuneCategory::Manipulation => {
                        let deliv = if matches!(
                            r,
                            Rune::Warp
                                | Rune::Heal
                                | Rune::Shield
                                | Rune::Reflect
                                | Rune::Cleanse
                                | Rune::Rewind
                                | Rune::Mimic
                                | Rune::SpiritWalk
                                | Rune::Domain
                                | Rune::Devour
                                | Rune::ChronoHaste
                                | Rune::Golem
                                | Rune::Portal
                                | Rune::Anchor
                                | Rune::Decoy
                                | Rune::ManaFont
                        ) {
                            Rune::SelfCast
                        } else {
                            Rune::Bolt
                        };
                        seq.push(deliv);
                        for _ in 0..tier {
                            seq.push(r);
                        }
                    }
                }

                // 1. Verify valid_rune_mask allows weaving each step of seq
                let mut buf = LiveRuneBuffer::default();
                for &step_r in &seq {
                    let mask = valid_rune_mask(&buf, 150.0, 150.0, false, 16);
                    assert!(
                        mask[3 + step_r as usize],
                        "valid_rune_mask blocked {:?} at tier {} in seq {:?}",
                        step_r,
                        tier,
                        seq
                    );
                    buf.runes.push(step_r);
                }

                // 2. At tier == 4, verify a 5th consecutive copy of `r` is blocked by valid_rune_mask
                if tier == 4 && matches!(
                    r.category(),
                    RuneCategory::Elemental | RuneCategory::Arcane | RuneCategory::Manipulation
                ) {
                    let mask5 = valid_rune_mask(&buf, 150.0, 150.0, false, 16);
                    assert!(
                        !mask5[3 + r as usize],
                        "5th consecutive copy of {:?} must be blocked by valid_rune_mask",
                        r
                    );
                }

                // 3. Verify compile_spell succeeds with max_resonance_tier == tier
                let compiled = compile_spell(&seq).unwrap_or_else(|e| {
                    panic!("compile_spell failed for {:?} x{}: {:?}", r, tier, e)
                });
                assert_eq!(
                    compiled.max_resonance_tier, tier as u8,
                    "Expected max_resonance_tier={} for {:?}, got {}",
                    tier, r, compiled.max_resonance_tier
                );
                if tier > 1 && r != Rune::Sacrifice {
                    assert!(
                        compiled.mana_cost >= prev_cost,
                        "Mana cost must not decrease with tier for {:?}: {} < {}",
                        r,
                        compiled.mana_cost,
                        prev_cost
                    );
                }
                prev_cost = compiled.mana_cost;

                // 4. Execute live in SimState and verify stability & hard physics limits
                let mut sim = SimState::new(39000 + (r as u64) * 10 + tier as u64, ArenaMode::Duel1v1, Biome::GrandMageSpire);
                sim.mages[0].mana = 150.0;
                sim.mages[0].hp = 425.0;
                sim.mages[0].aim_x = sim.mages[1].x;
                sim.mages[0].aim_y = sim.mages[1].y;
                sim.mages[0].rune_buf.runes = seq.clone();
                let _ = sim.apply_live_rune_action(0, 1, 16);
                for _ in 0..8 {
                    sim.step();
                }
                assert!(sim.fields.px.len() <= MAX_PARTICLES);
                assert!(sim.boulders.len() <= MAX_CHUNKS);
                for m in &sim.mages {
                    assert!(m.x.is_finite() && m.y.is_finite() && m.hp.is_finite());
                }
            }
        }
    }

    #[test]
    fn test_v390_key_resonance_mutations_warp_portal_fire_beam_golem_dispel() {
        // 1. Fire T3 triggers Blue Fire!
        let f1 = compile_spell(&[Rune::Bolt, Rune::Fire]).unwrap();
        let f3 = compile_spell(&[Rune::Bolt, Rune::Fire, Rune::Fire, Rune::Fire]).unwrap();
        let f4 = compile_spell(&[Rune::Bolt, Rune::Fire, Rune::Fire, Rune::Fire, Rune::Fire]).unwrap();
        assert!(!f1.segments[0].is_blue_fire());
        assert!(f3.segments[0].is_blue_fire());
        assert!(f4.segments[0].is_blue_fire());
        assert_eq!(f4.max_resonance_tier, 4);

        // 2. Golem HP scales T1(95) < T2(135) < T3(175) < T4(220)
        let mut golem_hps = Vec::new();
        for tier in 1..=4usize {
            let mut sim = SimState::new(39100 + tier as u64, ArenaMode::Duel1v1, Biome::GrandMageSpire);
            sim.mages[0].mana = 150.0;
            let mut seq = vec![Rune::SelfCast];
            seq.extend(std::iter::repeat(Rune::Golem).take(tier));
            sim.mages[0].rune_buf.runes = seq;
            assert!(sim.apply_live_rune_action(0, 1, 16));
            assert_eq!(sim.golems.len(), 1);
            assert_eq!(sim.golems[0].tier, tier as u8);
            golem_hps.push(sim.golems[0].max_hp);
        }
        assert!(golem_hps[0] < golem_hps[1] && golem_hps[1] < golem_hps[2] && golem_hps[2] < golem_hps[3]);

        // 3. Portal T1 vs T4 radius, life & tier
        let mut sim_p1 = SimState::new(39201, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim_p1.mages[0].mana = 150.0;
        sim_p1.mages[0].rune_buf.runes = vec![Rune::SelfCast, Rune::Portal];
        assert!(sim_p1.apply_live_rune_action(0, 1, 16));
        let mut sim_p4 = SimState::new(39204, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim_p4.mages[0].mana = 150.0;
        sim_p4.mages[0].rune_buf.runes = vec![Rune::SelfCast, Rune::Portal, Rune::Portal, Rune::Portal, Rune::Portal];
        assert!(sim_p4.apply_live_rune_action(0, 1, 16));
        assert_eq!(sim_p1.portals[0].tier, 1);
        assert_eq!(sim_p4.portals[0].tier, 4);
        assert!(sim_p4.portals[0].radius > sim_p1.portals[0].radius);
        assert!(sim_p4.portals[0].max_life > sim_p1.portals[0].max_life);

        // 4. Warp T1 vs T4 dodge timer & range
        let mut sim_w1 = SimState::new(39301, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim_w1.mages[0].mana = 150.0;
        sim_w1.mages[0].aim_x = sim_w1.mages[0].x + 600.0;
        sim_w1.mages[0].aim_y = sim_w1.mages[0].y;
        let w1_x0 = sim_w1.mages[0].x;
        sim_w1.mages[0].rune_buf.runes = vec![Rune::SelfCast, Rune::Warp];
        assert!(sim_w1.apply_live_rune_action(0, 1, 16));
        let w1_dist = (sim_w1.mages[0].x - w1_x0).abs();

        let mut sim_w4 = SimState::new(39304, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim_w4.mages[0].mana = 150.0;
        sim_w4.mages[0].aim_x = sim_w4.mages[0].x + 600.0;
        sim_w4.mages[0].aim_y = sim_w4.mages[0].y;
        let w4_x0 = sim_w4.mages[0].x;
        sim_w4.mages[0].rune_buf.runes = vec![Rune::SelfCast, Rune::Warp, Rune::Warp, Rune::Warp, Rune::Warp];
        assert!(sim_w4.apply_live_rune_action(0, 1, 16));
        let w4_dist = (sim_w4.mages[0].x - w4_x0).abs();
        assert!(w4_dist >= w1_dist, "T4 Warp dist {} should be >= T1 {}", w4_dist, w1_dist);
        assert!(sim_w4.mages[0].statuses.dodge_timer > sim_w1.mages[0].statuses.dodge_timer);

        // 5. Beam T1 vs T4 clash power
        let mut sim_b = SimState::new(39401, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim_b.mages[0].mana = 150.0;
        sim_b.mages[0].rune_buf.runes = vec![Rune::Beam, Rune::Beam, Rune::Beam, Rune::Beam, Rune::Lightning];
        assert!(sim_b.apply_live_rune_action(0, 1, 16));
        assert_eq!(sim_b.active_beams.len(), 1);
        assert_eq!(sim_b.active_beams[0].tier, 4);

        // 6. Dispel T3 applies shield_lockout when breaking enemy shield
        let mut sim_d = SimState::new(39501, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim_d.mages[0].mana = 150.0;
        sim_d.mages[1].x = sim_d.mages[0].x + 60.0;
        sim_d.mages[1].y = sim_d.mages[0].y;
        sim_d.mages[1].statuses.shield_hp = 50.0;
        sim_d.mages[1].statuses.shield_timer = 3.0;
        sim_d.mages[0].rune_buf.runes = vec![Rune::SelfCast, Rune::Dispel, Rune::Dispel, Rune::Dispel];
        assert!(sim_d.apply_live_rune_action(0, 1, 16));
        assert_eq!(sim_d.mages[1].statuses.shield_hp, 0.0);
        assert!(sim_d.mages[1].statuses.shield_lockout > 0.0);
    }

    #[test]
    fn test_v390_sensei_resonance_tiers_and_84_rune_coverage() {
        let mut seen = [false; Rune::COUNT];
        let mut has_t2 = false;
        let mut has_t3 = false;
        let mut has_t4 = false;
        let mut has_15plus_res_ult = false;

        for entry in SENSEI_SPELLBOOK {
            let compiled = compile_spell(entry.runes).unwrap_or_else(|e| {
                panic!("SENSEI_SPELLBOOK entry '{}' failed to compile: {:?}", entry.name, e)
            });
            for &r in entry.runes {
                seen[r as usize] = true;
            }
            if entry.min_tier <= 2 {
                assert_eq!(
                    compiled.max_resonance_tier, 1,
                    "T1-T2 Sensei spell '{}' must be 1x Base, got {}x",
                    entry.name, compiled.max_resonance_tier
                );
            }
            if entry.min_tier >= 3 && entry.min_tier <= 5 && compiled.max_resonance_tier == 2 {
                has_t2 = true;
            }
            if entry.min_tier >= 6 && entry.min_tier <= 8 && compiled.max_resonance_tier == 3 {
                has_t3 = true;
            }
            if entry.min_tier >= 9 && compiled.max_resonance_tier == 4 {
                has_t4 = true;
            }
            if entry.min_tier >= 9 && entry.runes.len() >= 15 && compiled.max_resonance_tier >= 3 {
                has_15plus_res_ult = true;
            }
        }

        let missing: Vec<Rune> = Rune::ALL
            .iter()
            .copied()
            .filter(|&r| !seen[r as usize])
            .collect();
        assert!(
            missing.is_empty(),
            "SENSEI_SPELLBOOK must cover all 88/88 runes; missing: {:?}",
            missing
        );
        assert!(has_t2, "T3-T5 Sensei must include 2x Resonance spells");
        assert!(has_t3, "T6-T8 Sensei must include 3x Resonance spells");
        assert!(has_t4, "T9-T10 Sensei must include 4x Resonance spells");
        assert!(has_15plus_res_ult, "T9-T10 Sensei must include 15-16 rune Resonance ultimates");
    }
}

