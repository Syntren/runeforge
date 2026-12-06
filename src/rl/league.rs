use crate::rl::obs::{compute_step_reward, DualHandAction, RewardSnapshot};
use crate::rl::ppo::{PpoStats, RlConfig};
use crate::rl::checkpoint::{
    current_timestamp_label, load_checkpoint_any, save_checkpoint_rfv2, AdamStateData,
    CheckpointKind, CheckpointMeta, CheckpointPayload, FullLeaguePayload, SingleModelPayload,
    CHECKPOINT_VERSION_V21,
};
use crate::rl::ppo_v2::{
    Bo3SeriesState, SpatialGRUActorCritic, TransitionV2, CHECKPOINT_VERSION_V2, GRU_DIM_V2,
};
use crate::rl::spatial::{
    build_spatial_observation_into, compute_live_action_mask, LiveActionMask, SpatialObservation,
};
use crate::runes::{unique_mage_color, Grimoire, OffHandMode, Rune, UniqueNameGen};
use crate::sim::{ArenaMode, Biome, MageInput, SimState, MAGE_MAX_HP, WORLD_W};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Explicit brain controller for each arena fighter (ZERO hidden fallback!).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FighterController {
    NeuralNet(usize),
    LoadedModel(usize),
    SenseiScript,
    HumanP1,
}

impl FighterController {
    pub fn badge(&self, league: &LeagueManager, loaded: &[ModelSnapshot]) -> String {
        match self {
            FighterController::NeuralNet(idx) => {
                if let Some(a) = league.agents.get(*idx) {
                    if league.generation == 0 && !league.sensei_pretrained {
                        "[NN · Untrained]".to_string()
                    } else {
                        format!("[NN · Gen {}]", a.generation.max(league.generation))
                    }
                } else {
                    "[NN]".to_string()
                }
            }
            FighterController::LoadedModel(idx) => {
                if let Some(m) = loaded.get(*idx) {
                    format!("[NN · {} Gen {}]", m.name, m.generation)
                } else {
                    "[NN · Model]".to_string()
                }
            }
            FighterController::SenseiScript => "[Sensei Script]".to_string(),
            FighterController::HumanP1 => "[Human P1]".to_string(),
        }
    }
}

/// Helper: steps a live rune buffer along a target rune recipe, returning the next valid 0..43 action.
fn step_live_recipe(
    buf: &crate::runes::LiveRuneBuffer,
    recipe: &[Rune],
    mana: f32,
    silenced: bool,
    max_len: usize,
) -> u8 {
    let mask = crate::runes::valid_rune_mask(buf, mana, crate::sim::MAGE_MAX_MANA, silenced, max_len);
    // If current buffer matches a prefix of recipe, append next rune or CAST when complete!
    let cur = &buf.runes;
    if cur.len() <= recipe.len() && cur.iter().zip(recipe.iter()).all(|(a, b)| a == b) {
        if cur.len() == recipe.len() {
            return if mask[1] { 1 } else { 0 };
        }
        let act = (recipe[cur.len()] as usize) + 3;
        return if mask[act] { act as u8 } else { 0 };
    }
    // Buffer holds a different recipe: CAST if already valid, else CLEAR to switch counter-spell!
    if mask[1] {
        1
    } else if mask[2] {
        2
    } else {
        0
    }
}

/// Sighted Dynamic Sensei v2 (Live 40-Rune Weaver):
/// Dynamically weaves counter-spells on the fly using all 40 runes based on real-time LOS,
/// enemy Wet/telegraphs, incoming projectiles, self statuses, and Dual-Cast Weaving!
pub fn sensei_action(sim: &SimState, mage_id: usize) -> DualHandAction {
    let Some(me) = sim.mages.get(mage_id) else {
        return DualHandAction::default();
    };
    if !me.alive {
        return DualHandAction::default();
    }

    let mut best_d2 = f32::MAX;
    let mut target_id = None;
    for m in &sim.mages {
        if !m.alive || m.id == mage_id || (sim.mode == ArenaMode::Team2v2 && m.team == me.team) {
            continue;
        }
        let d2 = (m.x - me.x).powi(2) + (m.y - me.y).powi(2);
        if d2 < best_d2 {
            best_d2 = d2;
            target_id = Some(m.id);
        }
    }

    let (tx, ty, enemy_wet, enemy_telegraph_beam) = if let Some(tid) = target_id {
        let e = &sim.mages[tid];
        let beam_tel = e.main_buf.runes.contains(&Rune::Beam) || e.off_buf.runes.contains(&Rune::Beam);
        (e.x, e.y, e.statuses.wet > 0.0, beam_tel)
    } else {
        (WORLD_W * 0.5, 800.0, false, false)
    };

    let dx = tx - me.x;
    let dy = ty - me.y;
    let dist = (dx * dx + dy * dy).sqrt().max(1.0);
    let has_los = sim.terrain.has_line_of_sight(me.x, me.y, tx, ty);

    // Anti-stuck + obstacle navigation
    let mut move_dir = 1u8;
    if me.x < 360.0 {
        move_dir = 2;
    } else if me.x > WORLD_W - 360.0 {
        move_dir = 0;
    } else if !has_los {
        if me.stuck_timer > 0.40 {
            move_dir = if dx > 0.0 { 0 } else { 2 };
        } else {
            move_dir = if dx > 0.0 { 2 } else { 0 };
        }
    } else if dist > 460.0 {
        move_dir = if dx > 0.0 { 2 } else { 0 };
    } else if dist < 170.0 {
        move_dir = if dx > 0.0 { 0 } else { 2 };
    }

    let dir_sign = (move_dir as f32) - 1.0;
    let wall_ahead = dir_sign != 0.0 && sim.terrain.is_solid_world(me.x + dir_sign * 34.0, me.y);
    let floor_ahead = sim.terrain.is_solid_world(me.x + dir_sign * 52.0, me.y + 42.0);
    let jump = u8::from(
        (me.stuck_timer > 0.35 || wall_ahead || !floor_ahead || (!has_los && dy < -40.0) || dy < -160.0)
            && me.jumps_left > 0,
    );

    let threatened = sim.projectiles.iter().any(|p| {
        p.owner != mage_id && (p.x - me.x).powi(2) + (p.y - me.y).powi(2) < 250.0 * 250.0
    }) || enemy_telegraph_beam;

    let silenced = me.statuses.silenced > 0.0;
    let max_len = sim.max_live_buffer_len;
    let aim_dx = (dx / dist).clamp(-1.0, 1.0);
    let mut aim_dy = (dy / dist).clamp(-1.0, 1.0);

    // 1. Choose dynamic Off-Hand recipe (Guard defense/cleanse/heal OR Converge Dual-Cast Weaving!)
    let (off_recipe, off_hand_mode): (&[Rune], OffHandMode) =
        if me.statuses.burning > 0.0 || me.statuses.corroded > 0.0 {
            (&[Rune::SelfCast, Rune::Cleanse], OffHandMode::Guard)
        } else if threatened {
            (&[Rune::SelfCast, Rune::Reflect], OffHandMode::Guard)
        } else if me.hp < MAGE_MAX_HP * 0.48 && !has_los {
            (&[Rune::SelfCast, Rune::Heal], OffHandMode::Guard)
        } else if has_los && (sim.tick / 120) % 2 == 0 {
            // Coordinate Fire + Wind Dual-Cast Weaving in Converge mode!
            (&[Rune::Bolt, Rune::Wind], OffHandMode::Converge)
        } else {
            (&[Rune::SelfCast, Rune::Shield], OffHandMode::Guard)
        };

    // 2. Choose dynamic Main-Hand recipe based on LOS, enemy Wet, and HP
    let main_recipe: Option<&[Rune]> = if !has_los {
        if dist < 420.0 && me.mana > 50.0 {
            aim_dy = (aim_dy - 0.30).clamp(-1.0, 1.0);
            Some(&[Rune::Bolt, Rune::Shatter])
        } else {
            None // Hold mana while navigating around wall!
        }
    } else if enemy_wet {
        Some(&[Rune::Bolt, Rune::Lightning])
    } else if me.hp < MAGE_MAX_HP * 0.55 {
        Some(&[Rune::Bolt, Rune::Siphon])
    } else {
        Some(&[Rune::Bolt, Rune::Fire])
    };

    let main_hand = match main_recipe {
        Some(rec) => step_live_recipe(&me.main_buf, rec, me.mana, silenced, max_len),
        None => 0,
    };
    let off_hand = step_live_recipe(&me.off_buf, off_recipe, me.mana, silenced, max_len);

    DualHandAction {
        aim_dx,
        aim_dy,
        move_dir,
        jump,
        main_hand,
        off_hand,
        is_live_rune_act: true,
        off_hand_mode,
    }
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
        std::fs::write(path, json).map_err(|e| format!("write: {e}"))
    }

    pub fn load_from_path<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = std::fs::read_to_string(&path).map_err(|e| format!("read: {e}"))?;
        let mut snap: Self = serde_json::from_str(&data).map_err(|e| format!("parse: {e}"))?;
        if snap.format_version != CHECKPOINT_VERSION_V2 {
            return Err(format!("Unsupported model version {} (RuneForge v2.0 requires v2)", snap.format_version));
        }
        let pc = snap.policy.param_count();
        snap.policy.adam_m = vec![0.0; pc];
        snap.policy.adam_v = vec![0.0; pc];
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
}

#[derive(Debug, Clone)]
pub struct TournamentMatch {
    pub round_name: String,
    pub a_id: usize,
    pub b_id: usize,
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
}

impl LiveTournament {
    pub fn start_from_league(league: &LeagueManager) -> Self {
        let mut order: Vec<usize> = (0..league.agents.len()).collect();
        order.sort_by(|&a, &b| league.agents[b].elo.total_cmp(&league.agents[a].elo));
        while order.len() < 8 {
            order.push(order.len() % league.agents.len());
        }
        let matches = vec![
            TournamentMatch {
                round_name: "QF Match 1/4".into(),
                a_id: order[0],
                b_id: order[7],
                winner_id: None,
                loser_id: None,
                damage_a: 0.0,
                damage_b: 0.0,
                weaves_a: 0,
                weaves_b: 0,
            },
            TournamentMatch {
                round_name: "QF Match 2/4".into(),
                a_id: order[3],
                b_id: order[4],
                winner_id: None,
                loser_id: None,
                damage_a: 0.0,
                damage_b: 0.0,
                weaves_a: 0,
                weaves_b: 0,
            },
            TournamentMatch {
                round_name: "QF Match 3/4".into(),
                a_id: order[1],
                b_id: order[6],
                winner_id: None,
                loser_id: None,
                damage_a: 0.0,
                damage_b: 0.0,
                weaves_a: 0,
                weaves_b: 0,
            },
            TournamentMatch {
                round_name: "QF Match 4/4".into(),
                a_id: order[2],
                b_id: order[5],
                winner_id: None,
                loser_id: None,
                damage_a: 0.0,
                damage_b: 0.0,
                weaves_a: 0,
                weaves_b: 0,
            },
        ];
        Self {
            active: true,
            matches,
            current_match: 0,
            pause_timer: 0.0,
            champion_id: None,
            runner_up_id: None,
            third_place_id: None,
        }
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

        if self.current_match == 3 && self.matches.len() == 4 {
            let w0 = self.matches[0].winner_id.unwrap();
            let w1 = self.matches[1].winner_id.unwrap();
            let w2 = self.matches[2].winner_id.unwrap();
            let w3 = self.matches[3].winner_id.unwrap();
            self.matches.push(TournamentMatch {
                round_name: "Semifinal 1/2".into(),
                a_id: w0,
                b_id: w1,
                winner_id: None,
                loser_id: None,
                damage_a: 0.0,
                damage_b: 0.0,
                weaves_a: 0,
                weaves_b: 0,
            });
            self.matches.push(TournamentMatch {
                round_name: "Semifinal 2/2".into(),
                a_id: w2,
                b_id: w3,
                winner_id: None,
                loser_id: None,
                damage_a: 0.0,
                damage_b: 0.0,
                weaves_a: 0,
                weaves_b: 0,
            });
        } else if self.current_match == 5 && self.matches.len() == 6 {
            let s0 = self.matches[4].winner_id.unwrap();
            let s1 = self.matches[5].winner_id.unwrap();
            self.matches.push(TournamentMatch {
                round_name: "GRAND FINAL".into(),
                a_id: s0,
                b_id: s1,
                winner_id: None,
                loser_id: None,
                damage_a: 0.0,
                damage_b: 0.0,
                weaves_a: 0,
                weaves_b: 0,
            });
        } else if self.current_match == 6 {
            self.champion_id = Some(win);
            self.runner_up_id = Some(lose);
            let sf1_l = self.matches[4].loser_id;
            let sf2_l = self.matches[5].loser_id;
            self.third_place_id = if self.matches[4].damage_a.max(self.matches[4].damage_b)
                >= self.matches[5].damage_a.max(self.matches[5].damage_b)
            {
                sf1_l
            } else {
                sf2_l
            };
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
    Bo3_1v1,
    Ffa4,
    VsSensei,
}

impl TrainMode {
    pub const fn label(self) -> &'static str {
        match self {
            TrainMode::Bo3_1v1 => "1v1 Bo3",
            TrainMode::Ffa4 => "4-Mage FFA",
            TrainMode::VsSensei => "vs Sensei",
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
            CurriculumOverride::Fixed(5) => "Fixed 5 Runes",
            CurriculumOverride::Fixed(8) => "Fixed 8 Runes",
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

#[derive(Debug, Clone)]
pub struct LeagueManager {
    pub agents: Vec<LeagueAgent>,
    pub hall_of_fame: Vec<HallOfFameEntry>,
    pub generation: u32,
    pub total_env_steps: u64,
    pub ppo_updates: u64,
    pub active_checkpoint_name: String,
    pub sensei_pretrained: bool,
    pub elo_history: Vec<(u32, f32, f32)>,
    pub weave_totals: [u32; 6],
    pub rune_usage_totals: [u32; 40],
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
    pub name_gen: UniqueNameGen,
    pub rng: Xoshiro256PlusPlus,
}

impl LeagueManager {
    pub fn new(pop_size: usize, seed: u64) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut name_gen = UniqueNameGen::default();
        let mut agents = Vec::with_capacity(pop_size.max(8));
        for i in 0..pop_size.max(8) {
            let g = Grimoire::random_free(&mut rng, 3);
            let name = name_gen.next_unique();
            agents.push(LeagueAgent {
                id: i,
                name,
                color: unique_mage_color(i),
                generation: 1,
                elo: 1000.0,
                wins: 0,
                matches: 0,
                total_weaves: 0,
                grimoire: g,
                rl_cfg: RlConfig::default(),
                policy: SpatialGRUActorCritic::new(&mut rng),
            });
        }
        Self {
            agents,
            hall_of_fame: Vec::new(),
            generation: 0,
            total_env_steps: 0,
            ppo_updates: 0,
            active_checkpoint_name: "new_session".to_string(),
            sensei_pretrained: false,
            elo_history: vec![(0, 1000.0, 1000.0)],
            weave_totals: [0; 6],
            rune_usage_totals: [0; 40],
            total_live_spell_len: 0,
            total_live_casts: 0,
            bo3_r1_wins: 0,
            bo3_r1_games: 0,
            bo3_adapt_wins: 0,
            bo3_adapt_games: 0,
            last_ppo_stats: PpoStats::default(),
            train_mode: TrainMode::Bo3_1v1,
            curriculum_override: CurriculumOverride::Auto,
            global_lr: 3e-4,
            global_entropy_coef: 0.015,
            train_history: Vec::new(),
            last_sensei_winrate: 0.0,
            name_gen,
            rng,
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
            return n.clamp(2, 8);
        }
        let top_elo = self
            .agents
            .iter()
            .map(|a| a.elo)
            .fold(1000.0_f32, f32::max);
        if top_elo < 1100.0 {
            3
        } else if top_elo < 1280.0 {
            5
        } else {
            8
        }
    }

    pub fn top_agent_index(&self) -> usize {
        self.agents
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.elo.total_cmp(&b.elo))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    pub fn apply_global_hyperparams(&mut self) {
        let lr = self.global_lr.clamp(1e-5, 3e-3);
        let ent = self.global_entropy_coef.clamp(0.0, 0.1);
        for a in &mut self.agents {
            a.rl_cfg.lr = lr;
            a.rl_cfg.entropy_coef = ent;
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

    pub fn evaluate_vs_sensei(&mut self, matches: usize) -> f32 {
        let n = matches.max(1);
        let top_idx = self.top_agent_index();
        let max_len = self.curriculum_max_runes();
        let mut wins = 0usize;
        let mut obs = SpatialObservation::default();
        for m in 0..n {
            let seed = self.rng.gen();
            let biome = Biome::ALL[m % Biome::ALL.len()];
            let mut sim = SimState::new(seed, ArenaMode::Duel1v1, biome);
            sim.max_live_buffer_len = max_len;
            let mut h = [0.0_f32; GRU_DIM_V2];
            let mut inputs = [MageInput::default(); 2];
            for _ in 0..900 {
                if sim.round_over {
                    break;
                }
                build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
                let mask = compute_live_action_mask(&sim, 0);
                let (act0, _, _, hn, _) =
                    self.agents[top_idx]
                        .policy
                        .sample_action(&obs, &h, &mask, &mut self.rng);
                h = hn;
                let act1 = sensei_action(&sim, 1);
                inputs[0] = act0.to_mage_input(sim.mages[0].x, sim.mages[0].y);
                inputs[1] = act1.to_mage_input(sim.mages[1].x, sim.mages[1].y);
                sim.step_with_inputs(&inputs);
            }
            let won = if let Some(wt) = sim.winner_team {
                wt == sim.mages[0].team
            } else {
                sim.mages[0].hp > sim.mages[1].hp
            };
            if won {
                wins += 1;
            }
        }
        wins as f32 / n as f32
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
            format_version: CHECKPOINT_VERSION_V21,
            kind: CheckpointKind::SingleModel,
            name: name.to_string(),
            description: description.to_string(),
            saved_at: current_timestamp_label(),
            generation: self.generation,
            total_env_steps: self.total_env_steps,
            ppo_updates: self.ppo_updates,
            elo: ag.elo,
            curriculum_max_runes: self.curriculum_max_runes(),
            sensei_pretrained: self.sensei_pretrained,
            agent_count: 1,
            grimoire_preview: ag.grimoire.slots[0].display_formula(),
            file_path: Some(path.as_ref().to_path_buf()),
            file_size_bytes: 0,
        };
        let adam = AdamStateData {
            m: ag.policy.adam_m.clone(),
            v: ag.policy.adam_v.clone(),
            t: ag.policy.adam_t,
        };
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
            format_version: CHECKPOINT_VERSION_V21,
            kind: CheckpointKind::FullLeague,
            name: name.to_string(),
            description: description.to_string(),
            saved_at: current_timestamp_label(),
            generation: self.generation,
            total_env_steps: self.total_env_steps,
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
            .map(|a| AdamStateData {
                m: a.policy.adam_m.clone(),
                v: a.policy.adam_v.clone(),
                t: a.policy.adam_t,
            })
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
                let pc = sp.agent.policy.param_count();
                if !reset_optimizer && sp.adam.m.len() == pc && sp.adam.v.len() == pc {
                    sp.agent.policy.adam_m = sp.adam.m;
                    sp.agent.policy.adam_v = sp.adam.v;
                    sp.agent.policy.adam_t = sp.adam.t;
                } else {
                    sp.agent.policy.adam_m = vec![0.0; pc];
                    sp.agent.policy.adam_v = vec![0.0; pc];
                    sp.agent.policy.adam_t = 0;
                }
                // Clone loaded model across the active training pool so TURBO TRAIN continues directly from it!
                let pop = self.agents.len().max(8);
                let mut new_agents = Vec::with_capacity(pop);
                for i in 0..pop {
                    let mut clone_ag = sp.agent.clone();
                    clone_ag.id = i;
                    clone_ag.color = unique_mage_color(i);
                    if i > 0 {
                        clone_ag.name = format!("{} #{}", sp.agent.name, i + 1);
                    }
                    new_agents.push(clone_ag);
                }
                self.agents = new_agents;
                self.hall_of_fame.push(HallOfFameEntry {
                    generation: sp.meta.generation,
                    name: format!("{} (Sparring)", sp.agent.name),
                    elo: sp.meta.elo,
                    grimoire: sp.agent.grimoire.clone(),
                });
                self.generation = sp.meta.generation;
                self.total_env_steps = sp.meta.total_env_steps;
                self.ppo_updates = sp.meta.ppo_updates;
                self.sensei_pretrained = sp.meta.sensei_pretrained;
                self.active_checkpoint_name = fname;
                self.global_lr = sp.agent.rl_cfg.lr;
                self.global_entropy_coef = sp.agent.rl_cfg.entropy_coef;
                Ok(sp.meta)
            }
            CheckpointPayload::FullLeague(mut lp) => {
                for (ag, adam) in lp.agents.iter_mut().zip(lp.adam_states.into_iter()) {
                    let pc = ag.policy.param_count();
                    if !reset_optimizer && adam.m.len() == pc && adam.v.len() == pc {
                        ag.policy.adam_m = adam.m;
                        ag.policy.adam_v = adam.v;
                        ag.policy.adam_t = adam.t;
                    } else {
                        ag.policy.adam_m = vec![0.0; pc];
                        ag.policy.adam_v = vec![0.0; pc];
                        ag.policy.adam_t = 0;
                    }
                }
                self.agents = lp.agents;
                self.hall_of_fame = lp.hall_of_fame;
                self.generation = lp.meta.generation;
                self.total_env_steps = lp.meta.total_env_steps;
                self.ppo_updates = lp.meta.ppo_updates;
                self.sensei_pretrained = lp.meta.sensei_pretrained;
                self.elo_history = lp.elo_history;
                self.weave_totals = lp.weave_totals;
                self.rune_usage_totals = [0; 40]; for (i, &v) in lp.rune_usage_totals.iter().take(40).enumerate() { self.rune_usage_totals[i] = v; }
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
                Ok(lp.meta)
            }
        }
    }

    /// Atomically saves both `models/autosave_league.rfv2` and `models/best_elo.rfv2`.
    pub fn autosave_default(&self) -> Result<(), String> {
        let _ = std::fs::create_dir_all("models");
        self.save_full_league_rfv2(
            "autosave_league",
            "Automatic league checkpoint",
            "models/autosave_league.rfv2",
        )?;
        let best_idx = self.top_agent_index();
        self.save_single_model_rfv2(
            best_idx,
            &format!("best_elo ({})", self.agents[best_idx].name),
            "Top Elo champion model",
            "models/best_elo.rfv2",
        )?;
        Ok(())
    }

    pub fn run_sensei_warmup(&mut self, episodes: usize, steps_per_ep: usize) {
        let pop = self.agents.len();
        let max_len = self.curriculum_max_runes();
        let mut all_trs: Vec<TransitionV2> = Vec::with_capacity(episodes * steps_per_ep);
        let mut obs = SpatialObservation::default();
        for ep in 0..episodes {
            let seed = self.rng.gen();
            let biome = Biome::ALL[ep % Biome::ALL.len()];
            let mut sim = SimState::new(seed, ArenaMode::Duel1v1, biome);
            sim.max_live_buffer_len = max_len;
            let a0 = ep % pop;
            let mut h = [0.0_f32; GRU_DIM_V2];
            let mut inputs = [MageInput::default(); 2];
            for _ in 0..steps_per_ep {
                if sim.round_over {
                    break;
                }
                let snap = RewardSnapshot::from_sim(&sim, 0);
                build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
                let mask = compute_live_action_mask(&sim, 0);
                let act0 = sensei_action(&sim, 0);
                let act1 = sensei_action(&sim, 1);
                let fwd = self.agents[a0].policy.forward(&obs, &h);
                inputs[0] = act0.to_mage_input(sim.mages[0].x, sim.mages[0].y);
                inputs[1] = act1.to_mage_input(sim.mages[1].x, sim.mages[1].y);
                sim.step_with_inputs(&inputs);
                let cur = RewardSnapshot::from_sim(&sim, 0);
                let won = sim.winner_team == Some(sim.mages[0].team);
                let draw = sim.round_over && sim.winner_team.is_none();
                let r = compute_step_reward(&snap, &cur, sim.round_over, won, draw);
                all_trs.push(TransitionV2 {
                    spatial_pool: fwd.spatial_pool,
                    scalar: obs.scalar,
                    h_prev: h,
                    mask,
                    action: act0,
                    log_prob: -3.5,
                    value: fwd.value,
                    reward: r,
                    done: sim.round_over || !cur.alive,
                });
                h = fwd.gru_cache.h;
            }
        }
        self.total_env_steps += all_trs.len() as u64;
        if all_trs.len() >= 16 {
            let cfg = RlConfig {
                epochs: 2,
                minibatch_size: 128,
                ..Default::default()
            };
            for a in &mut self.agents {
                self.last_ppo_stats = a.policy.ppo_update(&all_trs, &cfg);
            }
        }
        self.sensei_pretrained = true;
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

    pub fn run_parallel_training_round(&mut self, num_arenas: usize, steps_per_arena: usize) {
        self.apply_global_hyperparams();
        let pop = self.agents.len();
        let max_len = self.curriculum_max_runes();
        let tmode = self.train_mode;
        let mut matchups: Vec<([usize; 4], u64, Biome)> = Vec::with_capacity(num_arenas);
        for a in 0..num_arenas {
            let mut ids = [0usize; 4];
            for k in 0..4 {
                ids[k] = self.rng.gen_range(0..pop);
            }
            let biome = Biome::ALL[a % Biome::ALL.len()];
            matchups.push((ids, self.rng.gen(), biome));
        }

        let policies: Vec<SpatialGRUActorCritic> =
            self.agents.iter().map(|a| a.policy.clone()).collect();

        let results: Vec<(
            [usize; 4],
            Vec<(usize, TransitionV2)>,
            Option<usize>,
            [u32; 6],
            [u32; 40],
            u64,
            u64,
            [u32; 4],
        )> = matchups
            .par_iter()
            .map(|&(ids, seed, biome)| {
                let arena_mode = match tmode {
                    TrainMode::Ffa4 => ArenaMode::Ffa4,
                    TrainMode::Bo3_1v1 | TrainMode::VsSensei => ArenaMode::Duel1v1,
                };
                let mut sim = SimState::new(seed, arena_mode, biome);
                sim.max_live_buffer_len = max_len;
                let n_slots = sim.mages.len().min(4);
                let mut local_rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x9E3779B9);
                let mut h = [[0.0_f32; GRU_DIM_V2]; 4];
                let mut transitions = Vec::with_capacity(steps_per_arena * n_slots);
                let mut inputs = [MageInput::default(); 4];
                let mut snaps = [RewardSnapshot::default(); 4];
                let mut obs = SpatialObservation::default();

                for _ in 0..steps_per_arena {
                    if sim.round_over {
                        break;
                    }
                    let mut pools = [[0.0_f32; crate::rl::spatial::SPATIAL_POOL_DIM]; 4];
                    let mut scalars = [[0.0_f32; crate::rl::spatial::SCALAR_OBS_DIM]; 4];
                    let mut masks = [LiveActionMask::default(); 4];
                    let mut acts = [DualHandAction::default(); 4];
                    let mut lps = [0.0_f32; 4];
                    let mut vals = [0.0_f32; 4];
                    let h_prev = h;

                    for slot in 0..n_slots {
                        snaps[slot] = RewardSnapshot::from_sim(&sim, slot);
                        if tmode == TrainMode::VsSensei && slot == 1 {
                            let act = sensei_action(&sim, slot);
                            inputs[slot] = act.to_mage_input(sim.mages[slot].x, sim.mages[slot].y);
                            continue;
                        }
                        build_spatial_observation_into(&sim, slot, false, 0, 0, &mut obs);
                        masks[slot] = compute_live_action_mask(&sim, slot);
                        let (act, lp, val, h_new, pool) = policies[ids[slot]].sample_action(
                            &obs,
                            &h_prev[slot],
                            &masks[slot],
                            &mut local_rng,
                        );
                        pools[slot] = pool;
                        scalars[slot] = obs.scalar;
                        acts[slot] = act;
                        lps[slot] = lp;
                        vals[slot] = val;
                        h[slot] = h_new;
                        inputs[slot] = act.to_mage_input(sim.mages[slot].x, sim.mages[slot].y);
                    }

                    sim.step_with_inputs(&inputs[..n_slots]);

                    for slot in 0..n_slots {
                        if tmode == TrainMode::VsSensei && slot == 1 {
                            continue;
                        }
                        let cur = RewardSnapshot::from_sim(&sim, slot);
                        let won = sim.winner_team == Some(sim.mages[slot].team);
                        let draw = sim.round_over && sim.winner_team.is_none();
                        let reward = compute_step_reward(&snaps[slot], &cur, sim.round_over, won, draw);
                        transitions.push((
                            ids[slot],
                            TransitionV2 {
                                spatial_pool: pools[slot],
                                scalar: scalars[slot],
                                h_prev: h_prev[slot],
                                mask: masks[slot],
                                action: acts[slot],
                                log_prob: lps[slot],
                                value: vals[slot],
                                reward,
                                done: sim.round_over || !cur.alive,
                            },
                        ));
                    }
                }

                let winner_slot = sim.winner_team.map(|t| t as usize);
                let mut mage_weaves = [0u32; 4];
                for s in 0..n_slots {
                    mage_weaves[s] = sim.mages[s].weaves;
                }
                (
                    ids,
                    transitions,
                    winner_slot,
                    sim.weave_counts,
                    sim.rune_usage_counts,
                    sim.total_live_spell_len,
                    sim.total_live_casts,
                    mage_weaves,
                )
            })
            .collect();

        let mut per_agent: Vec<Vec<TransitionV2>> = vec![Vec::new(); pop];
        let mut reward_sum = 0.0_f32;
        let mut reward_cnt = 0usize;
        let mut sensei_games = 0usize;
        let mut sensei_wins = 0usize;
        for (ids, trs, winner_slot, wc, rusage, slen, scasts, mweaves) in results {
            let slot_div = match tmode {
                TrainMode::Ffa4 => 4,
                TrainMode::Bo3_1v1 => 2,
                TrainMode::VsSensei => 1,
            };
            self.total_env_steps += (trs.len() / slot_div).max(1) as u64;
            if tmode == TrainMode::VsSensei {
                sensei_games += 1;
                if winner_slot == Some(0) {
                    sensei_wins += 1;
                }
            }
            for k in 0..6 {
                self.weave_totals[k] += wc[k];
            }
            for k in 0..40 {
                self.rune_usage_totals[k] += rusage[k];
            }
            self.total_live_spell_len += slen;
            self.total_live_casts += scasts;
            for s in 0..4 {
                self.agents[ids[s]].matches += 1;
                self.agents[ids[s]].total_weaves += mweaves[s];
            }
            if let Some(ws) = winner_slot {
                if ws < 4 {
                    let win_id = ids[ws];
                    self.agents[win_id].wins += 1;
                    self.update_multiagent_elo(&ids, ws);
                }
            }
            for (aid, tr) in trs {
                reward_sum += tr.reward;
                reward_cnt += 1;
                per_agent[aid].push(tr);
            }
        }

        for (aid, batch) in per_agent.into_iter().enumerate() {
            if batch.len() >= 16 {
                let cfg = self.agents[aid].rl_cfg.clone();
                let stats = self.agents[aid].policy.ppo_update(&batch, &cfg);
                self.last_ppo_stats = stats;
            }
        }

        self.generation += 1;
        self.ppo_updates += 1;
        for a in &mut self.agents {
            a.generation = self.generation;
        }
        if self.generation % 3 == 0 {
            self.pbt_evolve_step();
        }
        if sensei_games > 0 {
            self.last_sensei_winrate = sensei_wins as f32 / sensei_games as f32;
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

        let top_elo = self.agents.iter().map(|a| a.elo).fold(0.0_f32, f32::max);
        let avg_elo = self.agents.iter().map(|a| a.elo).sum::<f32>() / (self.agents.len() as f32);
        self.elo_history.push((self.generation, top_elo, avg_elo));
    }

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
        });
        if self.hall_of_fame.len() > 24 {
            self.hall_of_fame.remove(0);
        }

        let max_runes = self.curriculum_max_runes();
        let replace_count = (self.agents.len() / 4).max(1);
        for k in 0..replace_count {
            let weak_id = order[self.agents.len() - 1 - k];
            let parent_a = order[k % replace_count];
            let parent_b = order[(k + 1) % replace_count.max(2).min(self.agents.len())];

            let parent_name = self.agents[parent_a].name.clone();
            let mut child_grimoire = if self.rng.gen_bool(0.5) {
                Grimoire::crossover(
                    &self.agents[parent_a].grimoire,
                    &self.agents[parent_b].grimoire,
                    &mut self.rng,
                )
            } else {
                self.agents[parent_a].grimoire.clone()
            };
            child_grimoire = child_grimoire.mutate(&mut self.rng, max_runes);

            let parent_policy = self.agents[parent_a].policy.clone();
            let mut child_cfg = self.agents[parent_a].rl_cfg.clone();
            let lr_mult = if self.rng.gen_bool(0.5) { 1.2 } else { 0.82 };
            child_cfg.lr = (child_cfg.lr * lr_mult).clamp(5e-5, 1e-3);
            child_cfg.entropy_coef = (child_cfg.entropy_coef * 0.98).clamp(0.003, 0.04);

            self.agents[weak_id].policy = parent_policy;
            self.agents[weak_id].grimoire = child_grimoire;
            self.agents[weak_id].rl_cfg = child_cfg;
            self.agents[weak_id].elo = (self.agents[parent_a].elo + 1000.0) * 0.5;
            self.agents[weak_id].name = self.name_gen.next_descendant(&parent_name);
            self.agents[weak_id].generation = self.generation;
        }
    }
}
