use crate::rl::obs::{compute_step_reward, DualHandAction, RewardSnapshot};
use crate::rl::ppo::{PpoStats, RlConfig};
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

#[derive(Debug, Clone)]
pub struct LeagueManager {
    pub agents: Vec<LeagueAgent>,
    pub hall_of_fame: Vec<HallOfFameEntry>,
    pub generation: u32,
    pub total_env_steps: u64,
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
        let pop = self.agents.len();
        let max_len = self.curriculum_max_runes();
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
                let mut sim = SimState::new(seed, ArenaMode::Ffa4, biome);
                sim.max_live_buffer_len = max_len;
                let mut local_rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x9E3779B9);
                let mut h = [[0.0_f32; GRU_DIM_V2]; 4];
                let mut transitions = Vec::with_capacity(steps_per_arena * 4);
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

                    for slot in 0..4 {
                        snaps[slot] = RewardSnapshot::from_sim(&sim, slot);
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

                    sim.step_with_inputs(&inputs);

                    for slot in 0..4 {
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
                let mage_weaves = [
                    sim.mages[0].weaves,
                    sim.mages[1].weaves,
                    sim.mages[2].weaves,
                    sim.mages[3].weaves,
                ];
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
        for (ids, trs, winner_slot, wc, rusage, slen, scasts, mweaves) in results {
            self.total_env_steps += (trs.len() / 4) as u64;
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
        for a in &mut self.agents {
            a.generation = self.generation;
        }
        if self.generation % 3 == 0 {
            self.pbt_evolve_step();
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
