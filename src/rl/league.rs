use crate::rl::obs::{
    build_observation, compute_action_mask, compute_step_reward, DualHandAction, RewardSnapshot,
};
use crate::rl::ppo::{PolicyNet, PpoStats, RlConfig, Transition, HIDDEN_DIM};
use crate::runes::{Grimoire, OffHandMode};
use crate::sim::{ArenaMode, Biome, MageInput, SimState, MAGE_MAX_HP, WORLD_W};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Tactical Sensei bot for Phase 0 (Sensei Dojo): avoids abysses, aims smoothly, uses Guard defense & Converge weaving.
pub fn sensei_action(sim: &SimState, mage_id: usize) -> DualHandAction {
    let Some(me) = sim.mages.get(mage_id) else {
        return DualHandAction::default();
    };
    if !me.alive {
        return DualHandAction::default();
    }

    // Find nearest living enemy
    let mut best_d2 = f32::MAX;
    let mut target = None;
    for m in &sim.mages {
        if !m.alive || m.id == mage_id || (sim.mode == ArenaMode::Team2v2 && m.team == me.team) {
            continue;
        }
        let d2 = (m.x - me.x).powi(2) + (m.y - me.y).powi(2);
        if d2 < best_d2 {
            best_d2 = d2;
            target = Some((m.x, m.y));
        }
    }

    let (tx, ty) = target.unwrap_or((WORLD_W * 0.5, 800.0));
    let dx = tx - me.x;
    let dy = ty - me.y;
    let dist = (dx * dx + dy * dy).sqrt().max(1.0);

    // Stay away from side abysses, keep mid-range combat spacing
    let mut move_dir = 1u8;
    if me.x < 420.0 {
        move_dir = 2;
    } else if me.x > WORLD_W - 420.0 {
        move_dir = 0;
    } else if dist > 460.0 {
        move_dir = if dx > 0.0 { 2 } else { 0 };
    } else if dist < 170.0 {
        move_dir = if dx > 0.0 { 0 } else { 2 };
    }

    let floor_ahead = sim
        .terrain
        .is_solid_world(me.x + (move_dir as f32 - 1.0) * 55.0, me.y + 42.0);
    let jump = u8::from(!floor_ahead && me.grounded || dy < -180.0 && me.grounded);

    let mask = compute_action_mask(sim, mage_id);
    let threatened = sim.projectiles.iter().any(|p| {
        p.owner != mage_id && (p.x - me.x).powi(2) + (p.y - me.y).powi(2) < 220.0 * 220.0
    });

    let mut main_hand = 0u8;
    let mut off_hand = 0u8;
    let mut off_hand_mode = OffHandMode::Converge;

    if (threatened || me.hp < MAGE_MAX_HP * 0.55) && mask.off_hand[2] {
        off_hand = 2;
        off_hand_mode = OffHandMode::Guard;
    } else if mask.main_hand[1] && mask.off_hand[1] {
        // Simultaneous dual-cast weaving!
        main_hand = 1;
        off_hand = 1;
        off_hand_mode = OffHandMode::Converge;
    } else if mask.main_hand[1] {
        main_hand = 1;
    } else if mask.main_hand[2] {
        main_hand = 2;
    } else if mask.off_hand[1] {
        off_hand = 1;
    }

    DualHandAction {
        aim_dx: (dx / dist).clamp(-1.0, 1.0),
        aim_dy: (dy / dist).clamp(-1.0, 1.0),
        move_dir,
        jump,
        main_hand,
        off_hand,
        off_hand_mode,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeagueAgent {
    pub id: usize,
    pub name: String,
    pub elo: f32,
    pub wins: u32,
    pub matches: u32,
    pub total_weaves: u32,
    pub grimoire: Grimoire,
    pub rl_cfg: RlConfig,
    pub policy: PolicyNet,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HallOfFameEntry {
    pub generation: u32,
    pub name: String,
    pub elo: f32,
    pub grimoire: Grimoire,
}

#[derive(Debug, Clone)]
pub struct LeagueManager {
    pub agents: Vec<LeagueAgent>,
    pub hall_of_fame: Vec<HallOfFameEntry>,
    pub generation: u32,
    pub total_env_steps: u64,
    pub elo_history: Vec<(u32, f32, f32)>, // (gen, top_elo, avg_elo)
    pub weave_totals: [u32; 6],
    pub last_ppo_stats: PpoStats,
    pub rng: Xoshiro256PlusPlus,
}

impl LeagueManager {
    pub fn new(pop_size: usize, seed: u64) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let presets = Grimoire::presets();
        let mut agents = Vec::with_capacity(pop_size);
        for i in 0..pop_size.max(4) {
            let mut g = presets[i % presets.len()].clone();
            if i >= presets.len() {
                g = g.mutate(&mut rng, 4);
                g.name = format!("Adept-{:02}", i + 1);
            }
            agents.push(LeagueAgent {
                id: i,
                name: format!("Mage-{:02} ({})", i + 1, g.name),
                elo: 1000.0,
                wins: 0,
                matches: 0,
                total_weaves: 0,
                grimoire: g,
                rl_cfg: RlConfig::default(),
                policy: PolicyNet::new(&mut rng),
            });
        }
        Self {
            agents,
            hall_of_fame: Vec::new(),
            generation: 0,
            total_env_steps: 0,
            elo_history: vec![(0, 1000.0, 1000.0)],
            weave_totals: [0; 6],
            last_ppo_stats: PpoStats::default(),
            rng,
        }
    }

    /// Arcane Curriculum: auto-expands allowed Grimoire spell length with Elo!
    pub fn curriculum_max_runes(&self) -> usize {
        let top_elo = self
            .agents
            .iter()
            .map(|a| a.elo)
            .fold(1000.0_f32, f32::max);
        if top_elo < 1100.0 {
            3
        } else if top_elo < 1250.0 {
            4
        } else if top_elo < 1400.0 {
            6
        } else {
            8
        }
    }

    /// Runs `num_arenas` parallel 4-Mage FFA arenas via Rayon, collects transitions, updates Elo & PPO!
    pub fn run_parallel_training_round(&mut self, num_arenas: usize, steps_per_arena: usize) {
        let pop = self.agents.len();
        let mut matchups: Vec<([usize; 4], u64, Biome)> = Vec::with_capacity(num_arenas);
        for a in 0..num_arenas {
            let mut ids = [0usize; 4];
            for k in 0..4 {
                ids[k] = self.rng.gen_range(0..pop);
            }
            let biome = Biome::ALL[a % Biome::ALL.len()];
            matchups.push((ids, self.rng.gen(), biome));
        }

        let policies: Vec<PolicyNet> = self.agents.iter().map(|a| a.policy.clone()).collect();
        let grimoires: Vec<Grimoire> = self.agents.iter().map(|a| a.grimoire.clone()).collect();

        let results: Vec<(
            [usize; 4],
            Vec<(usize, Transition)>,
            Option<usize>,
            [u32; 6],
            [u32; 4],
        )> = matchups
            .par_iter()
            .map(|&(ids, seed, biome)| {
                let mut sim = SimState::new(seed, ArenaMode::Ffa4, biome);
                let mut local_rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x9E3779B9);
                for slot in 0..4 {
                    sim.mages[slot].set_grimoire(grimoires[ids[slot]].clone());
                }
                let mut h = [[0.0_f32; HIDDEN_DIM]; 4];
                let mut transitions = Vec::with_capacity(steps_per_arena * 4);
                let mut inputs = [MageInput::default(); 4];
                let mut snaps = [RewardSnapshot::default(); 4];

                for _ in 0..steps_per_arena {
                    if sim.round_over {
                        break;
                    }
                    let mut obs_step = [[0.0_f32; crate::rl::OBS_DIM]; 4];
                    let mut masks = [crate::rl::ActionMask::default(); 4];
                    let mut acts = [DualHandAction::default(); 4];
                    let mut lps = [0.0_f32; 4];
                    let mut vals = [0.0_f32; 4];
                    let h_prev = h;

                    for slot in 0..4 {
                        snaps[slot] = RewardSnapshot::from_sim(&sim, slot);
                        obs_step[slot] = build_observation(&sim, slot);
                        masks[slot] = compute_action_mask(&sim, slot);
                        let (act, lp, val, h_new) = policies[ids[slot]].sample_action(
                            &obs_step[slot],
                            &h_prev[slot],
                            &masks[slot],
                            &mut local_rng,
                        );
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
                            Transition {
                                obs: obs_step[slot],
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
                (ids, transitions, winner_slot, sim.weave_counts, mage_weaves)
            })
            .collect();

        // Aggregate transitions per agent & update multi-agent Elo
        let mut per_agent: Vec<Vec<Transition>> = vec![Vec::new(); pop];
        for (ids, trs, winner_slot, wc, mweaves) in results {
            self.total_env_steps += (trs.len() / 4) as u64;
            for k in 0..6 {
                self.weave_totals[k] += wc[k];
            }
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

        // Run PPO updates for agents that collected trajectories
        for (aid, batch) in per_agent.into_iter().enumerate() {
            if batch.len() >= 16 {
                let cfg = self.agents[aid].rl_cfg.clone();
                let stats = self.agents[aid].policy.ppo_update(&batch, &cfg);
                self.last_ppo_stats = stats;
            }
        }

        self.generation += 1;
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

    /// Population-Based Training (PBT): bottom 25% copy & mutate from top 25% + archive Hall of Fame.
    pub fn pbt_evolve_step(&mut self) {
        let mut order: Vec<usize> = (0..self.agents.len()).collect();
        order.sort_by(|&a, &b| self.agents[b].elo.total_cmp(&self.agents[a].elo));

        // Record top champion in Hall of Fame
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
            self.agents[weak_id].name =
                format!("Gen{}-M{:02}", self.generation, weak_id + 1);
        }
    }
}
