pub mod league;
pub mod obs;
pub mod ppo;

pub use league::{
    scan_models_dir, sensei_action, FighterController, HallOfFameEntry, LeagueAgent, LeagueManager,
    LiveTournament, ModelSnapshot, TournamentMatch,
};
pub use obs::{
    build_observation, build_observation_into, compute_action_mask, compute_step_reward,
    ActionMask, DualHandAction, RewardSnapshot, OBS_DIM, OBS_MAGE_BASE, OBS_MAGE_LOS_OFFSET,
    OBS_RAYS_BASE, OBS_RAY_MAX_DIST,
};
pub use ppo::{
    fast_tanh, sigmoid, softmax2, softmax3, ForwardOut, GruCache, GruCell, LinearLayer, PolicyNet,
    PpoStats, RlConfig, Transition, CHECKPOINT_VERSION, HIDDEN_DIM,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{ArenaMode, Biome, SimState};
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    #[test]
    fn fast_tanh_and_sigmoid_accuracy_under_1e4() {
        for i in -600..=600 {
            let x = (i as f32) * 0.01;
            let err_t = (fast_tanh(x) - x.tanh()).abs();
            let err_s = (sigmoid(x) - (1.0 / (1.0 + (-x).exp()))).abs();
            assert!(err_t < 1e-4, "fast_tanh err {err_t} at x={x}");
            assert!(err_s < 1e-4, "fast_sigmoid err {err_s} at x={x}");
        }
    }


    #[test]
    fn test_sensei_v2_los_and_counter_weaving() {
        let mut sim = SimState::new(33, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim.terrain.cells.fill(crate::sim::Material::Empty);
        sim.mages[0].x = 800.0;
        sim.mages[0].y = 600.0;
        sim.mages[1].x = 1100.0;
        sim.mages[1].y = 600.0;

        // 1. Enemy is Wet -> Sensei weaves Lightning on Main Hand!
        sim.mages[1].statuses.wet = 4.0;
        sim.mages[0].main_buf.push_rune(crate::runes::Rune::Bolt, 8);
        sim.mages[0].main_buf.channel_cd = 0;
        let act_wet = sensei_action(&sim, 0);
        assert!(act_wet.is_live_rune_act);
        assert_eq!(act_wet.main_hand, (crate::runes::Rune::Lightning as u8) + 3);

        // 2. Self is Burning -> Sensei weaves Self -> Cleanse on Off Hand!
        sim.mages[0].statuses.burning = 3.0;
        sim.mages[0].off_buf.push_rune(crate::runes::Rune::SelfCast, 8);
        sim.mages[0].off_buf.channel_cd = 0;
        let act_burn = sensei_action(&sim, 0);
        assert_eq!(act_burn.off_hand, (crate::runes::Rune::Cleanse as u8) + 3);

        // 3. Blocked by wall at long distance -> Sensei holds mana (main_hand == 0) while navigating!
        sim.mages[0].main_buf.clear();
        sim.mages[1].x = 1600.0;
        sim.terrain.fill_rect(260, 100, 275, 220, crate::sim::Material::Stone);
        let act_wall = sensei_action(&sim, 0);
        assert_eq!(act_wall.main_hand, 0, "Sensei should not blindly spam mana into a distant wall");
    }

    #[test]
    fn test_obs_detects_wall_and_los() {
        let mut sim = SimState::new(77, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim.terrain.cells.fill(crate::sim::Material::Empty);
        sim.mages[0].x = 800.0;
        sim.mages[0].y = 600.0;
        sim.mages[1].x = 1000.0;
        sim.mages[1].y = 600.0;

        // Place a solid stone wall directly between mage 0 and mage 1 at x=880..920
        sim.terrain
            .fill_rect(220, 120, 230, 180, crate::sim::Material::Stone);
        let obs_blocked = build_observation(&sim, 0);
        assert_eq!(
            obs_blocked[OBS_MAGE_BASE + OBS_MAGE_LOS_OFFSET],
            0.0,
            "Enemy LOS must be 0.0 when blocked by stone wall"
        );
        let ray_east = obs_blocked[OBS_RAYS_BASE];
        assert!(
            ray_east < 0.35 && ray_east > 0.15,
            "East terrain ray should accurately detect wall at ~0.24, got {ray_east}"
        );

        // Remove wall -> LOS must become 1.0 and East ray must be 1.0!
        sim.terrain
            .fill_rect(220, 120, 230, 180, crate::sim::Material::Empty);
        let obs_clear = build_observation(&sim, 0);
        assert_eq!(
            obs_clear[OBS_MAGE_BASE + OBS_MAGE_LOS_OFFSET],
            1.0,
            "Enemy LOS must be 1.0 when wall is removed"
        );
        assert_eq!(obs_clear[OBS_RAYS_BASE], 1.0);
    }

    #[test]
    fn test_free_grimoire_unique_names_model_snapshot_and_tournament() {
        let league = LeagueManager::new(8, 2026);
        let names: std::collections::HashSet<&str> =
            league.agents.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names.len(), 8, "All 8 league agents must have unique names");
        for a in &league.agents {
            for s in &a.grimoire.slots {
                assert!(s.compile().is_ok(), "Free random spell must compile");
            }
        }

        let snap = ModelSnapshot {
            name: league.agents[0].name.clone(),
            saved_at: "2026-12-06".into(),
            generation: 3,
            elo: 1240.0,
            total_steps: 5000,
            sensei_pretrained: true,
            grimoire: league.agents[0].grimoire.clone(),
            policy: league.agents[0].policy.clone(),
            file_path: None,
        };
        let tmp = std::env::temp_dir().join("runeforge_v11_test.rfmodel.json");
        snap.save_to_path(&tmp).expect("save snapshot");
        let loaded = ModelSnapshot::load_from_path(&tmp).expect("load snapshot");
        assert_eq!(loaded.name, snap.name);
        assert_eq!(loaded.elo, snap.elo);
        let _ = std::fs::remove_file(&tmp);

        let mut tourney = LiveTournament::start_from_league(&league);
        assert_eq!(tourney.matches.len(), 4);
        for _ in 0..7 {
            tourney.record_match_result(true, 120.0, 80.0, 2, 1);
            if tourney.active {
                tourney.advance_to_next_match();
            }
        }
        assert!(!tourney.active);
        assert!(tourney.champion_id.is_some());
        assert!(tourney.runner_up_id.is_some());
        assert!(tourney.third_place_id.is_some());
    }

    #[test]
    fn action_masking_gives_zero_probability_to_unavailable_slots() {
        let probs = softmax3([2.5, 9.0, -1.0], &[true, false, true]);
        assert_eq!(probs[1], 0.0, "Masked slot must have exact 0.0 probability");
        assert!((probs[0] + probs[2] - 1.0).abs() < 1e-5);

        let mut sim = SimState::new(12, ArenaMode::Ffa4, Biome::GrandMageSpire);
        sim.mages[0].cooldowns[0] = 1.2;
        sim.mages[0].mana = 2.0;
        let mask = compute_action_mask(&sim, 0);
        assert!(mask.main_hand[0]);
        assert!(!mask.main_hand[1]);
        assert!(!mask.main_hand[2]);
        assert!(!mask.off_hand[1]);
        assert!(!mask.off_hand[2]);
    }

    #[test]
    fn ppo_gru_forward_backward_is_finite_and_updates_weights() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(77);
        let mut net = PolicyNet::new(&mut rng);
        let w_before = net.fc_in.w[0];
        let mut batch = Vec::new();
        let mut h = [0.0_f32; HIDDEN_DIM];

        for i in 0..32 {
            let mut obs = [0.0_f32; OBS_DIM];
            obs[0] = (i as f32) * 0.02;
            obs[7] = 0.8;
            let mask = ActionMask {
                main_hand: [true, true, false],
                off_hand: [true, true, true],
            };
            let (act, lp, val, h_next) = net.sample_action(&obs, &h, &mask, &mut rng);
            assert_ne!(act.main_hand, 2, "Masked action must never be sampled");
            batch.push(Transition {
                obs,
                h_prev: h,
                mask,
                action: act,
                log_prob: lp,
                value: val,
                reward: if i % 5 == 0 { 0.5 } else { -0.02 },
                done: i == 31,
            });
            h = h_next;
        }

        let cfg = RlConfig {
            epochs: 2,
            minibatch_size: 16,
            ..Default::default()
        };
        let stats = net.ppo_update(&batch, &cfg);
        assert!(stats.policy_loss.is_finite());
        assert!(stats.value_loss.is_finite());
        assert!(stats.entropy.is_finite());
        assert!(stats.grad_norm.is_finite());
        assert_ne!(net.fc_in.w[0], w_before, "Weights must update after PPO step");
    }

    #[test]
    fn league_parallel_rollout_pbt_and_checkpoint_roundtrip() {
        let mut league = LeagueManager::new(4, 101);
        league.run_parallel_training_round(2, 30);
        assert!(league.total_env_steps > 0);
        league.pbt_evolve_step();
        assert!(!league.hall_of_fame.is_empty());

        let tmp = std::env::temp_dir().join("runeforge_test_ckpt.json");
        league.agents[0].policy.save_checkpoint(&tmp).expect("save ckpt");
        let loaded = PolicyNet::load_checkpoint(&tmp).expect("load ckpt");
        assert_eq!(loaded.fc_in.w.len(), league.agents[0].policy.fc_in.w.len());
        let _ = std::fs::remove_file(&tmp);
    }
}
