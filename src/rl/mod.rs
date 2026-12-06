pub mod league;
pub mod obs;
pub mod ppo;

pub use league::{sensei_action, HallOfFameEntry, LeagueAgent, LeagueManager};
pub use obs::{
    build_observation, build_observation_into, compute_action_mask, compute_step_reward,
    ActionMask, DualHandAction, RewardSnapshot, OBS_DIM,
};
pub use ppo::{fast_tanh, 
    sigmoid, softmax2, softmax3, ForwardOut, GruCache, GruCell, LinearLayer, PolicyNet, PpoStats,
    RlConfig, Transition, CHECKPOINT_VERSION, HIDDEN_DIM,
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
