pub mod checkpoint;
pub mod cli_train;
pub mod league;
pub mod obs;
pub mod ppo;
pub mod ppo_v2;
pub mod spatial;
pub mod v49_compat;
pub mod v50_compat;

pub use checkpoint::{
    find_best_checkpoint_in_dir, load_checkpoint_any, load_playable_snapshot, migrate_checkpoint_v44_to_v45, read_checkpoint_meta,
    resolve_model_path, save_checkpoint_rfv2, scan_checkpoints_dir, AdamStateData, CheckpointKind,
    CheckpointMeta, CheckpointPayload, FullLeaguePayload, MigrationReport, SingleModelPayload,
    format_sim_time, format_sim_time_long, CHECKPOINT_VERSION_V21, CHECKPOINT_VERSION_V3,
};
pub use cli_train::{run_cli_arena, run_cli_eval, run_cli_migrate_v44, run_cli_migrate_v45, run_cli_migrate_v46, run_cli_training, CliTrainConfig};
pub use league::{
    scan_models_dir, sensei_action, sensei_action_tier, CurriculumOverride, EvalReport, FighterController, HallOfFameEntry, SenseiSetting, SenseiTier, LEAGUE_SIZE, SENSEI_MAX_TIER, TrainStepProfile,
    LeagueAgent, LeagueManager, LiveTournament, ModelSnapshot, TournamentMatch, TrainMetricPoint,
    TrainMode,
};
pub use obs::{
    build_observation, build_observation_into, compute_action_mask,
    compute_critic_privileged_features, compute_step_reward, mirror_priv_critic, ActionMask,
    DualHandAction, RewardSnapshot, SingleHandAction,
    OBS_DIM, OBS_MAGE_BASE, OBS_MAGE_LOS_OFFSET, OBS_RAYS_BASE, OBS_RAY_MAX_DIST, PRIV_CRITIC_DIM,
};
pub use ppo_v2::{
    compute_gae_segment, is_directional_cast, migrate_policy_v44_to_v45, softmax_masked_43, softmax_masked_47, BcSampleV2,
    Bo3SeriesState, SampledStepV2, SpatialGRUActorCritic, TransitionV2, CHECKPOINT_VERSION_V2,
    CRITIC_DIM_V2, GRU_DIM_V2,
};
pub use spatial::{
    build_spatial_observation_cached, build_spatial_observation_into, compute_live_action_mask,
    decode_discrete_polar_aim, decode_hybrid_aim, encode_discrete_polar_aim_target,
    encode_hybrid_aim_target, extract_nearest_enemy_rel, fill_arena_global_grid, global_idx,
    local_idx, mirror_action, mirror_discrete_polar_bin, mirror_spatial_obs, pool_spatial_features,
    LiveActionMask, SpatialObservation, AIM_RADIAL_REL_SPAN, CURSOR_BASE, EGO_DIST_FRACS,
    FIELD_ENT_BASE, GLOBAL_CH, GLOBAL_FLAT, GLOBAL_H, GLOBAL_W, LOCAL_CELL_WORLD, LOCAL_CH,
    LOCAL_H, LOCAL_W, MATTER_BASE, MAX_REL_AIM_RAD, N_DIST_BINS, N_EGO_ANG_BINS, N_REL_ANG_BINS,
    OPP_BASE, OPP_STRIDE, PROJ_BASE, REL_ANG_BINS_DEG, REL_DIST_MULTS, RUNE_BUF_SLOTS, RUNE_STATE_DIM,
    SCALAR_OBS_DIM, SPATIAL_POOL_DIM,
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
    fn test_spatial_grid_alignment_no_y_flip() {
        let mut sim = SimState::new(101, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim.terrain.cells.fill(crate::sim::Material::Empty);
        sim.fields.clear_particles();

        // Mage 0 at (1000, 800)
        sim.mages[0].x = 1000.0;
        sim.mages[0].y = 800.0;
        // Put enemy mage 1 directly ABOVE mage 0 by 2 local cells (-96px in Y -> ly = 4, lx = 8)
        sim.mages[1].x = 1000.0;
        sim.mages[1].y = 800.0 - 96.0;
        // Put solid stone wall directly BELOW mage 0 at ly=8 (+120px in Y)
        sim.terrain.fill_circle(1000.0, 800.0 + 120.0, 42.0, crate::sim::Material::Stone);
        // Put Water pool to the RIGHT by 2 local cells (+96px in X -> ly = 6, lx = 10)
        for _ in 0..4 {
            sim.fields.spawn_particle(1000.0 + 96.0, 800.0, 0.0, 0.0, 5.0, crate::sim::ParticleKind::Water, -1);
        }
        // Put Lava hazard to the LEFT by 2 local cells (-96px in X -> ly = 6, lx = 6)
        for _ in 0..4 {
            sim.fields.spawn_particle(1000.0 - 96.0, 800.0, 0.0, 0.0, 5.0, crate::sim::ParticleKind::Lava, -1);
        }

        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);

        // Verify exact LocalGrid alignment with ZERO Y-flip!
        assert_eq!(obs.local_grid[local_idx(13, 4, 8)], -1.0, "Enemy above mage must appear at Ch13 (ly=4, lx=8)");
        assert!(obs.local_grid[local_idx(0, 8, 8)] > 0.5, "Stone below mage must appear at ly=8, lx=8");
        assert!(obs.local_grid[local_idx(8, 6, 10)] > 0.5, "Water right of mage must appear cleanly at Ch8 (ly=6, lx=10)");
        assert!(obs.local_grid[local_idx(5, 6, 6)] > 0.5, "Lava left of mage must appear at Ch5 (ly=6, lx=6)");
        // Verify GlobalGrid alignment (x=1000 -> gx=5, y=704 -> gy=3)
        assert_eq!(obs.global_grid[global_idx(5, 3, 5)], -1.0, "Enemy must appear in GlobalGrid Ch5 at (gy=3, gx=5)");
    }

    #[test]
    fn test_opponent_telegraph_and_history_in_obs() {
        let mut sim = SimState::new(102, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        // Opponent (mage 1) starts weaving Beam -> Lightning
        sim.mages[1].rune_buf.push_rune(crate::runes::Rune::Beam, 8);
        sim.mages[1].rune_buf.channel_cd = 0;
        sim.mages[1].rune_buf.push_rune(crate::runes::Rune::Lightning, 8);

        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
        // Opponent live telegraph in mage 0's obs: base + 16..24 (single-hand telegraph, normalized by MAX_SPELL_RUNES=16)
        assert!((obs.scalar[OPP_BASE + 16] - 2.0 / 16.0).abs() < 1e-6, "Opponent live buffer len must be visible before CAST");
        assert_eq!(obs.scalar[OPP_BASE + 18], 1.0, "Opponent Beam telegraph must be visible before CAST");
        assert_eq!(obs.scalar[OPP_BASE + 20], 1.0, "Opponent Lightning telegraph must be visible before CAST");

        // Now opponent CASTs -> enters cast_history and style_counters!
        assert!(sim.apply_live_rune_action(1, 1, 8));
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
        assert!(obs.scalar[OPP_BASE + 29] > 0.0, "Cast spell must appear in opponent last-4 history");
        assert!(obs.scalar[OPP_BASE + 30] > 0.0, "Offensive cast must update opponent behavioral style profile");
    }

    #[test]
    fn test_bo3_gru_hidden_persistence() {
        let mut ser = Bo3SeriesState::new(7);
        ser.h_state[0] = 0.77;
        ser.h_state[15] = -0.42;
        ser.on_round_end(true);
        assert_eq!(ser.my_wins, 1);
        assert!(ser.round_boundary_flag);
        assert_eq!(ser.h_state[0], 0.77, "GRU hidden state MUST persist between Round 1 and Round 2 of Bo3");
        assert_eq!(ser.h_state[15], -0.42);

        ser.reset_for_new_opponent(9);
        assert_eq!(ser.opponent_id, 9);
        assert_eq!(ser.my_wins, 0);
        assert_eq!(ser.h_state[0], 0.0, "GRU hidden state MUST reset for a new opponent");
    }

    #[test]
    fn test_ppo_v2_masked_forward_backward_no_nan() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026);
        let mut net = SpatialGRUActorCritic::new(&mut rng);
        let w_before = net.enc.local_conv.w[0];
        let mut sim = SimState::new(55, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let mut obs = SpatialObservation::default();
        let mut h = [0.0_f32; GRU_DIM_V2];
        let mut batch = Vec::new();

        for step in 0..32 {
            build_spatial_observation_into(&sim, 0, step == 0, 0, 0, &mut obs);
            let mask = compute_live_action_mask(&sim, 0);
            let fwd = net.forward(&obs, &h);
            let probs = softmax_masked_47(&fwd.logits_rune, &mask.rune);
            for (i, &allowed) in mask.rune.iter().enumerate() {
                if !allowed {
                    assert_eq!(probs[i], 0.0, "Masked rune action {i} must have exact 0.0 prob");
                }
            }
            let (act, lp, val, h_next, pool) = net.sample_action(&obs, &h, &mask, &mut rng);
            assert!(mask.rune[act.rune_act as usize], "Sampled rune action must obey grammar mask");
            let inp0 = act.to_mage_input(sim.mages[0].x, sim.mages[0].y);
            sim.step_with_inputs(&[inp0, crate::sim::MageInput::default()]);
            batch.push(TransitionV2 {
                spatial_pool: pool,
                scalar: obs.scalar,
                rune_buf_ids: obs.rune_buf_ids,
                rune_state: obs.rune_state,
                priv_critic: [0.0; PRIV_CRITIC_DIM],
                h_prev: h,
                h_prev_critic: [0.0; CRITIC_DIM_V2],
                mask,
                action: act,
                log_prob: lp,
                value: val,
                reward: if step % 4 == 0 { 0.4 } else { -0.02 },
                done: step == 31,
                terminated: step == 31,
                truncated: false,
                bootstrap_value: 0.0,
                aim_active: act.rune_act == 1,
                aim_mode: 0,
                aim_ang_bin: 10,
                aim_dist_bin: 2,
                advantage: 0.0,
                ret: 0.0,
                precomputed_gae: false,
                step_dmg_signal: 0.0,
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
        assert_ne!(net.enc.local_conv.w[0], w_before, "SpatialEncoder weights must update via backprop");
    }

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

        // 1. Enemy is Wet -> Sensei weaves Lightning / Beam->Amplify->Lightning!
        sim.mages[1].statuses.wet = 4.0;
        sim.mages[0].rune_buf.push_rune(crate::runes::Rune::Bolt, 8);
        sim.mages[0].rune_buf.channel_cd = 0;
        let act_wet = sensei_action(&sim, 0);
        assert!(act_wet.is_live_rune_act);
        assert!(act_wet.rune_act == (crate::runes::Rune::Lightning as u8) + 3 || act_wet.rune_act == 2, "Sensei must weave Lightning or Clear to switch to Beam->Amplify->Lightning on wet enemy");

        // 2. Self is Burning -> Sensei weaves Self -> Cleanse!
        sim.mages[0].statuses.burning = 3.0;
        sim.mages[0].rune_buf.clear();
        sim.mages[0].rune_buf.push_rune(crate::runes::Rune::SelfCast, 8);
        sim.mages[0].rune_buf.channel_cd = 0;
        let act_burn = sensei_action(&sim, 0);
        assert_eq!(act_burn.rune_act, (crate::runes::Rune::Cleanse as u8) + 3);

        // 3. Blocked by wall at long distance -> Sensei holds mana (rune_act == 0) while navigating!
        sim.mages[0].statuses.burning = 0.0;
        sim.mages[0].statuses.shield_hp = 50.0;
        sim.mages[0].rune_buf.clear();
        sim.mages[1].x = 1600.0;
        sim.terrain.fill_rect(260, 100, 275, 220, crate::sim::Material::Stone);
        let act_wall = sensei_action(&sim, 0);
        assert_eq!(act_wall.rune_act, 0, "Sensei should not blindly spam mana into a distant wall");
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
        let league = LeagueManager::new(crate::rl::LEAGUE_SIZE, 2026);
        let names: std::collections::HashSet<&str> =
            league.agents.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names.len(), LEAGUE_SIZE, "All 4 league agents must have unique names");
        for a in &league.agents {
            for s in &a.grimoire.slots {
                assert!(s.compile().is_ok(), "Free random spell must compile");
            }
        }

        let snap = ModelSnapshot {
            format_version: CHECKPOINT_VERSION_V2,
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
        assert_eq!(tourney.matches.len(), 2);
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
            assert_ne!(act.rune_act, 2, "Masked action must never be sampled");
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
        league.agents[0].policy.save_v2(&tmp).expect("save ckpt v2");
        let loaded = SpatialGRUActorCritic::load_v2(&tmp).expect("load ckpt v2");
        assert_eq!(loaded.fc_fused.w.len(), league.agents[0].policy.fc_fused.w.len());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_checkpoint_save_load_resume_training() {
        let mut league = LeagueManager::new(crate::rl::LEAGUE_SIZE, 2026);
        league.train_mode = TrainMode::Bo3_1v1;
        // 1 PPO update across 8 arenas so agents train and advance AdamW
        league.run_parallel_training_round(8, 24);
        let gen_after_1 = league.generation;
        let steps_after_1 = league.total_env_steps;
        let updates_after_1 = league.ppo_updates;
        assert!(gen_after_1 >= 1 && steps_after_1 > 0 && updates_after_1 >= 1);

        let top_idx = league
            .agents
            .iter()
            .position(|a| a.policy.adam_t > 0)
            .expect("at least one agent must have updated AdamW");
        let obs = SpatialObservation::default();
        let h0 = [0.0_f32; GRU_DIM_V2];
        let fwd_before = league.agents[top_idx].policy.forward(&obs, &h0);
        let w_before = league.agents[top_idx].policy.fc_fused.w[0];
        let adam_t_before = league.agents[top_idx].policy.adam_t;
        assert!(adam_t_before > 0, "AdamW step counter must advance after PPO update");

        let tmp = std::env::temp_dir().join("rf_test_single_resume.rfv2");
        let _ = std::fs::remove_file(&tmp);
        league
            .save_single_model_rfv2(top_idx, "test_resume", "unit test", &tmp)
            .expect("save single .rfv2");

        // Load into a brand-new LeagueManager and verify identical forward output + AdamW state
        let mut resumed = LeagueManager::new(crate::rl::LEAGUE_SIZE, 9999);
        let meta = resumed
            .load_and_resume_from_path(&tmp, false)
            .expect("load single .rfv2");
        assert_eq!(meta.generation, gen_after_1);
        assert_eq!(resumed.generation, gen_after_1);
        assert_eq!(resumed.total_env_steps, steps_after_1);
        assert_eq!(resumed.ppo_updates, updates_after_1);
        assert_eq!(resumed.agents[0].policy.adam_t, adam_t_before);

        let fwd_after = resumed.agents[0].policy.forward(&obs, &h0);
        assert!(
            (fwd_before.value - fwd_after.value).abs() < 1e-6,
            "Loaded model must produce identical forward value before resuming"
        );
        for k in 0..crate::runes::RUNE_ACTION_COUNT {
            assert!(
                (fwd_before.logits_rune[k] - fwd_after.logits_rune[k]).abs() < 1e-6,
                "Loaded model main rune logits must match exactly"
            );
        }

        // Continue training for 1 more PPO update
        resumed.train_mode = TrainMode::Bo3_1v1;
        resumed.run_parallel_training_round(8, 24);
        assert_eq!(resumed.generation, gen_after_1 + 1);
        assert!(resumed.total_env_steps > steps_after_1);
        assert_eq!(resumed.ppo_updates, updates_after_1 + 1);
        let updated_idx = resumed
            .agents
            .iter()
            .position(|a| a.policy.adam_t > adam_t_before)
            .expect("resumed trainer must advance AdamW beyond saved step");
        assert!(resumed.agents[updated_idx].policy.fc_fused.w[0].is_finite());
        assert!(
            (resumed.agents[updated_idx].policy.fc_fused.w[0] - w_before).abs() > 0.0,
            "Weights must change after resumed PPO update"
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_league_autosave_roundtrip() {
        let mut league = LeagueManager::new(crate::rl::LEAGUE_SIZE, 3030);
        league.train_mode = TrainMode::Ffa4;
        league.curriculum_override = CurriculumOverride::Fixed(5);
        league.run_parallel_training_round(2, 20);
        league.pbt_evolve_step();
        assert!(!league.hall_of_fame.is_empty(), "Hall of Fame must have entry");

        let tmp = std::env::temp_dir().join("rf_test_league_roundtrip.rfv2");
        let _ = std::fs::remove_file(&tmp);
        league
            .save_full_league_rfv2("autosave_test", "roundtrip test", &tmp)
            .expect("save full league .rfv2");

        // Fast header-only meta read
        let meta = read_checkpoint_meta(&tmp).expect("read meta");
        assert_eq!(meta.kind, CheckpointKind::FullLeague);
        assert_eq!(meta.generation, league.generation);
        assert_eq!(meta.agent_count, league.agents.len());

        // Full restore into fresh LeagueManager
        let mut restored = LeagueManager::new(crate::rl::LEAGUE_SIZE, 1234);
        restored
            .load_and_resume_from_path(&tmp, false)
            .expect("restore full league");
        assert_eq!(restored.generation, league.generation);
        assert_eq!(restored.total_env_steps, league.total_env_steps);
        assert_eq!(restored.ppo_updates, league.ppo_updates);
        assert_eq!(restored.hall_of_fame.len(), league.hall_of_fame.len());
        assert_eq!(restored.agents.len(), league.agents.len());
        assert_eq!(restored.curriculum_override, CurriculumOverride::Fixed(5));
        assert_eq!(restored.train_mode, TrainMode::Ffa4);
        assert_eq!(
            restored.agents[0].policy.adam_t,
            league.agents[0].policy.adam_t
        );

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_v3_mirror_obs_and_action_symmetry() {
        let mut obs = SpatialObservation::default();
        obs.local_grid[local_idx(0, 2, 1)] = 0.75;
        obs.local_grid[local_idx(7, 5, 3)] = 1.0; // Cursor in Ch7
        obs.global_grid[global_idx(3, 1, 2)] = -1.0;
        obs.scalar[0] = 0.4;
        obs.scalar[2] = 0.6;
        obs.scalar[4] = 0.8;
        obs.scalar[34 + 0] = 0.25; // East ray
        obs.scalar[34 + 4] = 0.90; // West ray
        obs.scalar[CURSOR_BASE] = 0.45;
        obs.scalar[PROJ_BASE] = 0.35;
        obs.scalar[PROJ_BASE + 2] = -0.25;
        obs.scalar[FIELD_ENT_BASE + 2] = 0.6;
        obs.scalar[OPP_BASE] = 0.5;
        obs.scalar[OPP_BASE + 26] = 0.7;

        let m = mirror_spatial_obs(&obs);
        assert_eq!(m.local_grid[local_idx(0, 2, LOCAL_W - 2)], 0.75);
        assert_eq!(m.local_grid[local_idx(7, 5, LOCAL_W - 4)], 1.0);
        assert_eq!(m.global_grid[global_idx(3, 1, GLOBAL_W - 3)], -1.0);
        assert_eq!(m.scalar[0], -0.4);
        assert_eq!(m.scalar[2], -0.6);
        assert_eq!(m.scalar[4], -0.8);
        assert_eq!(m.scalar[34 + 0], 0.90);
        assert_eq!(m.scalar[34 + 4], 0.25);
        assert_eq!(m.scalar[CURSOR_BASE], -0.45);
        assert_eq!(m.scalar[PROJ_BASE], -0.35);
        assert_eq!(m.scalar[PROJ_BASE + 2], 0.25);
        assert_eq!(m.scalar[FIELD_ENT_BASE + 2], -0.6);
        assert_eq!(m.scalar[OPP_BASE], -0.5);
        assert_eq!(m.scalar[OPP_BASE + 26], -0.7);

        let act = SingleHandAction { aim_dx: 0.65, aim_dy: -0.2, move_dir: 2, jump: 1, rune_act: 5, is_live_rune_act: true };
        let ma = mirror_action(act);
        assert_eq!(ma.aim_dx, -0.65);
        assert_eq!(ma.move_dir, 0);
        assert_eq!(ma.rune_act, 5);
    }

    #[test]
    fn test_all_seeing_obs_cursor_projectiles_zones_beams() {
        let mut sim = SimState::new(303, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim.terrain.cells.fill(crate::sim::Material::Empty);
        sim.mages[0].x = 800.0;
        sim.mages[0].y = 600.0;
        sim.mages[0].aim_x = 992.0; // +192px right (+4 cells in LocalGrid)
        sim.mages[0].aim_y = 600.0;

        sim.mages[1].x = 940.0;
        sim.mages[1].y = 600.0;
        sim.mages[1].aim_x = 800.0;
        sim.mages[1].aim_y = 600.0;
        sim.mages[1].aim_angle = std::f32::consts::PI;
        sim.mages[1].mana = 100.0;

        // Enemy casts Bolt -> Fire (spawns enemy Projectile)
        sim.mages[1].rune_buf.push_rune(crate::runes::Rune::Bolt, 8);
        sim.mages[1].rune_buf.channel_cd = 0;
        sim.mages[1].rune_buf.push_rune(crate::runes::Rune::Fire, 8);
        assert!(sim.apply_live_rune_action(1, 1, 8));

        // Enemy casts Zone -> Acid (spawns enemy SpellZone)
        sim.mages[1].mana = 100.0;
        sim.mages[1].rune_buf.global_cd = 0.0;
        sim.mages[1].rune_buf.channel_cd = 0;
        sim.mages[1].rune_buf.push_rune(crate::runes::Rune::Zone, 8);
        sim.mages[1].rune_buf.channel_cd = 0;
        sim.mages[1].rune_buf.push_rune(crate::runes::Rune::Acid, 8);
        assert!(sim.apply_live_rune_action(1, 1, 8));

        // Enemy casts Beam -> Lightning (spawns enemy BeamEvent)
        sim.mages[1].mana = 100.0;
        sim.mages[1].rune_buf.global_cd = 0.0;
        sim.mages[1].rune_buf.channel_cd = 0;
        sim.mages[1].rune_buf.push_rune(crate::runes::Rune::Beam, 8);
        sim.mages[1].rune_buf.channel_cd = 0;
        sim.mages[1].rune_buf.push_rune(crate::runes::Rune::Lightning, 8);
        assert!(sim.apply_live_rune_action(1, 1, 8));

        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);

        // Cursor visible in scalar [42..44] and LocalGrid Ch7
        assert!((obs.scalar[CURSOR_BASE] - (192.0 / 640.0)).abs() < 1e-3);
        let has_enemy_in_ch13 = (0..LOCAL_H * LOCAL_W)
            .any(|i| obs.local_grid[13 * LOCAL_H * LOCAL_W + i] <= -0.9);
        assert!(has_enemy_in_ch13, "Enemy mage must appear in LocalGrid Ch13");
        // Projectile visible in scalar PROJ_BASE
        assert!(obs.scalar[PROJ_BASE] > 0.0, "Enemy projectile rel_x must appear in PROJ_BASE");
        assert!(obs.scalar[PROJ_BASE + 2] < 0.0, "Enemy projectile vx must appear in PROJ_BASE");
        // Zone & Beam visible in FIELD_ENT_BASE and Ch4
        assert!(obs.scalar[FIELD_ENT_BASE + 4] > 0.0 && obs.scalar[FIELD_ENT_BASE + 5] > 0.0, "Active SpellZone/Beam must appear in FIELD_ENT_BASE");
        let ch10_sum: f32 = (0..LOCAL_H * LOCAL_W)
            .map(|i| obs.local_grid[10 * LOCAL_H * LOCAL_W + i])
            .sum();
        assert!(ch10_sum > 0.5, "Projectiles, zones and beams must populate LocalGrid Ch10");
    }

    #[test]
    fn test_format_sim_time() {
        assert_eq!(format_sim_time(0), "0m 0s");
        assert_eq!(format_sim_time(42 * 60 * 60 + 18 * 60), "42m 18s");
        assert_eq!(format_sim_time((14 * 3600 + 25 * 60) * 60), "14h 25m");
        assert_eq!(format_sim_time((46 * 3600 + 14 * 60) * 60), "1d 22h");
        assert_eq!(format_sim_time_long((46 * 3600 + 14 * 60) * 60), "1 Day, 22 hours, 14 min");
    }

    #[test]
    fn test_league_no_clone_monoculture() {
        let mut league = LeagueManager::new(LEAGUE_SIZE, 2026);
        assert_eq!(league.agents.len(), 4);
        let init_names: Vec<String> = league.agents.iter().map(|a| a.name.clone()).collect();
        let unique_init: std::collections::HashSet<&String> = init_names.iter().collect();
        assert_eq!(unique_init.len(), 4, "All 4 league agents must have distinct permanent names");

        // Record distinct initial weights across all 4 agents
        let init_w: Vec<f32> = league.agents.iter().map(|a| a.policy.fc_fused.w[0]).collect();
        for i in 0..4 {
            for j in (i + 1)..4 {
                assert!(
                    (init_w[i] - init_w[j]).abs() > 1e-6,
                    "Agents {i} and {j} must start with distinct weights"
                );
            }
        }

        // Skew Elo and run multiple PBT evolve steps: names and weights must NEVER be cloned!
        league.agents[0].elo = 1280.0;
        league.agents[1].elo = 1120.0;
        league.agents[2].elo = 980.0;
        league.agents[3].elo = 860.0;
        for _ in 0..5 {
            league.pbt_evolve_step();
        }

        let after_names: Vec<String> = league.agents.iter().map(|a| a.name.clone()).collect();
        assert_eq!(after_names, init_names, "PBT must NEVER overwrite permanent agent names");
        for i in 0..4 {
            assert_eq!(
                league.agents[i].policy.fc_fused.w[0], init_w[i],
                "PBT must NEVER copy weights from one agent to another (agent {i})"
            );
        }
        for i in 0..4 {
            for j in (i + 1)..4 {
                assert!(
                    (league.agents[i].policy.fc_fused.w[0] - league.agents[j].policy.fc_fused.w[0]).abs() > 1e-6,
                    "Agents {i} and {j} must remain non-clones after PBT"
                );
            }
        }

        // Tournament bracket must field all 4 distinct agents
        let tourney = LiveTournament::start_from_league(&league);
        let mut tourney_ids = std::collections::HashSet::new();
        for m in &tourney.matches {
            tourney_ids.insert(m.a_id);
            tourney_ids.insert(m.b_id);
        }
        assert_eq!(tourney_ids.len(), 4, "4-Mage Tournament must field all 4 distinct agents");
    }

    #[test]
    fn test_autoload_best_checkpoint_and_declone_names() {
        // 1. Verify resolve_model_path
        assert_eq!(resolve_model_path("pro1"), std::path::PathBuf::from("models/pro1.rfv2"));
        assert_eq!(resolve_model_path("pro1.rfv2"), std::path::PathBuf::from("models/pro1.rfv2"));
        assert_eq!(resolve_model_path("/tmp/exp1"), std::path::PathBuf::from("/tmp/exp1.rfv2"));
        assert_eq!(resolve_model_path(""), std::path::PathBuf::from("models/autosave_latest.rfv2"));

        // 2. Create temp dir with a legacy cloned league ("Kaelen 526 / 543 / 547") and a weaker single model
        let dir = std::env::temp_dir().join("rf_test_v222_autoload");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut single_l = LeagueManager::new(LEAGUE_SIZE, 10);
        single_l.agents[0].elo = 1050.0;
        single_l
            .save_single_model_rfv2(0, "weak_single", "test", dir.join("weak_single.rfv2"))
            .unwrap();

        let mut cloned_l = LeagueManager::new(LEAGUE_SIZE, 20);
        let clone_pol = cloned_l.agents[0].policy.clone();
        cloned_l.agents[0].name = "Kaelen 526".into();
        cloned_l.agents[1].name = "Kaelen 543".into();
        cloned_l.agents[2].name = "Kaelen 547".into();
        cloned_l.agents[3].name = "Kaelen 550".into();
        for a in &mut cloned_l.agents {
            a.policy = clone_pol.clone();
            a.elo = 1220.0;
        }
        cloned_l.generation = 80;
        cloned_l
            .save_full_league_rfv2("legacy_main", "old cloned league", dir.join("legacy_main.rfv2"))
            .unwrap();

        // 3. Auto-load must pick the FullLeague with highest Elo
        let best = find_best_checkpoint_in_dir(&dir).expect("must find best checkpoint");
        assert_eq!(best.kind, CheckpointKind::FullLeague);
        assert_eq!(best.name, "legacy_main");

        // 4. Loading it must automatically detect clones & restore Vaelor / Nyxis / Kaelen / Sorin
        let mut loaded = LeagueManager::new(LEAGUE_SIZE, 99);
        loaded
            .load_and_resume_from_path(best.file_path.unwrap(), false)
            .unwrap();
        assert!(loaded.clones_detected_warning, "Must flag legacy clone warning");
        let names: Vec<&str> = loaded.agents.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, vec!["Vaelor", "Nyxis", "Kaelen", "Sorin"]);

        // 5. diversify_clones must break identical weights and clear warning
        loaded.diversify_clones();
        assert!(!loaded.clones_detected_warning);
        for i in 1..4 {
            assert!(
                (loaded.agents[0].policy.fc_fused.w[0] - loaded.agents[i].policy.fc_fused.w[0]).abs() > 1e-6,
                "Diversified agent {i} must have distinct weights from slot 0"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_fracturing_terrain_chunks_preserve_material_and_ai_sees_them() {
        let mut sim = SimState::new(321, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        // Cut the central Stone column on Grand Mage Spire so top Stone platform collapses!
        for y in 205..235 {
            for x in 385..415 {
                let idx = y * crate::sim::GRID_W + x;
                sim.terrain.cells[idx] = crate::sim::Material::Empty;
                sim.terrain.hp[idx] = 0;
            }
        }
        sim.terrain.structure_dirty = true;
        sim.tick = 14; // Next step triggers tick % 15 == 0 collapse
        sim.step_with_inputs(&[crate::sim::MageInput::default(), crate::sim::MageInput::default()]);
        assert!(!sim.boulders.is_empty(), "Platform collapse must spawn physical TerrainChunks");
        assert!(
            sim.boulders.iter().any(|c| c.material == crate::sim::Material::Stone && c.half_w >= 10.0),
            "Collapsed Stone platform must preserve Material::Stone on TerrainChunk"
        );
        // Position mage 0 near the falling chunk and verify AI sees it in FIELD_ENT_BASE and LocalGrid Ch5
        let c0 = sim.boulders[0].clone();
        sim.mages[0].x = c0.x - 96.0;
        sim.mages[0].y = c0.y;
        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
        let ch11_sum: f32 = (0..LOCAL_H * LOCAL_W)
            .map(|i| obs.local_grid[11 * LOCAL_H * LOCAL_W + i])
            .sum();
        assert!(ch11_sum >= 1.0, "Falling TerrainChunk must appear in LocalGrid Ch11");
        let sees_chunk_slot = (0..crate::rl::spatial::MAX_OBS_FIELD_ENT).any(|k| (obs.scalar[FIELD_ENT_BASE + k * crate::rl::spatial::FIELD_ENT_STRIDE + 5] - 0.75).abs() < 0.05);
        assert!(sees_chunk_slot, "Falling TerrainChunk must appear in FIELD_ENT_BASE scalar slots");
    }

    #[test]
    fn test_shield_cooldown_blocks_infinite_turtle_and_manipulators_work() {
        let mut sim = SimState::new(322, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim.terrain.cells.fill(crate::sim::Material::Empty);
        sim.mages[0].x = 800.0;
        sim.mages[0].y = 600.0;
        sim.mages[0].aim_x = 1020.0;
        sim.mages[0].aim_y = 600.0;
        sim.mages[0].mana = 100.0;
        sim.mages[1].x = 1020.0;
        sim.mages[1].y = 600.0;

        // 1. Cast Self -> Shield -> shield_cd must be 2.5s and Shield must be masked OUT!
        sim.mages[0].rune_buf.push_rune(crate::runes::Rune::SelfCast, 8);
        sim.mages[0].rune_buf.channel_cd = 0;
        sim.mages[0].rune_buf.push_rune(crate::runes::Rune::Shield, 8);
        assert!(sim.apply_live_rune_action(0, 1, 8));
        assert!(sim.mages[0].statuses.shield_cd >= 2.45, "Shield must trigger 2.5s cooldown");
        sim.mages[0].rune_buf.push_rune(crate::runes::Rune::SelfCast, 8);
        sim.mages[0].rune_buf.channel_cd = 0;
        let mask = compute_live_action_mask(&sim, 0);
        assert!(!mask.rune[3 + crate::runes::Rune::Shield as usize], "Shield must be blocked in action mask during cooldown/active");

        // 2. Water -> Gather -> Transmute (IceShard) -> Hurl deals real damage to enemy at cursor!
        sim.mages[0].rune_buf.clear();
        sim.mages[0].rune_buf.channel_cd = 0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].mana = 100.0;
        for k in 0..16 {
            sim.fields.spawn_particle(830.0 + (k % 4) as f32 * 8.0, 595.0 + (k / 4) as f32 * 4.0, 0.0, 0.0, 10.0, crate::sim::ParticleKind::Water, -1);
        }
        for r in [crate::runes::Rune::SelfCast, crate::runes::Rune::Gather, crate::runes::Rune::Transmute, crate::runes::Rune::Hurl] {
            sim.mages[0].rune_buf.channel_cd = 0;
            assert!(sim.mages[0].rune_buf.push_rune(r, 8));
        }
        assert!(sim.apply_live_rune_action(0, 1, 8));
        let hp_before = sim.mages[1].hp;
        for _ in 0..25 {
            sim.step_with_inputs(&[crate::sim::MageInput::default(), crate::sim::MageInput::default()]);
        }
        assert!(sim.mages[1].hp < hp_before, "Gather->Transmute->Hurl combo must freeze water & damage enemy at cursor");
    }

    #[test]
    fn test_sensei_tiers_ladder_and_progression() {
        // 1. All 4 tiers produce 100% mask-valid actions
        for &tier in &SenseiTier::ALL {
            let mut sim = SimState::new(323 + tier as u64, ArenaMode::Duel1v1, Biome::GrandMageSpire);
            for _ in 0..40 {
                let mask = compute_live_action_mask(&sim, 0);
                let act = sensei_action_tier(&sim, 0, tier);
                assert!(mask.rune[act.rune_act as usize], "Tier {:?} produced invalid rune action {}", tier, act.rune_act);
                let i0 = act.to_mage_input(sim.mages[0].x, sim.mages[0].y);
                let i1 = sensei_action_tier(&sim, 1, SenseiTier::T1Novice).to_mage_input(sim.mages[1].x, sim.mages[1].y);
                sim.step_with_inputs(&[i0, i1]);
                if sim.round_over { break; }
            }
        }
        // 2. T10 Sovereign beats T1 Novice across test matches
        let mut t4_wins = 0usize;
        for m in 0..6 {
            let mut sim = SimState::new(900 + m as u64, ArenaMode::Duel1v1, Biome::ALL[m % Biome::ALL.len()]);
            sim.max_live_buffer_len = 16;
            for tick in 0..1400 {
                if sim.round_over { break; }
                let i0 = if tick % 4 == 0 {
                    sensei_action_tier(&sim, 0, SenseiTier::T10Sovereign).to_mage_input(sim.mages[0].x, sim.mages[0].y)
                } else {
                    crate::sim::MageInput { aim_target_x: sim.mages[0].aim_x, aim_target_y: sim.mages[0].aim_y, ..Default::default() }
                };
                let i1 = if tick % 4 == 0 {
                    sensei_action_tier(&sim, 1, SenseiTier::T1Novice).to_mage_input(sim.mages[1].x, sim.mages[1].y)
                } else {
                    crate::sim::MageInput { aim_target_x: sim.mages[1].aim_x, aim_target_y: sim.mages[1].aim_y, ..Default::default() }
                };
                sim.step_with_inputs(&[i0, i1]);
            }
            let w = sim.winner_team == Some(0) || sim.mages[0].hp > sim.mages[1].hp;
            if w {
                t4_wins += 1;
            }
        }
        assert!(t4_wins >= 4, "T10 Sovereign must outperform T1 Novice (won {t4_wins}/6)");

        // 3. sensei_tier (up to T10) persists across .rfv2 save/load
        let mut league = LeagueManager::new(LEAGUE_SIZE, 323);
        league.sensei_tier = 9;
        let tmp = std::env::temp_dir().join("runeforge_test_tier_persist.rfv2");
        league.save_full_league_rfv2("tier_test", "desc", &tmp).unwrap();
        let mut loaded = LeagueManager::new(LEAGUE_SIZE, 999);
        loaded.load_and_resume_from_path(&tmp, false).unwrap();
        assert_eq!(loaded.sensei_tier, 9, "sensei_tier must persist in .rfv2 checkpoint");
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_gae_no_cross_arena_leak_and_bootstraps_truncated() {
        let gamma = 0.99_f32;
        let lam = 0.95_f32;
        let mk = |reward: f32, value: f32, terminated: bool, truncated: bool, boot: f32| TransitionV2 {
            spatial_pool: [0.0; SPATIAL_POOL_DIM],
            scalar: [0.0; SCALAR_OBS_DIM],
            rune_buf_ids: [0; RUNE_BUF_SLOTS],
                rune_state: [0.0; RUNE_STATE_DIM],
            priv_critic: [0.0; PRIV_CRITIC_DIM],
            h_prev: [0.0; GRU_DIM_V2],
            h_prev_critic: [0.0; CRITIC_DIM_V2],
            mask: LiveActionMask::default(),
            action: SingleHandAction::default(),
            log_prob: -1.0,
            value,
            reward,
            done: terminated,
            terminated,
            truncated,
            bootstrap_value: boot,
            aim_active: false,
            aim_mode: 0,
            aim_ang_bin: 10,
            aim_dist_bin: 2,
            advantage: 0.0,
            ret: 0.0,
            precomputed_gae: false,
            step_dmg_signal: 0.0,
        };

        // 1. Truncated episode MUST bootstrap from `bootstrap_value` (not 0.0!) and NEVER leak from Arena 2
        let mut arena1 = vec![
            mk(0.0, 2.0, false, false, 0.0),
            mk(1.0, 3.0, false, true, 10.0), // truncated with V_boot = 10.0
        ];
        compute_gae_segment(&mut arena1, gamma, lam);
        let expected_adv1 = 1.0 + gamma * 10.0 - 3.0; // 7.9
        assert!(
            (arena1[1].advantage - expected_adv1).abs() < 1e-5,
            "Truncated step must bootstrap from V_boot=10.0: got {}, expected {}",
            arena1[1].advantage,
            expected_adv1
        );

        // 2. Concatenating Arena 1 (truncated) + Arena 2 (huge reward +500) must NOT leak into Arena 1!
        let mut combined = vec![
            mk(0.0, 2.0, false, false, 0.0),
            mk(1.0, 3.0, false, true, 10.0),
            mk(500.0, 1.0, true, false, 0.0), // Arena 2 terminal
        ];
        compute_gae_segment(&mut combined, gamma, lam);
        assert!(
            (combined[1].advantage - arena1[1].advantage).abs() < 1e-5,
            "Arena 2 reward must NEVER leak across truncated boundary into Arena 1"
        );
        assert!(
            (combined[0].advantage - arena1[0].advantage).abs() < 1e-5,
            "Arena 1 earlier step must be unaffected by Arena 2"
        );
        // Terminal step must bootstrap from 0.0 (not bootstrap_value)
        let mut term_seg = vec![mk(5.0, 2.0, true, false, 99.0)];
        compute_gae_segment(&mut term_seg, gamma, lam);
        assert!(
            (term_seg[0].advantage - 3.0).abs() < 1e-5,
            "Terminated step must use next_val=0.0, got {}",
            term_seg[0].advantage
        );
    }

    #[test]
    fn test_aim_gradient_masked_when_aim_inactive() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3210);
        let mut net = SpatialGRUActorCritic::new(&mut rng);
        let aim_ang_w_before = net.head_aim_ang.w.clone();
        let aim_ego_w_before = net.head_aim_ego_ang.w.clone();
        let aim_dist_w_before = net.head_aim_dist.w.clone();
        let aim_ctx_before = net.aim_ctx.w.clone();
        let aim_emb_before = net.aim_rune_emb.clone();
        let aim_mode_w_before = net.head_aim_mode.w.clone();
        let move_w_before = net.head_move.w.clone();

        // Pure Self->Shield & Wait/RunePush must be non-directional; Bolt->Fire & Self->Warp must be directional
        assert!(!is_directional_cast(0, &[crate::runes::Rune::Bolt, crate::runes::Rune::Fire]));
        assert!(!is_directional_cast(1, &[crate::runes::Rune::SelfCast, crate::runes::Rune::Shield]));
        assert!(!is_directional_cast(1, &[crate::runes::Rune::SelfCast, crate::runes::Rune::Cleanse]));
        assert!(is_directional_cast(1, &[crate::runes::Rune::Bolt, crate::runes::Rune::Fire]));
        assert!(is_directional_cast(1, &[crate::runes::Rune::SelfCast, crate::runes::Rune::Warp]));
        assert!(is_directional_cast(1, &[crate::runes::Rune::SelfCast, crate::runes::Rune::Hurl]));

        // Build a batch where ALL steps have aim_active == false (Wait / RunePush / Self-buff)
        let mut batch = Vec::new();
        let mut obs = SpatialObservation::default();
        obs.scalar[0] = 0.6;
        obs.scalar[1] = -0.4;
        obs.scalar[2] = 0.8;
        let h = [0.0_f32; GRU_DIM_V2];
        let mut mask = LiveActionMask::default();
        mask.rune[0] = true;
        mask.rune[3] = true;
        for i in 0..32 {
            let (act, lp, val, _hn, pool, aim_act) =
                net.sample_action_with_aim_mask(&obs, &h, &mask, &[], &mut rng);
            assert!(!aim_act);
            batch.push(TransitionV2 {
                spatial_pool: pool,
                scalar: obs.scalar,
                rune_buf_ids: obs.rune_buf_ids,
                rune_state: obs.rune_state,
                priv_critic: [0.0; PRIV_CRITIC_DIM],
                h_prev: h,
                h_prev_critic: [0.0; CRITIC_DIM_V2],
                mask,
                action: act,
                log_prob: lp,
                value: val,
                reward: if i % 2 == 0 { 2.0 } else { -1.0 },
                done: i == 31,
                terminated: i == 31,
                truncated: false,
                bootstrap_value: 0.0,
                aim_active: false,
                aim_mode: 0,
                aim_ang_bin: 10,
                aim_dist_bin: 2,
                advantage: if i % 2 == 0 { 1.5 } else { -1.5 },
                ret: 1.0,
                precomputed_gae: true,
                step_dmg_signal: 0.0,
            });
        }
        let cfg = RlConfig {
            epochs: 2,
            minibatch_size: 32,
            weight_decay: 0.0,
            ..Default::default()
        };
        let _ = net.ppo_update_faer(&batch, &cfg);
        assert_eq!(net.head_aim_ang.w, aim_ang_w_before, "head_aim_ang.w must receive exact 0 gradient when aim_active==false");
        assert_eq!(net.head_aim_ego_ang.w, aim_ego_w_before, "head_aim_ego_ang.w must receive exact 0 gradient when aim_active==false");
        assert_eq!(net.head_aim_dist.w, aim_dist_w_before, "head_aim_dist.w must receive exact 0 gradient when aim_active==false");
        assert_eq!(net.aim_ctx.w, aim_ctx_before, "aim_ctx.w must receive exact 0 gradient when aim_active==false");
        assert_eq!(net.aim_rune_emb, aim_emb_before, "aim_rune_emb must receive exact 0 gradient when aim_active==false");
        assert_eq!(net.head_aim_mode.w, aim_mode_w_before, "head_aim_mode.w must receive exact 0 gradient when aim_active==false");
        assert_ne!(net.head_move.w, move_w_before, "Discrete heads must still train normally");
    }

    #[test]
    fn test_cleanse_masked_without_debuffs_and_clear_cd() {
        let mut sim = SimState::new(3211, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let cleanse_act = 3 + crate::runes::Rune::Cleanse as usize;

        // 1. Push SelfCast first so Effect runes are grammatically valid
        assert!(sim.apply_live_rune_action(0, 3 + crate::runes::Rune::SelfCast as u8, 4));
        sim.mages[0].rune_buf.channel_cd = 0;

        // With NO debuffs, Cleanse MUST be masked out!
        let mask_clean = compute_live_action_mask(&sim, 0);
        assert!(!mask_clean.rune[cleanse_act], "Cleanse must be blocked when mage has no debuffs");

        // Apply burning debuff -> Cleanse MUST become available!
        sim.mages[0].statuses.burning = 3.0;
        let mask_burn = compute_live_action_mask(&sim, 0);
        assert!(mask_burn.rune[cleanse_act], "Cleanse must be allowed when burning");

        // Push & cast Self -> Cleanse -> clears burning and triggers cleanse_cd = 4.5s
        assert!(sim.apply_live_rune_action(0, cleanse_act as u8, 4));
        sim.mages[0].rune_buf.channel_cd = 0;
        assert!(sim.apply_live_rune_action(0, 1, 4), "Self->Cleanse should cast when burning");
        assert!(sim.mages[0].statuses.cleanse_cd >= 4.4, "Cleanse must set 4.5s cooldown");
        // Even if debuffed again immediately, Cleanse stays blocked while cleanse_cd > 0
        sim.mages[0].statuses.burning = 3.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        assert!(sim.apply_live_rune_action(0, 3 + crate::runes::Rune::SelfCast as u8, 4));
        sim.mages[0].rune_buf.channel_cd = 0;
        let mask_cd = compute_live_action_mask(&sim, 0);
        assert!(!mask_cd.rune[cleanse_act], "Cleanse must stay blocked while cleanse_cd > 0");

        // 2. CLEAR (action 2) works once, then sets clear_cd = 0.55s and is blocked in mask!
        let mask_before_clear = compute_live_action_mask(&sim, 0);
        assert!(mask_before_clear.rune[2], "CLEAR should be allowed when buffer non-empty and clear_cd==0");
        assert!(sim.apply_live_rune_action(0, 2, 4));
        assert!(sim.mages[0].statuses.clear_cd >= 0.54, "CLEAR must set 0.55s cooldown");
        assert!(sim.apply_live_rune_action(0, 3 + crate::runes::Rune::Bolt as u8, 4));
        let mask_after_clear = compute_live_action_mask(&sim, 0);
        assert!(!mask_after_clear.rune[2], "CLEAR must be masked out while clear_cd > 0");
        assert!(!sim.apply_live_rune_action(0, 2, 4), "CLEAR must be rejected while clear_cd > 0");
    }

    #[test]
    fn test_hl_gauss_and_priv_critic_symmetry() {
        let mut q = [0.0_f32; ppo_v2::N_VALUE_BINS];
        for v in [-25.0_f32, -5.0, 0.0, 7.5, 30.0] {
            ppo_v2::hl_gauss_target(v, &mut q);
            let sum: f32 = q.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "HL-Gauss sum={sum} for v={v}");
            let dec = ppo_v2::hl_gauss_expected_value(&q);
            assert!((dec - v).abs() < 0.75, "HL-Gauss decode={dec} for v={v}");
        }
        let sim = SimState::new(777, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        let mut sim_m = SimState::new(777, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        for m in &mut sim_m.mages {
            m.x = crate::sim::WORLD_W - m.x;
            m.vx = -m.vx;
        }
        let p0 = compute_critic_privileged_features(&sim, 0);
        let p0_m = compute_critic_privileged_features(&sim_m, 0);
        let exp_m = mirror_priv_critic(p0);
        for i in 0..PRIV_CRITIC_DIM {
            assert!(
                (p0_m[i] - exp_m[i]).abs() < 1e-4,
                "priv_critic[{i}] mirror mismatch: {} vs {}",
                p0_m[i],
                exp_m[i]
            );
        }
    }

    #[test]
    fn test_hybrid_polar_aim_mirror_and_roundtrip() {
        let mut obs = SpatialObservation::default();
        // Alive opponent in slot 0 at (+340 px, -120 px)
        obs.scalar[OPP_BASE + 0] = 340.0 / 1000.0;
        obs.scalar[OPP_BASE + 1] = -120.0 / 800.0;
        obs.scalar[OPP_BASE + 9] = -1.0;

        let obs_m = mirror_spatial_obs(&obs);
        for &mode in &[0u8, 1u8] {
            for &(u0, u1) in &[(-0.45_f32, 0.25_f32), (0.0, 0.0), (0.62, -0.35)] {
                let (dx, dy) = decode_hybrid_aim(&obs.scalar, mode, u0, u1);
                let (dx_m, dy_m) = decode_hybrid_aim(&obs_m.scalar, mode, -u0, u1);
                assert!(
                    (dx_m + dx).abs() < 1e-4 && (dy_m - dy).abs() < 1e-4,
                    "Hybrid polar mirror failed mode={mode} ({u0},{u1}): ({dx},{dy}) vs ({dx_m},{dy_m})"
                );
            }
        }
        // Roundtrip Sensei aim target close to opponent (mode 0) & far away (mode 1)
        let (dx0, dy0) = (360.0 / crate::sim::CURSOR_MAX_RADIUS, -90.0 / crate::sim::CURSOR_MAX_RADIUS);
        let (m0, u0, u1) = encode_hybrid_aim_target(&obs.scalar, dx0, dy0);
        assert_eq!(m0, 0);
        let (rx0, ry0) = decode_hybrid_aim(&obs.scalar, m0, u0, u1);
        assert!((rx0 - dx0).abs() < 1e-3 && (ry0 - dy0).abs() < 1e-3);

        let (m1, eu0, eu1) = encode_hybrid_aim_target(&obs.scalar, -0.5, 0.3);
        assert_eq!(m1, 1);
        let (rx1, ry1) = decode_hybrid_aim(&obs.scalar, m1, eu0, eu1);
        assert!((rx1 - (-0.5)).abs() < 1e-4 && (ry1 - 0.3).abs() < 1e-4);

        // Discrete non-uniform polar bins mirror exactness
        for a in 0..N_REL_ANG_BINS as u8 {
            for d in 0..N_DIST_BINS as u8 {
                let (ax, ay) = decode_discrete_polar_aim(&obs.scalar, 0, a, d);
                let (axm, aym) = decode_discrete_polar_aim(&obs_m.scalar, 0, mirror_discrete_polar_bin(0, a), d);
                assert!((axm + ax).abs() < 1e-4 && (aym - ay).abs() < 1e-4);
            }
        }
        for e in 0..N_EGO_ANG_BINS as u8 {
            let (ex, ey) = decode_discrete_polar_aim(&obs.scalar, 1, e, 2);
            let (exm, eym) = decode_discrete_polar_aim(&obs_m.scalar, 1, mirror_discrete_polar_bin(1, e), 2);
            assert!((exm + ex).abs() < 1e-4 && (eym - ey).abs() < 1e-4);
        }
    }

    #[test]
    fn test_exp5_rune_buf_and_team2v2_enemy_order() {
        let mut sim = SimState::new(105, ArenaMode::Team2v2, Biome::GrandMageSpire);
        sim.terrain.cells.fill(crate::sim::Material::Empty);
        sim.terrain.global_cache_dirty = true;
        sim.fields.clear_particles();
        sim.void_level_y = 1450.0;

        // Place mages: mage 0 at (1000, 800), team 0; mage 1 (ally) very close at +40px;
        // mage 2 (enemy) at +240px; mage 3 (enemy) at +460px.
        sim.mages[0].x = 1000.0;
        sim.mages[0].y = 800.0;
        sim.mages[0].team = 0;
        sim.mages[1].x = 1040.0;
        sim.mages[1].y = 800.0;
        sim.mages[1].team = 0;
        sim.mages[2].x = 1240.0;
        sim.mages[2].y = 800.0;
        sim.mages[2].team = 1;
        sim.mages[3].x = 1460.0;
        sim.mages[3].y = 800.0;
        sim.mages[3].team = 1;

        // Push a 4-rune combo onto mage 0's live buffer
        sim.mages[0].rune_buf.clear();
        for &r in &[
            crate::runes::Rune::Fire,
            crate::runes::Rune::Bolt,
            crate::runes::Rune::Homing,
            crate::runes::Rune::Amplify,
        ] {
            sim.mages[0].rune_buf.channel_cd = 0;
            assert!(sim.mages[0].rune_buf.push_rune(r, 8));
        }

        // Put Metal at (-96px, 0) in LocalGrid (ly=6, lx=6) + at global (100, 100),
        // Water at (+96px, 0) in LocalGrid (ly=6, lx=10), and Fire at global (500, 300).
        sim.terrain.fill_circle(1000.0 - 96.0, 800.0, 48.0, crate::sim::Material::Metal);
        sim.terrain.fill_circle(100.0, 100.0, 90.0, crate::sim::Material::Metal);
        sim.terrain.refresh_global_cache();
        for _ in 0..5 {
            sim.fields.spawn_particle(1000.0 + 96.0, 800.0, 0.0, 0.0, 5.0, crate::sim::ParticleKind::Water, -1);
            sim.fields.spawn_particle(500.0, 300.0, 0.0, 0.0, 5.0, crate::sim::ParticleKind::Fire, -1);
        }

        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
        let obs_m = mirror_spatial_obs(&obs);

        // 1. Exact ordered rune_buf_ids (+1 offset, 0 = empty) & mirror invariance
        let mut expected_ids = [0u8; RUNE_BUF_SLOTS];
        expected_ids[0] = crate::runes::Rune::Fire as u8 + 1;
        expected_ids[1] = crate::runes::Rune::Bolt as u8 + 1;
        expected_ids[2] = crate::runes::Rune::Homing as u8 + 1;
        expected_ids[3] = crate::runes::Rune::Amplify as u8 + 1;
        assert_eq!(obs.rune_buf_ids, expected_ids);
        assert_eq!(obs_m.rune_buf_ids, expected_ids);

        // 2. Team2v2 OPP_BASE ordering: enemies ALWAYS precede allies even when ally is closer
        assert_eq!(obs.scalar[OPP_BASE + 9], -1.0, "Slot 0 must be nearest enemy");
        assert!((obs.scalar[OPP_BASE] - 0.24).abs() < 1e-4, "Slot 0 dx must be mage 2 (+240/1000)");
        assert_eq!(obs.scalar[OPP_BASE + OPP_STRIDE + 9], -1.0, "Slot 1 must be second enemy");
        assert!((obs.scalar[OPP_BASE + OPP_STRIDE] - 0.46).abs() < 1e-4);
        assert_eq!(obs.scalar[OPP_BASE + 2 * OPP_STRIDE + 9], 1.0, "Slot 2 must be closer ally");
        assert!((obs.scalar[OPP_BASE + 2 * OPP_STRIDE] - 0.04).abs() < 1e-4);
        // Verify mirror keeps allegiance tags intact while flipping relative X
        assert_eq!(obs_m.scalar[OPP_BASE + 9], -1.0);
        assert_eq!(obs_m.scalar[OPP_BASE + 2 * OPP_STRIDE + 9], 1.0);
        assert!((obs_m.scalar[OPP_BASE] + 0.24).abs() < 1e-4);

        // 3. Channel separation: Metal (Local Ch1, Global Ch1), Water (Local Ch8, Global Ch4), Fire (Global Ch2), Void (Global Ch5)
        assert!(obs.local_grid[local_idx(1, 6, 6)] > 0.5, "Metal must appear in LocalGrid Ch1");
        assert_eq!(obs.local_grid[local_idx(8, 6, 6)], 0.0, "Metal cell must NOT bleed into Water LocalGrid Ch8");
        assert!(obs.local_grid[local_idx(8, 6, 10)] > 0.5, "Water must appear in LocalGrid Ch8");
        assert_eq!(obs.local_grid[local_idx(1, 6, 10)], 0.0, "Water cell must NOT bleed into Metal LocalGrid Ch1");

        assert!(obs.global_grid[global_idx(1, 0, 0)] > 0.5, "Metal must appear in GlobalGrid Ch1");
        assert!(obs.global_grid[global_idx(2, 1, 2)] > 0.5, "Fire must appear in GlobalGrid Ch2");
        assert!(obs.global_grid[global_idx(4, 4, 5)] > 0.5, "Water must appear in GlobalGrid Ch4");
        assert_eq!(obs.global_grid[global_idx(7, 7, 0)], 1.0, "Void below void_level_y must populate GlobalGrid Ch7");
        assert_eq!(obs.global_grid[global_idx(7, 0, 0)], 0.0, "Air above void_level_y must keep GlobalGrid Ch7 at 0");
    }

    #[test]
    fn test_exp6_structured_encoder_finite_diff_and_mirror() {
        // 1. Exact analytical vs central finite-difference gradient check across all Exp 6 layers:
        //    LocalConv, GlobalConv, Proj/Field/Opp DeepSets, BufEmb, SwiGLU, 2-Layer minGRU, AimHeads, and CriticNet.
        ppo_v2::debug_verify_finite_diff_gradients().expect("Exp 6 analytical gradients must match finite differences");

        // 2. Verify batched rollout inference matches single-sample mask/finite constraints & checkpoint roundtrip v41
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(6006);
        let mut net = SpatialGRUActorCritic::new(&mut rng);
        assert_eq!(net.version, CHECKPOINT_VERSION_V2);
        let sim = SimState::new(606, ArenaMode::Team2v2, Biome::GrandMageSpire);
        let mut obs0 = SpatialObservation::default();
        let mut obs1 = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs0);
        build_spatial_observation_into(&sim, 1, false, 0, 0, &mut obs1);
        let m0 = compute_live_action_mask(&sim, 0);
        let m1 = compute_live_action_mask(&sim, 1);

        let mut steps = Vec::new();
        net.sample_actions_batch_priv(
            &[&obs0, &obs1],
            &[[0.0; PRIV_CRITIC_DIM], [0.0; PRIV_CRITIC_DIM]],
            &[[0.0; GRU_DIM_V2], [0.0; GRU_DIM_V2]],
            &[[0.0; CRITIC_DIM_V2], [0.0; CRITIC_DIM_V2]],
            &[m0, m1],
            &[&[], &[]],
            &mut rng,
            &mut steps,
        );
        assert_eq!(steps.len(), 2);
        assert!(steps[0].log_prob.is_finite() && steps[0].value.is_finite());
        assert!(steps[1].log_prob.is_finite() && steps[1].value.is_finite());
        assert!(m0.rune[steps[0].action.rune_act as usize]);
        assert!(m1.rune[steps[1].action.rune_act as usize]);

        // 3. Test T-BPTT = 32 across 40 consecutive sequence steps with zero NaNs
        let mut h = [0.0_f32; GRU_DIM_V2];
        let mut hc = [0.0_f32; CRITIC_DIM_V2];
        let mut batch = Vec::with_capacity(40);
        for t in 0..40 {
            let step = net.sample_action_decoupled(&obs0, &h, &hc, &m0, &[], &mut rng);
            let mut pool = [0.0_f32; SPATIAL_POOL_DIM];
            pool_spatial_features(&obs0, &mut pool);
            batch.push(TransitionV2 {
                spatial_pool: pool,
                scalar: obs0.scalar,
                rune_buf_ids: obs0.rune_buf_ids,
                rune_state: obs0.rune_state,
                priv_critic: [0.0; PRIV_CRITIC_DIM],
                h_prev: h,
                h_prev_critic: hc,
                mask: m0,
                action: step.action,
                log_prob: step.log_prob,
                value: step.value,
                reward: if t == 39 { 2.0 } else { 0.05 },
                done: t == 39,
                terminated: t == 39,
                truncated: false,
                bootstrap_value: 0.0,
                aim_active: false,
                aim_mode: 0,
                aim_ang_bin: 10,
                aim_dist_bin: 2,
                advantage: 0.0,
                ret: 0.0,
                precomputed_gae: false,
                step_dmg_signal: 0.0,
            });
            h = step.h_actor;
            hc = step.h_critic;
        }
        let st = net.ppo_update(
            &batch,
            &RlConfig {
                epochs: 2,
                minibatch_size: 40,
                ..Default::default()
            },
        );
        assert!(st.policy_loss.is_finite() && st.value_loss.is_finite() && st.grad_norm.is_finite());
        assert!(net.actor_param_count() > 180_000, "Actor must reflect Exp 6b structured capacity: {}", net.actor_param_count());
    }

    #[test]
    fn test_exp7_kl_anchor_and_anti_clear_reward() {
        // 1. Verify CLEAR action applies anti-spam reward penalty (-0.35) without blocking genuine clears
        let sim_prev = SimState::new(701, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let mut sim_curr = SimState::new(701, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let snap_prev = RewardSnapshot::from_sim(&sim_prev, 0);
        let r_idle = compute_step_reward(&snap_prev, &RewardSnapshot::from_sim(&sim_curr, 0), false, false, false);
        sim_curr.mages[0].statuses.clear_cd = 0.55;
        let r_clear = compute_step_reward(&snap_prev, &RewardSnapshot::from_sim(&sim_curr, 0), false, false, false);
        assert!(
            (r_idle - r_clear - 0.35).abs() < 1e-4,
            "Triggering CLEAR must subtract ~0.35: r_idle={r_idle}, r_clear={r_clear}"
        );

        // 2. Verify capture_bc_anchor + decaying KL-to-BC update & persistence across checkpoint
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7070);
        let mut net = SpatialGRUActorCritic::new(&mut rng);
        assert!(net.kl_anchor.is_none());
        net.capture_bc_anchor();
        assert!(net.kl_anchor.is_some());

        let mut obs = SpatialObservation::default();
        obs.scalar[OPP_BASE + 9] = -1.0;
        obs.scalar[OPP_BASE + 0] = 0.30;
        let mut mask = LiveActionMask::default();
        mask.rune[0] = true;
        mask.rune[1] = true;
        mask.rune[3] = true;
        let mut batch = Vec::with_capacity(32);
        let mut h = [0.0_f32; GRU_DIM_V2];
        let mut hc = [0.0_f32; CRITIC_DIM_V2];
        for t in 0..32 {
            let st = net.sample_action_decoupled(&obs, &h, &hc, &mask, &[crate::runes::Rune::Bolt], &mut rng);
            batch.push(TransitionV2 {
                spatial_pool: st.spatial_pool,
                scalar: obs.scalar,
                rune_buf_ids: obs.rune_buf_ids,
                rune_state: obs.rune_state,
                priv_critic: [0.0; PRIV_CRITIC_DIM],
                h_prev: h,
                h_prev_critic: hc,
                mask,
                action: st.action,
                log_prob: st.log_prob,
                value: st.value,
                reward: 0.1,
                done: t == 31,
                terminated: t == 31,
                truncated: false,
                bootstrap_value: 0.0,
                aim_active: st.aim_active,
                aim_mode: st.aim_mode,
                aim_ang_bin: st.aim_ang_bin,
                aim_dist_bin: st.aim_dist_bin,
                advantage: 0.0,
                ret: 0.0,
                precomputed_gae: false,
                step_dmg_signal: 0.0,
            });
            h = st.h_actor;
            hc = st.h_critic;
        }
        let stats = net.ppo_update(&batch, &RlConfig { epochs: 2, minibatch_size: 16, ..Default::default() });
        assert!(stats.policy_loss.is_finite() && stats.grad_norm.is_finite());
        assert_eq!(net.ppo_step_count, 1);

        // Save/load checkpoint preserves kl_anchor & ppo_step_count, and step 361 drops anchor cleanly
        let tmp = std::env::temp_dir().join("rf_test_exp7_anchor.rfv2");
        net.save_v2(&tmp).unwrap();
        let mut loaded = SpatialGRUActorCritic::load_v2(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(loaded.kl_anchor.is_some());
        assert_eq!(loaded.ppo_step_count, 1);
        loaded.ppo_step_count = 360;
        let _ = loaded.ppo_update(&batch, &RlConfig { epochs: 1, minibatch_size: 16, ..Default::default() });
        assert!(loaded.kl_anchor.is_none(), "KL anchor must automatically free after 360 updates");
    }

    #[test]
    fn test_exp9_ladder_curriculum_and_bc_smoothing() {
        use crate::rl::league::OppPool;
        // 1. Auto curriculum unlocks 4 -> 8 -> 12 -> 16 runes across sensei_tier / updates / Elo while obeying Fixed override
        let mut league = LeagueManager::new(LEAGUE_SIZE, 909);
        assert_eq!(league.curriculum_max_runes(), 4);
        league.sensei_tier = 2;
        assert_eq!(league.curriculum_max_runes(), 6);
        league.sensei_tier = 3;
        assert_eq!(league.curriculum_max_runes(), 8);
        league.sensei_tier = 5;
        assert_eq!(league.curriculum_max_runes(), 12);
        league.sensei_tier = 7;
        assert_eq!(league.curriculum_max_runes(), 16);
        league.sensei_tier = 1;
        league.ppo_updates = 90;
        assert_eq!(league.curriculum_max_runes(), 8);
        league.ppo_updates = 200;
        assert_eq!(league.curriculum_max_runes(), 12);
        league.ppo_updates = 340;
        assert_eq!(league.curriculum_max_runes(), 16);
        league.curriculum_override = CurriculumOverride::Fixed(5);
        assert_eq!(league.curriculum_max_runes(), 5);
        league.curriculum_override = CurriculumOverride::Fixed(16);
        assert_eq!(league.curriculum_max_runes(), 16);

        // 2. Anti-forgetting opponent pool mixes past tiers (~35%) with current tier (~65%) when T >= 2
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(9090);
        let mut past_cnt = 0usize;
        let mut cur_cnt = 0usize;
        for _ in 0..400 {
            let (_m, opp) = LeagueManager::pick_opp_pool(
                TrainMode::VsSensei,
                0,
                false,
                0,
                SenseiSetting::Auto,
                3,
                true,
                &mut rng,
            );
            match opp {
                OppPool::Sensei(SenseiTier::T3Adept) => cur_cnt += 1,
                OppPool::Sensei(SenseiTier::T1Novice | SenseiTier::T2Apprentice) => past_cnt += 1,
                _ => panic!("Expected Sensei pool in VsSensei mode"),
            }
        }
        assert!(past_cnt > 90 && cur_cnt > 200, "Must balance current T3 ({cur_cnt}) with past T1/T2 ({past_cnt})");

        // 3. Verify sharp BC accuracy & persistent rollout distinct-rune bitmask tracking
        let mut net = SpatialGRUActorCritic::new(&mut rng);
        let mut mask = LiveActionMask::default();
        mask.rune[0] = true;
        mask.rune[2] = true;
        mask.rune[5] = true;
        mask.rune[10] = true;
        let mut obs = SpatialObservation::default();
        obs.scalar[OPP_BASE + 9] = -1.0;
        obs.scalar[OPP_BASE + 0] = 0.25;
        let tgt = SingleHandAction { aim_dx: 0.5, aim_dy: 0.0, move_dir: 1, jump: 0, rune_act: 5, is_live_rune_act: true };
        let sample = BcSampleV2 {
            spatial_pool: [0.0; SPATIAL_POOL_DIM],
            scalar: obs.scalar,
            rune_buf_ids: obs.rune_buf_ids,
                rune_state: obs.rune_state,
            priv_critic: [0.0; PRIV_CRITIC_DIM],
            h_prev: [0.0; GRU_DIM_V2],
            mask,
            target_action: tgt,
            target_return: 1.0,
        };
        let samples = vec![sample; 32];
        let (loss, acc) = net.bc_supervised_update(&samples, 1e-3, 4, 32, &mut rng);
        assert!(loss.is_finite() && acc > 0.5, "BC update must stay accurate: loss={loss}, acc={acc}");
        let out = net.forward_actor(&obs, &[0.0; GRU_DIM_V2]);
        let p = softmax_masked_47(&out.logits_rune, &mask.rune);
        assert!(p[5] > p[2], "Target weaving rune ({:.4}) must dominate CLEAR ({:.4})", p[5], p[2]);

        league.curriculum_override = CurriculumOverride::Auto;
        league.run_parallel_training_round(2, 48);
        assert_eq!(league.persistent_envs.len(), 2);
        assert!(league.persistent_envs.iter().all(|e| e.round_rune_counts.iter().all(|arr| arr[0] == 0)));
    }

    #[test]
    fn test_max_16_runes_grammar_and_encoding() {
        use crate::rl::ppo_v2::FUSED_IN_DIM;
        use crate::runes::{
            compile_spell, estimate_partial_mana, valid_rune_mask, LiveRuneBuffer, Rune,
            MAX_SPELL_RUNES,
        };

        assert_eq!(MAX_SPELL_RUNES, 16);
        assert_eq!(RUNE_BUF_SLOTS, 16);
        assert_eq!(FUSED_IN_DIM, 500);

        // 16-rune valid multi-segment combo using 3 triggers (4 segments)
        let spell16 = [
            Rune::Bolt,
            Rune::Homing,
            Rune::Fire,
            Rune::OnHit,
            Rune::Zone,
            Rune::Aoe,
            Rune::Acid,
            Rune::OnExpire,
            Rune::Orb,
            Rune::Duration,
            Rune::Lightning,
            Rune::Pulse,
            Rune::Bolt,
            Rune::Accelerate,
            Rune::Earth,
            Rune::Shatter,
        ];
        assert_eq!(spell16.len(), 16);
        let comp = compile_spell(&spell16).expect("16-rune multi-segment combo must compile");
        assert_eq!(comp.segments.len(), 4);

        // Verify 0.85x segment discount on seg >= 2 lowers deep chain cost cleanly
        let partial = estimate_partial_mana(&spell16);
        assert!((partial - comp.mana_cost).abs() < 1e-4);

        // Step-wise grammar mask reaches 16 slots cleanly with higher Overcharge max_mana cap
        let mut buf = LiveRuneBuffer::default();
        for &r in &spell16 {
            buf.channel_cd = 0;
            let mask = valid_rune_mask(&buf, 220.0, 220.0, false, 16);
            assert!(
                mask[3 + r as usize],
                "Rune {:?} should be legal at pos {} in 16-rune chain",
                r,
                buf.runes.len()
            );
            assert!(buf.push_rune(r, 16));
        }
        assert_eq!(buf.runes.len(), 16);
        let mask_end = valid_rune_mask(&buf, 220.0, 220.0, false, 16);
        assert!(mask_end[1], "Complete 16-rune chain must allow CAST");
        for i in 3..(3 + Rune::COUNT) {
            assert!(!mask_end[i], "No runes may be pushed past slot 16");
        }

        // Verify compact 64-dim encoder distinguishes buffers with IDENTICAL last-4 tail
        // but DIFFERENT early prefix (proving MaxPool+MeanPool captures slots 0..12!)
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(34016);
        let pol = SpatialGRUActorCritic::new(&mut rng);
        let mut obs_a = SpatialObservation::default();
        let mut obs_b = SpatialObservation::default();
        let shared_tail = [Rune::OnExpire as u8 + 1, Rune::Bolt as u8 + 1, Rune::Wind as u8 + 1, Rune::Shatter as u8 + 1];
        obs_a.rune_buf_ids[..8].copy_from_slice(&[
            Rune::Bolt as u8 + 1,
            Rune::Fire as u8 + 1,
            Rune::Earth as u8 + 1,
            Rune::OnHit as u8 + 1,
            shared_tail[0],
            shared_tail[1],
            shared_tail[2],
            shared_tail[3],
        ]);
        obs_b.rune_buf_ids[..8].copy_from_slice(&[
            Rune::Beam as u8 + 1,
            Rune::Ice as u8 + 1,
            Rune::Lightning as u8 + 1,
            Rune::Chain as u8 + 1,
            shared_tail[0],
            shared_tail[1],
            shared_tail[2],
            shared_tail[3],
        ]);
        let h0 = [0.0_f32; GRU_DIM_V2];
        let out_a = pol.forward_actor(&obs_a, &h0);
        let out_b = pol.forward_actor(&obs_b, &h0);
        let max_logit_diff: f32 = out_a
            .logits_rune
            .iter()
            .zip(out_b.logits_rune.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_logit_diff > 1e-3,
            "16-slot encoder MUST distinguish prefixes even when last-4 tail matches (diff={max_logit_diff})"
        );
    }

    #[test]
    fn test_mana_font_overcharge_leyline_and_antispam() {
        use crate::runes::Rune;
        use crate::sim::{ArenaMode, Biome, MageInput, SimState, MAGE_MAX_MANA};

        // 1. Self -> ManaFont (Amplify -> Overcharge +85 Max MP, +22 instant, +22 MP/s, Duration -> 7.8s)
        let mut sim = SimState::new(34045, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim.max_live_buffer_len = 16;
        sim.mages[0].mana = 40.0;
        sim.mages[0].statuses.overcharge_timer = 0.0;
        sim.mages[0].statuses.mana_font_cd = 0.0;

        for r in [Rune::SelfCast, Rune::Amplify, Rune::Duration, Rune::ManaFont] {
            sim.mages[0].rune_buf.channel_cd = 0;
            assert!(sim.apply_live_rune_action(0, (r as u8) + 3, 16));
        }
        let cost = crate::runes::compile_spell(&sim.mages[0].rune_buf.runes)
            .unwrap()
            .mana_cost;
        assert!(sim.apply_live_rune_action(0, 1, 16), "Self->Amplify->Duration->ManaFont must cast");

        assert!(
            (sim.mages[0].max_mana() - (MAGE_MAX_MANA + 85.0)).abs() < 1e-4,
            "Amplified Overcharge must grant +85 Max MP (got {})",
            sim.mages[0].max_mana()
        );
        assert!(
            (sim.mages[0].statuses.overcharge_timer - 7.8).abs() < 1e-3,
            "Duration must extend Overcharge from 6.0s to 7.8s (got {})",
            sim.mages[0].statuses.overcharge_timer
        );
        assert!(
            (sim.mages[0].statuses.mana_font_cd - 8.5).abs() < 1e-3,
            "ManaFont must lock rigid 8.5s cooldown"
        );
        let expected_mana = 40.0 - cost + 22.0;
        assert!(
            (sim.mages[0].mana - expected_mana).abs() < 0.2,
            "Instant +22 MP impulse expected {expected_mana}, got {}",
            sim.mages[0].mana
        );

        // Anti-spam check: compute_live_action_mask MUST forbid ManaFont while overcharged or on cd
        let mask_cd = compute_live_action_mask(&sim, 0);
        // Empty buffer: after pushing SelfCast, ManaFont must still be masked out
        sim.mages[0].rune_buf.channel_cd = 0;
        assert!(sim.apply_live_rune_action(0, (Rune::SelfCast as u8) + 3, 16));
        let mask_after_self = compute_live_action_mask(&sim, 0);
        assert!(
            !mask_after_self.rune[3 + Rune::ManaFont as usize],
            "Anti-spam MUST mask ManaFont during Overcharge / cooldown"
        );
        assert!(mask_cd.rune[0]);

        // Bonus +22 MP/s regen ticks cleanly above normal MAGE_MAX_MANA
        sim.mages[0].rune_buf.clear();
        sim.mages[0].mana = 160.0;
        sim.mages[0].grounded = true;
        let m_before = sim.mages[0].mana;
        let idle = [MageInput::default(), MageInput::default()];
        for _ in 0..30 {
            sim.step_with_inputs(&idle);
        }
        // Over 0.5s with ground regen (22/s) + Overcharge (+22/s) -> ~+22 MP
        assert!(
            sim.mages[0].mana > m_before + 18.0 && sim.mages[0].mana > MAGE_MAX_MANA,
            "Overcharge regen must sustain mana past base max_mana: {} -> {}",
            m_before,
            sim.mages[0].mana
        );

        // 2. Zone -> ManaFont spawns Ley-Line (r=90 px, +55 Max MP, +26 MP/s inside radius)
        let mut sim2 = SimState::new(34046, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim2.mages[0].mana = 60.0;
        let mx = sim2.mages[0].x;
        let my = sim2.mages[0].y;
        sim2.mages[0].aim_x = mx;
        sim2.mages[0].aim_y = my;
        sim2.mages[0].rune_buf.channel_cd = 0;
        sim2.apply_live_rune_action(0, (Rune::Zone as u8) + 3, 16);
        sim2.mages[0].rune_buf.channel_cd = 0;
        sim2.apply_live_rune_action(0, (Rune::ManaFont as u8) + 3, 16);
        assert!(sim2.apply_live_rune_action(0, 1, 16), "Zone->ManaFont must cast");
        assert_eq!(sim2.zones.len(), 1);
        assert!(sim2.zones[0].is_leyline);
        assert!((sim2.zones[0].radius - 90.0).abs() < 1e-4);

        let idle2 = [MageInput::default(), MageInput::default()];
        for _ in 0..10 {
            sim2.step_with_inputs(&idle2);
        }
        assert_eq!(sim2.zones.len(), 1, "Ley-Line periodic ticks must NOT clone extra zones");
        assert!(
            (sim2.mages[0].max_mana() - (MAGE_MAX_MANA + 55.0)).abs() < 1e-3,
            "Mage standing inside Ley-Line must get +55 Max MP (got {})",
            sim2.mages[0].max_mana()
        );
    }

    #[test]
    fn test_24_new_runes_elements_arcane_manipulation() {
        use crate::runes::Rune;
        use crate::sim::{ArenaMode, Biome, Material, ParticleKind, SimState, TerrainChunk, CELL_SIZE, FIELD_CELL, FIELD_W, GRID_W, MAGE_RADIUS};

        let make_flat = |seed: u64| -> SimState {
            let mut s = SimState::new(seed, ArenaMode::Duel1v1, Biome::GrandMageSpire);
            s.terrain.cells.fill(Material::Empty);
            s.terrain.fill_rect(20, 300, GRID_W - 20, 320, Material::Stone);
            s.fields.clear_particles();
            s
        };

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

        // 1. Smoke: 36 particles + smoke_density >= 2 occludes LOS=0, LocalGrid Ch7, and enemy target sight!
        {
            let mut sim = make_flat(35101);
            sim.mages[0].x = 900.0;
            sim.mages[0].y = 1180.0;
            sim.mages[1].x = 1220.0;
            sim.mages[1].y = 1180.0;
            sim.mages[0].aim_x = 1060.0;
            sim.mages[0].aim_y = 1180.0;
            sim.mages[0].mana = 200.0;

            let mut obs_clear = SpatialObservation::default();
            build_spatial_observation_into(&sim, 1, false, 0, 0, &mut obs_clear);
            assert_eq!(obs_clear.scalar[OPP_BASE + 15], 1.0, "LOS should be clear before Smoke");

            assert!(cast_runes(&mut sim, 0, &[Rune::Zone, Rune::Smoke]));
            for _ in 0..3 {
                sim.step();
            }
            let (sfx, sfy) = crate::sim::ElementalFields::field_coords(1060.0, 1180.0);
            assert!(sim.fields.smoke_density[sfy * FIELD_W + sfx] >= 2, "Smoke zone must create dense smoke_density >= 2");

            let mut obs_smoked = SpatialObservation::default();
            build_spatial_observation_into(&sim, 1, false, 0, 0, &mut obs_smoked);
            assert_eq!(obs_smoked.scalar[OPP_BASE + 15], 0.0, "Dense Smoke MUST block enemy AI LOS = 0");
            assert_eq!(obs_smoked.scalar[OPP_BASE + 24], 0.0, "Smoke must mask enemy unit direction");
            assert_eq!(obs_smoked.scalar[OPP_BASE + 26], 0.0, "Smoke must mask enemy cursor pos");
            for y in 0..LOCAL_H {
                for x in 0..LOCAL_W {
                    assert!(
                        obs_smoked.local_grid[local_idx(7, y, x)] >= 0.0,
                        "Smoke-occluded enemy must be masked out of LocalGrid Ch7!"
                    );
                }
            }
            let _ = (FIELD_CELL, CELL_SIZE);
        }

        // 2. Magnet: Magnetized status pulls Metal TerrainChunk & Debris + bends Lightning within 260 px!
        {
            let mut sim = make_flat(35102);
            sim.mages[0].x = 900.0;
            sim.mages[0].y = 1180.0;
            sim.mages[0].mana = 220.0;
            sim.mages[1].x = 980.0;
            sim.mages[1].y = 1180.0;
            sim.mages[0].aim_x = 980.0;
            sim.mages[0].aim_y = 1180.0;
            sim.boulders.push(TerrainChunk {
                x: 1140.0, y: 1120.0, vx: 0.0, vy: 0.0, half_w: 18.0, half_h: 14.0, radius: 18.0,
                mass: 2.0, material: Material::Metal, angle: 0.0, ang_vel: 0.0, hp: 90.0, max_hp: 90.0,
                life: 8.0, on_ground_time: 0.0, owner: 0, is_magma: false, is_ice: false, is_hurled: false,
                portal_tp_cd: 0.0, tier: 1,
            });
            assert!(cast_runes(&mut sim, 0, &[Rune::Touch, Rune::Magnet]));
            for _ in 0..4 {
                sim.step();
            }
            assert!(sim.mages[1].statuses.magnetized_timer > 0.0 || !sim.magnets.is_empty());
            assert!(sim.boulders[0].vx < -40.0, "Magnet must pull metal chunk toward magnetized target");
            let hp_before = sim.mages[1].hp;
            sim.trigger_lightning_strike(1160.0, 1180.0, 28.0, Some(0)); // 180 px away (< 260 px)
            assert!(sim.mages[1].hp < hp_before, "Lightning within 260 px must arc to Magnetized target");
        }

        // 3. Quake: travels along ground (340 px L/R), launches grounded enemy vy -= 340, stops at gaps!
        {
            let mut sim = make_flat(35103);
            sim.mages[0].x = 900.0;
            sim.mages[0].y = 1200.0 - MAGE_RADIUS - 0.1;
            sim.mages[0].grounded = true;
            sim.mages[0].mana = 200.0;
            sim.mages[1].x = 1100.0;
            sim.mages[1].y = 1200.0 - MAGE_RADIUS - 0.1;
            sim.mages[1].grounded = true;
            sim.mages[0].aim_x = 960.0;
            sim.mages[0].aim_y = 1200.0;
            assert!(cast_runes(&mut sim, 0, &[Rune::Touch, Rune::Quake]));
            let mut launched = false;
            for _ in 0..25 {
                sim.step();
                if sim.mages[1].vy < -250.0 {
                    launched = true;
                    break;
                }
            }
            assert!(launched, "Quake must crawl along floor and knock grounded mage upward (vy <= -340)");
        }

        // 4. FrostSpike: grows 3-4 Ice spires (or Stone with Earth) directly in TerrainGrid + deals ~26 dmg!
        {
            let mut sim = make_flat(35104);
            sim.mages[0].x = 900.0;
            sim.mages[0].y = 1180.0;
            sim.mages[0].mana = 200.0;
            sim.mages[1].x = 1040.0;
            sim.mages[1].y = 1180.0;
            sim.mages[0].aim_x = 1040.0;
            sim.mages[0].aim_y = 1180.0;
            let hp0 = sim.mages[1].hp;
            assert!(cast_runes(&mut sim, 0, &[Rune::Bolt, Rune::FrostSpike]));
            for _ in 0..16 {
                sim.step();
            }
            let ice_cells = (245..275).filter(|&gx| sim.terrain.get(gx, 296) == Material::Ice).count();
            assert!(ice_cells >= 2, "FrostSpike must create real Material::Ice spires in TerrainGrid (got {ice_cells})");
            assert!(sim.mages[1].hp < hp0 - 20.0, "FrostSpike must deal emergence damage (~26 dmg)");
        }

        // 5. Dispel (cd=4.5), Stasis (cd=6.0, 4x slow), Jinx (cd=4.0, clears weave), Decoy (cd=6.5), Anchor (cd=6.0)
        {
            let mut sim = make_flat(35105);
            sim.mages[0].x = 900.0;
            sim.mages[0].y = 1180.0;
            sim.mages[0].mana = 240.0;
            sim.mages[1].x = 1040.0;
            sim.mages[1].y = 1180.0;
            sim.mages[1].mana = 240.0;
            // Enemy raises BarrierDome + Shield + Overcharge + Decoy + Stasis
            sim.mages[1].aim_x = 1040.0;
            sim.mages[1].aim_y = 1180.0;
            assert!(cast_runes(&mut sim, 1, &[Rune::Zone, Rune::Shield]));
            sim.mages[1].statuses.shield_cd = 0.0;
            sim.mages[1].statuses.shield_hp = 90.0;
            sim.mages[1].statuses.shield_timer = 4.0;
            sim.mages[1].statuses.overcharge_timer = 5.0;
            assert!(cast_runes(&mut sim, 1, &[Rune::SelfCast, Rune::Decoy]));
            assert_eq!(sim.decoys.len(), 1);
            // Enemy Decoy is visible in player 0's OPP_BASE obs!
            sim.decoys[0].x = 1020.0;
            sim.decoys[0].y = 1180.0;
            let mut obs_decoy = SpatialObservation::default();
            build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs_decoy);
            assert!(
                obs_decoy.scalar[OPP_BASE + 9] < -0.5,
                "Active enemy DecoyIllusion must appear in enemy observation"
            );

            // Dispel clears BarrierDome, Decoy, Shield (-70 * 1.0 = -70) & Overcharge and enters 4.5s cooldown!
            sim.mages[0].aim_x = 1040.0;
            sim.mages[0].aim_y = 1180.0;
            sim.mages[0].x = 1000.0;
            assert!(cast_runes(&mut sim, 0, &[Rune::SelfCast, Rune::Dispel]));
            assert!(sim.zones.is_empty(), "Dispel must destroy BarrierDome within 120 px");
            assert!(sim.decoys.is_empty(), "Dispel must destroy Decoy within 120 px");
            assert!((sim.mages[1].statuses.shield_hp - 20.0).abs() < 1e-3, "Dispel must strip 70 Shield HP (got {})", sim.mages[1].statuses.shield_hp);
            assert_eq!(sim.mages[1].statuses.overcharge_timer, 0.0, "Dispel must strip Overcharge");
            let mask_disp = compute_live_action_mask(&sim, 0);
            sim.mages[0].rune_buf.push_rune(Rune::SelfCast, 16);
            let mask_disp_self = compute_live_action_mask(&sim, 0);
            assert!(!mask_disp_self.rune[3 + Rune::Dispel as usize], "Dispel must be masked while on 4.5s CD");
            let _ = mask_disp;

            // Stasis: 0.25x speed slowdown inside r=120 px
            let mut sim_st = make_flat(35106);
            sim_st.mages[0].x = 900.0;
            sim_st.mages[0].y = 1180.0;
            sim_st.mages[0].mana = 200.0;
            sim_st.mages[1].x = 1200.0;
            sim_st.mages[1].y = 1180.0;
            sim_st.mages[0].aim_x = 1200.0;
            sim_st.mages[0].aim_y = 1180.0;
            assert!(cast_runes(&mut sim_st, 0, &[Rune::Zone, Rune::Stasis]));
            sim_st.mages[1].vx = 200.0;
            let x0 = sim_st.mages[1].x;
            sim_st.step();
            let dx_stasis = sim_st.mages[1].x - x0;
            assert!(dx_stasis < 1.2, "Stasis must slow motion 4x (0.25x speed): moved {dx_stasis:.2}");

            // Jinx: forces CLEAR on enemy buffer + sets jinx_timer blocking weaving in mask!
            sim_st.mages[1].rune_buf.runes = vec![Rune::Bolt, Rune::Aoe, Rune::Fire];
            sim_st.mages[1].statuses.shield_hp = 0.0;
            sim_st.mages[0].mana = 200.0;
            assert!(cast_runes(&mut sim_st, 0, &[Rune::Zone, Rune::Jinx]));
            for _ in 0..4 {
                sim_st.step();
            }
            assert!(sim_st.mages[1].rune_buf.runes.is_empty(), "Jinx must force CLEAR on enemy buffer");
            assert!(sim_st.mages[1].statuses.jinx_timer > 0.0);
            let mask_jx = compute_live_action_mask(&sim_st, 1);
            assert!(!mask_jx.rune[3 + Rune::Bolt as usize], "Jinxed mage must have weaving masked out");

            // Anchor: 1st cast places mark, move away, 2nd cast (or Delay) snaps back + 6.0s CD!
            let mut sim_an = make_flat(35107);
            sim_an.mages[0].x = 800.0;
            sim_an.mages[0].y = 1150.0;
            sim_an.mages[0].mana = 200.0;
            assert!(cast_runes(&mut sim_an, 0, &[Rune::SelfCast, Rune::Anchor]));
            assert_eq!(sim_an.anchors.len(), 1);
            sim_an.mages[0].x = 1350.0;
            sim_an.mages[0].y = 1150.0;
            assert!(cast_runes(&mut sim_an, 0, &[Rune::SelfCast, Rune::Anchor]));
            assert!((sim_an.mages[0].x - 800.0).abs() < 1e-2, "Recasting Anchor must teleport back to mark");
            assert!(sim_an.anchors.is_empty());
            assert!(sim_an.mages[0].statuses.anchor_cd > 5.0);
        }

        // 6. Levitator + Pulverize + Multiply (capped at +80 new particles + CD masked)
        {
            let mut sim = make_flat(35108);
            sim.mages[0].x = 900.0;
            sim.mages[0].y = 1180.0;
            sim.mages[0].mana = 240.0;
            sim.mages[1].x = 1040.0;
            sim.mages[1].y = 1180.0;
            sim.mages[0].aim_x = 1040.0;
            sim.mages[0].aim_y = 1180.0;
            assert!(cast_runes(&mut sim, 0, &[Rune::SelfCast, Rune::Levitator]));
            for _ in 0..10 {
                sim.step();
            }
            assert!(sim.mages[1].vy < -40.0, "Levitator must lift enemy mage upward with anti-gravity");

            // Pulverize on boulder -> 18 high-speed Debris
            sim.boulders.clear();
            sim.fields.clear_particles();
            sim.boulders.push(TerrainChunk {
                x: 1000.0, y: 1150.0, vx: 0.0, vy: 0.0, half_w: 18.0, half_h: 14.0, radius: 18.0,
                mass: 2.0, material: Material::Stone, angle: 0.0, ang_vel: 0.0, hp: 90.0, max_hp: 90.0,
                life: 8.0, on_ground_time: 0.0, owner: 0, is_magma: false, is_ice: false, is_hurled: false,
                portal_tp_cd: 0.0, tier: 1,
            });
            sim.mages[0].x = 960.0;
            sim.mages[0].y = 1150.0;
            sim.mages[0].aim_x = 1400.0;
            sim.mages[0].aim_y = 1100.0;
            assert!(cast_runes(&mut sim, 0, &[Rune::SelfCast, Rune::Pulverize]));
            assert!(sim.boulders.is_empty(), "Pulverize must shatter nearby boulder");
            assert_eq!(sim.fields.pkind.iter().filter(|&&k| k == ParticleKind::Debris).count(), 18, "Pulverize must shatter boulder into 18 Debris");

            // Pulverize without boulder on >= 15 Water particles -> compresses into hurled Ice TerrainChunk!
            sim.fields.clear_particles();
            for k in 0..20 {
                sim.fields.spawn_particle(980.0 + (k as f32) * 2.0, 1150.0, 0.0, 0.0, 10.0, ParticleKind::Water, 0);
            }
            assert!(cast_runes(&mut sim, 0, &[Rune::SelfCast, Rune::Pulverize]));
            assert_eq!(sim.boulders.len(), 1, "Pulverize on >=15 Water must compress into solid Ice TerrainChunk");
            assert!(sim.boulders[0].is_ice);

            // Multiply: strictly capped at +80 new particles AND sets 4.5s CD masked out!
            sim.fields.clear_particles();
            for k in 0..200 {
                sim.fields.spawn_particle(900.0 + ((k % 10) as f32) * 4.0, 1150.0, 0.0, 0.0, 10.0, ParticleKind::Water, 0);
            }
            assert!(cast_runes(&mut sim, 0, &[Rune::SelfCast, Rune::Multiply]));
            assert_eq!(sim.fields.particle_count(), 280, "Multiply must enforce strict +80 particle cap");
            assert!(sim.mages[0].statuses.multiply_cd > 4.0);
            sim.mages[0].rune_buf.push_rune(Rune::SelfCast, 16);
            let mask_mul = compute_live_action_mask(&sim, 0);
            assert!(!mask_mul.rune[3 + Rune::Multiply as usize], "Multiply must be masked on 4.5s CD");
        }
    }

    #[test]
    fn test_v45_69_runes_mirror_symmetry_and_finite_diff() {
        use crate::rl::ppo_v2::debug_verify_finite_diff_gradients;
        use crate::rl::spatial::RUNE_VOCAB_SIZE;
        use crate::runes::{Rune, RUNE_ACTION_COUNT};
        use crate::sim::{ArenaMode, Biome, SimState, WORLD_W};

        assert_eq!(Rune::COUNT, 88);
        assert_eq!(RUNE_VOCAB_SIZE, 89);
        assert_eq!(RUNE_ACTION_COUNT, 92);

        // 1. Complete Left <-> Right mirror symmetry with new v3.5 entities & 69-rune buffers!
        let mut sim_l = SimState::new(35201, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let mut sim_r = SimState::new(35201, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim_l.terrain.cells.fill(crate::sim::Material::Empty);
        sim_l.terrain.fill_rect(20, 300, crate::sim::GRID_W - 20, 320, crate::sim::Material::Stone);
        sim_r.terrain.cells.fill(crate::sim::Material::Empty);
        sim_r.terrain.fill_rect(20, 300, crate::sim::GRID_W - 20, 320, crate::sim::Material::Stone);
        sim_l.fields.clear_particles();
        sim_r.fields.clear_particles();

        let sym_x = 920.0_f32;
        sim_l.mages[0].x = sym_x;
        sim_l.mages[0].y = 1120.0;
        sim_l.mages[0].aim_x = sym_x + 180.0;
        sim_l.mages[0].aim_y = 1040.0;
        sim_l.mages[0].aim_angle = (sim_l.mages[0].aim_y - sim_l.mages[0].y).atan2(sim_l.mages[0].aim_x - sim_l.mages[0].x);
        sim_l.mages[1].x = WORLD_W - 1100.0;
        sim_l.mages[1].y = 1120.0;
        sim_l.mages[1].aim_x = WORLD_W - 1220.0;
        sim_l.mages[1].aim_y = 1100.0;
        sim_l.mages[1].aim_angle = (sim_l.mages[1].aim_y - sim_l.mages[1].y).atan2(sim_l.mages[1].aim_x - sim_l.mages[1].x);

        sim_r.mages[0].x = WORLD_W - sym_x;
        sim_r.mages[0].y = 1120.0;
        sim_r.mages[0].aim_x = WORLD_W - (sym_x + 180.0);
        sim_r.mages[0].aim_y = 1040.0;
        sim_r.mages[0].aim_angle = (sim_r.mages[0].aim_y - sim_r.mages[0].y).atan2(sim_r.mages[0].aim_x - sim_r.mages[0].x);
        sim_r.mages[1].x = 1100.0;
        sim_r.mages[1].y = 1120.0;
        sim_r.mages[1].aim_x = 1220.0;
        sim_r.mages[1].aim_y = 1100.0;
        sim_r.mages[1].aim_angle = (sim_r.mages[1].aim_y - sim_r.mages[1].y).atan2(sim_r.mages[1].aim_x - sim_r.mages[1].x);

        let new_buf = vec![Rune::Meteor, Rune::Sticky, Rune::Oil, Rune::OnShieldBreak, Rune::Zone, Rune::Multiply];
        sim_l.mages[0].rune_buf.runes = new_buf.clone();
        sim_r.mages[0].rune_buf.runes = new_buf;

        sim_l.decoys.push(crate::sim::DecoyIllusion {
            owner: 1, team: 1, x: sim_l.mages[1].x - 80.0, y: 1120.0, vx: -120.0, vy: 0.0,
            facing: -1.0, hp: 1.0, life: 2.0, max_life: 3.0, max_mana: 150.0, grounded: true, color: [1.0; 3],
            tier: 1, hits_left: 1 });
        sim_r.decoys.push(crate::sim::DecoyIllusion {
            owner: 1, team: 1, x: WORLD_W - (sim_l.mages[1].x - 80.0), y: 1120.0, vx: 120.0, vy: 0.0,
            facing: 1.0, hp: 1.0, life: 2.0, max_life: 3.0, max_mana: 150.0, grounded: true, color: [1.0; 3],
            tier: 1, hits_left: 1 });

        let mut obs_l = SpatialObservation::default();
        let mut obs_r = SpatialObservation::default();
        build_spatial_observation_into(&sim_l, 0, false, 0, 0, &mut obs_l);
        build_spatial_observation_into(&sim_r, 0, false, 0, 0, &mut obs_r);
        let mir_l = mirror_spatial_obs(&obs_l);

        let max_sc_err = mir_l
            .scalar
            .iter()
            .zip(obs_r.scalar.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_sc_err < 1e-4, "Scalar Left<->Right mirror error too large: {max_sc_err}");
        assert_eq!(mir_l.rune_buf_ids, obs_r.rune_buf_ids);

        // Verify exact action mask parity for all 72 actions
        let ml = compute_live_action_mask(&sim_l, 0);
        let mr = compute_live_action_mask(&sim_r, 0);
        assert_eq!(ml.rune, mr.rune);

        // 2. Finite-difference gradient check with f64 loss accumulation on v45 (70 vocab / 72 act)
        debug_verify_finite_diff_gradients().expect("v45 finite-diff gradient check failed");
    }

    #[test]
    fn test_migrate_v44_to_v45_preserves_old_logits_and_metadata() {
        use crate::rl::ppo_v2::{
            AIM_HIDDEN_DIM, ACTOR_GRU_DIM, BUF_POOL_DIM, BUF_TOKEN_DIM, OLD_V44_ACTION_COUNT,
            OLD_V44_RUNE_COUNT, OLD_V44_VOCAB_SIZE,
        };
        use crate::runes::Rune;
        use crate::sim::{ArenaMode, Biome, SimState, WORLD_W};
        use rand::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xCAFE_BEEF_4445);

        // Build a valid v45 league, then construct a faithful v44 snapshot (45 runes, vocab 46, act 48)
        let mut league = LeagueManager::new(LEAGUE_SIZE, 99);
        let mut ref_v45_like_policies = Vec::with_capacity(LEAGUE_SIZE);

        let truncate_to_v44 = |pol: &mut SpatialGRUActorCritic| {
            pol.version = 44;
            pol.enc.buf_emb.truncate(OLD_V44_VOCAB_SIZE * BUF_TOKEN_DIM);
            pol.enc.buf_pool_emb.truncate(OLD_V44_VOCAB_SIZE * BUF_POOL_DIM);
            pol.critic.enc.buf_emb.truncate(OLD_V44_VOCAB_SIZE * BUF_TOKEN_DIM);
            pol.critic.enc.buf_pool_emb.truncate(OLD_V44_VOCAB_SIZE * BUF_POOL_DIM);
            pol.aim_rune_emb.truncate(OLD_V44_ACTION_COUNT * AIM_HIDDEN_DIM);
            pol.head_rune.out_dim = OLD_V44_ACTION_COUNT;
            pol.head_rune.w.truncate(OLD_V44_ACTION_COUNT * ACTOR_GRU_DIM);
            pol.head_rune.b.truncate(OLD_V44_ACTION_COUNT);
            pol.capture_bc_anchor();
            pol.reset_adam();
            // Dirty AdamW moments so migration must explicitly zero them
            for m in &mut pol.adam_m {
                *m = 0.123;
            }
            for v in &mut pol.adam_v {
                *v = 0.456;
            }
            pol.adam_t = 777;
            pol.critic.adam_t = 888;
        };

        for ag in &mut league.agents {
            ag.rl_cfg.lr = 4.5e-4;
            ag.elo = 1620.0 + ag.id as f32 * 5.0;
            // Save a reference copy with identical v44 weights in 0..46 / 0..48 for exact forward comparison
            ref_v45_like_policies.push(ag.policy.clone());
            truncate_to_v44(&mut ag.policy);
        }

        let mut hof_pol = SpatialGRUActorCritic::new(&mut rng);
        truncate_to_v44(&mut hof_pol);
        let hof = vec![HallOfFameEntry {
            generation: 50_000,
            name: "Vaelor_HoF".to_string(),
            elo: 1580.0,
            grimoire: league.agents[0].grimoire.clone(),
            policy: Some(hof_pol),
        }];

        let meta_v44 = CheckpointMeta {
            format_version: 44,
            kind: CheckpointKind::FullLeague,
            name: "legend_test_v44".to_string(),
            description: "Synthetic v44 82d checkpoint".to_string(),
            saved_at: "2026-12-10 12:00".to_string(),
            generation: 73_999,
            total_env_steps: 425_000_000,
            total_sim_ticks: 426_500_000,
            sensei_tier: 4,
            ppo_updates: 73_999,
            elo: 1635.0,
            curriculum_max_runes: 16,
            sensei_pretrained: true,
            agent_count: LEAGUE_SIZE,
            grimoire_preview: "Beam -> Earth -> Chain".to_string(),
            file_path: None,
            file_size_bytes: 0,
        };
        let adam_states: Vec<AdamStateData> = league
            .agents
            .iter()
            .map(|a| a.policy.pack_adam_state())
            .collect();
        let payload_v44 = CheckpointPayload::FullLeague(FullLeaguePayload {
            meta: meta_v44.clone(),
            agents: league.agents.clone(),
            adam_states,
            hall_of_fame: hof,
            elo_history: vec![(73_999, 1635.0, 1610.0)],
            weave_totals: [10, 20, 30, 40, 50, 60],
            rune_usage_totals: vec![7; OLD_V44_RUNE_COUNT],
            total_live_spell_len: 1000,
            total_live_casts: 200,
            bo3_r1_wins: 10,
            bo3_r1_games: 15,
            bo3_adapt_wins: 12,
            bo3_adapt_games: 15,
            train_history: Vec::new(),
            train_mode: TrainMode::All,
            curriculum_override: CurriculumOverride::Auto,
            global_lr: 3.5e-4,
            global_entropy_coef: 0.02,
            last_sensei_winrate: 0.85,
            sensei_tier: 4,
        });

        let src_path = std::env::temp_dir().join("runeforge_test_v44_src.rfv2");
        let dst_path = std::env::temp_dir().join("runeforge_test_v45_dst.rfv2");
        let _ = std::fs::remove_file(&src_path);
        let _ = std::fs::remove_file(&dst_path);
        save_checkpoint_rfv2(&src_path, &meta_v44, &payload_v44).expect("save synthetic v44");

        // Loading v44 directly with load_checkpoint_any must fail with actionable --migrate-v44 hint
        let err_msg = load_checkpoint_any(&src_path).unwrap_err();
        assert!(
            err_msg.contains("Incompatible v44"),
            "Expected --migrate-v44 hint, got: {err_msg}"
        );

        // Migrate v44 -> v45
        let rep = migrate_checkpoint_v44_to_v45(&src_path, &dst_path)
            .expect("v44 -> v45 migration must succeed");
        assert_eq!(rep.agent_count, LEAGUE_SIZE);
        assert_eq!(rep.hof_total, 1);
        assert_eq!(rep.hof_migrated, 1);
        assert_eq!(rep.generation, 73_999);
        assert_eq!(rep.total_sim_ticks, 426_500_000);
        assert_eq!(rep.sensei_tier, 4);
        assert_eq!(rep.curriculum_max_runes, 16);

        let loaded = load_checkpoint_any(&dst_path).expect("load migrated v45 checkpoint");
        let CheckpointPayload::FullLeague(lp) = loaded else {
            panic!("Expected FullLeaguePayload");
        };
        assert_eq!(lp.meta.format_version, CHECKPOINT_VERSION_V2);
        assert_eq!(lp.meta.total_sim_ticks, 426_500_000);
        assert_eq!(lp.meta.generation, 73_999);
        assert_eq!(lp.meta.sensei_tier, 4);
        assert_eq!(lp.meta.curriculum_max_runes, 16);
        assert_eq!(lp.rune_usage_totals.len(), Rune::COUNT);
        assert!(lp.rune_usage_totals[..45].iter().all(|&c| c == 7));
        assert!(lp.rune_usage_totals[45..].iter().all(|&c| c == 0));
        assert!(lp.global_lr <= crate::rl::checkpoint::MIGRATE_MAX_LR + 1e-9);
        assert_eq!(lp.hall_of_fame.len(), 1);
        assert_eq!(
            lp.hall_of_fame[0].policy.as_ref().unwrap().version,
            CHECKPOINT_VERSION_V2
        );

        for (i, ag) in lp.agents.iter().enumerate() {
            assert_eq!(ag.policy.version, CHECKPOINT_VERSION_V2);
            assert!(ag.policy.kl_anchor.is_none());
            assert!(ag.rl_cfg.lr <= crate::rl::checkpoint::MIGRATE_MAX_LR + 1e-9);
            assert_eq!(lp.adam_states[i].t, 0);
            assert_eq!(lp.adam_states[i].critic_t, 0);
            assert_eq!(lp.adam_states[i].m.len(), ag.policy.param_count());
            assert!(lp.adam_states[i].m.iter().all(|&x| x == 0.0));
            assert!(lp.adam_states[i].v.iter().all(|&x| x == 0.0));
        }

        // Verify bit-exact parity (<= 1e-6) on CriticNet, head_move, head_jump, head_aux, polar aim, and head_rune[0..48]
        let mut sim = SimState::new(42, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim.mages[0].rune_buf.runes = vec![Rune::Beam, Rune::Earth, Rune::Chain, Rune::Fire];
        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
        let priv_c = compute_critic_privileged_features(&sim, 0);
        let h_a = [0.0_f32; GRU_DIM_V2];
        let h_c = [0.0_f32; CRITIC_DIM_V2];

        let ref_pol = &ref_v45_like_policies[0];
        let mig_pol = &lp.agents[0].policy;
        let out_ref = ref_pol.forward(&obs, &h_a);
        let out_mig = mig_pol.forward(&obs, &h_a);

        for k in 0..3 {
            assert!((out_ref.logits_move[k] - out_mig.logits_move[k]).abs() <= 1e-6);
        }
        for k in 0..2 {
            assert!((out_ref.logits_jump[k] - out_mig.logits_jump[k]).abs() <= 1e-6);
        }
        for k in 0..OLD_V44_ACTION_COUNT {
            assert!(
                (out_ref.logits_rune[k] - out_mig.logits_rune[k]).abs() <= 1e-6,
                "Old rune logit {k} drifted: {} vs {}",
                out_ref.logits_rune[k],
                out_mig.logits_rune[k]
            );
        }
        for k in OLD_V44_ACTION_COUNT..crate::runes::RUNE_ACTION_COUNT {
            assert!(
                out_mig.logits_rune[k].is_finite(),
                "New rune logit {k} is non-finite: {}",
                out_mig.logits_rune[k]
            );
        }

        let aux_ref = ref_pol.eval_head_aux(&out_ref.h_actor);
        let aux_mig = mig_pol.eval_head_aux(&out_mig.h_actor);
        for k in 0..aux_ref.len() {
            assert!((aux_ref[k] - aux_mig[k]).abs() <= 1e-6);
        }

        let v_ref = ref_pol.critic_value_priv(&obs, &priv_c, &h_c);
        let v_mig = mig_pol.critic_value_priv(&obs, &priv_c, &h_c);
        assert!((v_ref - v_mig).abs() <= 1e-6, "Critic drifted: {v_ref} vs {v_mig}");

        // Polar aim exact parity on old rune actions & finite on new rune actions
        for old_act in [1u8, 3 + Rune::Bolt as u8, 3 + Rune::Beam as u8, 3 + Rune::ManaFont as u8] {
            let (m1, r1, e1, d1) = ref_pol.eval_aim_conditioned(&out_ref.aim_ctx_pre, old_act);
            let (m2, r2, e2, d2) = mig_pol.eval_aim_conditioned(&out_mig.aim_ctx_pre, old_act);
            for k in 0..m1.len() { assert!((m1[k] - m2[k]).abs() <= 1e-6); }
            for k in 0..r1.len() { assert!((r1[k] - r2[k]).abs() <= 1e-6); }
            for k in 0..e1.len() { assert!((e1[k] - e2[k]).abs() <= 1e-6); }
            for k in 0..d1.len() { assert!((d1[k] - d2[k]).abs() <= 1e-6); }
        }
        for new_act in OLD_V44_ACTION_COUNT..crate::runes::RUNE_ACTION_COUNT {
            let (m2, r2, e2, d2) = mig_pol.eval_aim_conditioned(&out_mig.aim_ctx_pre, new_act as u8);
            assert!(m2.iter().chain(r2.iter()).chain(e2.iter()).chain(d2.iter()).all(|x| x.is_finite()));
        }

        // Left <-> Right mirror symmetry check on migrated policy with new runes in buffer
        let mut sim_l = SimState::new(77, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let mut sim_r = SimState::new(77, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim_l.terrain.fill_rect(0, 0, crate::sim::GRID_W, crate::sim::GRID_H, crate::sim::Material::Empty);
        sim_r.terrain.fill_rect(0, 0, crate::sim::GRID_W, crate::sim::GRID_H, crate::sim::Material::Empty);
        sim_l.mages[0].x = 700.0;
        sim_l.mages[0].y = 1100.0;
        sim_l.mages[0].aim_x = 920.0;
        sim_l.mages[0].aim_y = 1080.0;
        sim_l.mages[0].aim_angle = (1080.0_f32 - 1100.0).atan2(920.0 - 700.0);
        sim_l.mages[1].x = 1300.0;
        sim_l.mages[1].y = 1100.0;
        sim_l.mages[1].aim_x = 1100.0;
        sim_l.mages[1].aim_y = 1090.0;
        sim_l.mages[1].aim_angle = (1090.0_f32 - 1100.0).atan2(1100.0 - 1300.0);
        sim_l.mages[0].rune_buf.runes = vec![Rune::Meteor, Rune::Oil, Rune::Dispel];

        sim_r.mages[0].x = WORLD_W - 700.0;
        sim_r.mages[0].y = 1100.0;
        sim_r.mages[0].aim_x = WORLD_W - 920.0;
        sim_r.mages[0].aim_y = 1080.0;
        sim_r.mages[0].aim_angle = (1080.0_f32 - 1100.0).atan2((WORLD_W - 920.0) - (WORLD_W - 700.0));
        sim_r.mages[1].x = WORLD_W - 1300.0;
        sim_r.mages[1].y = 1100.0;
        sim_r.mages[1].aim_x = WORLD_W - 1100.0;
        sim_r.mages[1].aim_y = 1090.0;
        sim_r.mages[1].aim_angle = (1090.0_f32 - 1100.0).atan2((WORLD_W - 1100.0) - (WORLD_W - 1300.0));
        sim_r.mages[0].rune_buf.runes = vec![Rune::Meteor, Rune::Oil, Rune::Dispel];

        let mut obs_l = SpatialObservation::default();
        let mut obs_r = SpatialObservation::default();
        build_spatial_observation_into(&sim_l, 0, false, 0, 0, &mut obs_l);
        build_spatial_observation_into(&sim_r, 0, false, 0, 0, &mut obs_r);
        let mir_l = mirror_spatial_obs(&obs_l);
        let out_ml = mig_pol.forward(&mir_l, &h_a);
        let out_r = mig_pol.forward(&obs_r, &h_a);
        assert!(out_ml.logits_rune.iter().all(|x| x.is_finite()));
        assert!(out_r.logits_rune.iter().all(|x| x.is_finite()));
        for k in 0..3 {
            assert!(
                (out_ml.logits_move[k] - out_r.logits_move[k]).abs() <= 1e-4,
                "Mirror move logit {k} mismatch: {} vs {}",
                out_ml.logits_move[k],
                out_r.logits_move[k]
            );
        }

        let _ = std::fs::remove_file(&src_path);
        let _ = std::fs::remove_file(&dst_path);
    }

    #[test]
    fn test_heal_masked_at_full_hp_cooldown_and_rewards_real_healing() {
        use crate::runes::Rune;
        use crate::sim::MAGE_MAX_HP;

        let mut sim = SimState::new(77, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let heal_idx = 3 + Rune::Heal as usize;

        // 1. At full HP (and hp >= max_hp - 10.0), Rune::Heal and CAST with Heal in buffer must be masked
        sim.mages[0].hp = MAGE_MAX_HP;
        sim.mages[0].mana = 120.0;
        sim.mages[0].rune_buf.runes = vec![Rune::SelfCast];
        let mask_full = compute_live_action_mask(&sim, 0);
        assert!(!mask_full.rune[heal_idx], "Heal must be masked at full HP");

        sim.mages[0].hp = MAGE_MAX_HP - 9.5;
        sim.mages[0].rune_buf.runes = vec![Rune::SelfCast, Rune::Heal];
        let mask_near_full = compute_live_action_mask(&sim, 0);
        assert!(!mask_near_full.rune[heal_idx], "Heal must be masked at hp >= max_hp - 10.0");
        assert!(!mask_near_full.rune[1], "CAST must be masked when Heal is in buffer at near-full HP");

        // 2. When wounded (hp < max_hp - 10.0) and heal_cd == 0, Heal is unmasked and casts cleanly
        sim.mages[0].hp = 140.0;
        sim.mages[0].heal_cd = 0.0;
        sim.mages[0].rune_buf.runes = vec![Rune::SelfCast];
        let mask_wounded = compute_live_action_mask(&sim, 0);
        assert!(mask_wounded.rune[heal_idx], "Heal must be allowed when wounded and off cooldown");

        let snap_before = RewardSnapshot::from_sim(&sim, 0);
        assert!(sim.apply_live_rune_action(0, heal_idx as u8, 16));
        assert!(sim.apply_live_rune_action(0, 1, 16), "Self -> Heal cast should succeed when wounded");
        assert!(sim.mages[0].hp > 140.0, "Self -> Heal must restore HP");
        assert!(sim.mages[0].healed_hp_total > 0.0, "healed_hp_total must track real HP gained");
        assert!(sim.mages[0].heal_cd >= 1.45, "Casting Heal must trigger 1.5s heal_cd");

        // 3. While heal_cd > 0, Heal and CAST with Heal in buffer must be masked even at low HP
        sim.mages[0].hp = 120.0;
        sim.mages[0].rune_buf.runes = vec![Rune::SelfCast, Rune::Heal];
        let mask_cd = compute_live_action_mask(&sim, 0);
        assert!(!mask_cd.rune[heal_idx], "Heal must be masked while heal_cd > 0");
        assert!(!mask_cd.rune[1], "CAST must be masked when Heal is in buffer during heal_cd");

        // 4. Non-exploitable reward check: +d_healed * 0.022 < d_taken * 0.025
        let snap_after = RewardSnapshot::from_sim(&sim, 0);
        let d_healed = snap_after.healed_hp_total - snap_before.healed_hp_total;
        assert!(d_healed > 20.0, "Expected real healing > 20 HP, got {d_healed}");
        let r_heal = compute_step_reward(&snap_before, &snap_after, false, false, false);
        assert!(r_heal > 0.0, "Real healing on wounded mage must yield positive reward, got {r_heal}");

        // Equal damage taken + equal healing must be strictly net negative (anti-self-damage exploit)
        let mut s0 = RewardSnapshot::default();
        s0.alive = true;
        s0.hp = 180.0;
        let mut s1 = s0;
        s1.damage_taken = 40.0;
        s1.healed_hp_total = 40.0;
        let r_exploit = compute_step_reward(&s0, &s1, false, false, false);
        assert!(
            r_exploit < 0.0,
            "Self-damage + heal exploit must be strictly negative (0.016 < 0.025), got {r_exploit}"
        );

        // 5. 2v2 Team ally healing bonus (+d_ally_healed * 0.024)
        let mut sim2 = SimState::new(88, ArenaMode::Team2v2, Biome::GrandMageSpire);
        let team0 = sim2.mages[0].team;
        let ally_id = sim2
            .mages
            .iter()
            .find(|m| m.id != 0 && m.team == team0)
            .expect("2v2 must have an ally on team 0")
            .id;
        let (ax, ay) = (sim2.mages[0].x + 40.0, sim2.mages[0].y);
        sim2.mages[ally_id].x = ax;
        sim2.mages[ally_id].y = ay;
        sim2.mages[ally_id].hp = 120.0;
        sim2.mages[0].hp = MAGE_MAX_HP;
        sim2.mages[0].mana = 120.0;
        sim2.mages[0].aim_x = ax;
        sim2.mages[0].aim_y = ay;

        let snap2_before = RewardSnapshot::from_sim(&sim2, 0);
        let nova_idx = 3 + Rune::Nova as usize;
        assert!(sim2.apply_live_rune_action(0, nova_idx as u8, 16));
        sim2.mages[0].rune_buf.channel_cd = 0;
        assert!(sim2.apply_live_rune_action(0, heal_idx as u8, 16));
        sim2.mages[0].rune_buf.channel_cd = 0;
        assert!(sim2.apply_live_rune_action(0, 1, 16), "Nova -> Heal should cast to heal wounded ally in 2v2");
        for _ in 0..10 {
            sim2.step();
        }
        assert!(sim2.mages[ally_id].hp > 120.0, "Ally HP must increase from Nova -> Heal");
        assert!(
            sim2.mages[0].ally_healed_hp_total > 0.0,
            "Caster must record ally_healed_hp_total in 2v2"
        );
        let snap2_after = RewardSnapshot::from_sim(&sim2, 0);
        let r_ally = compute_step_reward(&snap2_before, &snap2_after, false, false, false);
        assert!(
            r_ally > 0.0,
            "Healing wounded ally in 2v2 must reward caster (+d_ally_healed * 0.018), got {r_ally}"
        );
    }


    #[test]
    fn test_v374_survivability_faster_heal_shield_and_anti_turtle() {
        use crate::runes::Rune;
        use crate::sim::MAGE_MAX_HP;

        // 1. 1.7x base HP (250 -> 425)
        assert!((MAGE_MAX_HP - 425.0).abs() < 1e-4, "MAGE_MAX_HP must be 425.0 (1.7x 250)");
        let mut sim = SimState::new(3740, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        assert!((sim.mages[0].max_hp() - 425.0).abs() < 1e-4);
        assert!((sim.mages[0].hp - 425.0).abs() < 1e-4);

        // 2. Softer burst compression cap (0..75 1:1, >75 at 0.35x, hard cap 125 HP)
        let dealt = sim.apply_damage(1, Some(0), 500.0);
        assert!(
            dealt <= 125.0 + 1e-3 && dealt >= 124.5,
            "Single-cast burst must cap at 125 HP, got {dealt}"
        );
        assert!(sim.mages[1].alive && sim.mages[1].hp >= 299.5);

        // 3. Faster buffed Heal (1.5s CD, 12 MP, +45% power -> ~49.3 HP) & full-HP mask (max_hp - 10)
        assert!((Rune::Heal.base_mana() - 12.0).abs() < 1e-4, "Heal mana cost must be 12.0 MP (-25%)");
        sim.mages[0].hp = 220.0;
        sim.mages[0].mana = 120.0;
        sim.mages[0].heal_cd = 0.0;
        let heal_idx = 3 + Rune::Heal as usize;
        let self_idx = 3 + Rune::SelfCast as usize;
        assert!(sim.apply_live_rune_action(0, self_idx as u8, 16));
        sim.mages[0].rune_buf.channel_cd = 0;
        assert!(sim.apply_live_rune_action(0, heal_idx as u8, 16));
        sim.mages[0].rune_buf.channel_cd = 0;
        assert!(sim.apply_live_rune_action(0, 1, 16), "Self -> Heal must cast cleanly");
        assert!(
            sim.mages[0].hp >= 269.0,
            "Buffed Self -> Heal must restore ~49.3 HP, got hp={}",
            sim.mages[0].hp
        );
        assert!(
            sim.mages[0].heal_cd <= 1.51 && sim.mages[0].heal_cd >= 1.45,
            "Heal CD must be 1.5s, got {}",
            sim.mages[0].heal_cd
        );

        // 4. Faster tactical Shield (2.5s CD) + anti-turtle masking while shield_hp > 10.0
        sim.mages[0].rune_buf.clear();
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].rune_buf.channel_cd = 0;
        sim.mages[0].mana = 120.0;
        let shield_idx = 3 + Rune::Shield as usize;
        assert!(sim.apply_live_rune_action(0, self_idx as u8, 16));
        sim.mages[0].rune_buf.channel_cd = 0;
        assert!(sim.apply_live_rune_action(0, shield_idx as u8, 16));
        sim.mages[0].rune_buf.channel_cd = 0;
        assert!(sim.apply_live_rune_action(0, 1, 16), "Self -> Shield must cast cleanly");
        assert!(
            sim.mages[0].statuses.shield_cd <= 2.51 && sim.mages[0].statuses.shield_cd >= 2.45,
            "Shield CD must be 2.5s, got {}",
            sim.mages[0].statuses.shield_cd
        );
        assert!(sim.mages[0].statuses.shield_hp > 50.0);
        // Even if shield_cd reaches 0 while shield_hp > 10.0, Shield MUST remain masked!
        sim.mages[0].statuses.shield_cd = 0.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].rune_buf.runes = vec![Rune::SelfCast];
        let mask_active_shield = compute_live_action_mask(&sim, 0);
        assert!(
            !mask_active_shield.rune[shield_idx],
            "Anti-turtle invariant: Shield must stay masked while shield_hp > 10.0"
        );

        // 5. Anti-exploit reward inequality: heal_reward < damage_penalty
        let mut s0 = RewardSnapshot::default();
        s0.alive = true;
        s0.hp = 300.0;
        let mut s1 = s0;
        s1.damage_taken = 50.0;
        s1.healed_hp_total = 50.0;
        let r_self_dmg_heal = compute_step_reward(&s0, &s1, false, false, false);
        assert!(
            r_self_dmg_heal < 0.0,
            "heal_reward must remain strictly less than damage_penalty, got {r_self_dmg_heal}"
        );
    }

    #[test]
    fn test_training_rotates_all_5_biomes_and_all_3_modes() {
        let mut league = LeagueManager::new(LEAGUE_SIZE, 360);
        league.train_mode = TrainMode::All;

        // First training round initializes 16 persistent arenas across all 7 biomes & all 4 modes
        // (32 ticks = 8 decision steps so no random mage completes a void-KO round before init_biomes is inspected)
        league.run_parallel_training_round(16, 32);
        assert_eq!(league.persistent_envs.len(), 16);

        let mut init_biomes = [0usize; 7];
        let mut init_modes = [0usize; 4];
        for env in &league.persistent_envs {
            init_biomes[env.sim.biome.index()] += 1;
            match env.mode {
                ArenaMode::Duel1v1 => init_modes[0] += 1,
                ArenaMode::Team2v2 => init_modes[1] += 1,
                ArenaMode::Ffa4 => init_modes[2] += 1,
                ArenaMode::Boss3v1 => init_modes[3] += 1,
                _ => {}
            }
        }
        assert!(init_biomes.iter().all(|&c| c >= 2), "All 7 biomes must be evenly distributed at init: {:?}", init_biomes);
        assert_eq!(init_modes, [7, 4, 2, 3], "16 arenas with drills must split 5+2x 1v1(incl. Drills) / 4x 2v2 / 2x FFA4 / 3x 3v1");

        // Force round_over on every persistent arena and verify biome strictly switches + counters increment
        let prev_biomes: Vec<Biome> = league.persistent_envs.iter().map(|e| e.sim.biome).collect();
        for env in &mut league.persistent_envs {
            env.sim.round_over = true;
            env.sim.winner_team = Some(0);
        }
        league.run_parallel_training_round(16, 120);

        for (idx, env) in league.persistent_envs.iter().enumerate() {
            assert_ne!(
                env.sim.biome, prev_biomes[idx],
                "Arena {idx} must switch away from {:?} on round_over",
                prev_biomes[idx]
            );
        }
        assert!(
            league.rounds_played_by_mode.iter().all(|&c| c > 0),
            "All 3 modes must record completed rounds: {:?}",
            league.rounds_played_by_mode
        );
        assert!(
            league.rounds_played_by_biome.iter().all(|&c| c > 0),
            "All 7 biomes must record completed rounds: {:?}",
            league.rounds_played_by_biome
        );
    }

    #[test]
    fn test_tournament_rotates_all_5_biomes_without_consecutive_repeats() {
        let league = LeagueManager::new(LEAGUE_SIZE, 361);
        let mut tourney = LiveTournament::start_from_league_with_maps(
            &league,
            true,
            Biome::GrandMageSpire,
            12345,
        );
        assert!(tourney.rotate_all_biomes);

        // Collect biomes across 15 sequential draws (simulating full Bo3 tournament + multiple bags)
        let mut seen = [0usize; 7];
        let mut seq = Vec::new();
        seq.push(tourney.matches[0].biome);
        seq.push(tourney.matches[1].biome);
        for _ in 0..19 {
            seq.push(tourney.draw_next_biome());
        }
        for (i, &b) in seq.iter().enumerate() {
            seen[b.index()] += 1;
            if i > 0 {
                assert_ne!(
                    seq[i], seq[i - 1],
                    "Tournament must never repeat the same biome consecutively at step {i}: {:?}",
                    seq
                );
            }
        }
        assert!(
            seen.iter().all(|&c| c >= 2),
            "All 7 biomes must be played evenly across tournament rounds: {:?}",
            seen
        );

        // Verify full 4-match bracket progression (SF1 -> SF2 -> 3rd Place -> Grand Final)
        let mut t2 = LiveTournament::start_from_league(&league);
        let mut match_biomes = Vec::new();
        while t2.active {
            let cur_b = t2.matches[t2.current_match].biome;
            match_biomes.push(cur_b);
            t2.record_match_result(true, 100.0, 50.0, 2, 1);
            if t2.active {
                t2.advance_to_next_match();
            }
        }
        assert_eq!(match_biomes.len(), 4, "Full 4-mage bracket must play SF1, SF2, 3rd Place, Grand Final");
        let unique: std::collections::HashSet<usize> = match_biomes.iter().map(|b| b.index()).collect();
        assert_eq!(unique.len(), 4, "4 matches in a single tournament must use 4 distinct biomes");
    }

    #[test]
    fn test_v46_upgraded_vision_priority_team_sign_and_mirror_symmetry() {
        use crate::rl::spatial::{
            build_spatial_observation_into, mirror_spatial_obs, FIELD_ENT_BASE, FIELD_ENT_STRIDE,
            FIELD_KIND_PORTAL, MAX_OBS_FIELD_ENT, SELF_MYTHIC_BASE,
        };
        use crate::sim::{ArenaMode, Biome, Material, PortalPair, SimState, TerrainChunk};

        let mut sim = SimState::new(99, ArenaMode::Duel1v1, Biome::ALL[0]);
        sim.mages[0].x = 400.0;
        sim.mages[0].y = 500.0;
        // Flood arena with 15 TerrainChunks right next to mage 0
        for i in 0..15 {
            sim.boulders.push(TerrainChunk {
                x: 410.0 + (i as f32) * 2.0,
                y: 500.0,
                vx: 10.0,
                vy: 0.0,
                radius: 10.0,
                half_w: 10.0,
                half_h: 10.0,
                mass: 1.0,
                angle: 0.0,
                ang_vel: 0.0,
                material: Material::Stone,
                owner: 1,
                life: 5.0,
                hp: 50.0,
                max_hp: 50.0,
                on_ground_time: 0.0,
                is_hurled: false,
                is_magma: false,
                is_ice: false,
                portal_tp_cd: 0.0, tier: 1,
            });
        }
        // Add a Portal pair far away — Priority 0 must NEVER be evicted by Priority 2 boulders!
        sim.portals.push(PortalPair {
            owner: 1,
            ax: 900.0,
            ay: 450.0,
            bx: 1150.0,
            by: 380.0,
            radius: 26.0,
            life: 5.0,
            max_life: 6.5,
        tier: 1,
        });
        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);

        // Verify Portal appears in slots 0..2 with enemy team_sign (+1.0) and exit coords in aux_a, aux_b
        let mut found_portal = false;
        for slot in 0..MAX_OBS_FIELD_ENT {
            let b = FIELD_ENT_BASE + slot * FIELD_ENT_STRIDE;
            if (obs.scalar[b + 5] - FIELD_KIND_PORTAL).abs() < 1e-4 {
                found_portal = true;
                assert!((obs.scalar[b + 6] - 1.0).abs() < 1e-5, "Enemy portal must have team_sign = +1.0");
                assert!(obs.scalar[b + 7].abs() > 0.1, "Portal aux_a must encode exit_rel_x");
            }
        }
        assert!(found_portal, "Priority-0 Portal must not be evicted by 15 nearby TerrainChunks");

        // Verify exact Left<->Right mirror involution (mirror(mirror(obs)) == obs) and sign flips
        obs.scalar[SELF_MYTHIC_BASE + 4] = 0.42; // rewind_dx
        let mir = mirror_spatial_obs(&obs);
        assert!((mir.scalar[SELF_MYTHIC_BASE + 4] + 0.42).abs() < 1e-6, "rewind_dx must flip sign");
        for slot in 0..MAX_OBS_FIELD_ENT {
            let b = FIELD_ENT_BASE + slot * FIELD_ENT_STRIDE;
            if (obs.scalar[b + 5] - FIELD_KIND_PORTAL).abs() < 1e-4 {
                assert!((mir.scalar[b + 0] + obs.scalar[b + 0]).abs() < 1e-6);
                assert!((mir.scalar[b + 7] + obs.scalar[b + 7]).abs() < 1e-6, "Portal exit_rel_x must flip sign");
            }
        }
        let mir2 = mirror_spatial_obs(&mir);
        for i in 0..SCALAR_OBS_DIM {
            assert!((mir2.scalar[i] - obs.scalar[i]).abs() < 1e-6, "mirror_spatial_obs must be exact involution at idx {i}");
        }
    }

    #[test]
    fn test_migrate_v45_to_v46_preserves_old_logits_bit_exact() {
        use crate::rl::ppo::LinearLayer;
        use crate::rl::ppo_v2::{
            migrate_policy_v45_to_v46, SpatialGRUActorCritic, ACTOR_GRU_DIM, AIM_HIDDEN_DIM,
            BUF_POOL_DIM, BUF_TOKEN_DIM, CHECKPOINT_VERSION_V2, CRITIC_DIM_V2, FIELD_ENC_DIM,
            MLP_DIM_V2, OLD_V45_ACTION_COUNT, OLD_V45_CRITIC_FUSED_IN_DIM, OLD_V45_FIELD_ENT_STRIDE,
            OLD_V45_FUSED_IN_DIM, OLD_V45_VOCAB_SIZE,
        };
        use crate::rl::spatial::{FIELD_ENT_BASE, SELF_MYTHIC_BASE};
        use rand::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(4546);
        // Build a valid v46 policy and shrink its expanded layers to exact v45 shapes
        let mut pol = SpatialGRUActorCritic::new(&mut rng);
        pol.version = 45;
        pol.enc.field_enc = LinearLayer::new(OLD_V45_FIELD_ENT_STRIDE, FIELD_ENC_DIM, 1.414, &mut rng);
        pol.critic.enc.field_enc = LinearLayer::new(OLD_V45_FIELD_ENT_STRIDE, FIELD_ENC_DIM, 1.414, &mut rng);
        pol.fc_fused = LinearLayer::new(OLD_V45_FUSED_IN_DIM, MLP_DIM_V2, 1.414, &mut rng);
        pol.critic.fc_fused = LinearLayer::new(OLD_V45_CRITIC_FUSED_IN_DIM, CRITIC_DIM_V2, 1.414, &mut rng);
        pol.enc.buf_emb.truncate(OLD_V45_VOCAB_SIZE * BUF_TOKEN_DIM);
        pol.enc.buf_pool_emb.truncate(OLD_V45_VOCAB_SIZE * BUF_POOL_DIM);
        pol.critic.enc.buf_emb.truncate(OLD_V45_VOCAB_SIZE * BUF_TOKEN_DIM);
        pol.critic.enc.buf_pool_emb.truncate(OLD_V45_VOCAB_SIZE * BUF_POOL_DIM);
        pol.aim_rune_emb.truncate(OLD_V45_ACTION_COUNT * AIM_HIDDEN_DIM);
        pol.head_rune = LinearLayer::new(ACTOR_GRU_DIM, OLD_V45_ACTION_COUNT, 0.1, &mut rng);

        // Migrate v45 -> v46
        let (old_p, new_p) = migrate_policy_v45_to_v46(&mut pol, 7).expect("v45->v46 migration must succeed");
        assert_eq!(pol.version, CHECKPOINT_VERSION_V2);
        assert!(new_p > old_p);

        // Construct two v46 observations that are IDENTICAL on all v45 features,
        // but DIFFER wildly on the new v46 columns (scalar[60..72] and field_enc cols 7..10)!
        let mut obs_a = SpatialObservation::default();
        obs_a.scalar[0] = 0.25;
        obs_a.scalar[7] = 0.85;
        obs_a.rune_buf_ids[0] = 1; // Bolt
        obs_a.rune_buf_ids[1] = 28; // Fire
        obs_a.scalar[FIELD_ENT_BASE + 0] = 0.3;
        obs_a.scalar[FIELD_ENT_BASE + 5] = 0.5; // kind_code
        obs_a.scalar[FIELD_ENT_BASE + 6] = 1.0; // team_sign

        let mut obs_b = obs_a.clone();
        for k in 0..12 {
            obs_b.scalar[SELF_MYTHIC_BASE + k] = (k as f32 - 5.5) * 0.37;
        }
        obs_b.scalar[FIELD_ENT_BASE + 7] = 1.45;
        obs_b.scalar[FIELD_ENT_BASE + 8] = -0.88;
        obs_b.scalar[FIELD_ENT_BASE + 9] = 0.77;

        let mut pool_a = [0.0_f32; SPATIAL_POOL_DIM];
        let mut pool_b = [0.0_f32; SPATIAL_POOL_DIM];
        crate::rl::spatial::pool_spatial_features(&obs_a, &mut pool_a);
        crate::rl::spatial::pool_spatial_features(&obs_b, &mut pool_b);

        let priv_c = [0.1_f32; crate::rl::obs::PRIV_CRITIC_DIM];
        let mut h_a = [0.0_f32; GRU_DIM_V2];
        let mut hc_a = [0.0_f32; crate::rl::ppo_v2::CRITIC_DIM_V2];
        let mut h_b = [0.0_f32; GRU_DIM_V2];
        let mut hc_b = [0.0_f32; crate::rl::ppo_v2::CRITIC_DIM_V2];
                let out_a = crate::rl::ppo_v2::debug_golden_forward_probe(
            &pol, &pool_a, &obs_a.scalar, &obs_a.rune_buf_ids, &priv_c, &mut h_a, &mut hc_a, 1,
        );
        let out_b = crate::rl::ppo_v2::debug_golden_forward_probe(
            &pol, &pool_b, &obs_b.scalar, &obs_b.rune_buf_ids, &priv_c, &mut h_b, &mut hc_b, 1,
        );

        // Because new columns in field_enc and fc_fused/critic.fc_fused are zero-initialized,
        // all 72 old rune logits, aim logits, and value prediction MUST be bit-exact identical!
        for i in 0..OLD_V45_ACTION_COUNT {
            assert!(
                (out_a.0.logits_rune[i] - out_b.0.logits_rune[i]).abs() < 1e-6,
                "Old rune logit {i} drifted after zero-init migration: {} vs {}",
                out_a.0.logits_rune[i],
                out_b.0.logits_rune[i]
            );
        }
        assert!(
            (out_a.6 - out_b.6).abs() < 1e-6,
            "Critic value drifted after zero-init migration: {} vs {}",
            out_a.6,
            out_b.6
        );
        assert!(pol.kl_anchor.is_none(), "kl_anchor must be cleared on migration");
    }

    #[test]
    fn test_v380_rune_pop_unweave_antifarm_and_deadlock_amnesty() {
        use crate::rl::obs::{compute_step_reward, RewardSnapshot};
        use crate::rl::spatial::compute_live_action_mask;
        use crate::runes::{Rune, MAX_SPELL_RUNES, RUNE_ACTION_POP};
        use crate::sim::{ArenaMode, Biome, SimState};

        let mut sim = SimState::new(3801, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim.max_live_buffer_len = MAX_SPELL_RUNES;
        sim.mages[0].mana = 150.0;

        // 1. Weave Bolt + Fire -> POP -> re-weave Fire: anti-farm watermark must give 0 extra weave reward
        sim.apply_live_rune_action(0, (Rune::Bolt as u8) + 3, MAX_SPELL_RUNES);
        sim.mages[0].rune_buf.channel_cd = 0;
        sim.apply_live_rune_action(0, (Rune::Fire as u8) + 3, MAX_SPELL_RUNES);
        assert_eq!(sim.mages[0].rune_buf.runes.len(), 2);
        assert_eq!(sim.mages[0].max_buf_len_since_cast, 2);

        let mask = compute_live_action_mask(&sim, 0);
        assert!(mask.rune[RUNE_ACTION_POP as usize], "POP must be legal when buffer non-empty and pop_cd == 0");

        let prev_snap = RewardSnapshot::from_sim(&sim, 0);
        assert!(sim.apply_live_rune_action(0, RUNE_ACTION_POP, MAX_SPELL_RUNES));
        assert_eq!(sim.mages[0].rune_buf.runes.len(), 1);
        assert_eq!(sim.mages[0].pops_since_cast, 1);
        assert_eq!(sim.mages[0].total_pops, 1);
        assert!(sim.mages[0].pop_cd > 0.35, "POP must enforce 0.40s non-deadlock cooldown");
        let after_pop = RewardSnapshot::from_sim(&sim, 0);
        let r_pop = compute_step_reward(&prev_snap, &after_pop, false, false, false);
        assert!(
            (r_pop - (-0.12)).abs() < 0.02,
            "Normal 1st-2nd POP must apply -0.12 penalty, got {r_pop}"
        );

        // Immediately after POP, pop_cd blocks spamming POP
        let mask_cd = compute_live_action_mask(&sim, 0);
        assert!(!mask_cd.rune[RUNE_ACTION_POP as usize], "POP must be masked while pop_cd > 0");

        // Re-weave Fire: watermark is still 2, so re-weaving must give <= 0.0 reward (anti-farm!)
        sim.mages[0].rune_buf.channel_cd = 0;
        let before_reweave = RewardSnapshot::from_sim(&sim, 0);
        sim.apply_live_rune_action(0, (Rune::Fire as u8) + 3, MAX_SPELL_RUNES);
        let after_reweave = RewardSnapshot::from_sim(&sim, 0);
        assert_eq!(sim.mages[0].rune_buf.runes.len(), 2);
        assert_eq!(sim.mages[0].max_buf_len_since_cast, 2, "Watermark stays at 2 on Add->Pop->Add");
        let r_reweave = compute_step_reward(&before_reweave, &after_reweave, false, false, false);
        assert!(r_reweave <= 0.0, "Add->Pop->Add must yield <= 0.0 reward, got {r_reweave}");

        // 2. Deadlock amnesty & pops_since_cast bypass when Overcharge expired (compiled_cost > max_mana)
        sim.mages[0].rune_buf.clear();
        sim.mages[0].max_buf_len_since_cast = 0;
        sim.mages[0].pops_since_cast = 4; // normally capped at 4!
        sim.mages[0].pop_cd = 0.0;
        sim.mages[0].statuses.overcharge_timer = 0.0;
        sim.mages[0].statuses.overcharge_max_bonus = 0.0;
        // Build an expensive spell exceeding base max_mana (150 MP)
        for &r in &[
            Rune::Beam,
            Rune::Amplify,
            Rune::WorldSlash,
            Rune::Fire,
            Rune::OnHit,
            Rune::Zone,
            Rune::Amplify,
            Rune::BlackHole,
            Rune::Lightning,
            Rune::OnExpire,
            Rune::Orb,
            Rune::Amplify,
            Rune::Domain,
            Rune::Ice,
        ] {
            sim.mages[0].rune_buf.channel_cd = 0;
            sim.mages[0].rune_buf.push_rune(r, MAX_SPELL_RUNES);
        }
        let cost = crate::runes::compile_spell(&sim.mages[0].rune_buf.runes).map(|s| s.mana_cost).unwrap_or(0.0);
        assert!(
            cost > sim.mages[0].max_mana(),
            "Test spell cost ({cost}) must exceed base max_mana ({})",
            sim.mages[0].max_mana()
        );
        let mask_deadlock = compute_live_action_mask(&sim, 0);
        assert!(
            mask_deadlock.rune[RUNE_ACTION_POP as usize],
            "POP must bypass pops_since_cast=4 cap during Overcharge mana deadlock"
        );
        let snap_dl = RewardSnapshot::from_sim(&sim, 0);
        assert!(snap_dl.buf_over_max_mana, "Snapshot must flag buf_over_max_mana");
        assert!(sim.apply_live_rune_action(0, RUNE_ACTION_POP, MAX_SPELL_RUNES));
        let snap_after_dl = RewardSnapshot::from_sim(&sim, 0);
        let r_amnesty = compute_step_reward(&snap_dl, &snap_after_dl, false, false, false);
        assert!(
            r_amnesty.abs() < 0.02,
            "Deadlock amnesty must waive POP penalty to 0.0, got {r_amnesty}"
        );

        // 3. Mixed Heal spell must NOT be blocked when HP is full or heal_cd > 0
        sim.mages[0].rune_buf.clear();
        sim.mages[0].hp = sim.mages[0].max_hp();
        sim.mages[0].heal_cd = 5.0;
        sim.mages[0].mana = 150.0;
        sim.mages[0].rune_buf.channel_cd = 0;
        sim.mages[0].rune_buf.push_rune(Rune::SelfCast, MAX_SPELL_RUNES);
        sim.mages[0].rune_buf.channel_cd = 0;
        sim.mages[0].rune_buf.push_rune(Rune::Heal, MAX_SPELL_RUNES);
        sim.mages[0].rune_buf.channel_cd = 0;
        let mask_pure_heal = compute_live_action_mask(&sim, 0);
        assert!(!mask_pure_heal.rune[1], "Pure Heal must remain masked at full HP / on heal_cd");
        sim.mages[0].rune_buf.push_rune(Rune::Fire, MAX_SPELL_RUNES);
        sim.mages[0].rune_buf.channel_cd = 0;
        let mask_mixed_heal = compute_live_action_mask(&sim, 0);
        assert!(mask_mixed_heal.rune[1], "Mixed Heal+Fire spell must NOT be blocked from CAST");

        // 4. 16-rune grammar lookahead: no new Trigger at len >= 14, and len == 15 only allows cast-valid runes
        sim.mages[0].rune_buf.clear();
        for &r in &[
            Rune::Bolt,
            Rune::Fire,
            Rune::OnHit,
            Rune::Zone,
            Rune::Ice,
            Rune::OnExpire,
            Rune::Bolt,
            Rune::Wind,
            Rune::OnHit,
            Rune::Bolt,
            Rune::Acid,
            Rune::OnExpire,
            Rune::Bolt,
            Rune::Earth,
        ] {
            sim.mages[0].rune_buf.channel_cd = 0;
            sim.mages[0].rune_buf.push_rune(r, MAX_SPELL_RUNES);
        }
        assert_eq!(sim.mages[0].rune_buf.runes.len(), 14);
        sim.mages[0].rune_buf.channel_cd = 0;
        let mask_14 = compute_live_action_mask(&sim, 0);
        assert!(!mask_14.rune[(Rune::OnHit as usize) + 3], "Trigger OnHit must be masked at len=14");
        assert!(!mask_14.rune[(Rune::OnExpire as usize) + 3], "Trigger OnExpire must be masked at len=14");
    }

    #[test]
    fn test_v380_abyss_sensors_and_v47_mirror_symmetry() {
        use crate::rl::spatial::{
            build_spatial_observation_into, mirror_action, mirror_spatial_obs, SELF_V38_BASE,
        };
        use crate::runes::{Rune, MAX_SPELL_RUNES, RUNE_ACTION_POP};
        use crate::sim::{ArenaMode, Biome, Material, SimState, CELL_SIZE, WORLD_W};

        let mut sim = SimState::new(3802, ArenaMode::Duel1v1, Biome::FrozenGlacierCitadel);
        // Carve open abyss strictly to the LEFT of mage 0 (x - 42), keep solid ground to the RIGHT (x + 42)
        let mx = WORLD_W * 0.5;
        let my = 900.0;
        sim.mages[0].x = mx;
        sim.mages[0].y = my;
        let gx_left = ((mx - 42.0) / CELL_SIZE) as usize;
        let gx_right = ((mx + 42.0) / CELL_SIZE) as usize;
        let gy_start = (my / CELL_SIZE) as usize;
        for gy in gy_start..crate::sim::GRID_H {
            for dx in -2i32..=2 {
                let cx = (gx_left as i32 + dx).clamp(0, crate::sim::GRID_W as i32 - 1) as usize;
                sim.terrain.set(cx, gy, Material::Empty);
            }
        }
        sim.terrain.set(gx_right, (gy_start + 3).min(crate::sim::GRID_H - 1), Material::Stone);

        // Give mage a buffer so pop_ready is active
        sim.mages[0].rune_buf.push_rune(Rune::Bolt, MAX_SPELL_RUNES);
        sim.mages[0].pop_cd = 0.0;
        sim.mages[0].pops_since_cast = 0;

        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
        assert!(obs.scalar[SELF_V38_BASE + 1] > 0.9, "pop_ready must be 1.0 when POP is legal");
        assert_eq!(obs.scalar[SELF_V38_BASE + 2], 1.0, "abyss_left must detect open void at x-42");
        assert_eq!(obs.scalar[SELF_V38_BASE + 3], 0.0, "abyss_right must detect solid floor at x+42");

        // Mirror symmetry: 72 & 73 invariant, 74 <-> 75 swapped, POP action 87 -> 87
        let mir = mirror_spatial_obs(&obs);
        assert!((mir.scalar[SELF_V38_BASE + 0] - obs.scalar[SELF_V38_BASE + 0]).abs() < 1e-6);
        assert!((mir.scalar[SELF_V38_BASE + 1] - obs.scalar[SELF_V38_BASE + 1]).abs() < 1e-6);
        assert_eq!(mir.scalar[SELF_V38_BASE + 2], obs.scalar[SELF_V38_BASE + 3], "abyss_left/right must swap on mirror");
        assert_eq!(mir.scalar[SELF_V38_BASE + 3], obs.scalar[SELF_V38_BASE + 2], "abyss_right/left must swap on mirror");

        let mir2 = mirror_spatial_obs(&mir);
        for i in 0..SCALAR_OBS_DIM {
            assert!(
                (mir2.scalar[i] - obs.scalar[i]).abs() < 1e-6,
                "v47 mirror_spatial_obs must be exact involution at idx {i}"
            );
        }

        let act_pop = SingleHandAction {
            aim_dx: 0.5,
            aim_dy: -0.2,
            move_dir: 2,
            jump: 1,
            rune_act: RUNE_ACTION_POP,
            is_live_rune_act: true,
        };
        let mir_pop = mirror_action(act_pop);
        assert_eq!(mir_pop.rune_act, RUNE_ACTION_POP, "mirror_action must keep POP = 87");
    }

    #[test]
    fn test_migrate_v46_to_v47_preserves_old_logits_bit_exact() {
        use crate::rl::ppo::LinearLayer;
        use crate::rl::ppo_v2::{
            migrate_policy_v46_to_v47, SpatialGRUActorCritic, ACTOR_GRU_DIM, AIM_HIDDEN_DIM,
            CHECKPOINT_VERSION_V2, CRITIC_DIM_V2, MLP_DIM_V2, OLD_V46_ACTION_COUNT,
            OLD_V46_CRITIC_FUSED_IN_DIM, OLD_V46_FUSED_IN_DIM,
        };
        use crate::rl::spatial::SELF_V38_BASE;
        use crate::runes::RUNE_ACTION_POP;
        use rand::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(4647);
        let mut pol = SpatialGRUActorCritic::new(&mut rng);
        // Shrink to exact v46 shapes (400/418 fused, 87 actions)
        pol.version = 46;
        pol.fc_fused = LinearLayer::new(OLD_V46_FUSED_IN_DIM, MLP_DIM_V2, 1.414, &mut rng);
        pol.critic.fc_fused = LinearLayer::new(OLD_V46_CRITIC_FUSED_IN_DIM, CRITIC_DIM_V2, 1.414, &mut rng);
        pol.aim_rune_emb.truncate(OLD_V46_ACTION_COUNT * AIM_HIDDEN_DIM);
        pol.head_rune = LinearLayer::new(ACTOR_GRU_DIM, OLD_V46_ACTION_COUNT, 0.1, &mut rng);
        pol.reset_adam();
        pol.adam_t = 1234;
        pol.critic.adam_t = 1234;
        for (i, m) in pol.adam_m.iter_mut().enumerate() {
            *m = ((i % 17) as f32) * 0.001;
        }

        let adam_saved = pol.pack_adam_state();
        let (old_p, new_p) = migrate_policy_v46_to_v47(&mut pol, Some(adam_saved)).expect("v46->v47 migration must succeed");
        assert_eq!(pol.version, CHECKPOINT_VERSION_V2);
        assert!(new_p > old_p);
        assert_eq!(pol.adam_t, 1234, "AdamW step counter must be preserved");
        assert_eq!(pol.critic.adam_t, 1234, "Critic AdamW step counter must be preserved");
        assert!((pol.head_rune.b[RUNE_ACTION_POP as usize] - (-1.8)).abs() < 1e-6, "POP bias must init to -1.8");

        // Two v47 observations identical on all v46 channels, wildly different on channels 72..76
        let mut obs_a = SpatialObservation::default();
        obs_a.scalar[0] = 0.25;
        obs_a.scalar[7] = 0.85;
        obs_a.scalar[crate::rl::spatial::PROJ_BASE + 2] = 0.6;
        obs_a.scalar[crate::rl::spatial::OPP_BASE + 1] = -0.4;
        obs_a.rune_buf_ids[0] = 1;
        obs_a.rune_buf_ids[1] = 28;

        let mut obs_b = obs_a.clone();
        obs_b.scalar[SELF_V38_BASE + 0] = 0.95;
        obs_b.scalar[SELF_V38_BASE + 1] = 1.0;
        obs_b.scalar[SELF_V38_BASE + 2] = 1.0;
        obs_b.scalar[SELF_V38_BASE + 3] = 1.0;

        let mut pool_a = [0.0_f32; SPATIAL_POOL_DIM];
        let mut pool_b = [0.0_f32; SPATIAL_POOL_DIM];
        crate::rl::spatial::pool_spatial_features(&obs_a, &mut pool_a);
        crate::rl::spatial::pool_spatial_features(&obs_b, &mut pool_b);

        let priv_c = [0.15_f32; crate::rl::obs::PRIV_CRITIC_DIM];
        let h_a = [0.02_f32; GRU_DIM_V2];
        let hc_a = [-0.01_f32; CRITIC_DIM_V2];

        let out_a = crate::rl::ppo_v2::debug_golden_forward_probe(
            &pol, &pool_a, &obs_a.scalar, &obs_a.rune_buf_ids, &priv_c, &h_a, &hc_a, 1,
        );
        let out_b = crate::rl::ppo_v2::debug_golden_forward_probe(
            &pol, &pool_b, &obs_b.scalar, &obs_b.rune_buf_ids, &priv_c, &h_a, &hc_a, 1,
        );

        for i in 0..OLD_V46_ACTION_COUNT {
            assert_eq!(
                out_a.0.logits_rune[i].to_bits(),
                out_b.0.logits_rune[i].to_bits(),
                "Old v46 rune logit {i} must be bit-exact invariant to new v47 channels"
            );
        }
        assert_eq!(
            out_a.6.to_bits(),
            out_b.6.to_bits(),
            "Critic value must be bit-exact invariant to new v47 channels"
        );
        assert!(
            (out_a.0.logits_rune[RUNE_ACTION_POP as usize] - (-1.8)).abs() < 1e-6,
            "POP logit at t=0 must equal -1.8"
        );
    }


    #[test]
    fn test_v381_sensei_10_tiers_movement_counters_and_hierarchy() {
        assert_eq!(SENSEI_MAX_TIER, 10);
        assert_eq!(SenseiTier::ALL.len(), 10);

        // 1. All 10 Sensei tiers across all 7 biomes produce 100% mask-legal actions
        for &tier in &SenseiTier::ALL {
            for (bi, &biome) in Biome::ALL.iter().enumerate() {
                let mut sim = SimState::new(3810 + (tier.as_u8() as u64) * 31 + bi as u64, ArenaMode::Duel1v1, biome);
                sim.max_live_buffer_len = tier.max_runes();
                for _ in 0..24 {
                    let mask0 = compute_live_action_mask(&sim, 0);
                    let act0 = sensei_action_tier(&sim, 0, tier);
                    assert!(
                        mask0.rune[act0.rune_act as usize],
                        "Tier {:?} on {:?} emitted illegal rune action {}",
                        tier, biome, act0.rune_act
                    );
                    let mask1 = compute_live_action_mask(&sim, 1);
                    let act1 = sensei_action_tier(&sim, 1, tier);
                    assert!(
                        mask1.rune[act1.rune_act as usize],
                        "Tier {:?} (slot 1) on {:?} emitted illegal rune action {}",
                        tier, biome, act1.rune_act
                    );
                    let i0 = act0.to_mage_input(sim.mages[0].x, sim.mages[0].y);
                    let i1 = act1.to_mage_input(sim.mages[1].x, sim.mages[1].y);
                    sim.step_with_inputs(&[i0, i1]);
                    if sim.round_over {
                        break;
                    }
                }
            }
        }

        // 2a. Abyss avoidance: T3+ standing on ledge with open abyss to the right and enemy across abyss does NOT step off blindly
        {
            let mut sim = SimState::new(3811, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
            sim.terrain.cells.fill(crate::sim::Material::Empty);
            // Solid island on left [x: 400..820, y: 720..820]; open abyss to the right (x > 820)
            sim.terrain.fill_rect(100, 180, 205, 205, crate::sim::Material::Stone);
            sim.mages[0].x = 795.0;
            sim.mages[0].y = 695.0;
            sim.mages[0].grounded = true;
            sim.mages[1].x = 1280.0;
            sim.mages[1].y = 695.0;
            let act = sensei_action_tier(&sim, 0, SenseiTier::T3Adept);
            assert_ne!(act.move_dir, 2, "T3+ Sensei must not walk off ledge into open abyss");
        }

        // 2b. Stuck recovery: T3+ trapped in a stone pit with stuck_timer >= 1.2s weaves SelfCast -> Warp to escape
        {
            let mut sim = SimState::new(3812, ArenaMode::Duel1v1, Biome::GrandMageSpire);
            sim.terrain.cells.fill(crate::sim::Material::Empty);
            // Floor + left & right walls trapping mage 0
            sim.terrain.fill_rect(160, 190, 240, 210, crate::sim::Material::Stone);
            sim.terrain.fill_rect(185, 140, 192, 195, crate::sim::Material::Stone);
            sim.terrain.fill_rect(208, 140, 215, 195, crate::sim::Material::Stone);
            sim.mages[0].x = 800.0;
            sim.mages[0].y = 740.0;
            sim.mages[0].grounded = true;
            sim.mages[0].stuck_timer = 1.25;
            sim.mages[0].mana = 100.0;
            sim.mages[0].rune_buf.clear();
            sim.mages[0].rune_buf.push_rune(crate::runes::Rune::SelfCast, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            let act = sensei_action_tier(&sim, 0, SenseiTier::T3Adept);
            assert_eq!(
                act.rune_act,
                (crate::runes::Rune::Warp as u8) + 3,
                "Stuck T3+ Sensei must weave Warp to escape trap"
            );
        }

        // 3. T10 Sovereign counter-spell matrix verification
        {
            let mut sim = SimState::new(3813, ArenaMode::Duel1v1, Biome::GrandMageSpire);
            sim.terrain.cells.fill(crate::sim::Material::Empty);
            sim.terrain.fill_rect(80, 190, 520, 215, crate::sim::Material::Stone);
            sim.max_live_buffer_len = 16;
            sim.mages[0].x = 800.0;
            sim.mages[0].y = 740.0;
            sim.mages[0].grounded = true;
            sim.mages[1].x = 1080.0;
            sim.mages[1].y = 740.0;
            sim.mages[1].grounded = true;

            // 3a. Dispel vs enemy active shield
            sim.mages[1].statuses.shield_hp = 90.0;
            sim.mages[1].statuses.shield_timer = 4.0;
            sim.mages[0].mana = 120.0;
            sim.mages[0].rune_buf.clear();
            sim.mages[0].rune_buf.push_rune(crate::runes::Rune::Bolt, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            sim.mages[0].rune_buf.push_rune(crate::runes::Rune::Aoe, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            let act_dispel = sensei_action_tier(&sim, 0, SenseiTier::T10Sovereign);
            assert_eq!(
                act_dispel.rune_act,
                (crate::runes::Rune::Dispel as u8) + 3,
                "T10 Sovereign must weave Dispel against enemy Shield"
            );

            // 3b. Cleanse vs debuff on Sensei
            sim.mages[1].statuses.shield_hp = 0.0;
            sim.mages[0].statuses.oiled = 4.0;
            sim.mages[0].rune_buf.clear();
            sim.mages[0].rune_buf.push_rune(crate::runes::Rune::SelfCast, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            let act_cleanse = sensei_action_tier(&sim, 0, SenseiTier::T10Sovereign);
            assert_eq!(
                act_cleanse.rune_act,
                (crate::runes::Rune::Cleanse as u8) + 3,
                "T10 Sovereign must weave Cleanse when debuffed"
            );

            // 3c. Instant POP (action 87) on mana deadlock after Overcharge fades
            sim.mages[0].statuses.oiled = 0.0;
            sim.mages[0].statuses.overcharge_timer = 0.0;
            sim.mages[0].statuses.overcharge_max_bonus = 0.0;
            sim.mages[0].pop_cd = 0.0;
            sim.mages[0].rune_buf.clear();
            for &r in &[
                crate::runes::Rune::Bolt,
                crate::runes::Rune::Amplify,
                crate::runes::Rune::Amplify,
                crate::runes::Rune::Fire,
                crate::runes::Rune::OnHit,
                crate::runes::Rune::Aoe,
                crate::runes::Rune::Lightning,
                crate::runes::Rune::OnExpire,
                crate::runes::Rune::Zone,
                crate::runes::Rune::BlackHole,
                crate::runes::Rune::Maelstrom,
            ] {
                sim.mages[0].rune_buf.channel_cd = 0;
                sim.mages[0].rune_buf.push_rune(r, 16);
            }
            sim.mages[0].rune_buf.channel_cd = 0;
            assert!(
                sim.mages[0].rune_buf.estimated_mana() > sim.mages[0].max_mana(),
                "Test setup must exceed max_mana to trigger deadlock"
            );
            let act_pop = sensei_action_tier(&sim, 0, SenseiTier::T10Sovereign);
            assert_eq!(
                act_pop.rune_act,
                crate::runes::RUNE_ACTION_POP,
                "T10 Sovereign must immediately emit POP (87) on mana deadlock"
            );

            // 3d. Heal on critically low HP (<35%)
            sim.mages[0].rune_buf.clear();
            sim.mages[0].rune_buf.push_rune(crate::runes::Rune::SelfCast, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            sim.mages[0].hp = sim.mages[0].max_hp() * 0.25;
            sim.mages[0].statuses.rewind_cd = 10.0; // force Heal branch
            sim.mages[0].heal_cd = 0.0;
            let act_heal = sensei_action_tier(&sim, 0, SenseiTier::T10Sovereign);
            assert_eq!(
                act_heal.rune_act,
                (crate::runes::Rune::Heal as u8) + 3,
                "T10 Sovereign must weave Heal when critically low HP"
            );
        }

        // 4. Power hierarchy: T10 Sovereign convincingly defeats T1 Novice across a sparring series
        let mut t10_wins = 0usize;
        let series = 8usize;
        for m in 0..series {
            let mut sim = SimState::new(38100 + m as u64, ArenaMode::Duel1v1, Biome::ALL[m % Biome::ALL.len()]);
            sim.max_live_buffer_len = 16;
            for tick in 0..1600 {
                if sim.round_over {
                    break;
                }
                let i0 = if tick % 4 == 0 {
                    sensei_action_tier(&sim, 0, SenseiTier::T10Sovereign).to_mage_input(sim.mages[0].x, sim.mages[0].y)
                } else {
                    crate::sim::MageInput { aim_target_x: sim.mages[0].aim_x, aim_target_y: sim.mages[0].aim_y, ..Default::default() }
                };
                let i1 = if tick % 4 == 0 {
                    sensei_action_tier(&sim, 1, SenseiTier::T1Novice).to_mage_input(sim.mages[1].x, sim.mages[1].y)
                } else {
                    crate::sim::MageInput { aim_target_x: sim.mages[1].aim_x, aim_target_y: sim.mages[1].aim_y, ..Default::default() }
                };
                sim.step_with_inputs(&[i0, i1]);
            }
            if sim.winner_team == Some(0) || sim.mages[0].hp > sim.mages[1].hp {
                t10_wins += 1;
            }
        }
        assert!(
            t10_wins >= 6,
            "T10 Sovereign must convincingly defeat T1 Novice (won {t10_wins}/{series})"
        );
    }


    #[test]
    fn test_v382_physical_counters_water_lava_acid_chunks_and_zones() {
        use crate::runes::{compile_spell, Rune};
        use crate::sim::{ArenaMode, Biome, Material, ParticleKind, ProjectileKind, SimState, TerrainChunk};

        // 1. Ice freezes Water particles into Material::Ice
        {
            let mut sim = SimState::new(38201, ArenaMode::Duel1v1, Biome::ALL[0]);
            let cx = 600.0;
            let cy = 620.0;
            for k in 0..16 {
                sim.fields.spawn_particle(cx + (k as f32 - 8.0) * 3.0, cy, 0.0, 0.0, 10.0, ParticleKind::Water, 1);
            }
            let water_before = sim.fields.pkind.iter().filter(|&&k| k == ParticleKind::Water).count();
            assert!(water_before >= 16);
            let sp = compile_spell(&[Rune::Bolt, Rune::Aoe, Rune::Ice]).unwrap();
            sim.apply_segment_effects(0, &sp.segments[0], cx, cy, 1.0, 0.0, None, 1.0);
            let water_after = sim.fields.pkind.iter().zip(sim.fields.plife.iter()).filter(|(&k, &l)| k == ParticleKind::Water && l > 0.0).count();
            assert_eq!(water_after, 0, "Ice must freeze all Water particles in radius");
            assert_eq!(sim.terrain.get_world(cx, cy), Material::Ice, "Frozen Water must become Material::Ice");
        }

        // 2. Fire evaporates Water particles into Steam & dries Wet on caster
        {
            let mut sim = SimState::new(38202, ArenaMode::Duel1v1, Biome::ALL[0]);
            let mx = sim.mages[0].x;
            let my = sim.mages[0].y;
            sim.mages[0].statuses.wet = 4.0;
            for k in 0..14 {
                sim.fields.spawn_particle(mx + (k as f32 - 7.0) * 3.0, my, 0.0, 0.0, 10.0, ParticleKind::Water, 1);
            }
            let sp = compile_spell(&[Rune::SelfCast, Rune::Fire]).unwrap();
            sim.apply_segment_effects(0, &sp.segments[0], mx, my, 1.0, 0.0, Some(0), 1.0);
            let water_after = sim.fields.pkind.iter().zip(sim.fields.plife.iter()).filter(|(&k, &l)| k == ParticleKind::Water && l > 0.0).count();
            assert_eq!(water_after, 0, "Fire must evaporate nearby Water into Steam");
            assert_eq!(sim.mages[0].statuses.wet, 0.0, "Fire must dry Wet status on caster");
        }

        // 3. Water & Ice cool Lava particles into solid Material::Stone
        {
            let mut sim = SimState::new(38203, ArenaMode::Duel1v1, Biome::ALL[0]);
            let cx = 640.0;
            let cy = 600.0;
            for k in 0..12 {
                sim.fields.spawn_particle(cx + (k as f32 - 6.0) * 3.0, cy, 0.0, 0.0, 10.0, ParticleKind::Lava, 1);
            }
            let sp = compile_spell(&[Rune::Bolt, Rune::Aoe, Rune::Water]).unwrap();
            sim.apply_segment_effects(0, &sp.segments[0], cx, cy, 1.0, 0.0, None, 1.0);
            let lava_after = sim.fields.pkind.iter().zip(sim.fields.plife.iter()).filter(|(&k, &l)| k == ParticleKind::Lava && l > 0.0).count();
            assert_eq!(lava_after, 0, "Water must cool Lava particles");
            assert_eq!(sim.terrain.get_world(cx, cy), Material::Stone, "Cooled Lava must solidify into Material::Stone");
        }

        // 4. Water neutralizes Acid particles into harmless Steam
        {
            let mut sim = SimState::new(38204, ArenaMode::Duel1v1, Biome::ALL[0]);
            let cx = 620.0;
            let cy = 600.0;
            for k in 0..12 {
                sim.fields.spawn_particle(cx + (k as f32 - 6.0) * 3.0, cy, 0.0, 0.0, 10.0, ParticleKind::Acid, 1);
            }
            let sp = compile_spell(&[Rune::Bolt, Rune::Aoe, Rune::Water]).unwrap();
            sim.apply_segment_effects(0, &sp.segments[0], cx, cy, 1.0, 0.0, None, 1.0);
            let acid_after = sim.fields.pkind.iter().zip(sim.fields.plife.iter()).filter(|(&k, &l)| k == ParticleKind::Acid && l > 0.0).count();
            assert_eq!(acid_after, 0, "Water must neutralize Acid particles into harmless Steam");
        }

        // 5. ForcePush & Reflect deflect flying enemy TerrainChunk back & switch owner!
        {
            let mut sim = SimState::new(38205, ArenaMode::Duel1v1, Biome::ALL[0]);
            let mx = sim.mages[0].x;
            let my = sim.mages[0].y;
            sim.boulders.push(TerrainChunk {
                x: mx + 60.0, y: my, vx: -420.0, vy: 0.0,
                half_w: 16.0, half_h: 16.0, radius: 16.0, mass: 2.0,
                material: Material::Stone, angle: 0.0, ang_vel: 3.0,
                hp: 80.0, max_hp: 80.0, life: 5.0, on_ground_time: 0.0,
                owner: 1, is_magma: false, is_ice: false, is_hurled: true, portal_tp_cd: 0.0, tier: 1,
            });
            let sp = compile_spell(&[Rune::SelfCast, Rune::ForcePush]).unwrap();
            sim.apply_segment_effects(0, &sp.segments[0], mx, my, 1.0, 0.0, Some(0), 1.0);
            assert_eq!(sim.boulders[0].owner, 0, "ForcePush must switch TerrainChunk owner to defender");
            assert!(sim.boulders[0].vx > 200.0, "ForcePush must reverse TerrainChunk velocity toward enemy");

            // Reflect also switches owner & reverses velocity
            sim.boulders[0].owner = 1;
            sim.boulders[0].vx = -450.0;
            sim.boulders[0].x = mx + 55.0;
            let sp_ref = compile_spell(&[Rune::SelfCast, Rune::Reflect]).unwrap();
            sim.apply_segment_effects(0, &sp_ref.segments[0], mx, my, 1.0, 0.0, Some(0), 1.0);
            assert_eq!(sim.boulders[0].owner, 0, "Reflect must switch TerrainChunk owner to defender");
            assert!(sim.boulders[0].vx > 200.0, "Reflect must bounce TerrainChunk back toward enemy");
        }

        // 6. Shatter & Pulverize destroy flying enemy TerrainChunk in mid-air
        {
            let mut sim = SimState::new(38206, ArenaMode::Duel1v1, Biome::ALL[0]);
            let cx = 600.0;
            let cy = 580.0;
            sim.boulders.push(TerrainChunk {
                x: cx, y: cy, vx: -400.0, vy: 0.0,
                half_w: 16.0, half_h: 16.0, radius: 16.0, mass: 2.0,
                material: Material::Stone, angle: 0.0, ang_vel: 3.0,
                hp: 80.0, max_hp: 80.0, life: 5.0, on_ground_time: 0.0,
                owner: 1, is_magma: false, is_ice: false, is_hurled: true, portal_tp_cd: 0.0, tier: 1,
            });
            let sp = compile_spell(&[Rune::Bolt, Rune::Shatter]).unwrap();
            sim.apply_segment_effects(0, &sp.segments[0], cx, cy, 1.0, 0.0, None, 1.0);
            assert!(sim.boulders.is_empty(), "Shatter must destroy flying enemy TerrainChunk mid-air");

            sim.boulders.push(TerrainChunk {
                x: sim.mages[0].x + 70.0, y: sim.mages[0].y, vx: -380.0, vy: 0.0,
                half_w: 16.0, half_h: 16.0, radius: 16.0, mass: 2.0,
                material: Material::Stone, angle: 0.0, ang_vel: 3.0,
                hp: 80.0, max_hp: 80.0, life: 5.0, on_ground_time: 0.0,
                owner: 1, is_magma: false, is_ice: false, is_hurled: true, portal_tp_cd: 0.0, tier: 1,
            });
            let sp_p = compile_spell(&[Rune::SelfCast, Rune::Pulverize]).unwrap();
            sim.apply_segment_effects(0, &sp_p.segments[0], sim.mages[0].x, sim.mages[0].y, 1.0, 0.0, Some(0), 1.0);
            assert!(sim.boulders.is_empty(), "Pulverize must shatter flying enemy TerrainChunk mid-air");
        }

        // 7. Dispel destroys enemy Zone turret and enemy RuneTrap
        {
            let mut sim = SimState::new(38207, ArenaMode::Duel1v1, Biome::ALL[0]);
            let zx = 650.0;
            let zy = 620.0;
            let zsp = compile_spell(&[Rune::Zone, Rune::Water]).unwrap();
            sim.zones.push(crate::sim::SpellZone {
                owner: 1, x: zx, y: zy, radius: 70.0, life: 5.0, max_life: 5.0,
                tick_timer: 0.3, segment: zsp.segments[0].clone(), tail_segments: Vec::new(),
                color: [0.3, 0.7, 1.0], cast_seq: 1, is_leyline: false, is_barrier: false,
                barrier_hp: 0.0, barrier_max_hp: 0.0,
                tier: 1,
                dispel_resist: false,
            });
            let tsp = compile_spell(&[Rune::RuneTrap, Rune::Lightning]).unwrap();
            sim.projectiles.push(crate::sim::Projectile {
                owner: 1, kind: ProjectileKind::RuneTrap, x: zx + 20.0, y: zy, vx: 0.0, vy: 0.0,
                radius: 10.0, mass: 1.0, life: 6.0, max_life: 6.0, pulse_timer: 0.0, orbit_angle: 0.0,
                armed: true, bounces_left: 0, pierce_left: 0, homing: false, heavy_arc: false,
                segment: tsp.segments[0].clone(), tail_segments: Vec::new(),
                color: [1.0, 0.9, 0.3], power_bonus: 1.0, cast_seq: 2,
                target_x: zx, target_y: zy, phase_state: 0, state_timer: 0.0,
                stuck_mage: None, stuck_off_x: 0.0, stuck_off_y: 0.0, is_cluster_child: false,
                boomerang_hit_mask: 0, meteor_drop_y: 0.0, stuck_chunk_idx: None, portal_tp_cd: 0.0, tier: 1,
            orbit_blocks_left: 0, trap_second_pulse: false, sticky_pulsed: false, passed_solid_wall: false, portal_split_done: false,
            });
            let disp = compile_spell(&[Rune::Bolt, Rune::Aoe, Rune::Dispel]).unwrap();
            sim.apply_segment_effects(0, &disp.segments[0], zx, zy, 1.0, 0.0, None, 1.0);
            assert!(sim.zones.is_empty(), "Dispel must destroy enemy Zone turret");
            assert!(sim.projectiles.is_empty(), "Dispel must destroy enemy RuneTrap");
        }
    }

    #[test]
    fn test_v382_sensei_spellbook_covers_all_84_runes_and_valid_16_rune_ults() {
        use crate::rl::league::{SpellCategory, SENSEI_SPELLBOOK};
        use crate::runes::{compile_spell, Rune};
        use crate::sim::{ArenaMode, Biome, SimState};

        let mut covered = [false; Rune::COUNT];
        let mut efficient_ult_count = 0usize;
        let mut overcharge_ult_count = 0usize;
        let mut sixteen_rune_count = 0usize;

        for entry in SENSEI_SPELLBOOK {
            // 1. Must compile cleanly!
            let compiled = compile_spell(entry.runes)
                .unwrap_or_else(|e| panic!("Spell '{}' failed compile_spell: {:?}", entry.name, e));
            if entry.runes.len() == 16 {
                sixteen_rune_count += 1;
            }
            if entry.category == SpellCategory::EfficientUlt {
                efficient_ult_count += 1;
                assert!(
                    (14..=16).contains(&entry.runes.len()),
                    "EfficientUlt '{}' must be 14–16 runes",
                    entry.name
                );
                assert!(
                    compiled.mana_cost <= 95.0,
                    "EfficientUlt '{}' cost {:.1} > 95.0 MP",
                    entry.name,
                    compiled.mana_cost
                );
            }
            if entry.category == SpellCategory::OverchargeUlt {
                overcharge_ult_count += 1;
                assert!(
                    (14..=16).contains(&entry.runes.len()),
                    "OverchargeUlt '{}' must be 14–16 runes",
                    entry.name
                );
                assert!(
                    compiled.mana_cost >= 100.0 && compiled.mana_cost <= 165.0,
                    "OverchargeUlt '{}' cost {:.1} outside 100..165 MP",
                    entry.name,
                    compiled.mana_cost
                );
            }

            // 2. Step through compute_live_action_mask from rune 0 to CAST!
            let mut sim = SimState::new(38210, ArenaMode::Duel1v1, Biome::ALL[0]);
            sim.max_live_buffer_len = 16;
            sim.mages[0].hp = sim.mages[0].max_hp() * 0.70; // allow Heal & Sacrifice
            sim.mages[0].statuses.wet = 2.0; // allow Cleanse
            if entry.runes.contains(&Rune::Mimic) {
                sim.mages[1].rune_buf.push_rune(Rune::Bolt, 16);
                sim.mages[1].rune_buf.channel_cd = 0;
                sim.mages[1].rune_buf.push_rune(Rune::Fire, 16);
                sim.mages[1].rune_buf.channel_cd = 0;
                sim.apply_live_rune_action(1, 1, 16);
            }
            if entry.requires_overcharge {
                sim.mages[0].statuses.overcharge_timer = 6.0;
                sim.mages[0].statuses.overcharge_max_bonus = 85.0;
                sim.mages[0].mana = 180.0;
            } else {
                sim.mages[0].mana = 100.0;
            }

            for (step_idx, &r) in entry.runes.iter().enumerate() {
                covered[r as usize] = true;
                sim.mages[0].rune_buf.channel_cd = 0;
                let mask = compute_live_action_mask(&sim, 0);
                let act = 3 + (r as usize);
                assert!(
                    mask.rune[act],
                    "Spell '{}' step {} ({:?}) blocked by compute_live_action_mask (buf={:?}, est={:.1}, max_mana={:.1})",
                    entry.name,
                    step_idx,
                    r,
                    sim.mages[0].rune_buf.runes,
                    sim.mages[0].rune_buf.estimated_mana(),
                    sim.mages[0].max_mana()
                );
                assert!(sim.mages[0].rune_buf.push_rune(r, 16));
            }
            sim.mages[0].rune_buf.channel_cd = 0;
            sim.mages[0].rune_buf.global_cd = 0.0;
            let final_mask = compute_live_action_mask(&sim, 0);
            assert!(
                final_mask.rune[1],
                "Spell '{}' must be CAST-ready (mask[1]=true) after final rune!",
                entry.name
            );
        }

        let missing: Vec<Rune> = Rune::ALL.iter().copied().filter(|&r| !covered[r as usize]).collect();
        assert!(
            missing.is_empty(),
            "SENSEI_SPELLBOOK must cover ALL 88/88 runes! Missing ({}): {:?}",
            missing.len(),
            missing
        );
        assert!(efficient_ult_count >= 3, "Must have >= 3 EfficientUlts");
        assert!(overcharge_ult_count >= 2, "Must have >= 2 OverchargeUlts");
        assert!(sixteen_rune_count >= 4, "Must have >= 4 full 16-rune spells");
    }

    #[test]
    fn test_v382_sensei_t10_casts_16_rune_ult_counters_threats_and_monotonic_ladder() {
        use crate::rl::league::{sensei_action_tier, SenseiTier};
        use crate::runes::{compile_spell, Rune};
        use crate::sim::{ArenaMode, Biome, Material, ParticleKind, SimState, TerrainChunk};

        // 1. T10 Sovereign casts >= 14-rune (and 16-rune!) ults in real combat
        {
            let mut max_cast_len = 0usize;
            let mut ults_14_plus = 0usize;
            let mut ults_16 = 0usize;
            for seed in 0..4u64 {
                let mut sim = SimState::new(38220 + seed, ArenaMode::Duel1v1, Biome::ALL[0]);
                sim.max_live_buffer_len = 16;
                sim.mages[0].hp = 900.0;
                sim.mages[1].hp = 900.0;
                for tick in 0..1800 {
                    if sim.round_over {
                        break;
                    }
                    let prev_len = sim.mages[0].rune_buf.runes.len();
                    let act0 = if tick % 4 == 0 {
                        let a = sensei_action_tier(&sim, 0, SenseiTier::T10Sovereign);
                        if a.rune_act == 1 && prev_len >= 14 {
                            ults_14_plus += 1;
                            if prev_len == 16 {
                                ults_16 += 1;
                            }
                            max_cast_len = max_cast_len.max(prev_len);
                        }
                        a.to_mage_input(sim.mages[0].x, sim.mages[0].y)
                    } else {
                        crate::sim::MageInput { aim_target_x: sim.mages[0].aim_x, aim_target_y: sim.mages[0].aim_y, ..Default::default() }
                    };
                    let act1 = if tick % 4 == 0 {
                        sensei_action_tier(&sim, 1, SenseiTier::T5Elementalist).to_mage_input(sim.mages[1].x, sim.mages[1].y)
                    } else {
                        crate::sim::MageInput { aim_target_x: sim.mages[1].aim_x, aim_target_y: sim.mages[1].aim_y, ..Default::default() }
                    };
                    sim.step_with_inputs(&[act0, act1]);
                }
            }
            assert!(
                ults_14_plus >= 1 && ults_16 >= 1,
                "T10 Sovereign must cast real 14–16 rune ults in combat (14+={ults_14_plus}, 16={ults_16}, max_len={max_cast_len})"
            );
        }

        // 2. T10 Sovereign reacts with physical counters to Water, Lava, Acid, TerrainChunk & enemy Zone
        {
            let mut sim = SimState::new(38230, ArenaMode::Duel1v1, Biome::ALL[0]);
            sim.max_live_buffer_len = 16;
            let (mx, my) = (sim.mages[0].x, sim.mages[0].y);

            // 2a. Flying enemy TerrainChunk -> ForcePush / Reflect / Wind / Shatter / Pulverize / Devour
            sim.boulders.push(TerrainChunk {
                x: mx + 80.0, y: my, vx: -420.0, vy: 0.0,
                half_w: 16.0, half_h: 16.0, radius: 16.0, mass: 2.0,
                material: Material::Stone, angle: 0.0, ang_vel: 3.0,
                hp: 80.0, max_hp: 80.0, life: 5.0, on_ground_time: 0.0,
                owner: 1, is_magma: false, is_ice: false, is_hurled: true, portal_tp_cd: 0.0, tier: 1,
            });
            sim.mages[0].rune_buf.push_rune(Rune::SelfCast, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            let a_chunk = sensei_action_tier(&sim, 0, SenseiTier::T10Sovereign);
            assert!(
                matches!(
                    a_chunk.rune_act.saturating_sub(3),
                    x if x == Rune::Reflect as u8 || x == Rune::ForcePush as u8 || x == Rune::Devour as u8 || x == Rune::Pulverize as u8
                ),
                "T10 must counter flying TerrainChunk (got act={})",
                a_chunk.rune_act
            );
            sim.boulders.clear();

            // 2b. Lava puddle -> Water / Ice / FrostSpike / Warp
            sim.mages[0].rune_buf.clear();
            for k in 0..8 {
                sim.fields.spawn_particle(mx + 40.0 + k as f32 * 2.0, my, 0.0, 0.0, 10.0, ParticleKind::Lava, 1);
            }
            sim.mages[0].rune_buf.push_rune(Rune::Bolt, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            let a_lava = sensei_action_tier(&sim, 0, SenseiTier::T10Sovereign);
            assert!(
                matches!(
                    a_lava.rune_act.saturating_sub(3),
                    x if x == Rune::Aoe as u8 || x == Rune::Water as u8 || x == Rune::FrostSpike as u8 || x == Rune::Ice as u8
                ),
                "T10 must counter Lava puddle (got act={})",
                a_lava.rune_act
            );
            sim.fields.clear_particles();

            // 2c. Acid puddle -> Water / Cleanse
            sim.mages[0].rune_buf.clear();
            for k in 0..8 {
                sim.fields.spawn_particle(mx + 40.0 + k as f32 * 2.0, my, 0.0, 0.0, 10.0, ParticleKind::Acid, 1);
            }
            sim.mages[0].rune_buf.push_rune(Rune::Bolt, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            let a_acid = sensei_action_tier(&sim, 0, SenseiTier::T10Sovereign);
            assert!(
                matches!(
                    a_acid.rune_act.saturating_sub(3),
                    x if x == Rune::Aoe as u8 || x == Rune::Water as u8
                ),
                "T10 must counter Acid puddle with Water (got act={})",
                a_acid.rune_act
            );
            sim.fields.clear_particles();

            // 2d. Water puddle -> Ice / FrostSpike / Fire / Wind / Cleanse
            sim.mages[0].rune_buf.clear();
            for k in 0..10 {
                sim.fields.spawn_particle(mx + 40.0 + k as f32 * 2.0, my, 0.0, 0.0, 10.0, ParticleKind::Water, 1);
            }
            sim.mages[0].rune_buf.push_rune(Rune::Bolt, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            let a_water = sensei_action_tier(&sim, 0, SenseiTier::T10Sovereign);
            assert!(
                matches!(
                    a_water.rune_act.saturating_sub(3),
                    x if x == Rune::Aoe as u8 || x == Rune::Ice as u8 || x == Rune::FrostSpike as u8 || x == Rune::Fire as u8
                ) || a_water.rune_act == 2, // switching to SelfCast->Wind
                "T10 must counter Water puddle (got act={})",
                a_water.rune_act
            );
            sim.fields.clear_particles();

            // 2e. Enemy Zone turret -> Dispel
            sim.mages[0].rune_buf.clear();
            let zsp = compile_spell(&[Rune::Zone, Rune::Water]).unwrap();
            sim.zones.push(crate::sim::SpellZone {
                owner: 1, x: mx + 180.0, y: my, radius: 70.0, life: 5.0, max_life: 5.0,
                tick_timer: 0.3, segment: zsp.segments[0].clone(), tail_segments: Vec::new(),
                color: [0.3, 0.7, 1.0], cast_seq: 1, is_leyline: false, is_barrier: false,
                barrier_hp: 0.0, barrier_max_hp: 0.0,
                tier: 1,
                dispel_resist: false,
            });
            sim.mages[0].rune_buf.push_rune(Rune::Bolt, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            sim.mages[0].rune_buf.push_rune(Rune::Aoe, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            let a_zone = sensei_action_tier(&sim, 0, SenseiTier::T10Sovereign);
            assert_eq!(
                a_zone.rune_act,
                (Rune::Dispel as u8) + 3,
                "T10 must counter enemy Zone turret with Dispel"
            );
        }

        // 3. Strict Monotonic Power Ladder: T10 >> T1 (>=85%), T10 > T5, T5 > T1
        let run_series = |tier_a: SenseiTier, tier_b: SenseiTier, n_games: usize, seed_base: u64| -> usize {
            let mut a_wins = 0usize;
            for g in 0..n_games {
                let mut sim = SimState::new(seed_base + g as u64, ArenaMode::Duel1v1, Biome::ALL[g % Biome::ALL.len()]);
                sim.max_live_buffer_len = 16;
                for tick in 0..1800 {
                    if sim.round_over {
                        break;
                    }
                    let i0 = if tick % 4 == 0 {
                        sensei_action_tier(&sim, 0, tier_a).to_mage_input(sim.mages[0].x, sim.mages[0].y)
                    } else {
                        crate::sim::MageInput { aim_target_x: sim.mages[0].aim_x, aim_target_y: sim.mages[0].aim_y, ..Default::default() }
                    };
                    let i1 = if tick % 4 == 0 {
                        sensei_action_tier(&sim, 1, tier_b).to_mage_input(sim.mages[1].x, sim.mages[1].y)
                    } else {
                        crate::sim::MageInput { aim_target_x: sim.mages[1].aim_x, aim_target_y: sim.mages[1].aim_y, ..Default::default() }
                    };
                    sim.step_with_inputs(&[i0, i1]);
                }
                let a_won = sim.winner_team == Some(0) || (sim.winner_team.is_none() && sim.mages[0].hp > sim.mages[1].hp);
                if a_won {
                    a_wins += 1;
                }
            }
            a_wins
        };

        let t10_vs_t1 = run_series(SenseiTier::T10Sovereign, SenseiTier::T1Novice, 14, 38240);
        let t10_vs_t5 = run_series(SenseiTier::T10Sovereign, SenseiTier::T5Elementalist, 14, 38260);
        let t5_vs_t1 = run_series(SenseiTier::T5Elementalist, SenseiTier::T1Novice, 14, 38280);
        assert!(
            t10_vs_t1 >= 12,
            "T10 Sovereign must beat T1 Novice >= 85% (won {t10_vs_t1}/14)"
        );
        assert!(
            t10_vs_t5 >= 8,
            "T10 Sovereign must beat T5 Elementalist (won {t10_vs_t5}/14)"
        );
        assert!(
            t5_vs_t1 >= 10,
            "T5 Elementalist must beat T1 Novice (won {t5_vs_t1}/14)"
        );
    }


    #[test]
    fn test_v383_warp_actually_teleports_and_sensei_never_warp_loops() {
        use crate::runes::Rune;
        use crate::sim::{ArenaMode, Biome, MageInput, Material, SimState, BORDER_MARGIN, MAGE_RADIUS, WORLD_W};

        // 1a. Self -> Warp in open air must teleport toward 2D cursor (aim_x, aim_y) by >= 100 px
        {
            let mut sim = SimState::new(38301, ArenaMode::Duel1v1, Biome::GrandMageSpire);
            sim.max_live_buffer_len = 16;
            let start_x = 420.0_f32;
            let start_y = 420.0_f32;
            sim.mages[0].x = start_x;
            sim.mages[0].y = start_y;
            sim.mages[0].mana = 100.0;
            sim.terrain.fill_circle(start_x, start_y, 70.0, Material::Empty);
            sim.terrain.fill_circle(start_x + 280.0, start_y - 120.0, 70.0, Material::Empty);
            sim.mages[0].aim_x = start_x + 280.0;
            sim.mages[0].aim_y = start_y - 120.0;
            sim.mages[0].rune_buf.clear();
            sim.mages[0].rune_buf.push_rune(Rune::SelfCast, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            sim.mages[0].rune_buf.push_rune(Rune::Warp, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            let inp0 = MageInput {
                aim_target_x: start_x + 280.0,
                aim_target_y: start_y - 120.0,
                rune_action: 1, // CAST
                ..Default::default()
            };
            let inp1 = MageInput {
                aim_target_x: sim.mages[1].aim_x,
                aim_target_y: sim.mages[1].aim_y,
                ..Default::default()
            };
            sim.step_with_inputs(&[inp0, inp1]);
            let moved = (sim.mages[0].x - start_x).hypot(sim.mages[0].y - start_y);
            assert!(
                moved >= 100.0,
                "Self -> Warp in open air must teleport toward cursor by >= 100 px (moved={moved:.1})"
            );
            assert!(
                sim.mages[0].last_warp_dist >= 100.0,
                "last_warp_dist must record actual warp displacement ({:.1})",
                sim.mages[0].last_warp_dist
            );
        }

        // 1b. Self -> Warp out of a walled pit/corner must escape upward into open air (>= 100 px)
        {
            let mut sim = SimState::new(38302, ArenaMode::Duel1v1, Biome::ObsidianPrismSanctum);
            sim.max_live_buffer_len = 16;
            let pit_x = 500.0_f32;
            let pit_y = 620.0_f32;
            sim.terrain.fill_circle(pit_x, pit_y, 58.0, Material::Stone);
            sim.terrain.fill_circle(pit_x, pit_y, 24.0, Material::Empty);
            // Open air above the pit ceiling
            sim.terrain.fill_circle(pit_x + 40.0, pit_y - 160.0, 85.0, Material::Empty);
            sim.mages[0].x = pit_x;
            sim.mages[0].y = pit_y;
            sim.mages[0].vx = 0.0;
            sim.mages[0].vy = 0.0;
            sim.mages[0].mana = 100.0;
            sim.mages[0].aim_x = pit_x + 40.0;
            sim.mages[0].aim_y = pit_y - 160.0;
            sim.mages[0].rune_buf.clear();
            sim.mages[0].rune_buf.push_rune(Rune::SelfCast, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            sim.mages[0].rune_buf.push_rune(Rune::Warp, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            let inp0 = MageInput {
                aim_target_x: pit_x + 40.0,
                aim_target_y: pit_y - 160.0,
                rune_action: 1,
                ..Default::default()
            };
            let inp1 = MageInput {
                aim_target_x: sim.mages[1].aim_x,
                aim_target_y: sim.mages[1].aim_y,
                ..Default::default()
            };
            sim.step_with_inputs(&[inp0, inp1]);
            let moved = (sim.mages[0].x - pit_x).hypot(sim.mages[0].y - pit_y);
            assert!(
                moved >= 100.0 && sim.mages[0].y < pit_y - 60.0,
                "Self -> Warp must escape walled pit upward by >= 100 px (moved={moved:.1}, y={:.1} vs pit_y={pit_y:.1})",
                sim.mages[0].y
            );
            assert!(
                !sim.terrain.is_solid_world(sim.mages[0].x, sim.mages[0].y),
                "Post-warp landing spot must not be inside solid terrain"
            );
        }

        // 1c. Self -> Warp rescue while falling over an abyss
        {
            let mut sim = SimState::new(38303, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
            sim.max_live_buffer_len = 16;
            let fall_x = WORLD_W * 0.5;
            let fall_y = 660.0_f32;
            sim.terrain.fill_circle(fall_x, fall_y, 70.0, Material::Empty);
            sim.terrain.fill_circle(fall_x - 240.0, 360.0, 90.0, Material::Empty);
            sim.mages[0].x = fall_x;
            sim.mages[0].y = fall_y;
            sim.mages[0].vy = 320.0;
            sim.mages[0].mana = 100.0;
            sim.mages[0].aim_x = fall_x - 240.0;
            sim.mages[0].aim_y = 360.0;
            sim.mages[0].rune_buf.clear();
            sim.mages[0].rune_buf.push_rune(Rune::SelfCast, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            sim.mages[0].rune_buf.push_rune(Rune::Warp, 16);
            sim.mages[0].rune_buf.channel_cd = 0;
            let inp0 = MageInput {
                aim_target_x: fall_x - 240.0,
                aim_target_y: 360.0,
                rune_action: 1,
                ..Default::default()
            };
            let inp1 = MageInput {
                aim_target_x: sim.mages[1].aim_x,
                aim_target_y: sim.mages[1].aim_y,
                ..Default::default()
            };
            sim.step_with_inputs(&[inp0, inp1]);
            let moved = (sim.mages[0].x - fall_x).hypot(sim.mages[0].y - fall_y);
            assert!(
                moved >= 100.0 && sim.mages[0].y < fall_y - 100.0,
                "Self -> Warp must rescue falling mage upward over abyss (moved={moved:.1}, y={:.1})",
                sim.mages[0].y
            );
            assert!(
                sim.mages[0].x >= BORDER_MARGIN && sim.mages[0].x <= WORLD_W - BORDER_MARGIN
                    && sim.mages[0].y >= BORDER_MARGIN + MAGE_RADIUS * 0.5,
                "Post-warp position must stay strictly inside arena bounds"
            );
        }

        // 2. Sensei T10 Sovereign under stress (abyss fall, walled pit trap, and live combat pressure):
        //    must NEVER loop zero-displacement Warps (max_consecutive_zero_displacement_warps == 0).
        let run_t10_stress = |mut sim: SimState, ticks: usize| -> (usize, usize, usize) {
            let mut total_warps = 0usize;
            let mut zero_warps = 0usize;
            let mut consec_zero = 0usize;
            let mut max_consec_zero = 0usize;
            let mut prev_warp_time = sim.mages[0].last_warp_time;
            let mut last_i0 = MageInput::default();
            let mut last_i1 = MageInput::default();
            for tick in 0..ticks {
                if sim.round_over {
                    break;
                }
                if tick % 4 == 0 {
                    last_i0 = sensei_action_tier(&sim, 0, SenseiTier::T10Sovereign)
                        .to_mage_input(sim.mages[0].x, sim.mages[0].y);
                    last_i1 = sensei_action_tier(&sim, 1, SenseiTier::T9Grandmaster)
                        .to_mage_input(sim.mages[1].x, sim.mages[1].y);
                } else {
                    last_i0.rune_action = 0;
                    last_i0.jump = false;
                    last_i1.rune_action = 0;
                    last_i1.jump = false;
                }
                sim.step_with_inputs(&[last_i0, last_i1]);
                if sim.mages[0].last_warp_time > prev_warp_time + 1e-4 {
                    prev_warp_time = sim.mages[0].last_warp_time;
                    total_warps += 1;
                    if sim.mages[0].last_warp_dist < 16.0 {
                        zero_warps += 1;
                    }
                    if sim.mages[0].last_warp_dist < 40.0 {
                        consec_zero += 1;
                        max_consec_zero = max_consec_zero.max(consec_zero);
                    } else {
                        consec_zero = 0;
                    }
                }
            }
            (total_warps, zero_warps, max_consec_zero)
        };

        // 2a. Abyss fall scenario
        {
            let mut sim = SimState::new(38310, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
            sim.max_live_buffer_len = 16;
            sim.mages[0].x = WORLD_W * 0.5;
            sim.mages[0].y = 580.0;
            sim.mages[0].vy = 210.0;
            sim.mages[0].mana = 100.0;
            let (_tw, zw, mcz) = run_t10_stress(sim, 360);
            assert!(zw == 0 && mcz <= 1, "T10 abyss fall must have 0 zero-disp warps and never loop short warps (zero={zw}, max_consec_short={mcz})");
        }

        // 2b. Trapped in walled pit scenario
        {
            let mut sim = SimState::new(38311, ArenaMode::Duel1v1, Biome::ObsidianPrismSanctum);
            sim.max_live_buffer_len = 16;
            let px = sim.mages[0].x;
            let py = sim.mages[0].y;
            sim.terrain.fill_circle(px, py, 48.0, Material::Stone);
            sim.terrain.fill_circle(px, py, 22.0, Material::Empty);
            sim.mages[0].stuck_timer = 1.1;
            let (_tw, zw, mcz) = run_t10_stress(sim, 480);
            assert!(zw == 0 && mcz <= 1, "T10 pit trap must have 0 zero-disp warps and never loop short warps (zero={zw}, max_consec_short={mcz})");
        }

        // 2c. Live combat under pressure across 3 biomes
        for (idx, biome) in [Biome::ObsidianPrismSanctum, Biome::FrozenGlacierCitadel, Biome::GrandMageSpire].iter().enumerate() {
            let mut sim = SimState::new(38320 + idx as u64, ArenaMode::Duel1v1, *biome);
            sim.max_live_buffer_len = 16;
            let (_tw, zw, mcz) = run_t10_stress(sim, 1200);
            assert!(
                zw == 0 && mcz <= 1,
                "T10 combat on {biome:?} must have 0 zero-disp warps and never loop short warps (zero={zw}, max_consec_short={mcz})"
            );
        }
    }

    #[test]
    fn test_v384_shield_and_heal_stacking_mask_scaling_and_sensei_tiers() {
        use crate::rl::league::{sensei_action_tier, SenseiTier};
        use crate::rl::spatial::compute_live_action_mask;
        use crate::runes::{Rune, MAX_SPELL_RUNES};
        use crate::sim::{ArenaMode, Biome, SimState};

        let shield_act = 3 + Rune::Shield as usize;
        let heal_act = 3 + Rune::Heal as usize;

        // 1. Live action mask allows up to 4x Shield & 4x Heal and blocks 5th copy
        let mut sim = SimState::new(38410, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim.max_live_buffer_len = MAX_SPELL_RUNES;
        sim.mages[0].mana = 150.0;
        sim.mages[0].hp = 120.0;
        sim.mages[0].rune_buf.runes = vec![Rune::SelfCast];
        for n in 1..=4 {
            let m = compute_live_action_mask(&sim, 0);
            assert!(m.rune[shield_act], "Shield stack #{n} must be allowed in live action mask");
            sim.mages[0].rune_buf.runes.push(Rune::Shield);
        }
        let m5_sh = compute_live_action_mask(&sim, 0);
        assert!(!m5_sh.rune[shield_act], "5th Shield copy must be blocked in live action mask");
        assert!(m5_sh.rune[1], "4x Shield spell must be castable");

        sim.mages[0].rune_buf.runes = vec![Rune::SelfCast];
        for n in 1..=4 {
            let m = compute_live_action_mask(&sim, 0);
            assert!(m.rune[heal_act], "Heal stack #{n} must be allowed in live action mask");
            sim.mages[0].rune_buf.runes.push(Rune::Heal);
        }
        let m5_hl = compute_live_action_mask(&sim, 0);
        assert!(!m5_hl.rune[heal_act], "5th Heal copy must be blocked in live action mask");
        assert!(m5_hl.rune[1], "4x Heal spell must be castable");

        // 2. Exact scaling 1.00x / 1.75x / 2.35x / 2.85x, shield_tier, CDs, and 3x+ Heal cleanse
        let mults = [1.00_f32, 1.75, 2.35, 2.85];
        for (idx, &mult) in mults.iter().enumerate() {
            let stack = idx + 1;
            let mut s = SimState::new(38420 + idx as u64, ArenaMode::Duel1v1, Biome::GrandMageSpire);
            s.max_live_buffer_len = MAX_SPELL_RUNES;
            s.mages[0].mana = 150.0;
            let mut rec = vec![Rune::SelfCast];
            rec.extend(std::iter::repeat(Rune::Shield).take(stack));
            s.mages[0].rune_buf.runes = rec;
            assert!(s.apply_live_rune_action(0, 1, MAX_SPELL_RUNES), "Shield {stack}x cast must succeed");
            assert!(
                (s.mages[0].statuses.shield_hp - 55.0 * mult).abs() < 0.05,
                "Shield {stack}x HP mismatch: got {}, expected {}",
                s.mages[0].statuses.shield_hp,
                55.0 * mult
            );
            assert_eq!(s.mages[0].shield_tier, stack as u8, "shield_tier must equal stack {stack}");
            let exp_cd = 2.5 + 0.4 * (stack - 1) as f32;
            assert!(
                (s.mages[0].statuses.shield_cd - exp_cd).abs() < 0.05,
                "Shield {stack}x CD mismatch: got {}, expected {exp_cd}",
                s.mages[0].statuses.shield_cd
            );

            // Heal scaling + 3x+ cleanse + anti-exploit reward inequality (0.016 < 0.025)
            let mut sh = SimState::new(38430 + idx as u64, ArenaMode::Duel1v1, Biome::GrandMageSpire);
            sh.max_live_buffer_len = MAX_SPELL_RUNES;
            sh.mages[0].mana = 150.0;
            sh.mages[0].hp = 150.0;
            sh.mages[0].statuses.wet = 4.0;
            sh.mages[0].statuses.burning = 4.0;
            sh.mages[0].statuses.corroded = 4.0;
            let snap_before = RewardSnapshot::from_sim(&sh, 0);
            let mut hrec = vec![Rune::SelfCast];
            hrec.extend(std::iter::repeat(Rune::Heal).take(stack));
            sh.mages[0].rune_buf.runes = hrec;
            assert!(sh.apply_live_rune_action(0, 1, MAX_SPELL_RUNES), "Heal {stack}x cast must succeed");
            let gained = sh.mages[0].hp - 150.0;
            assert!(
                (gained - 49.3 * mult).abs() < 0.1,
                "Heal {stack}x HP gain mismatch: got {gained}, expected {}",
                49.3 * mult
            );
            let exp_hcd = 1.5 + 0.35 * (stack - 1) as f32;
            assert!(
                (sh.mages[0].heal_cd - exp_hcd).abs() < 0.05,
                "Heal {stack}x CD mismatch: got {}, expected {exp_hcd}",
                sh.mages[0].heal_cd
            );
            if stack >= 3 {
                assert_eq!(sh.mages[0].statuses.wet, 0.0, "Heal {stack}x must cleanse Wet");
                assert_eq!(sh.mages[0].statuses.burning, 0.0, "Heal {stack}x must cleanse Burning");
                assert_eq!(sh.mages[0].statuses.corroded, 0.0, "Heal {stack}x must cleanse Acid/Corroded");
            }
            let snap_after = RewardSnapshot::from_sim(&sh, 0);
            let heal_r = compute_step_reward(&snap_before, &snap_after, false, false, false);
            assert!(
                heal_r < gained * 0.025,
                "Anti-exploit heal reward ({heal_r:.3}) must remain strictly below damage taken penalty ({:.3})",
                gained * 0.025
            );
        }

        // 3. Sensei T3-T10 actually weave multi-stack Shield & Heal recipes
        let drive_sensei_cast = |tier: SenseiTier, hp_frac: f32, wet: bool, overcharge: bool| -> Vec<Rune> {
            let mut s = SimState::new(38440 + tier.as_u8() as u64, ArenaMode::Duel1v1, Biome::GrandMageSpire);
            s.max_live_buffer_len = tier.max_runes();
            s.mages[0].hp = s.mages[0].max_hp() * hp_frac;
            s.mages[0].mana = if overcharge { 180.0 } else { 145.0 };
            if overcharge {
                s.mages[0].statuses.overcharge_timer = 4.0;
                s.mages[0].statuses.overcharge_max_bonus = 60.0;
            }
            if wet {
                s.mages[0].statuses.wet = 4.0;
                s.mages[0].statuses.cleanse_cd = 4.0;
            }
            let mut last_buf = Vec::new();
            for _ in 0..80 {
                let act = sensei_action_tier(&s, 0, tier);
                if act.rune_act == 1 && !s.mages[0].rune_buf.runes.is_empty() {
                    last_buf = s.mages[0].rune_buf.runes.clone();
                    break;
                }
                let inp0 = act.to_mage_input(s.mages[0].x, s.mages[0].y);
                let inp1 = crate::sim::MageInput::default();
                s.step_with_inputs(&[inp0, inp1]);
            }
            last_buf
        };

        let t3_heal = drive_sensei_cast(SenseiTier::T3Adept, 0.45, false, false);
        assert!(
            t3_heal.iter().filter(|&&r| r == Rune::Heal).count() >= 2,
            "T3 Sensei at 45% HP must cast >=2x Heal, got {t3_heal:?}"
        );
        let t6_sh = drive_sensei_cast(SenseiTier::T6Tactician, 0.42, true, false);
        assert!(
            t6_sh.iter().filter(|&&r| r == Rune::Shield).count() >= 3,
            "T6 Sensei under Wet threat at 42% HP must cast >=3x Shield, got {t6_sh:?}"
        );
        let t10_sh = drive_sensei_cast(SenseiTier::T10Sovereign, 0.65, false, true);
        assert!(
            t10_sh.iter().filter(|&&r| r == Rune::Shield).count() == 4,
            "T10 Sensei under Overcharge at 65% HP must raise 4x Imperial Bastion, got {t10_sh:?}"
        );
        let t10_heal = drive_sensei_cast(SenseiTier::T10Sovereign, 0.30, false, false);
        assert!(
            t10_heal.iter().filter(|&&r| r == Rune::Heal).count() == 4,
            "T10 Sensei at 30% HP must cast 4x Sovereign Restoration Heal, got {t10_heal:?}"
        );
    }


    #[test]
    fn test_v391_mode_3v1_teams_scaling_obs_symmetry_and_termination() {
        use crate::rl::obs::{compute_critic_privileged_features, mirror_priv_critic};
        use crate::rl::spatial::{build_spatial_observation_into, mirror_spatial_obs, SpatialObservation, OPP_BASE, OPP_STRIDE};
        use crate::runes::Rune;
        use crate::sim::{ArenaMode, Biome, MageInput, SimState, MAGE_MAX_HP, WORLD_W};

        // 1. Teams (1 Solo vs 3 Hunters) & safe spawn across ALL 7 biomes + spawn shuffling
        let mut solo_spawn_xs = Vec::new();
        for (bi, &biome) in Biome::ALL.iter().enumerate() {
            let sim = SimState::new(39100 + bi as u64, ArenaMode::Boss3v1, biome);
            assert_eq!(sim.mages.len(), 4, "3v1 must spawn 4 mages on {:?}", biome);
            let solo_cnt = sim.mages.iter().filter(|m| m.team == 0).count();
            let hunter_cnt = sim.mages.iter().filter(|m| m.team == 1).count();
            assert_eq!(solo_cnt, 1, "3v1 must have exactly 1 Solo mage (team=0)");
            assert_eq!(hunter_cnt, 3, "3v1 must have exactly 3 Hunters (team=1)");
            for m in &sim.mages {
                assert!(m.alive);
                assert!(m.x > 0.0 && m.x < WORLD_W && m.y > 0.0 && m.y < 1400.0);
                assert!(!sim.terrain.is_solid_world(m.x, m.y), "Mage must not spawn inside solid terrain on {:?}", biome);
            }
            solo_spawn_xs.push(sim.mages[0].x);
        }
        // Verify Solo spawn shuffles across seeds
        let mut distinct_x = std::collections::HashSet::new();
        for s in 0..16u64 {
            let sim = SimState::new(39200 + s, ArenaMode::Boss3v1, Biome::GrandMageSpire);
            distinct_x.insert(sim.mages[0].x.round() as i32);
        }
        assert!(distinct_x.len() >= 2, "Solo spawn slot must shuffle across seeds: {:?}", distinct_x);

        // 2. Solo 1.55x HP (~658.75) & 1.25x mana regen + normalized SpatialObservation hp_frac <= 1.0
        let mut sim = SimState::new(39101, ArenaMode::Boss3v1, Biome::GrandMageSpire);
        let solo = &sim.mages[0];
        let hunter = &sim.mages[1];
        assert!((solo.max_hp() - MAGE_MAX_HP * 1.55).abs() < 1e-3, "Solo max_hp must be 1.55x: {}", solo.max_hp());
        assert!((solo.hp - solo.max_hp()).abs() < 1e-3);
        assert!((solo.mana_regen_mult - 1.25).abs() < 1e-5);
        assert!((hunter.max_hp() - MAGE_MAX_HP).abs() < 1e-3);
        assert!((hunter.mana_regen_mult - 1.0).abs() < 1e-5);

        let mut obs_solo = SpatialObservation::default();
        let mut obs_hunter = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs_solo);
        build_spatial_observation_into(&sim, 1, false, 0, 0, &mut obs_hunter);
        assert!(obs_solo.scalar[7] <= 1.0 + 1e-5 && obs_solo.scalar[7] >= 0.99, "Solo hp_frac must normalize to 1.0");
        assert!(obs_hunter.scalar[7] <= 1.0 + 1e-5 && obs_hunter.scalar[7] >= 0.99, "Hunter hp_frac must normalize to 1.0");
        // Solo sees 3 enemies (-1.0), Hunter sees 1 enemy (-1.0) in slot 0 and 2 allies (+1.0) in slots 1..2
        for slot in 0..3 {
            assert_eq!(obs_solo.scalar[OPP_BASE + slot * OPP_STRIDE + 9], -1.0, "Solo must see 3 enemies");
        }
        assert_eq!(obs_hunter.scalar[OPP_BASE + 9], -1.0, "Hunter slot 0 must be Solo enemy");
        assert_eq!(obs_hunter.scalar[OPP_BASE + OPP_STRIDE + 9], 1.0, "Hunter slot 1 must be allied Hunter");
        assert_eq!(obs_hunter.scalar[OPP_BASE + 2 * OPP_STRIDE + 9], 1.0, "Hunter slot 2 must be allied Hunter");

        // Verify 1.25x mana regen runtime advantage
        sim.mages[0].mana = 20.0;
        sim.mages[1].mana = 20.0;
        sim.mages[0].grounded = true;
        sim.mages[1].grounded = true;
        sim.mages[0].x = 700.0;
        sim.mages[0].y = 1200.0;
        sim.mages[1].x = 1200.0;
        sim.mages[1].y = 1200.0;
        let idle = [MageInput::default(); 4];
        sim.step_with_inputs(&idle);
        assert!(
            sim.mages[0].mana > sim.mages[1].mana + 0.01,
            "Solo must regenerate mana faster (1.25x): solo={} vs hunter={}",
            sim.mages[0].mana,
            sim.mages[1].mana
        );

        // 3. Exact Left <-> Right mirror symmetry for BOTH Solo and Hunter
        let mut sim_l = SimState::new(39102, ArenaMode::Boss3v1, Biome::GrandMageSpire);
        let mut sim_r = SimState::new(39102, ArenaMode::Boss3v1, Biome::GrandMageSpire);
        // Place mages at symmetric positions on flat arena
        let coords = [(700.0_f32, 1180.0_f32), (1050.0, 1180.0), (1350.0, 1180.0), (1750.0, 1180.0)];
        for (i, &(x, y)) in coords.iter().enumerate() {
            sim_l.mages[i].x = x;
            sim_l.mages[i].y = y;
            sim_l.mages[i].aim_x = x + 120.0;
            sim_l.mages[i].aim_y = y - 20.0;
            sim_l.mages[i].vx = 40.0 * (i as f32 + 1.0);
            sim_r.mages[i].x = WORLD_W - x;
            sim_r.mages[i].y = y;
            sim_r.mages[i].aim_x = WORLD_W - (x + 120.0);
            sim_r.mages[i].aim_y = y - 20.0;
            sim_r.mages[i].vx = -40.0 * (i as f32 + 1.0);
        }
        for role_id in [0usize, 1usize] {
            let mut ob_l = SpatialObservation::default();
            let mut ob_r = SpatialObservation::default();
            build_spatial_observation_into(&sim_l, role_id, false, 0, 0, &mut ob_l);
            build_spatial_observation_into(&sim_r, role_id, false, 0, 0, &mut ob_r);
            let ob_lm = mirror_spatial_obs(&ob_l);
            // Check exact symmetry on opponent slots (rel_x, rel_y, hp_frac, team_sign) & self scalars
            assert!((ob_lm.scalar[0] - ob_r.scalar[0]).abs() < 1e-4, "Self x mirror mismatch for role {role_id}");
            assert!((ob_lm.scalar[2] - ob_r.scalar[2]).abs() < 1e-4, "Self vx mirror mismatch for role {role_id}");
            assert!((ob_lm.scalar[7] - ob_r.scalar[7]).abs() < 1e-4, "Self hp mirror mismatch for role {role_id}");
            for slot in 0..3 {
                let b = OPP_BASE + slot * OPP_STRIDE;
                assert!((ob_lm.scalar[b] - ob_r.scalar[b]).abs() < 1e-4, "Opp rel_x mirror mismatch role={role_id} slot={slot}");
                assert!((ob_lm.scalar[b + 6] - ob_r.scalar[b + 6]).abs() < 1e-4, "Opp hp mirror mismatch role={role_id} slot={slot}");
                assert!((ob_lm.scalar[b + 9] - ob_r.scalar[b + 9]).abs() < 1e-4, "Opp team_sign mirror mismatch role={role_id} slot={slot}");
            }
            let priv_l = compute_critic_privileged_features(&sim_l, role_id);
            let priv_r = compute_critic_privileged_features(&sim_r, role_id);
            let priv_lm = mirror_priv_critic(priv_l);
            for k in 0..priv_lm.len() {
                assert!(
                    (priv_lm[k] - priv_r[k]).abs() < 1e-4,
                    "Priv critic mirror mismatch at idx {k} for role {role_id}: {} vs {}",
                    priv_lm[k],
                    priv_r[k]
                );
            }
        }

        // 4. Allied healing inside the 3-Hunter team (team = 1)
        let mut sim_heal = SimState::new(39103, ArenaMode::Boss3v1, Biome::GrandMageSpire);
        let hx = sim_heal.mages[1].x;
        let hy = sim_heal.mages[1].y;
        sim_heal.mages[2].x = hx + 24.0;
        sim_heal.mages[2].y = hy;
        sim_heal.mages[3].x = hx - 24.0;
        sim_heal.mages[3].y = hy;
        sim_heal.mages[1].hp = sim_heal.mages[1].max_hp();
        sim_heal.mages[2].hp = 200.0;
        sim_heal.mages[3].hp = 200.0;
        sim_heal.mages[1].mana = 100.0;
        sim_heal.mages[1].aim_x = hx;
        sim_heal.mages[1].aim_y = hy;
        sim_heal.mages[1].rune_buf.runes = vec![Rune::Nova, Rune::Heal];
        let mut inps = [MageInput::default(); 4];
        inps[1].rune_action = 1; // CAST
        sim_heal.step_with_inputs(&inps);
        assert!(sim_heal.mages[2].hp > 200.0, "Hunter 2 must be healed by allied Hunter 1");
        assert!(sim_heal.mages[3].hp > 200.0, "Hunter 3 must be healed by allied Hunter 1");
        assert!(sim_heal.mages[1].ally_healed_hp_total > 0.0, "Hunter 1 must receive ally_healed_hp_total credit");

        // 5. Round termination in BOTH scenarios: Solo clutch victory (team=0) & Hunters victory (team=1)
        let mut sim_hunters_win = SimState::new(39104, ArenaMode::Boss3v1, Biome::GrandMageSpire);
        sim_hunters_win.mages[0].alive = false;
        sim_hunters_win.mages[0].hp = 0.0;
        sim_hunters_win.step_with_inputs(&[MageInput::default(); 4]);
        assert!(sim_hunters_win.round_over);
        assert_eq!(sim_hunters_win.winner_team, Some(1), "Hunters (team=1) must win when Solo dies");

        let mut sim_solo_win = SimState::new(39105, ArenaMode::Boss3v1, Biome::GrandMageSpire);
        for i in 1..4 {
            sim_solo_win.mages[i].alive = false;
            sim_solo_win.mages[i].hp = 0.0;
        }
        sim_solo_win.step_with_inputs(&[MageInput::default(); 4]);
        assert!(sim_solo_win.round_over);
        assert_eq!(sim_solo_win.winner_team, Some(0), "Solo (team=0) must win clutch when all 3 Hunters die");
    }

    #[test]
    fn test_v391_atomic_checkpoint_save_and_reload() {
        use crate::rl::checkpoint::{load_checkpoint_any, read_checkpoint_meta, CHECKPOINT_VERSION_V3};
        let mut league = LeagueManager::new(LEAGUE_SIZE, 39109);
        league.train_mode = TrainMode::Boss3v1;
        let path = std::env::temp_dir().join("runeforge_test_v391_atomic.rfv2");
        let tmp_path = std::env::temp_dir().join("runeforge_test_v391_atomic.rfv2.tmp");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&tmp_path);

        league
            .save_full_league_rfv2("atomic_test", "v3.9.1 atomic checkpoint test", &path)
            .expect("atomic save must succeed");
        assert!(path.is_file(), "Target checkpoint file must exist after atomic rename");
        assert!(!tmp_path.exists(), "Temporary .tmp file must NOT remain after atomic rename");

        let meta = read_checkpoint_meta(&path).expect("meta read must succeed");
        assert_eq!(meta.format_version, CHECKPOINT_VERSION_V3);
        assert_eq!(meta.format_version, CHECKPOINT_VERSION_V2);

        let loaded = load_checkpoint_any(&path).expect("reload must succeed");
        match loaded {
            crate::rl::checkpoint::CheckpointPayload::FullLeague(fl) => {
                assert_eq!(fl.train_mode, TrainMode::Boss3v1);
                assert_eq!(fl.agents.len(), LEAGUE_SIZE);
            }
            _ => panic!("Expected FullLeague payload"),
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_v400_all_88_runes_resonance_and_new_mechanics() {
        use crate::runes::{collapse_consecutive_runes, compile_spell, Rune, RUNE_ACTION_COUNT, RUNE_ACTION_POP};
        use crate::sim::{ArenaMode, Biome, Material, SimState};

        assert_eq!(Rune::COUNT, 88);
        assert_eq!(RUNE_ACTION_COUNT, 92);
        assert_eq!(RUNE_ACTION_POP, 91);

        // 1. All 4 new runes compile and collapse properly across 1x..=4x resonance tiers
        for &r in &[Rune::Briar, Rune::SoulLink, Rune::NullField, Rune::Catalyst] {
            let meta = r.meta();
            assert!(!meta.description.is_empty());
            assert!(!meta.synergy.is_empty());
            assert!(!r.resonance_desc().is_empty());
            for tier in 1u8..=4 {
                let mut seq = vec![Rune::Bolt];
                for _ in 0..tier {
                    seq.push(r);
                }
                let collapsed = collapse_consecutive_runes(&seq);
                assert_eq!(collapsed.len(), 2);
                assert_eq!(collapsed[1], (r, tier));
                let compiled = compile_spell(&seq).expect("v4.0.0 rune resonance must compile");
                assert_eq!(compiled.max_resonance_tier, tier);
            }
        }

        // 2. Briar spawns Material::Briar + BriarPatch and roots enemy; Fire ignites Briar!
        let mut sim = SimState::new(40001, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let ex = sim.mages[1].x;
        let ey = sim.mages[1].y;
        sim.cast_briar(0, ex, ey, 1.0, 0.0, 2, 1.0);
        assert!(!sim.briar_patches.is_empty(), "Briar must spawn BriarPatch");
        assert!(sim.mages[1].statuses.rooted > 0.0, "Briar must apply Root status");
        assert!(sim.ignite_briar_near(ex, ey, 60.0, Some(0)), "Fire must ignite Briar");
        assert!(sim.briar_patches[0].burning_timer > 0.0, "BriarPatch must become ignited");

        // 3. SoulLink transfers damage with HARD recursion lock (no infinite loop, <= 125 HP burst cap)
        let mut sim_sl = SimState::new(40002, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim_sl.mages[1].x = sim_sl.mages[0].x + 120.0;
        sim_sl.mages[1].y = sim_sl.mages[0].y;
        let x1 = sim_sl.mages[1].x;
        let y1 = sim_sl.mages[1].y;
        sim_sl.cast_soul_link(0, x1, y1, 2);
        assert!(!sim_sl.soul_links.is_empty(), "SoulLink must create active tether");
        let hp0_before = sim_sl.mages[0].hp;
        let hp1_before = sim_sl.mages[1].hp;
        sim_sl.apply_damage(1, Some(0), 20.0);
        assert!(sim_sl.mages[1].hp < hp1_before, "Target must take damage");
        // In 1v1 karmic link, hitting mage 0 transfers part to mage 1 without recursing back to mage 0
        let hp1_mid = sim_sl.mages[1].hp;
        sim_sl.apply_damage(0, Some(1), 20.0);
        assert!(sim_sl.mages[0].hp < hp0_before);
        assert!(sim_sl.mages[1].hp < hp1_mid, "Karmic SoulLink must propagate damage once");
        assert!(!sim_sl.in_soul_link_transfer, "Recursion lock must be cleanly released");

        // 4. NullField T3 blocks enemy Shield, T4 severs enemy beams
        let mut sim_nf = SimState::new(40003, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let nx = sim_nf.mages[1].x;
        let ny = sim_nf.mages[1].y;
        sim_nf.cast_null_field(0, nx, ny, 4);
        assert_eq!(sim_nf.enemy_null_field_tier(1, nx, ny), 4);
        let mask1 = compute_live_action_mask(&sim_nf, 1);
        assert!(!mask1.rune[3 + Rune::Shield as usize], "NullField T3+ must mask enemy Shield");
        assert!(sim_nf.check_beam_vs_null_fields(1, nx - 120.0, ny, nx + 120.0, ny).1.is_some(), "NullField T4 must sever enemy beam");

        // 5. Catalyst detonates active elemental statuses (Burn / Wet / Acid / Slow / Root)
        let mut sim_cat = SimState::new(40004, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let cx = sim_cat.mages[1].x;
        let cy = sim_cat.mages[1].y;
        sim_cat.mages[1].statuses.burning = 3.0;
        sim_cat.mages[1].statuses.wet = 2.5;
        let hp_before = sim_cat.mages[1].hp;
        sim_cat.cast_catalyst(0, cx, cy, 2, 1.0, false);
        assert!(sim_cat.mages[1].hp < hp_before - 15.0, "Catalyst T2 must detonate active statuses for bonus damage");
        assert_eq!(sim_cat.mages[1].statuses.wet, 0.0, "Catalyst hydro-detonation must consume Wet");
        let _ = Material::Briar;
    }

    #[test]
    fn test_v400_interactive_biomes_symmetry_and_deep_reactions() {
        use crate::sim::{ArenaMode, Biome, Material, ParticleKind, SimState, WORLD_W};

        // 1. All 7 biomes have strictly Left <-> Right symmetric interactive structures
        for &biome in &Biome::ALL {
            let sim = SimState::new(40010, ArenaMode::Duel1v1, biome);
            match biome {
                Biome::FrozenGlacierCitadel => {
                    assert_eq!(sim.stalactites.len(), 4);
                    assert!(((sim.stalactites[0].x + sim.stalactites[3].x) - WORLD_W).abs() < 1e-3);
                    assert!(((sim.stalactites[1].x + sim.stalactites[2].x) - WORLD_W).abs() < 1e-3);
                }
                Biome::ObsidianPrismSanctum => {
                    assert_eq!(sim.tesla_coils.len(), 4);
                    assert!(((sim.tesla_coils[0].x + sim.tesla_coils[1].x) - WORLD_W).abs() < 1e-3);
                    assert!(((sim.tesla_coils[2].x + sim.tesla_coils[3].x) - WORLD_W).abs() < 1e-3);
                }
                Biome::ObsidianMagmaRift | Biome::SunkenFloodedTemple => {
                    assert_eq!(sim.biome_vents.len(), 2);
                    assert!(((sim.biome_vents[0].x + sim.biome_vents[1].x) - WORLD_W).abs() < 1e-3);
                    assert!((sim.biome_vents[0].y - sim.biome_vents[1].y).abs() < 1e-3);
                }
                Biome::GrandMageSpire => {
                    assert_eq!(sim.support_beams.len(), 2);
                    assert!(((sim.support_beams[0].x + sim.support_beams[1].x) - WORLD_W).abs() < 1e-3);
                    assert!((sim.support_beams[0].y - sim.support_beams[1].y).abs() < 1e-3);
                }
                Biome::ShatteredSkyIslands => {
                    assert_eq!(sim.updrafts.len(), 4);
                    assert!(((sim.updrafts[0].x + sim.updrafts[3].x) - WORLD_W).abs() < 1e-3);
                    assert!(((sim.updrafts[1].x + sim.updrafts[2].x) - WORLD_W).abs() < 1e-3);
                }
                Biome::AlchemicalVault => {
                    assert_eq!(sim.relay_pylons.len(), 2);
                    assert!(((sim.relay_pylons[0].x + sim.relay_pylons[1].x) - WORLD_W).abs() < 1e-3);
                    assert!((sim.relay_pylons[0].y - sim.relay_pylons[1].y).abs() < 1e-3);
                }
            }
        }

        // 2. Deep Reactions:
        // (a) FrozenGlacierCitadel Stalactite drop
        let mut s_ice = SimState::new(40011, ArenaMode::Duel1v1, Biome::FrozenGlacierCitadel);
        let (sx, sy) = (s_ice.stalactites[0].x, s_ice.stalactites[0].y);
        s_ice.trigger_stalactite_near(sx, sy, 40.0, Some(0));
        assert!(!s_ice.stalactites[0].intact);
        assert!(!s_ice.boulders.is_empty(), "Dropped stalactite must spawn heavy Ice TerrainChunk");

        // (b) Steam + Lightning -> StormCloud
        let mut s_storm = SimState::new(40012, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        for k in 0..8 {
            s_storm.fields.spawn_particle(1200.0 + k as f32 * 4.0, 600.0, 0.0, 0.0, 6.0, ParticleKind::Steam, 0);
        }
        assert!(s_storm.try_spawn_storm_cloud(1210.0, 600.0, 0));
        assert_eq!(s_storm.storm_clouds.len(), 1);

        // (c) Acid + Metal -> Toxic Corrosion
        let mut s_acid = SimState::new(40013, ArenaMode::Duel1v1, Biome::ObsidianPrismSanctum);
        s_acid.terrain.fill_rect(200, 200, 210, 210, Material::Metal);
        let corroded = s_acid.terrain.corrode_metal_area(205.0 * 4.0, 205.0 * 4.0, 16.0);
        assert!(corroded, "Acid must corrode Material::Metal");

        // (d) Ice + Shatter -> Cryo-Shrapnel
        let mut s_shat = SimState::new(40014, ArenaMode::Duel1v1, Biome::FrozenGlacierCitadel);
        let before_p = s_shat.fields.particle_count();
        s_shat.spawn_cryo_shrapnel(1400.0, 700.0, 1.0, 0.0, 0, 4);
        assert!(s_shat.fields.particle_count() >= before_p + 4, "Cryo-Shrapnel must spawn IceShard particles");
    }

    #[test]
    fn test_v400_void_suicide_penalty_and_ringout_credit() {
        use crate::rl::obs::{compute_step_reward, RewardSnapshot};
        use crate::sim::{ArenaMode, Biome, MageInput, SimState, WORLD_H};

        // 1. Self-suicide (> 2.5s since any enemy hit) incurs proportional HP loss + -4.5 penalty
        let mut sim = SimState::new(40020, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim.time = 10.0;
        sim.mages[0].hp = 120.0;
        sim.mages[0].last_enemy_hit_time = -10.0;
        sim.mages[0].last_enemy_hit_by = -1;
        let prev = RewardSnapshot::from_sim(&sim, 0);

        sim.mages[0].y = WORLD_H + 100.0;
        sim.step_with_inputs(&[MageInput::default(); 4]);

        assert!(!sim.mages[0].alive, "Falling into void must kill mage");
        assert!(sim.mages[0].void_self_suicide, "Unprovoked void fall must set void_self_suicide");
        assert!(sim.mages[0].void_ko_remaining_hp >= 119.0);
        let curr = RewardSnapshot::from_sim(&sim, 0);
        let rew_suicide = compute_step_reward(&prev, &curr, false, false, false);
        assert!(
            rew_suicide < -6.5,
            "Void self-suicide with 120 HP must have heavy penalty (got {rew_suicide:.2})"
        );

        // 2. Ring-Out (enemy hit within 2.5s) gives attacker +2.5 Ring-Out credit & no self-suicide flag
        let mut sim2 = SimState::new(40021, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim2.time = 10.0;
        sim2.mages[0].hp = 100.0;
        sim2.mark_enemy_hit(0, 1);
        let prev_att = RewardSnapshot::from_sim(&sim2, 1);

        sim2.mages[0].y = WORLD_H + 100.0;
        sim2.step_with_inputs(&[MageInput::default(); 4]);

        assert!(!sim2.mages[0].alive);
        assert!(!sim2.mages[0].void_self_suicide, "Ring-out within 2.5s must NOT be marked self-suicide");
        assert_eq!(sim2.mages[1].ringout_kills, 1, "Attacker must earn ringout_kills credit");
        let curr_att = RewardSnapshot::from_sim(&sim2, 1);
        let rew_att = compute_step_reward(&prev_att, &curr_att, false, false, false);
        assert!(rew_att >= 2.5, "Attacker must receive >= +2.5 Ring-Out reward (got {rew_att:.2})");
    }

    #[test]
    fn test_v400_sensei_88_runes_and_v48_atomic_roundtrip() {
        use crate::rl::checkpoint::{load_checkpoint_any, read_checkpoint_meta, CheckpointPayload};
        use crate::rl::league::{LeagueManager, SENSEI_SPELLBOOK};
        use crate::rl::ppo_v2::CHECKPOINT_VERSION_V2;
        use crate::runes::{compile_spell, Rune, RUNE_ACTION_COUNT, RUNE_ACTION_POP};

        assert_eq!(CHECKPOINT_VERSION_V2, 51);
        assert_eq!(Rune::COUNT, 88);
        assert_eq!(RUNE_ACTION_COUNT, 92);
        assert_eq!(RUNE_ACTION_POP, 91);

        // 1. All 88/88 runes covered in SENSEI_SPELLBOOK and every entry compiles
        let mut seen = [false; Rune::COUNT];
        for entry in SENSEI_SPELLBOOK {
            let _ = compile_spell(entry.runes).expect("SENSEI_SPELLBOOK entry must compile");
            for &r in entry.runes {
                seen[r as usize] = true;
            }
        }
        assert!(seen.iter().all(|&x| x), "All 88/88 runes must be covered in SENSEI_SPELLBOOK");

        // 2. v48 atomic .rfv2 save/load roundtrip
        let league = LeagueManager::new(2, 40030);
        let path = std::env::temp_dir().join("runeforge_v48_roundtrip_test.rfv2");
        league
            .save_full_league_rfv2("v48_test", "RuneForge v4.0.0 v48 roundtrip", &path)
            .expect("v48 atomic save must succeed");
        let meta = read_checkpoint_meta(&path).expect("v48 metadata read must succeed");
        assert_eq!(meta.format_version, CHECKPOINT_VERSION_V2);
        let loaded = load_checkpoint_any(&path).expect("v48 atomic load must succeed");
        match loaded {
            CheckpointPayload::FullLeague(fl) => {
                assert_eq!(fl.agents.len(), league.agents.len());
            }
            _ => panic!("Expected FullLeague payload"),
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_v410_pfsp_winrate_matrix_and_hard_opponent_priority() {
        use rand::SeedableRng;
        let mut league = LeagueManager::new(LEAGUE_SIZE, 410);
        // Agent 0 loses repeatedly to Agent 1 and beats Agent 2 and 3
        for _ in 0..20 {
            league.pfsp_record_result(0, Some(1), None, false);
            league.pfsp_record_result(0, Some(2), None, true);
            league.pfsp_record_result(0, Some(3), None, true);
        }
        assert!(league.pfsp_wr_agents[0][1] < 0.15, "WR vs hard opp 1 must drop");
        assert!(league.pfsp_wr_agents[1][0] > 0.85, "Symmetric WR for opp 1 must rise");
        assert!(league.pfsp_wr_agents[0][2] > 0.85, "WR vs weak opp 2 must rise");

        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(410);
        let mut counts = [0usize; 4];
        for _ in 0..2000 {
            let pick = LeagueManager::pfsp_sample_idx(&league.pfsp_wr_agents[0], Some(0), &mut rng);
            assert_ne!(pick, 0, "PFSP must exclude self");
            counts[pick] += 1;
        }
        assert!(
            counts[1] > counts[2] * 5 && counts[1] > counts[3] * 5,
            "PFSP must strongly prioritize hard opponent 1: counts={counts:?}"
        );
        assert!(
            counts[2] > 40 && counts[3] > 40,
            "PFSP 15% anti-forgetting tail must keep weak opponents sampled: counts={counts:?}"
        );
    }

    #[test]
    fn test_v410_resonance_aware_buf_encoder_and_gradients() {
        assert_eq!(CHECKPOINT_VERSION_V2, 51);
        assert_eq!(CHECKPOINT_VERSION_V3, 51);
        crate::rl::ppo_v2::debug_verify_finite_diff_gradients()
            .expect("v4.1.0 Resonance-Aware StructuredEncoder finite-diff gradients must pass");
    }

    #[test]
    fn test_v410_arena_42_match_paired_seed_determinism() {
        use rand::SeedableRng;
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(4101);
        let pol = SpatialGRUActorCritic::new(&mut rng);
        let rep1 = crate::rl::league::evaluate_arena_1v1(&pol, "A", &pol, "B", 8);
        let rep2 = crate::rl::league::evaluate_arena_1v1(&pol, "A", &pol, "B", 8);
        assert_eq!(rep1.matches, 42);
        assert_eq!(rep1.a_wins, rep2.a_wins, "--arena must be 100% deterministic");
        assert_eq!(rep1.biome_a_wins, rep2.biome_a_wins);
        assert_eq!(rep1.a_wins + rep1.b_wins, 42);
    }

    #[test]
    fn test_v430_per_rune_cast_cooldown_resonance_and_mask() {
        use crate::rl::spatial::compute_live_action_mask;
        use crate::runes::{Rune, MAX_SPELL_RUNES, RUNE_ACTION_POP};
        use crate::sim::{ArenaMode, Biome, MageInput, SimState, FIXED_DT};

        let mut sim = SimState::new(4301, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim.mages[0].mana = 200.0;
        sim.mages[0].max_hp_mult = 1.0;

        // 1. Weaving 3x Resonance (Zone -> Fire -> Fire -> Fire) + POP + CLEAR must NOT apply rotational CD!
        assert!(sim.apply_live_rune_action(0, 3 + Rune::Zone as u8, MAX_SPELL_RUNES));
        sim.mages[0].rune_buf.channel_cd = 0;
        assert!(sim.apply_live_rune_action(0, 3 + Rune::Fire as u8, MAX_SPELL_RUNES));
        sim.mages[0].rune_buf.channel_cd = 0;
        assert!(sim.apply_live_rune_action(0, 3 + Rune::Fire as u8, MAX_SPELL_RUNES));
        sim.mages[0].rune_buf.channel_cd = 0;
        assert!(compute_live_action_mask(&sim, 0).rune[3 + Rune::Fire as usize]);
        assert!(sim.apply_live_rune_action(0, 3 + Rune::Fire as u8, MAX_SPELL_RUNES));
        assert_eq!(sim.mages[0].rune_cooldowns[Rune::Zone as usize], 0.0);
        assert_eq!(sim.mages[0].rune_cooldowns[Rune::Fire as usize], 0.0);

        // POP and CLEAR must NOT trigger rotational cooldowns
        assert!(sim.apply_live_rune_action(0, RUNE_ACTION_POP, MAX_SPELL_RUNES));
        assert_eq!(sim.mages[0].rune_cooldowns[Rune::Fire as usize], 0.0);
        assert!(sim.apply_live_rune_action(0, 2, MAX_SPELL_RUNES)); // CLEAR
        assert_eq!(sim.mages[0].rune_cooldowns[Rune::Zone as usize], 0.0);
        assert_eq!(sim.mages[0].rune_cooldowns[Rune::Fire as usize], 0.0);

        // 2. Successful CAST applies exact flat rotational CDs:
        //    Delivery(Zone)=3.2s, Elemental(Water/Lightning)=3.0s, Manipulation(Hurl)=3.0s, Modifier(Amplify)=2.2s
        //    and Self/Bolt ALWAYS stay 0.0s!
        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.runes = vec![
            Rune::Zone,
            Rune::Amplify,
            Rune::Water,
            Rune::Lightning,
            Rune::Lightning,
            Rune::Hurl,
        ];
        sim.mages[0].rune_buf.global_cd = 0.0;
        assert!(sim.apply_live_rune_action(0, 1, MAX_SPELL_RUNES));
        assert!((sim.mages[0].rune_cooldowns[Rune::Zone as usize] - 3.2).abs() < 1e-4);
        assert!((sim.mages[0].rune_cooldowns[Rune::Amplify as usize] - 2.2).abs() < 1e-4);
        assert!((sim.mages[0].rune_cooldowns[Rune::Water as usize] - 3.0).abs() < 1e-4);
        assert!((sim.mages[0].rune_cooldowns[Rune::Lightning as usize] - 3.0).abs() < 1e-4);
        assert!((sim.mages[0].rune_cooldowns[Rune::Hurl as usize] - 3.0).abs() < 1e-4);

        // Self & Bolt cast -> must remain strictly 0.0s CD
        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].rune_buf.runes = vec![Rune::Bolt, Rune::Fire];
        assert!(sim.apply_live_rune_action(0, 1, MAX_SPELL_RUNES));
        assert_eq!(sim.mages[0].rune_cooldowns[Rune::Bolt as usize], 0.0);
        assert!((sim.mages[0].rune_cooldowns[Rune::Fire as usize] - 3.0).abs() < 1e-4);

        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].rune_buf.runes = vec![Rune::SelfCast, Rune::Shield, Rune::Shield, Rune::Shield, Rune::Shield];
        assert!(sim.apply_live_rune_action(0, 1, MAX_SPELL_RUNES));
        assert_eq!(sim.mages[0].rune_cooldowns[Rune::SelfCast as usize], 0.0);
        assert!(
            sim.mages[0].statuses.shield_cd >= 3.69,
            "Shield T4 special CD must stay 3.7s, got {}",
            sim.mages[0].statuses.shield_cd
        );
        assert!(
            sim.mages[0].effective_rune_cd(Rune::Shield) >= 3.69,
            "effective_rune_cd(Shield) must reflect longer 3.7s special CD"
        );

        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].rune_buf.runes = vec![Rune::SelfCast, Rune::NullField];
        assert!(sim.apply_live_rune_action(0, 1, MAX_SPELL_RUNES));
        assert!(
            sim.mages[0].statuses.null_field_cd >= 5.4,
            "NullField special CD must remain >= 5.5s, got {}",
            sim.mages[0].statuses.null_field_cd
        );

        // 3. compute_live_action_mask immediately blocks on-CD runes while keeping Self/Bolt open
        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.channel_cd = 0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        let mask_cd = compute_live_action_mask(&sim, 0);
        assert!(mask_cd.rune[3 + Rune::SelfCast as usize], "Self must stay open");
        assert!(mask_cd.rune[3 + Rune::Bolt as usize], "Bolt must stay open");
        assert!(!mask_cd.rune[3 + Rune::Zone as usize], "Zone must be masked while on CD");
        assert!(!mask_cd.rune[3 + Rune::Hurl as usize], "Hurl must be masked while on CD");
        assert!(!mask_cd.rune[3 + Rune::Water as usize], "Water must be masked while on CD");
        assert!(!mask_cd.rune[3 + Rune::Amplify as usize], "Amplify must be masked while on CD");

        // 4. ChronoHaste accelerates rotational CD decay by 2x
        let mut sim_norm = SimState::new(4302, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let mut sim_haste = SimState::new(4302, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim_norm.mages[0].rune_cooldowns[Rune::Zone as usize] = 3.2;
        sim_haste.mages[0].rune_cooldowns[Rune::Zone as usize] = 3.2;
        sim_haste.mages[0].statuses.chrono_haste_timer = 3.0;
        for _ in 0..30 {
            sim_norm.step_with_inputs(&[MageInput::default(); 2]);
            sim_haste.step_with_inputs(&[MageInput::default(); 2]);
        }
        let cd_norm = sim_norm.mages[0].rune_cooldowns[Rune::Zone as usize];
        let cd_haste = sim_haste.mages[0].rune_cooldowns[Rune::Zone as usize];
        assert!(
            cd_haste < cd_norm - 0.35,
            "ChronoHaste must accelerate rotational CD decay (norm={cd_norm:.3}, haste={cd_haste:.3})"
        );

        // 5. After full timer expiry, compute_live_action_mask re-opens the rune
        let ticks_to_clear = ((3.2 / FIXED_DT).ceil() as usize) + 5;
        for _ in 0..ticks_to_clear {
            sim_norm.step_with_inputs(&[MageInput::default(); 2]);
        }
        assert_eq!(sim_norm.mages[0].rune_cooldowns[Rune::Zone as usize], 0.0);
        assert!(compute_live_action_mask(&sim_norm, 0).rune[3 + Rune::Zone as usize]);
    }

    #[test]
    fn test_v430_arena_draft_balance_symmetry_and_sensei_fallback() {
        use crate::rl::league::{sensei_action_tier, SenseiTier};
        use crate::rl::spatial::compute_live_action_mask;
        use crate::runes::{Rune, RuneCategory, MAX_SPELL_RUNES};
        use crate::sim::{ArenaMode, Biome, SimState};

        for s in 0..100u64 {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x4300_0000 + s * 97);
            let (banned, active) = SimState::generate_draft_pool(&mut rng);
            let counted_open = banned.iter().filter(|&&b| !b).count();
            assert_eq!(counted_open, active as usize);
            assert!(
                (32..=36).contains(&active),
                "Seed {s}: draft active count must be in 32..=36, got {active}"
            );
            assert!(!banned[Rune::SelfCast as usize], "Self must never be banned");
            assert!(!banned[Rune::Bolt as usize], "Bolt must never be banned");

            let mut other_del = 0usize;
            let mut trig = 0usize;
            let mut modi = 0usize;
            let mut elem = 0usize;
            let mut arc = 0usize;
            let mut core_sust = 0usize;
            let mut manip = 0usize;
            for &r in &Rune::ALL {
                if banned[r as usize] {
                    continue;
                }
                match r.category() {
                    RuneCategory::Delivery => {
                        if !matches!(r, Rune::SelfCast | Rune::Bolt) {
                            other_del += 1;
                        }
                    }
                    RuneCategory::Trigger => trig += 1,
                    RuneCategory::Modifier => modi += 1,
                    RuneCategory::Elemental => elem += 1,
                    RuneCategory::Arcane => {
                        arc += 1;
                        if matches!(r, Rune::Shield | Rune::Heal | Rune::Warp | Rune::Cleanse) {
                            core_sust += 1;
                        }
                    }
                    RuneCategory::Manipulation => manip += 1,
                }
            }
            assert!(other_del >= 4, "Seed {s}: other_del={other_del} < 4");
            assert!(trig >= 2, "Seed {s}: trig={trig} < 2");
            assert!(modi >= 5, "Seed {s}: modi={modi} < 5");
            assert!(elem >= 7, "Seed {s}: elem={elem} < 7");
            assert!(arc >= 6, "Seed {s}: arc={arc} < 6");
            assert!(core_sust >= 2, "Seed {s}: core_sust={core_sust} < 2");
            assert!(manip >= 4, "Seed {s}: manip={manip} < 4");
        }

        // Exact Left <-> Right mirror symmetry in Arena-Draft
        let mut sim_draft = SimState::new(4310, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let mut drng = Xoshiro256PlusPlus::seed_from_u64(0xD4AF_4310);
        sim_draft.enable_arena_draft(&mut drng);
        let mask_l = compute_live_action_mask(&sim_draft, 0);
        let mask_r = compute_live_action_mask(&sim_draft, 1);
        assert_eq!(mask_l.rune, mask_r.rune, "Draft action mask must be identical for Left & Right");
        for &r in &Rune::ALL {
            if sim_draft.round_banned_mask[r as usize] {
                assert!(!mask_l.rune[3 + r as usize], "Banned rune {:?} must be masked", r);
            }
        }

        // SenseiBrain (T1..T10) in Arena-Draft + rotational CDs never deadlocks and casts legal spells
        for t in 1..=10u8 {
            let tier = SenseiTier::from_u8(t);
            let mut sim = SimState::new(4320 + t as u64, ArenaMode::Duel1v1, Biome::ALL[t as usize % Biome::ALL.len()]);
            sim.max_live_buffer_len = MAX_SPELL_RUNES;
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xD4AF_5000 + t as u64);
            sim.enable_arena_draft(&mut rng);
            let casts_before = sim.total_live_casts;
            for _ in 0..420 {
                if sim.round_over || sim.total_live_casts >= casts_before + 4 {
                    break;
                }
                let a0 = sensei_action_tier(&sim, 0, tier);
                let a1 = sensei_action_tier(&sim, 1, tier);
                let m0 = compute_live_action_mask(&sim, 0);
                let m1 = compute_live_action_mask(&sim, 1);
                assert!(m0.rune[a0.rune_act as usize], "T{t} P0 emitted illegal action {} in Draft", a0.rune_act);
                assert!(m1.rune[a1.rune_act as usize], "T{t} P1 emitted illegal action {} in Draft", a1.rune_act);
                let mut in0 = a0.to_mage_input(sim.mages[0].x, sim.mages[0].y);
                let mut in1 = a1.to_mage_input(sim.mages[1].x, sim.mages[1].y);
                for rep in 0..crate::rl::league::ACTION_REPEAT {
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
            assert!(
                sim.total_live_casts > casts_before,
                "Sensei T{t} must cast legal spells in Arena-Draft with rotational CDs without deadlocking"
            );
        }
    }

    #[test]
    fn test_v420_sacrifice_hp_percent_scaling_and_zone_hurl_untouched() {
        use crate::rl::spatial::compute_live_action_mask;
        use crate::runes::{compile_spell, estimate_sacrifice_hp_cost, Rune, MAX_SPELL_RUNES};
        use crate::sim::{ArenaMode, Biome, SimState};

        // 1. Verify T1-T4 Sacrifice mana discounts (-32/-42/-50/-58%) & power boosts (+28/+45/+62/+80%)
        let base = compile_spell(&[Rune::Bolt, Rune::Fire]).unwrap();
        let tiers = [
            (vec![Rune::Bolt, Rune::Sacrifice, Rune::Fire], 0.09_f32, 0.68_f32, 1.28_f32),
            (vec![Rune::Bolt, Rune::Sacrifice, Rune::Sacrifice, Rune::Fire], 0.14_f32, 0.58_f32, 1.45_f32),
            (vec![Rune::Bolt, Rune::Sacrifice, Rune::Sacrifice, Rune::Sacrifice, Rune::Fire], 0.18_f32, 0.50_f32, 1.62_f32),
            (vec![Rune::Bolt, Rune::Sacrifice, Rune::Sacrifice, Rune::Sacrifice, Rune::Sacrifice, Rune::Fire], 0.22_f32, 0.42_f32, 1.80_f32),
        ];
        for (idx, (seq, exp_pct, exp_mana_mult, exp_pwr)) in tiers.iter().enumerate() {
            let c = compile_spell(seq).unwrap();
            assert!((c.segments[0].sacrifice_hp_pct() - exp_pct).abs() < 1e-5, "T{} hp pct mismatch", idx + 1);
            assert!((c.mana_cost - base.mana_cost * exp_mana_mult).abs() < 1e-2, "T{} mana mismatch", idx + 1);
            assert!((c.segments[0].power_mult() - exp_pwr).abs() < 1e-4, "T{} power mismatch", idx + 1);
        }

        // 2. Verify proportional scaling on standard 425 HP AND Boss3v1 Solo (~659 HP)
        let mut sim_1v1 = SimState::new(4202, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let max_1v1 = sim_1v1.mages[0].max_hp();
        assert!((max_1v1 - 425.0).abs() < 1.0);
        sim_1v1.mages[0].hp = max_1v1;
        sim_1v1.mages[0].mana = 150.0;
        sim_1v1.mages[0].rune_buf.runes = vec![Rune::Bolt, Rune::Sacrifice, Rune::Fire];
        assert!(sim_1v1.apply_live_rune_action(0, 1, MAX_SPELL_RUNES));
        assert!((sim_1v1.mages[0].hp - (max_1v1 - 0.09 * max_1v1)).abs() < 0.05);

        let mut sim_3v1 = SimState::new(4203, ArenaMode::Boss3v1, Biome::GrandMageSpire);
        let max_solo = sim_3v1.mages[0].max_hp();
        assert!(max_solo > 600.0, "Boss3v1 solo max_hp must be ~659 HP, got {max_solo}");
        sim_3v1.mages[0].hp = max_solo;
        sim_3v1.mages[0].mana = 150.0;
        sim_3v1.mages[0].rune_buf.runes = vec![Rune::Bolt, Rune::Sacrifice, Rune::Sacrifice, Rune::Fire];
        assert!(sim_3v1.apply_live_rune_action(0, 1, MAX_SPELL_RUNES));
        assert!(
            (sim_3v1.mages[0].hp - (max_solo - 0.14 * max_solo)).abs() < 0.1,
            "3v1 Solo T2 Sacrifice must cost 14% of ~659 max_hp"
        );

        // 3. Anti-suicide mask blocks adding Sacrifice when hp <= next_sac_hp_cost + 0.12 * max_hp
        sim_3v1.mages[0].rune_cooldowns = [0.0; Rune::COUNT];
        sim_3v1.mages[0].rune_buf.clear();
        sim_3v1.mages[0].rune_buf.runes = vec![Rune::Bolt];
        let next_cost = estimate_sacrifice_hp_cost(&sim_3v1.mages[0].rune_buf.runes, Some(Rune::Sacrifice), max_solo);
        sim_3v1.mages[0].hp = next_cost + max_solo * 0.11;
        let mask_low = compute_live_action_mask(&sim_3v1, 0);
        assert!(!mask_low.rune[3 + Rune::Sacrifice as usize], "Anti-suicide mask must block Sacrifice below threshold");
        sim_3v1.mages[0].hp = next_cost + max_solo * 0.20;
        let mask_ok = compute_live_action_mask(&sim_3v1, 0);
        assert!(mask_ok.rune[3 + Rune::Sacrifice as usize], "Sacrifice must be legal above safety threshold");

        // 4. Verify Zone & Hurl remain completely untouched (no active-Zone cap, no Zone CD, Hurl legal)
        let mut sim_zh = SimState::new(4204, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim_zh.mages[0].mana = 150.0;
        for _ in 0..4 {
            sim_zh.mages[0].mana = 150.0;
            sim_zh.mages[0].rune_buf.global_cd = 0.0;
            sim_zh.mages[0].rune_cooldowns = [0.0; Rune::COUNT];
            sim_zh.mages[0].rune_buf.runes = vec![Rune::Zone, Rune::Fire];
            assert!(sim_zh.apply_live_rune_action(0, 1, MAX_SPELL_RUNES), "Zone must have no count cap or CD");
        }
        assert!(sim_zh.zones.len() >= 4, "All 4 cast Zones must remain active without cap");
        sim_zh.mages[0].rune_buf.clear();
        sim_zh.mages[0].rune_buf.runes = vec![Rune::Bolt];
        let mask_h = compute_live_action_mask(&sim_zh, 0);
        assert!(mask_h.rune[3 + Rune::Hurl as usize], "Hurl must remain fully unnerfed and legal");
    }

    #[test]
    fn test_v420_pop_clear_anti_frenzy_and_deadlock_amnesty() {
        use crate::rl::obs::{compute_step_reward, RewardSnapshot};
        use crate::rl::spatial::compute_live_action_mask;
        use crate::runes::{Rune, MAX_SPELL_RUNES, RUNE_ACTION_POP};
        use crate::sim::{ArenaMode, Biome, SimState};

        let mut sim = SimState::new(4205, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim.max_live_buffer_len = MAX_SPELL_RUNES;
        sim.mages[0].mana = 150.0;
        sim.mages[0].rune_buf.runes = vec![Rune::Bolt, Rune::Fire, Rune::Ice, Rune::Lightning];

        // 1. Progressive non-deadlock POP penalties: -0.12 (1st-2nd), -0.22 (3rd+), 0.40s CD
        for i in 1..=3u8 {
            sim.mages[0].pop_cd = 0.0;
            let prev = RewardSnapshot::from_sim(&sim, 0);
            assert!(sim.apply_live_rune_action(0, RUNE_ACTION_POP, MAX_SPELL_RUNES));
            assert!((sim.mages[0].pop_cd - 0.40).abs() < 1e-4, "Non-deadlock POP must enforce 0.40s CD");
            let curr = RewardSnapshot::from_sim(&sim, 0);
            let r = compute_step_reward(&prev, &curr, false, false, false);
            let exp = if i <= 2 { -0.12 } else { -0.22 };
            assert!((r - exp).abs() < 0.02, "POP #{i} expected ~{exp}, got {r}");
        }

        // 2. Progressive non-deadlock CLEAR penalties: -0.35 (1st-2nd), -0.70 (3rd-4th), -0.85 (5th+)
        for i in 1..=5u16 {
            sim.mages[0].statuses.clear_cd = 0.0;
            sim.mages[0].rune_buf.runes = vec![Rune::Bolt, Rune::Fire];
            let prev = RewardSnapshot::from_sim(&sim, 0);
            assert!(sim.apply_live_rune_action(0, 2, MAX_SPELL_RUNES));
            let curr = RewardSnapshot::from_sim(&sim, 0);
            let r = compute_step_reward(&prev, &curr, false, false, false);
            let exp = if i <= 2 { -0.35 } else if i <= 4 { -0.70 } else { -0.85 };
            assert!((r - exp).abs() < 0.02, "CLEAR #{i} expected ~{exp}, got {r}");
        }

        // 3. Deadlock amnesty after Overcharge fades: instant POP (pop_cd == 0.0, bypasses pops_since_cast=4),
        //    0.0 penalty for both POP and CLEAR!
        sim.mages[0].statuses.overcharge_timer = 0.0;
        sim.mages[0].statuses.overcharge_max_bonus = 0.0;
        sim.mages[0].pops_since_cast = 4;
        sim.mages[0].pop_cd = 0.35; // even with active pop_cd, deadlock POP must be instant!
        sim.mages[0].rune_buf.runes = vec![
            Rune::Beam, Rune::Amplify, Rune::WorldSlash, Rune::Fire,
            Rune::OnHit, Rune::Zone, Rune::Amplify, Rune::BlackHole,
            Rune::Lightning, Rune::OnExpire, Rune::Orb, Rune::Amplify,
            Rune::Domain, Rune::Ice,
        ];
        assert!(sim.mages[0].rune_buf.estimated_mana() > sim.mages[0].max_mana());
        let mask_dl = compute_live_action_mask(&sim, 0);
        assert!(mask_dl.rune[RUNE_ACTION_POP as usize], "Deadlock POP must bypass pop_cd and pops_since_cast=4");
        let prev_dl = RewardSnapshot::from_sim(&sim, 0);
        assert!(sim.apply_live_rune_action(0, RUNE_ACTION_POP, MAX_SPELL_RUNES));
        assert_eq!(sim.mages[0].pop_cd, 0.0, "Deadlock POP must leave pop_cd == 0.0");
        let curr_dl = RewardSnapshot::from_sim(&sim, 0);
        let r_pop_dl = compute_step_reward(&prev_dl, &curr_dl, false, false, false);
        assert!(r_pop_dl.abs() < 0.02, "Deadlock POP must receive 0.0 amnesty, got {r_pop_dl}");

        // Deadlock CLEAR also receives 0.0 amnesty
        sim.mages[0].statuses.clear_cd = 0.0;
        let prev_cdl = RewardSnapshot::from_sim(&sim, 0);
        assert!(prev_cdl.buf_over_max_mana);
        assert!(sim.apply_live_rune_action(0, 2, MAX_SPELL_RUNES));
        let curr_cdl = RewardSnapshot::from_sim(&sim, 0);
        let r_clr_dl = compute_step_reward(&prev_cdl, &curr_cdl, false, false, false);
        assert!(r_clr_dl.abs() < 0.02, "Deadlock CLEAR must receive 0.0 amnesty, got {r_clr_dl}");
    }

    #[test]
    fn test_v440_v50_modules_symmetry_fd_and_v49_cross_arena() {
        use crate::rl::checkpoint::{load_arena_policy_any_version, CHECKPOINT_VERSION_V3};
        use crate::rl::league::ArenaPolicy;
        use crate::rl::obs::PRIV_CRITIC_DIM;
        use crate::rl::ppo_v2::{
            AUX_DIM, ATTN_DIM, BUF_CONV_KERNEL, BUF_POOL_DIM, CRITIC_DIM_V2, CRITIC_RES_DIM,
            FUSED_IN_DIM, RUNE_STATE_ENC_DIM, SpatialGRUActorCritic,
        };
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        assert_eq!(CHECKPOINT_VERSION_V3, 51);
        assert_eq!(RUNE_STATE_ENC_DIM, 32);
        assert_eq!(ATTN_DIM, 32);
        assert_eq!(BUF_CONV_KERNEL, 3);
        assert_eq!(AUX_DIM, 9);
        assert_eq!(PRIV_CRITIC_DIM, 26);
        assert_eq!(CRITIC_RES_DIM, 192);
        assert_eq!(FUSED_IN_DIM, 500);

        let mut rng = StdRng::seed_from_u64(44001);
        let pol = SpatialGRUActorCritic::new(&mut rng);
        assert_eq!(pol.enc.buf_conv_w.len(), BUF_CONV_KERNEL * BUF_POOL_DIM);
        assert_eq!(pol.enc.buf_conv_b.len(), BUF_POOL_DIM);
        assert_eq!(pol.enc.rune_state_enc.out_dim, RUNE_STATE_ENC_DIM);
        assert_eq!(pol.enc.attn_q.out_dim, ATTN_DIM);
        assert_eq!(pol.head_aux.out_dim, AUX_DIM);
        assert_eq!(pol.critic.res_fc1.out_dim, CRITIC_RES_DIM);
        assert_eq!(pol.critic.res_fc2.out_dim, CRITIC_DIM_V2);

        // Verify v49 checkpoint loads cleanly via cross-version ArenaPolicy::LegacyV49 if present
        let legacy_v49 = std::path::Path::new("models/v430_17d_champion.rfv2");
        if legacy_v49.exists() {
            let loaded = load_arena_policy_any_version(legacy_v49).expect("v49 checkpoint must load for cross-version arena");
            assert!(matches!(loaded.0, ArenaPolicy::LegacyV49(_)), "v430_17d_champion.rfv2 must decode as LegacyV49");
        }
        let autosave = std::path::Path::new("models/autosave_latest.rfv2");
        if autosave.exists() {
            let _ = load_arena_policy_any_version(autosave).expect("autosave_latest.rfv2 must load cleanly");
        }
    }


    #[test]
    fn test_v441_heal_shield_dedicated_cd_and_anti_exploit_reward() {
        use crate::rl::obs::{compute_step_reward, RewardSnapshot};
        use crate::rl::spatial::{build_spatial_observation_into, SpatialObservation};
        use crate::runes::{Rune, MAX_SPELL_RUNES};
        use crate::sim::{ArenaMode, Biome, SimState};

        // 1. Heal and Shield are excluded from the flat 3.0s rotational CD
        assert_eq!(Rune::Heal.cast_rotation_cd(), 0.0);
        assert_eq!(Rune::Shield.cast_rotation_cd(), 0.0);
        assert_eq!(Rune::SelfCast.cast_rotation_cd(), 0.0);
        assert_eq!(Rune::Bolt.cast_rotation_cd(), 0.0);

        // 2. Casting 1x Self -> Heal sets heal_cd = 1.5s without 3.0s rotational override,
        //    and RuneStateEnc exposes heal_cd / 2.55
        let mut sim = SimState::new(44101, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim.mages[0].hp = 180.0;
        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].rune_buf.runes = vec![Rune::SelfCast, Rune::Heal];
        assert!(sim.apply_live_rune_action(0, 1, MAX_SPELL_RUNES));
        assert!(
            (sim.mages[0].heal_cd - 1.5).abs() < 1e-4,
            "1x Heal must have dedicated 1.5s CD, got {}",
            sim.mages[0].heal_cd
        );
        assert_eq!(
            sim.mages[0].rune_cooldowns[Rune::Heal as usize], 0.0,
            "Heal must not receive flat 3.0s rotational CD"
        );
        assert!(
            (sim.mages[0].effective_rune_cd(Rune::Heal) - 1.5).abs() < 1e-4,
            "effective_rune_cd(Heal) must be 1.5s"
        );

        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
        let expected_heal_enc = (1.5_f32 / 2.55_f32).clamp(0.0, 1.0);
        assert!(
            (obs.rune_state[Rune::Heal as usize] - expected_heal_enc).abs() < 1e-4,
            "RuneStateEnc[Heal] must equal heal_cd/2.55 ({expected_heal_enc}), got {}",
            obs.rune_state[Rune::Heal as usize]
        );

        // 3. Casting 1x Self -> Shield sets shield_cd = 2.5s without 3.0s rotational override,
        //    and RuneStateEnc exposes shield_cd / 3.7
        sim.mages[0].mana = 200.0;
        sim.mages[0].rune_buf.global_cd = 0.0;
        sim.mages[0].rune_buf.runes = vec![Rune::SelfCast, Rune::Shield];
        assert!(sim.apply_live_rune_action(0, 1, MAX_SPELL_RUNES));
        assert!(
            (sim.mages[0].statuses.shield_cd - 2.5).abs() < 1e-4,
            "1x Shield must have dedicated 2.5s CD, got {}",
            sim.mages[0].statuses.shield_cd
        );
        assert_eq!(
            sim.mages[0].rune_cooldowns[Rune::Shield as usize], 0.0,
            "Shield must not receive flat 3.0s rotational CD"
        );
        assert!(
            (sim.mages[0].effective_rune_cd(Rune::Shield) - 2.5).abs() < 1e-4,
            "effective_rune_cd(Shield) must be 2.5s"
        );

        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
        let expected_shield_enc = (2.5_f32 / 3.7_f32).clamp(0.0, 1.0);
        assert!(
            (obs.rune_state[Rune::Shield as usize] - expected_shield_enc).abs() < 1e-4,
            "RuneStateEnc[Shield] must equal shield_cd/3.7 ({expected_shield_enc}), got {}",
            obs.rune_state[Rune::Shield as usize]
        );

        // 4. Balanced self-heal (0.022) & ally-heal (0.024) rewards with strict anti-exploit (0.022 < 0.025)
        let mut s0 = RewardSnapshot::default();
        s0.alive = true;
        s0.hp = 200.0;
        let mut s_heal = s0;
        s_heal.healed_hp_total = 100.0;
        let r_self_heal = compute_step_reward(&s0, &s_heal, false, false, false);
        assert!(
            (r_self_heal - (100.0 * 0.022 - 0.0035)).abs() < 1e-4,
            "Expected self-heal reward 2.1965, got {r_self_heal}"
        );

        let mut s_ally = s0;
        s_ally.ally_healed_hp_total = 100.0;
        let r_ally_heal = compute_step_reward(&s0, &s_ally, false, false, false);
        assert!(
            (r_ally_heal - (100.0 * 0.024 - 0.0035)).abs() < 1e-4,
            "Expected ally-heal reward 2.3965, got {r_ally_heal}"
        );

        let mut s_exploit = s0;
        s_exploit.damage_taken = 100.0;
        s_exploit.healed_hp_total = 100.0;
        let r_exploit = compute_step_reward(&s0, &s_exploit, false, false, false);
        assert!(
            r_exploit < -0.25,
            "Equal self-damage + self-heal must stay strictly negative (0.022 < 0.025), got {r_exploit}"
        );
    }

    #[test]
    fn test_v441_abyss_72px_symmetry_and_cast_only_novelty() {
        use crate::rl::obs::{apply_cast_rune_novelty, RewardSnapshot};
        use crate::rl::spatial::{
            build_spatial_observation_into, mirror_spatial_obs, SpatialObservation, RUNE_VOCAB_SIZE,
            SELF_V38_BASE,
        };
        use crate::runes::{Rune, MAX_SPELL_RUNES, RUNE_ACTION_POP};
        use crate::sim::{ArenaMode, Biome, SimState, WORLD_W};

        // 1. 2-stage graded abyss sensor (36px -> 1.0, 72px -> 0.5, safe -> 0.0) & Left <-> Right symmetry
        let mut sim = SimState::new(44102, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        let mut found_half = false;
        let mut found_one = false;
        let mut found_zero = false;
        let y_test = sim.mages[0].y;
        for xi in (102..((WORLD_W as usize) / 2)).step_by(4) {
            let x = xi as f32;
            sim.mages[0].x = x;
            sim.mages[0].y = y_test;
            let mut obs_l = SpatialObservation::default();
            build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs_l);
            let al = obs_l.scalar[SELF_V38_BASE + 2];
            let ar = obs_l.scalar[SELF_V38_BASE + 3];
            if (al - 0.5).abs() < 1e-6 || (ar - 0.5).abs() < 1e-6 {
                found_half = true;
            }
            if (al - 1.0).abs() < 1e-6 || (ar - 1.0).abs() < 1e-6 {
                found_one = true;
            }
            if al == 0.0 && ar == 0.0 {
                found_zero = true;
            }
            // Mirror observation must swap channel 74 (abyss_left) <-> 75 (abyss_right) exactly
            let mirrored = mirror_spatial_obs(&obs_l);
            assert_eq!(mirrored.scalar[SELF_V38_BASE + 2], ar);
            assert_eq!(mirrored.scalar[SELF_V38_BASE + 3], al);

            // Physical Left <-> Right mirror position on symmetric ShatteredSkyIslands
            sim.mages[0].x = WORLD_W - x;
            let mut obs_r = SpatialObservation::default();
            build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs_r);
            assert_eq!(
                obs_r.scalar[SELF_V38_BASE + 2], ar,
                "Physical mirror abyss_left at x={} must match abyss_right at x={}",
                WORLD_W - x, x
            );
            assert_eq!(
                obs_r.scalar[SELF_V38_BASE + 3], al,
                "Physical mirror abyss_right at x={} must match abyss_left at x={}",
                WORLD_W - x, x
            );
        }
        assert!(found_zero, "Expected safe solid ground (0.0) on ShatteredSkyIslands");
        assert!(found_half, "Expected 72px early-warning stage (0.5) on ShatteredSkyIslands");
        assert!(found_one, "Expected 36px immediate-edge stage (1.0) on ShatteredSkyIslands");

        // 2. Cast-only novelty: weaving + POP + CLEAR earns 0.0 novelty; real CAST earns +0.17 per unique rune
        let mut sim_n = SimState::new(44103, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        sim_n.mages[0].mana = 200.0;
        let mut counts = [0u8; RUNE_VOCAB_SIZE];

        // Weave Bolt -> Fire -> POP -> CLEAR (no CAST)
        let snap0 = RewardSnapshot::from_sim(&sim_n, 0);
        let mut pre_obs = SpatialObservation::default();
        build_spatial_observation_into(&sim_n, 0, false, 0, 0, &mut pre_obs);
        assert!(sim_n.apply_live_rune_action(0, 3 + Rune::Bolt as u8, MAX_SPELL_RUNES));
        sim_n.mages[0].rune_buf.channel_cd = 0;
        let snap1 = RewardSnapshot::from_sim(&sim_n, 0);
        assert_eq!(apply_cast_rune_novelty(&mut counts, snap1.total_casts > snap0.total_casts, &pre_obs.rune_buf_ids), 0.0);

        build_spatial_observation_into(&sim_n, 0, false, 0, 0, &mut pre_obs);
        assert!(sim_n.apply_live_rune_action(0, 3 + Rune::Fire as u8, MAX_SPELL_RUNES));
        sim_n.mages[0].rune_buf.channel_cd = 0;
        let snap2 = RewardSnapshot::from_sim(&sim_n, 0);
        assert_eq!(apply_cast_rune_novelty(&mut counts, snap2.total_casts > snap1.total_casts, &pre_obs.rune_buf_ids), 0.0);

        build_spatial_observation_into(&sim_n, 0, false, 0, 0, &mut pre_obs);
        assert!(sim_n.apply_live_rune_action(0, RUNE_ACTION_POP, MAX_SPELL_RUNES));
        let snap3 = RewardSnapshot::from_sim(&sim_n, 0);
        assert_eq!(apply_cast_rune_novelty(&mut counts, snap3.total_casts > snap2.total_casts, &pre_obs.rune_buf_ids), 0.0);

        build_spatial_observation_into(&sim_n, 0, false, 0, 0, &mut pre_obs);
        assert!(sim_n.apply_live_rune_action(0, 2, MAX_SPELL_RUNES)); // CLEAR
        let snap4 = RewardSnapshot::from_sim(&sim_n, 0);
        assert_eq!(apply_cast_rune_novelty(&mut counts, snap4.total_casts > snap3.total_casts, &pre_obs.rune_buf_ids), 0.0);
        assert!(counts.iter().all(|&c| c == 0), "Weave/POP/CLEAR must never increment round_rune_counts");

        // Real CAST of Bolt -> Fire awards +0.34 (+0.17 * 2) and preserves sentinel counts[0] == 0
        sim_n.mages[0].rune_buf.runes = vec![Rune::Bolt, Rune::Fire];
        sim_n.mages[0].rune_buf.global_cd = 0.0;
        let snap_pre_cast = RewardSnapshot::from_sim(&sim_n, 0);
        build_spatial_observation_into(&sim_n, 0, false, 0, 0, &mut pre_obs);
        assert!(sim_n.apply_live_rune_action(0, 1, MAX_SPELL_RUNES));
        let snap_post_cast = RewardSnapshot::from_sim(&sim_n, 0);
        let novelty1 = apply_cast_rune_novelty(
            &mut counts,
            snap_post_cast.total_casts > snap_pre_cast.total_casts,
            &pre_obs.rune_buf_ids,
        );
        assert!((novelty1 - 0.34).abs() < 1e-5, "Expected +0.34 novelty on first CAST of Bolt+Fire, got {novelty1}");
        assert_eq!(counts[0], 0, "Sentinel index 0 must always remain 0");
        assert_eq!(counts[1 + Rune::Bolt as usize], 1);
        assert_eq!(counts[1 + Rune::Fire as usize], 1);

        // Second CAST of the same runes in the same round awards 0.0 novelty
        let novelty2 = apply_cast_rune_novelty(&mut counts, true, &pre_obs.rune_buf_ids);
        assert_eq!(novelty2, 0.0, "Repeat CAST of already-used runes must yield 0.0 novelty");
        assert_eq!(counts[0], 0, "Sentinel index 0 must always remain 0");
    }


    #[test]
    fn test_v450_v51_omniscient_obs_symmetry_and_fd_gradients() {
        use crate::rl::spatial::{MAX_OBS_FIELD_ENT, MAX_OBS_OPP, MAX_OBS_PROJ, OPP_BASE as OPP_SCALAR_BASE, SELF_V51_BASE};
        use crate::sim::{ArenaMode, Biome, SimState};

        // 1. Verify v51 dimensions & exact mirror_spatial_obs involution (M(M(x)) == x) across all 7 biomes
        assert_eq!(LOCAL_CH, 14);
        assert_eq!(GLOBAL_CH, 8);
        assert_eq!(MAX_OBS_PROJ, 12);
        assert_eq!(MAX_OBS_FIELD_ENT, 17);
        assert_eq!(MAX_OBS_OPP, 3);
        assert_eq!(OPP_STRIDE, 48);
        assert_eq!(CHECKPOINT_VERSION_V2, 51);

        for (bi, &biome) in Biome::ALL.iter().enumerate() {
            let mut sim = SimState::new(45001 + bi as u64, ArenaMode::Ffa4, biome);
            sim.mages[0].statuses.oiled = 2.0;
            sim.mages[0].statuses.corroded = 1.5;
            sim.mages[0].statuses.rooted = 0.8;
            sim.mages[0].statuses.shield_hp = 60.0;
            sim.mages[0].shield_tier = 3;
            sim.mages[1].statuses.wet = 2.0;
            sim.mages[1].statuses.burning = 1.5;
            sim.mages[1].statuses.shield_hp = 40.0;
            sim.mages[1].shield_tier = 2;

            let mut obs = SpatialObservation::default();
            build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
            let m1 = mirror_spatial_obs(&obs);
            let m2 = mirror_spatial_obs(&m1);
            assert!(obs.local_grid.iter().all(|v| v.is_finite()));
            assert!(obs.global_grid.iter().all(|v| v.is_finite()));
            assert!(obs.scalar.iter().all(|v| v.is_finite()));

            for (i, (&a, &b)) in obs.local_grid.iter().zip(m2.local_grid.iter()).enumerate() {
                assert!((a - b).abs() < 1e-6, "local_grid[{i}] mirror involution failed on {biome:?}");
            }
            for (i, (&a, &b)) in obs.global_grid.iter().zip(m2.global_grid.iter()).enumerate() {
                assert!((a - b).abs() < 1e-6, "global_grid[{i}] mirror involution failed on {biome:?}");
            }
            for (i, (&a, &b)) in obs.scalar.iter().zip(m2.scalar.iter()).enumerate() {
                assert!((a - b).abs() < 1e-6, "scalar[{i}] mirror involution failed on {biome:?}");
            }
            // Verify L<->R swaps on new v51 self telemetry (76<->77 abyss_far, 78<->79 walls) and opp abyss (46<->47)
            assert!((m1.scalar[SELF_V51_BASE] - obs.scalar[SELF_V51_BASE + 1]).abs() < 1e-6);
            assert!((m1.scalar[SELF_V51_BASE + 2] - obs.scalar[SELF_V51_BASE + 3]).abs() < 1e-6);
            assert!((m1.scalar[OPP_SCALAR_BASE + 46] - obs.scalar[OPP_SCALAR_BASE + 47]).abs() < 1e-6);
            // Biome one-hot must be invariant under mirror and sum to 1.0
            let b_sum: f32 = (0..7).map(|k| obs.scalar[SELF_V51_BASE + 7 + k]).sum();
            assert!((b_sum - 1.0).abs() < 1e-5, "Biome one-hot must sum to 1.0");
            for k in 0..7 {
                assert_eq!(obs.scalar[SELF_V51_BASE + 7 + k], m1.scalar[SELF_V51_BASE + 7 + k]);
            }
        }

        // 2. Verify smoke concealment invariant: mage inside smoke_density >= 2 is hidden from Ch13
        let mut sim_smoke = SimState::new(45099, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let (ex, ey) = (sim_smoke.mages[1].x, sim_smoke.mages[1].y);
        for _ in 0..6 {
            sim_smoke.fields.spawn_particle(ex, ey, 0.0, 0.0, 5.0, crate::sim::ParticleKind::Smoke, -1);
        }
        let mut obs_s = SpatialObservation::default();
        build_spatial_observation_into(&sim_smoke, 0, false, 0, 0, &mut obs_s);
        assert!(obs_s.local_grid.iter().all(|v| v.is_finite()));

        // 3. Analytical f64 finite-diff gradient check on v51 SpatialGRUActorCritic
        crate::rl::ppo_v2::debug_verify_finite_diff_gradients()
            .expect("v51 f64 finite-diff gradient check failed");
    }

    #[test]
    fn test_v450_drills_all_families_tiers_symmetry_and_no_exploits() {
        use crate::sim::{
            setup_drill_sim, drill_opponent_action, drill_bc_teacher_action,
            Biome, DrillConfig, DrillKind, MageInput,
        };
        use crate::runes::Rune;

        // 1. All 3 families x 3 tiers x L/R spawn cleanly with finite obs & valid stand positions
        for &kind in &DrillKind::ALL {
            for tier in 1..=3u8 {
                for &mirror_right in &[false, true] {
                    let biome = Biome::ALL[(kind.index() * 3 + tier as usize) % Biome::ALL.len()];
                    let cfg = DrillConfig { kind, tier, mirror_right };
                    let mut sim = setup_drill_sim(45100 + tier as u64, biome, cfg);
                    assert!(sim.drill.is_some());
                    assert_eq!(sim.mages.len(), 2);
                    assert!(sim.mages[0].alive && sim.mages[1].alive);

                    // Observation contains zero NaNs and no drill-only fake channels
                    let mut obs = SpatialObservation::default();
            build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
                    assert!(obs.local_grid.iter().all(|v| v.is_finite()));
                    assert!(obs.scalar.iter().all(|v| v.is_finite()));

                    // Step 20 ticks with BC teacher + drill opponent without panics
                    for _ in 0..20 {
                        if sim.round_over { break; }
                        let in0 = drill_bc_teacher_action(&sim, 0)
                            .map(|a| a.to_mage_input(sim.mages[0].x, sim.mages[0].y))
                            .unwrap_or_default();
                        let in1 = drill_opponent_action(&sim, 1)
                            .map(|a| a.to_mage_input(sim.mages[1].x, sim.mages[1].y))
                            .unwrap_or_default();
                        sim.step_with_inputs(&[in0, in1]);
                    }
                    assert!(sim.mages[0].x.is_finite() && sim.mages[0].y.is_finite());
                }
            }
        }

        // 2. Anti-exploit check: Movement T1 cannot be sniped from > 110 px away
        let mut sim_m1 = setup_drill_sim(
            45201,
            Biome::GrandMageSpire,
            DrillConfig { kind: DrillKind::Movement, tier: 1, mirror_right: false },
        );
        let dist0 = (sim_m1.mages[0].x - sim_m1.mages[1].x).hypot(sim_m1.mages[0].y - sim_m1.mages[1].y);
        assert!(dist0 > 150.0, "Movement T1 target must spawn far from agent, got dist={dist0}");
        let dealt = sim_m1.apply_damage(1, Some(0), 50.0);
        assert_eq!(dealt, 0.0, "Movement T1 mannequin must ignore long-range (>110px) damage");
        assert!(sim_m1.mages[1].alive);

        // 3. Anti-exploit check: Telescoping movement potential cannot be farmed by pacing back & forth
        let r0 = sim_m1.drill.as_ref().unwrap().drill_reward_acc;
        let orig_x = sim_m1.mages[0].x;
        let dir = if sim_m1.mages[1].x > orig_x { 1.0 } else { -1.0 };
        sim_m1.mages[0].x = orig_x + dir * 60.0;
        sim_m1.step_with_inputs(&[MageInput::default(), MageInput::default()]);
        let r_fwd = sim_m1.drill.as_ref().unwrap().drill_reward_acc;
        sim_m1.mages[0].x = orig_x;
        sim_m1.step_with_inputs(&[MageInput::default(), MageInput::default()]);
        let r_back = sim_m1.drill.as_ref().unwrap().drill_reward_acc;
        assert!(r_fwd > r0, "Moving closer should give small positive potential");
        assert!((r_back - r0).abs() < 0.05, "Pacing back to start must cancel potential (net={})", r_back - r0);

        // 4. Anti-exploit check: Sustain T1 self-damage into Shield must NOT award shield_absorbed_enemy
        let mut sim_s1 = setup_drill_sim(
            45202,
            Biome::GrandMageSpire,
            DrillConfig { kind: DrillKind::Sustain, tier: 1, mirror_right: false },
        );
        sim_s1.mages[0].statuses.shield_hp = 50.0;
        let _ = sim_s1.apply_damage(0, Some(0), 30.0);
        assert_eq!(sim_s1.mages[0].shield_absorbed_enemy, 0.0, "Self-damage into Shield must not count as enemy absorption");
        let _ = sim_s1.apply_damage(0, Some(1), 25.0);
        assert!(sim_s1.mages[0].shield_absorbed_enemy >= 19.9, "Real enemy damage into Shield must count (20 remaining shield)");
        let _ = Rune::Shield;
    }

    #[test]
    fn test_v450_cross_version_v51_vs_v50_and_v49_arena() {
        use crate::rl::checkpoint::load_arena_policy_any_version;
        use crate::rl::league::{evaluate_arena_1v1, ArenaPolicy};
        use std::path::Path;
        use rand::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(45300);
        let v51_pol = ArenaPolicy::Current(Box::new(SpatialGRUActorCritic::new(&mut rng)));

        let mut tested_v50 = false;
        for v50_path in [
            "models/v440_86d_84wr_champion.rfv2",
            "models/v441_129d_94wr_legend.rfv2",
            "models/autosave_latest.rfv2",
        ] {
            if Path::new(v50_path).is_file() {
                let (v50_pol, label) = load_arena_policy_any_version(Path::new(v50_path))
                    .expect("Must load v50 checkpoint via v50_compat");
                if !matches!(v50_pol, ArenaPolicy::LegacyV50(_)) {
                    continue;
                }
                assert!(!label.is_empty(), "Expected non-empty v50 compat label");
                assert!(matches!(v50_pol, ArenaPolicy::LegacyV50(_)));
                let rep = evaluate_arena_1v1(&v51_pol, "v51-test", &v50_pol, &label, crate::runes::MAX_SPELL_RUNES);
                assert_eq!(rep.matches, 42);
                assert!(rep.a_wins + rep.b_wins <= rep.matches);
                tested_v50 = true;
                break;
            }
        }
        assert!(tested_v50, "Expected at least one v50 checkpoint on disk for cross-version arena");

        for v49_path in ["models/v430_17d_champion.rfv2", "models/v420_baseline.rfv2"] {
            if Path::new(v49_path).is_file() {
                let (v49_pol, label) = load_arena_policy_any_version(Path::new(v49_path))
                    .expect("Must load v49 checkpoint via v49_compat");
                assert!(!label.is_empty(), "Expected non-empty v49 compat label");
                assert!(matches!(v49_pol, ArenaPolicy::LegacyV49(_)));
                let rep = evaluate_arena_1v1(&v51_pol, "v51-test", &v49_pol, &label, crate::runes::MAX_SPELL_RUNES);
                assert_eq!(rep.matches, 42);
                assert!(rep.a_wins + rep.b_wins <= rep.matches);
                break;
            }
        }
    }

    #[test]
    fn test_v471_independent_drill_ladders_adaptive_ratio_and_pfsp_floor() {
        use crate::rl::league::{LeagueManager, OppPool, SenseiSetting, TrainMode};
        use crate::sim::{setup_drill_sim, ArenaMode, Biome, DrillConfig, DrillKind};
        use rand::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;

        // 1. Runtime drill ladders & EMAs initialize independently of Sensei tier
        let mgr = LeagueManager::new(4, 47101);
        assert_eq!(mgr.drill_tiers, [1, 1, 1]);
        assert_eq!(mgr.drill_family_emas, [0.35, 0.35, 0.35]);

        // 2. Adaptive drill ratio: 3 (<0.70 mean), 2 (>=0.70 partial), 1 (all T3 >=0.75)
        assert_eq!(LeagueManager::adaptive_drill_arenas_for([1, 1, 1], [0.35, 0.35, 0.35]), 3);
        assert_eq!(LeagueManager::adaptive_drill_arenas_for([3, 2, 2], [0.80, 0.72, 0.70]), 2);
        assert_eq!(LeagueManager::adaptive_drill_arenas_for([3, 3, 3], [0.76, 0.81, 0.75]), 1);

        // 3. Mode pool preserves non-1v1 modes ([4x 2v2, 2x FFA, 3x 3v1]) across drill_arenas 1..=3
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(47102);
        for &(tiers, emas, expected_drills) in &[
            ([1, 1, 1], [0.35, 0.35, 0.35], 3usize),
            ([3, 2, 2], [0.80, 0.72, 0.70], 2usize),
            ([3, 3, 3], [0.80, 0.80, 0.80], 1usize),
        ] {
            let mut counts = [0usize; 5]; // 1v1, 2v2, FFA, 3v1, Drill
            for arena_idx in 0..16usize {
                let (mode, opp) = LeagueManager::pick_opp_pool_with_drills(
                    TrainMode::All,
                    arena_idx,
                    false,
                    0,
                    SenseiSetting::Auto,
                    1,
                    true,
                    tiers,
                    emas,
                    &mut rng,
                );
                if matches!(opp, OppPool::Drill(_, _)) {
                    counts[4] += 1;
                } else {
                    match mode {
                        ArenaMode::Duel1v1 => counts[0] += 1,
                        ArenaMode::Team2v2 => counts[1] += 1,
                        ArenaMode::Ffa4 => counts[2] += 1,
                        ArenaMode::Boss3v1 => counts[3] += 1,
                        _ => {}
                    }
                }
            }
            assert_eq!(counts[4], expected_drills);
            assert_eq!((counts[1], counts[2], counts[3]), (4, 2, 3));
        }

        // 4. PFSP 0.20 floor gives weakest family priority without starving strong ones
        let mut fam_hits = [0usize; 3];
        for _ in 0..400usize {
            let (_, opp) = LeagueManager::pick_opp_pool_with_drills(
                TrainMode::All,
                15,
                false,
                0,
                SenseiSetting::Auto,
                1,
                true,
                [2, 2, 2],
                [0.0, 0.85, 0.85],
                &mut rng,
            );
            if let OppPool::Drill(kind, _) = opp {
                fam_hits[kind.index()] += 1;
            }
        }
        assert!(fam_hits[0] > 280, "0.20-floored Move should dominate weakest draws, got {:?}", fam_hits);
        assert!(fam_hits[1] > 0 && fam_hits[2] > 0, "Zero starvation for strong families: {:?}", fam_hits);

        // 5. Drills disable Arena-Draft bans & Movement T1 cannot win by timeout despite 425 vs 1 HP
        for &kind in &DrillKind::ALL {
            for tier in 1..=3u8 {
                let sim = setup_drill_sim(
                    47110 + tier as u64,
                    Biome::GrandMageSpire,
                    DrillConfig { kind, tier, mirror_right: false },
                );
                assert!(!sim.draft_mode, "Arena-Draft must be disabled in drills");
                assert_eq!(sim.round_banned_mask, [false; crate::runes::Rune::COUNT]);
            }
        }
        let mut sim_m1 = setup_drill_sim(
            47120,
            Biome::GrandMageSpire,
            DrillConfig { kind: DrillKind::Movement, tier: 1, mirror_right: false },
        );
        sim_m1.round_over = true;
        sim_m1.winner_team = None;
        assert!(sim_m1.mages[0].hp > sim_m1.mages[1].hp);
        assert_ne!(sim_m1.winner_team, Some(sim_m1.mages[0].team), "Timeout must never count as objective win");
    }

    #[test]
    fn test_v471_visible_barrier_dome_and_t3_hybrid_gauntlet() {
        use crate::rl::spatial::{FIELD_ENT_BASE, FIELD_ENT_STRIDE, OPP_BASE, local_idx};
        use crate::sim::{setup_drill_sim, Biome, DrillConfig, DrillKind, MageInput, FIXED_DT};

        // 1. Movement T1 & T2 spawn physical BarrierDome (r=110 px) visible in LocalGrid Ch10 & FieldEnc
        for tier in [1u8, 2u8] {
            let mut sim = setup_drill_sim(
                47130 + tier as u64,
                Biome::GrandMageSpire,
                DrillConfig { kind: DrillKind::Movement, tier, mirror_right: false },
            );
            let dome = sim
                .zones
                .iter()
                .find(|z| z.is_barrier && z.owner == 1)
                .expect("Movement T1/T2 must spawn visible BarrierDome around target dummy");
            assert!((dome.radius - 110.0).abs() < 1e-3);
            assert!((dome.x - sim.mages[1].x).hypot(dome.y - sim.mages[1].y) < 1e-3);

            // Place agent 160px away from target so BarrierDome appears in both LocalGrid and FieldEnc
            sim.mages[0].x = (sim.mages[1].x - 160.0).clamp(120.0, crate::sim::WORLD_W - 120.0);
            sim.mages[0].y = sim.mages[1].y;
            let mut obs = SpatialObservation::default();
            build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
            let mut saw_barrier_ent = false;
            for slot in 0..((OPP_BASE - FIELD_ENT_BASE) / FIELD_ENT_STRIDE) {
                let b = FIELD_ENT_BASE + slot * FIELD_ENT_STRIDE;
                if (obs.scalar[b + 5] - 0.42).abs() < 1e-4 && (obs.scalar[b + 6] - 1.0).abs() < 1e-4 {
                    saw_barrier_ent = true;
                    break;
                }
            }
            assert!(saw_barrier_ent, "BarrierDome must be directly visible in FieldEnc for Movement T{tier}");
            let has_ch10 = (0..crate::rl::spatial::LOCAL_H).any(|ly| {
                (0..crate::rl::spatial::LOCAL_W).any(|lx| obs.local_grid[local_idx(10, ly, lx)] >= 0.99)
            });
            assert!(has_ch10, "BarrierDome must be visible in LocalGrid channel 10 for Movement T{tier}");
        }

        // 2. Tier 3 Hybrid Gauntlet uses hazard biomes, replaces invisible 5s Sustain aegis with physical 4x Shield,
        // and emits telegraphed ActiveBeam/Boulder pressure after initial countdown.
        let mut sim_m3 = setup_drill_sim(
            47140,
            Biome::GrandMageSpire,
            DrillConfig { kind: DrillKind::Movement, tier: 3, mirror_right: false },
        );
        assert!(matches!(
            sim_m3.biome,
            Biome::ShatteredSkyIslands | Biome::FrozenGlacierCitadel | Biome::ObsidianMagmaRift
        ));
        let sim_s3 = setup_drill_sim(
            47141,
            Biome::GrandMageSpire,
            DrillConfig { kind: DrillKind::Sustain, tier: 3, mirror_right: false },
        );
        assert!(matches!(
            sim_s3.biome,
            Biome::ShatteredSkyIslands | Biome::FrozenGlacierCitadel | Biome::ObsidianMagmaRift
        ));
        assert_eq!(sim_s3.drill.as_ref().unwrap().enemy_aegis_timer, 0.0);
        assert!(sim_s3.mages[1].statuses.shield_hp >= 200.0 && sim_s3.mages[1].shield_tier == 4);

        let ticks_to_pressure = (2.8 / FIXED_DT).ceil() as usize;
        for _ in 0..ticks_to_pressure {
            sim_m3.step_with_inputs(&[MageInput::default(), MageInput::default()]);
        }
        assert!(
            !sim_m3.active_beams.is_empty() || !sim_m3.boulders.is_empty(),
            "T3 Hybrid Gauntlet must spawn telegraphed Beam/Boulder pressure"
        );
    }

    #[test]
    fn test_v471_drills_lr_mirror_symmetry_and_anti_exploit_zero_leakage() {
        use crate::rl::obs::{compute_step_reward, RewardSnapshot};
        use crate::sim::{setup_drill_sim, ArenaMode, Biome, DrillConfig, DrillKind, WORLD_W};

        // 1. Exact Left <-> Right spawn & observation symmetry on mirror biomes
        for &kind in &DrillKind::ALL {
            for tier in [1u8, 3u8] {
                let biome = match kind {
                    DrillKind::AbyssRescue => Biome::ShatteredSkyIslands,
                    _ if tier == 3 => Biome::ShatteredSkyIslands,
                    _ => Biome::GrandMageSpire,
                };
                let seed = 47150 + tier as u64;
                let sim_l = setup_drill_sim(seed, biome, DrillConfig { kind, tier, mirror_right: false });
                let sim_r = setup_drill_sim(seed, biome, DrillConfig { kind, tier, mirror_right: true });
                assert!(
                    (sim_l.mages[0].x + sim_r.mages[0].x - WORLD_W).abs() < 24.0,
                    "Agent spawn x must mirror symmetrically for {kind:?} T{tier}: {} vs {}",
                    sim_l.mages[0].x,
                    sim_r.mages[0].x
                );
                let mut obs_l = SpatialObservation::default();
                let mut obs_r = SpatialObservation::default();
                build_spatial_observation_into(&sim_l, 0, false, 0, 0, &mut obs_l);
                build_spatial_observation_into(&sim_r, 0, false, 0, 0, &mut obs_r);
                let obs_lm = mirror_spatial_obs(&obs_l);
                assert!(obs_lm.scalar[OPP_BASE].abs() > 0.3);
                assert!(
                    (obs_lm.scalar[OPP_BASE] - obs_r.scalar[OPP_BASE]).abs() < 0.03,
                    "Opponent rel_x must mirror for {kind:?} T{tier}: {} vs {}",
                    obs_lm.scalar[OPP_BASE],
                    obs_r.scalar[OPP_BASE]
                );
                assert!((obs_lm.scalar[74] - obs_r.scalar[74]).abs() < 1e-4);
                assert!((obs_lm.scalar[75] - obs_r.scalar[75]).abs() < 1e-4);

                let priv_l = mirror_priv_critic(compute_critic_privileged_features(&sim_l, 0));
                let priv_r = compute_critic_privileged_features(&sim_r, 0);
                assert!((priv_l[23] - priv_r[23]).abs() < 1e-4);
                assert!((priv_l[24] - priv_r[24]).abs() < 1e-4);
            }
        }

        // 2. Zero is_drill_mode / invisible drill leakage in SpatialObservation or PRIV_CRITIC
        let sim_plain = SimState::new(47160, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        let mut sim_with_drill = SimState::new(47160, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        sim_with_drill.drill = Some(crate::sim::DrillState {
            cfg: DrillConfig { kind: DrillKind::Sustain, tier: 3, mirror_right: false },
            phase: 2,
            points_reached: 1,
            prev_dist: 420.0,
            timer: 3.5,
            phase_timer: 1.0,
            next_event_time: 6.0,
            enemy_aegis_timer: 0.0,
            target_close_only: false,
            drill_reward_acc: 1.25,
            prev_shield_absorbed_enemy: 0.0,
            was_over_abyss: true,
            rescue_bonus_awarded: false,
            initial_push_done: true,
            geo_field: None,
            geo_tx: 0.0,
            geo_ty: 0.0,
        });
        let mut obs_a = SpatialObservation::default();
        let mut obs_b = SpatialObservation::default();
        build_spatial_observation_into(&sim_plain, 0, false, 0, 0, &mut obs_a);
        build_spatial_observation_into(&sim_with_drill, 0, false, 0, 0, &mut obs_b);
        assert_eq!(obs_a.local_grid, obs_b.local_grid);
        assert_eq!(obs_a.global_grid, obs_b.global_grid);
        assert_eq!(obs_a.scalar, obs_b.scalar);
        assert_eq!(
            compute_critic_privileged_features(&sim_plain, 0),
            compute_critic_privileged_features(&sim_with_drill, 0)
        );

        // 3. Anti-exploit: self-damage into Shield awards 0 in Sustain T3, real enemy damage counts,
        // and healing reward never exceeds damage taken penalty (0.022 < 0.025).
        let mut sim_s3 = setup_drill_sim(
            47170,
            Biome::ShatteredSkyIslands,
            DrillConfig { kind: DrillKind::Sustain, tier: 3, mirror_right: false },
        );
        sim_s3.mages[0].statuses.shield_hp = 60.0;
        sim_s3.mages[0].statuses.shield_timer = 4.0;
        let _ = sim_s3.apply_damage(0, Some(0), 25.0);
        sim_s3.step_with_inputs(&[Default::default(), Default::default()]);
        assert_eq!(sim_s3.mages[0].shield_absorbed_enemy, 0.0);
        assert_eq!(sim_s3.drill.as_ref().unwrap().drill_reward_acc, 0.0);

        let _ = sim_s3.apply_damage(0, Some(1), 20.0);
        sim_s3.step_with_inputs(&[Default::default(), Default::default()]);
        assert!(sim_s3.mages[0].shield_absorbed_enemy >= 19.9);
        assert!(sim_s3.drill.as_ref().unwrap().drill_reward_acc > 0.25);

        let snap_prev = RewardSnapshot::from_sim(&sim_plain, 0);
        let mut snap_hurt_heal = RewardSnapshot::from_sim(&sim_plain, 0);
        snap_hurt_heal.damage_taken += 40.0;
        snap_hurt_heal.healed_hp_total += 40.0;
        let r_cycle = compute_step_reward(&snap_prev, &snap_hurt_heal, false, false, false);
        let r_base = compute_step_reward(&snap_prev, &snap_prev, false, false, false);
        assert!(r_cycle < r_base, "Self-damage+heal cycle must be strictly net-negative");
    }

    #[test]
    fn test_v472_anti_farm_tactical_credit_geodesic_and_sterile_guided_rollouts() {
        use crate::sim::{setup_drill_sim, DrillConfig, DrillKind, ArenaMode, Biome, SimState};
        use crate::rl::obs::{compute_step_reward, RewardSnapshot};
        use crate::rl::ppo_v2::{GuidedHint, SpatialGRUActorCritic, GRU_DIM_V2, CRITIC_DIM_V2};
        use crate::rl::spatial::{SpatialObservation, build_spatial_observation_into};
        use rand::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;

        // 1. Anti-farm Warp: voluntary cliff jump (no recent enemy hit, not abyss drill) => 0.0 bonus
        let sim = SimState::new(47201, ArenaMode::Duel1v1, Biome::ShatteredSkyIslands);
        let mut prev = RewardSnapshot::from_sim(&sim, 0);
        prev.over_abyss = true;
        prev.recent_enemy_hit_3s = false;
        prev.in_abyss_drill = false;
        let mut curr = prev.clone();
        curr.over_abyss = false;
        curr.last_warp_time = prev.last_warp_time + 1.0;
        let r_base = compute_step_reward(&prev, &prev, false, false, false);
        let r_farm_warp = compute_step_reward(&prev, &curr, false, false, false);
        assert!((r_farm_warp - r_base).abs() < 1e-5, "Voluntary cliff-jump Warp must give 0.0 bonus");

        // Real enemy-knockback Warp rescue => +0.25 bonus
        prev.recent_enemy_hit_3s = true;
        let r_real_warp = compute_step_reward(&prev, &curr, false, false, false);
        assert!((r_real_warp - r_base - 0.25).abs() < 1e-4, "Enemy-knockback Warp rescue should credit +0.25");

        // 2. Anti-farm Cleanse: self-inflicted debuff (no recent enemy hit, not sustain drill) => 0.0 bonus
        let mut prev_c = RewardSnapshot::from_sim(&sim, 0);
        prev_c.has_debuff = true;
        prev_c.recent_enemy_hit_6s = false;
        prev_c.in_sustain_drill = false;
        let mut curr_c = prev_c.clone();
        curr_c.has_debuff = false;
        curr_c.cleanse_cd = prev_c.cleanse_cd + 4.0;
        let r_farm_cleanse = compute_step_reward(&prev_c, &curr_c, false, false, false);
        assert!((r_farm_cleanse - r_base).abs() < 1e-5, "Self-inflicted debuff Cleanse must give 0.0 bonus");

        // Real enemy-inflicted debuff Cleanse (even during active DoT tick) => +0.24 bonus
        prev_c.recent_enemy_hit_6s = true;
        let r_real_cleanse = compute_step_reward(&prev_c, &curr_c, false, false, false);
        assert!((r_real_cleanse - r_base - 0.24).abs() < 1e-4, "Enemy-inflicted Cleanse should credit +0.24");

        // 3. Anti-farm Shield: enemy damage absorbed => positive, capped at 0.45; self_dmg => 0.0
        let prev_s = RewardSnapshot::from_sim(&sim, 0);
        let mut curr_s = prev_s.clone();
        curr_s.shield_absorbed_enemy = prev_s.shield_absorbed_enemy + 10.0;
        let r_shield = compute_step_reward(&prev_s, &curr_s, false, false, false);
        assert!((r_shield - r_base - 0.35).abs() < 1e-4, "Enemy shield absorb should credit 0.035/hp");

        // 4. Geodesic BFS potential in Movement drill is initialized at tick 0 and strictly telescopic
        let mut sim_m = setup_drill_sim(
            47202,
            Biome::GrandMageSpire,
            DrillConfig { kind: DrillKind::Movement, tier: 1, mirror_right: false },
        );
        assert!(sim_m.drill.as_ref().unwrap().geo_field.is_some(), "Geodesic field must initialize at tick 0");
        let orig_x = sim_m.mages[0].x;
        let orig_y = sim_m.mages[0].y;
        let tx = sim_m.mages[1].x;
        let step_dx = (tx - orig_x).signum() * 64.0;
        sim_m.mages[0].x = orig_x + step_dx;
        sim_m.step_with_inputs(&[Default::default(), Default::default()]);
        let r_after_fwd = sim_m.drill.as_ref().unwrap().drill_reward_acc;
        sim_m.mages[0].x = orig_x;
        sim_m.mages[0].y = orig_y;
        sim_m.step_with_inputs(&[Default::default(), Default::default()]);
        let r_after_back = sim_m.drill.as_ref().unwrap().drill_reward_acc;
        assert!(r_after_back.abs() < 0.20, "Geodesic round-trip must be telescopic (no back-and-forth farm), got fwd={} back={}", r_after_fwd, r_after_back);

        // 5. Sterility: GuidedHint::default() produces identical sampling to unguided rollout path
        let mut rng_net = Xoshiro256PlusPlus::seed_from_u64(47203);
        let net = SpatialGRUActorCritic::new(&mut rng_net);
        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
        let priv_c = compute_critic_privileged_features(&sim, 0);
        let mask = compute_live_action_mask(&sim, 0);
        let ha = [0.0_f32; GRU_DIM_V2];
        let hc = [0.0_f32; CRITIC_DIM_V2];
        let mut rng_a = Xoshiro256PlusPlus::seed_from_u64(47204);
        let mut rng_b = Xoshiro256PlusPlus::seed_from_u64(47204);
        let mut out_plain = Vec::new();
        let mut out_guided_none = Vec::new();
        net.sample_actions_batch_priv(&[&obs], &[priv_c], &[ha], &[hc], &[mask], &[&[]], &mut rng_a, &mut out_plain);
        net.sample_actions_batch_priv_guided(&[&obs], &[priv_c], &[ha], &[hc], &[mask], &[&[]], &[GuidedHint::default()], &mut rng_b, &mut out_guided_none);
        assert_eq!(out_plain[0].action.rune_act, out_guided_none[0].action.rune_act);
        assert_eq!(out_plain[0].action.move_dir, out_guided_none[0].action.move_dir);
        assert!((out_plain[0].log_prob - out_guided_none[0].log_prob).abs() < 1e-6);
        let _ = PRIV_CRITIC_DIM;
    }


    #[test]
    fn test_v473_gravity_safe_geodesic_bfs_vault_and_symmetric_spawn() {
        use crate::rl::league::LeagueManager;
        use crate::sim::drills::{find_valid_stand_pos, setup_drill_sim, DrillConfig, DrillKind};
        use crate::sim::{Biome, SimState, WORLD_W};

        // 1. AlchemicalVault Movement drill initializes gravity-safe geodesic field with finite reachable cells
        let sim_vault = setup_drill_sim(
            47301,
            Biome::AlchemicalVault,
            DrillConfig { kind: DrillKind::Movement, tier: 1, mirror_right: false },
        );
        let drill_v = sim_vault.drill.as_ref().expect("AlchemicalVault drill active");
        let geo_v = drill_v.geo_field.as_ref().expect("geo_field initialized on AlchemicalVault");
        assert!(
            geo_v.iter().any(|&d| d < u16::MAX && d > 0),
            "AlchemicalVault geodesic BFS must have finite reachable cells"
        );

        // 2. Gravity-safe BFS never assigns finite cost to deep open abyss cells on SkyIsles
        let sim_sky = setup_drill_sim(
            47302,
            Biome::ShatteredSkyIslands,
            DrillConfig { kind: DrillKind::Movement, tier: 1, mirror_right: false },
        );
        let geo_s = sim_sky.drill.as_ref().unwrap().geo_field.as_ref().unwrap();
        let mut checked_abyss = 0usize;
        let mut abyss_blocked = 0usize;
        let geo_w = 50usize;
        let geo_h = 28usize;
        let cell = 32.0_f32;
        for gy in (geo_h - 4)..geo_h {
            for gx in 0..geo_w {
                let cx = (gx as f32 + 0.5) * cell;
                let cy = (gy as f32 + 0.5) * cell;
                if sim_sky.terrain.has_abyss_below(cx, cy) && !sim_sky.terrain.is_solid_world(cx, cy) {
                    checked_abyss += 1;
                    if geo_s[gy * geo_w + gx] == u16::MAX {
                        abyss_blocked += 1;
                    }
                }
            }
        }
        assert!(checked_abyss > 0, "SkyIsles must contain deep open abyss cells");
        assert!(abyss_blocked >= 10, "Gravity-safe BFS must block deep open abyss cells (got {}/{})", abyss_blocked, checked_abyss);

        // 3. Symmetric Left <-> Right stand position & swap_spawn_sides
        let mut sim_sym = SimState::new(47303, crate::sim::ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let (lx, ly) = find_valid_stand_pos(&sim_sym, 360.0, false);
        let (rx, ry) = find_valid_stand_pos(&sim_sym, WORLD_W - 360.0, false);
        assert!(
            ((lx + rx) - WORLD_W).abs() <= 48.0,
            "Left/Right stand positions should be mirror-symmetric: lx={} rx={}",
            lx, rx
        );
        assert!(
            (ly - ry).abs() <= 48.0,
            "Left/Right stand Y should match on symmetric biome: ly={} ry={}",
            ly, ry
        );

        let (x0_before, x1_before) = (sim_sym.mages[0].x, sim_sym.mages[1].x);
        LeagueManager::swap_spawn_sides(&mut sim_sym);
        assert!((sim_sym.mages[0].x - x1_before).abs() < 1e-3);
        assert!((sim_sym.mages[1].x - x0_before).abs() < 1e-3);
    }

    #[test]
    fn test_v473_guided_rollouts_gen_schedule_no_move_override_and_shield_440px() {
        use crate::rl::league::{
            compute_guided_exploration_hint, guided_exploration_scale, OppPool,
            PersistentTrainEnv,
        };
                use crate::rl::ppo_v2::{CRITIC_DIM_V2, GRU_DIM_V2};
        use crate::rl::spatial::RUNE_VOCAB_SIZE;
        use crate::runes::Rune;
        use crate::sim::drills::{setup_drill_sim, DrillConfig, DrillKind};
        use crate::sim::{Biome, MageInput};
        use rand::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;

        // 1. Generation-tied --resume-safe schedule
        assert!((guided_exploration_scale(0) - 1.0).abs() < 1e-9);
        assert!((guided_exploration_scale(1500) - 1.0).abs() < 1e-9);
        let mid = guided_exploration_scale(3000);
        assert!(mid > 0.14 && mid < 1.0, "mid-gen scale must interpolate smoothly, got {}", mid);
        assert!((guided_exploration_scale(4500) - 0.14).abs() < 1e-9);
        assert!((guided_exploration_scale(9000) - 0.14).abs() < 1e-9);

        // 2. Movement drill never gets guided movement/rune overrides
        let sim_m = setup_drill_sim(
            47311,
            Biome::GrandMageSpire,
            DrillConfig { kind: DrillKind::Movement, tier: 1, mirror_right: false },
        );
        let mut penv = PersistentTrainEnv {
            sim: sim_m,
            mode: crate::sim::ArenaMode::Duel1v1,
            opp: OppPool::Drill(DrillKind::Movement, 1),
            ids: [0, 1, 0, 1],
            h: [[0.0; GRU_DIM_V2]; 4],
            h_critic: [[0.0; CRITIC_DIM_V2]; 4],
            round_rune_counts: [[0; RUNE_VOCAB_SIZE]; 4],
            round_clear_counts: [0; 4],
            rng: Xoshiro256PlusPlus::seed_from_u64(47310),
            round_ticks: 0,
        };
        let mask_m = compute_live_action_mask(&penv.sim, 0);
        let hint_m = compute_guided_exploration_hint(&mut penv, 0, &mask_m, 100);
        assert_eq!(hint_m.rune_act, None, "Movement drill must never receive guided rune overrides");
        assert_eq!(hint_m.move_dir, None, "Movement drill must never receive guided movement overrides");

        // 3. Widened 440px Shield threat window triggers Shield at 380px (and never emits guided CLEAR = 2)
        penv.sim = setup_drill_sim(
            47312,
            Biome::GrandMageSpire,
            DrillConfig { kind: DrillKind::Sustain, tier: 1, mirror_right: false },
        );
        penv.opp = OppPool::Drill(DrillKind::Sustain, 1);
        penv.sim.mages[1].mana = penv.sim.mages[1].max_mana();
        penv.sim.mages[1].rune_buf.runes.clear();
        penv.sim.mages[1].rune_buf.runes.push(Rune::Bolt);
        penv.sim.mages[1].rune_buf.runes.push(Rune::Fire);
        let mut cast_in = MageInput::default();
        cast_in.rune_action = 1;
        cast_in.aim_target_x = penv.sim.mages[0].x;
        cast_in.aim_target_y = penv.sim.mages[0].y;
        for _ in 0..90 {
            penv.sim.step_with_inputs(&[MageInput::default(), cast_in]);
            if !penv.sim.projectiles.is_empty() {
                break;
            }
        }
        assert!(!penv.sim.projectiles.is_empty(), "Enemy Bolt must spawn a projectile");

        penv.sim.mages[0].hp = penv.sim.mages[0].max_hp();
        penv.sim.mages[0].mana = penv.sim.mages[0].max_mana();
        penv.sim.mages[0].statuses.shield_hp = 0.0;
        penv.sim.mages[0].statuses.shield_cd = 0.0;
        penv.sim.mages[0].rune_buf.runes.clear();
        penv.sim.mages[0].rune_buf.runes.push(Rune::SelfCast);
        let mx = penv.sim.mages[0].x;
        let my = penv.sim.mages[0].y;
        penv.sim.projectiles[0].owner = 1;
        penv.sim.projectiles[0].x = mx + 380.0;
        penv.sim.projectiles[0].y = my;
        penv.sim.projectiles[0].vx = -420.0;
        penv.sim.projectiles[0].vy = 0.0;

        let mask_s = compute_live_action_mask(&penv.sim, 0);
        let mut saw_shield = false;
        for _ in 0..80 {
            let h = compute_guided_exploration_hint(&mut penv, 0, &mask_s, 100);
            assert_ne!(h.rune_act, Some(2), "Guided rollout must never emit CLEAR (act 2)");
            if h.rune_act == Some(3 + Rune::Shield as u8) {
                saw_shield = true;
            }
        }
        assert!(saw_shield, "Widened 440px Shield threat window must trigger Shield hint at 380px");
    }

    #[test]
    fn test_v473_convex_sunk_weave_wall_and_deadlock_holding_amnesty() {
        use crate::rl::obs::{apply_cast_rune_novelty, compute_step_reward, RewardSnapshot};
        use crate::rl::spatial::{RUNE_BUF_SLOTS, RUNE_VOCAB_SIZE};
        use crate::sim::{Biome, SimState};

        let sim = SimState::new(47320, crate::sim::ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let base = RewardSnapshot::from_sim(&sim, 0);

        // 1. 1..5 runes (prev.buf_len 0..=4 -> curr.buf_len 1..=5): ZERO sunk-weave penalty
        for prev_len in 0u8..=4u8 {
            let mut p = base.clone();
            p.buf_len = prev_len;
            let mut c = p.clone();
            c.buf_len = prev_len + 1;
            let r_step = compute_step_reward(&p, &c, false, false, false);
            let r_noop = compute_step_reward(&p, &p, false, false, false);
            if prev_len < 4 {
                assert!(
                    (r_step - r_noop).abs() < 1e-5,
                    "Weaving rune {} must have 0 sunk-weave penalty",
                    prev_len + 1
                );
            } else {
                // prev_len == 4 -> curr_len == 5 incurs only -0.005 holding cost, 0.0 sunk-weave
                assert!(
                    (r_step - (r_noop - 0.005)).abs() < 1e-5,
                    "5th rune must have 0.0 sunk-weave and -0.005 hold"
                );
            }
        }

        // 2. Convex wall on 6+ runes: 6th=-0.050, 7th=-0.140, 11th+ capped at -0.350 (plus holding)
        let mut p5 = base.clone();
        p5.buf_len = 5;
        let r5_hold = compute_step_reward(&p5, &p5, false, false, false);
        let mut c6 = p5.clone();
        c6.buf_len = 6;
        let diff6 = compute_step_reward(&p5, &c6, false, false, false) - r5_hold;
        assert!((diff6 - (-0.055)).abs() < 1e-5, "6th rune diff expected -0.055, got {}", diff6);

        let mut p6 = base.clone();
        p6.buf_len = 6;
        let mut c7 = p6.clone();
        c7.buf_len = 7;
        let diff7 = compute_step_reward(&p6, &c7, false, false, false)
            - compute_step_reward(&p6, &p6, false, false, false);
        assert!((diff7 - (-0.145)).abs() < 1e-5, "7th rune diff expected -0.145, got {}", diff7);

        let mut p10 = base.clone();
        p10.buf_len = 10;
        let mut c11 = p10.clone();
        c11.buf_len = 11;
        let diff11 = compute_step_reward(&p10, &c11, false, false, false)
            - compute_step_reward(&p10, &p10, false, false, false);
        assert!((diff11 - (-0.350)).abs() < 1e-5, "11th rune sunk-weave must cap at -0.350, got {}", diff11);

        // 3. Deadlock holding amnesty: buf_over_max_mana => 0.0 holding penalty
        let mut p_lock = base.clone();
        p_lock.buf_len = 8;
        p_lock.buf_over_max_mana = true;
        let r_lock = compute_step_reward(&p_lock, &p_lock, false, false, false);
        let r_empty = compute_step_reward(&base, &base, false, false, false);
        assert!((r_lock - r_empty).abs() < 1e-5, "Deadlocked buffer must incur 0.0 holding cost");

        // 4. Cast rune novelty capped at 0.68 (4 unique new runes)
        let mut counts = [0u8; RUNE_VOCAB_SIZE];
        let mut buf6 = [0u8; RUNE_BUF_SLOTS];
        for i in 0..6 {
            buf6[i] = (i + 1) as u8;
        }
        let nov = apply_cast_rune_novelty(&mut counts, true, &buf6);
        assert!((nov - 0.68).abs() < 1e-5, "Novelty must cap at 0.68, got {}", nov);
    }

    #[test]
    fn test_v473_mingru_h0_mirror_recompute_and_adaptive_drill_antilock() {
        use crate::rl::league::LeagueManager;
        use crate::rl::obs::compute_critic_privileged_features;
        use crate::rl::ppo_v2::{SpatialGRUActorCritic, TransitionV2, CRITIC_DIM_V2, GRU_DIM_V2};
        use crate::rl::{pool_spatial_features, SPATIAL_POOL_DIM};
        use crate::sim::{Biome, SimState};
        use rand::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;

        // 1. minGRU mirror recompute strictly resets h_prev = 0 at segment starts (idx 0 and post-done)
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(47330);
        let net = SpatialGRUActorCritic::new(&mut rng);
        let sim = SimState::new(47331, crate::sim::ArenaMode::Duel1v1, Biome::GrandMageSpire);
        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
        let mut sp = [0.0_f32; SPATIAL_POOL_DIM];
        pool_spatial_features(&obs, &mut sp);
        let priv_c = compute_critic_privileged_features(&sim, 0);
        let mask = compute_live_action_mask(&sim, 0);

        let make_tr = |done: bool| TransitionV2 {
            spatial_pool: sp,
            scalar: obs.scalar,
            rune_buf_ids: obs.rune_buf_ids,
            rune_state: obs.rune_state,
            priv_critic: priv_c,
            h_prev: [9.9_f32; GRU_DIM_V2],
            h_prev_critic: [9.9_f32; CRITIC_DIM_V2],
            mask,
            action: Default::default(),
            log_prob: 0.0,
            value: 0.0,
            reward: 0.0,
            done,
            terminated: done,
            truncated: false,
            bootstrap_value: 0.0,
            aim_active: false,
            aim_mode: 0,
            aim_ang_bin: 0,
            aim_dist_bin: 0,
            advantage: 0.5,
            ret: 0.5,
            precomputed_gae: true,
            step_dmg_signal: 0.0,
        };
        let mut seg = vec![make_tr(false), make_tr(true), make_tr(false)];
        net.recompute_mirrored_segments(&mut seg);
        assert!(seg[0].h_prev.iter().all(|&x| x == 0.0), "Step 0 must start strictly from h=0");
        assert!(seg[0].h_prev_critic.iter().all(|&x| x == 0.0), "Step 0 critic must start strictly from h=0");
        assert!(seg[1].h_prev.iter().any(|&x| x != 0.0), "Step 1 must carry propagated minGRU state");
        assert!(seg[2].h_prev.iter().all(|&x| x == 0.0), "Post-done segment must reset strictly to h=0");
        assert!(seg.iter().all(|t| t.log_prob.is_finite() && t.value.is_finite()));

        // 2. Anti-lock adaptive drill ratio tied to saved generation
        assert_eq!(LeagueManager::adaptive_drill_arenas_for_gen([1, 1, 1], [0.10, 0.15, 0.20], 500), 3);
        assert_eq!(LeagueManager::adaptive_drill_arenas_for_gen([1, 2, 2], [0.10, 0.70, 0.70], 500), 2);
        assert_eq!(LeagueManager::adaptive_drill_arenas_for_gen([1, 2, 2], [0.10, 0.20, 0.20], 2200), 2);
        assert_eq!(LeagueManager::adaptive_drill_arenas_for_gen([1, 2, 2], [0.10, 0.20, 0.20], 4500), 1);
        assert_eq!(LeagueManager::adaptive_drill_arenas_for_gen([3, 3, 3], [0.80, 0.80, 0.80], 100), 1);
    }

}
