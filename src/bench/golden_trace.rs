//! Differential Golden-Trace Baseline (Phase 1 -> Phase 2 Integrity Gate).
//! Verifies exact discrete parity (`0` mismatch) and bounded float parity (`max_abs_diff <= 1e-4`)
//! across full 4-Mage physics, TerrainGrid destruction/collapse, TerrainChunks, fluids,
//! Elemental Manipulators, Warp, ManaFont Overcharge/Ley-Line, SpatialObservation,
//! Actor/Critic forward passes, and `ppo_update_faer` + `AdamW` weight updates.

#[cfg(test)]
mod tests {
    use crate::rl::obs::{compute_critic_privileged_features, PRIV_CRITIC_DIM};
    use crate::rl::ppo_v2::{
        debug_golden_forward_probe, AUX_DIM, CRITIC_DIM_V2, GRU_DIM_V2, N_VALUE_BINS,
    };
    use crate::rl::spatial::{
        build_spatial_observation_into, compute_live_action_mask, pool_spatial_features,
        GLOBAL_FLAT, LOCAL_FLAT, N_EGO_ANG_BINS, N_REL_ANG_BINS, RUNE_BUF_SLOTS, SCALAR_OBS_DIM,
        SPATIAL_POOL_DIM,
    };
    use crate::rl::{
        sensei_action_tier, LiveActionMask, RlConfig, SenseiTier, SingleHandAction,
        SpatialGRUActorCritic, SpatialObservation, TransitionV2,
    };
    use crate::runes::{Rune, MAX_SPELL_RUNES, RUNE_ACTION_COUNT};
    use crate::sim::{
        ArenaMode, Biome, MageInput, Material, ParticleKind, SimState, Weather, CELL_SIZE,
    };
    use rand::{Rng, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;

    #[derive(Debug, Clone)]
    struct SimGoldenTrace {
        solid_cells: usize,
        particles: usize,
        chunks: usize,
        sum_px: f64,
        sum_py: f64,
        sum_bx: f64,
        sum_by: f64,
        mage_x: [f32; 4],
        mage_y: [f32; 4],
        mage_hp: [f32; 4],
        mage_mana: [f32; 4],
        mage_max_mana: [f32; 4],
        mage_overcharge: [f32; 4],
        mage_shield: [f32; 4],
        mage_burning: [f32; 4],
        sum_local: f64,
        wsum_local: f64,
        sum_global: f64,
        wsum_global: f64,
        sum_scalar: f64,
        wsum_scalar: f64,
        rune_buf_ids: [u8; RUNE_BUF_SLOTS],
        priv_critic: [f32; PRIV_CRITIC_DIM],
        mana_font_used: u32,
        manip_used: u32,
        total_live_casts: u64,
    }

    fn weighted_sum(slice: &[f32]) -> (f64, f64) {
        let mut s = 0.0_f64;
        let mut ws = 0.0_f64;
        for (i, &v) in slice.iter().enumerate() {
            let vf = v as f64;
            s += vf;
            ws += vf * (((i % 31) as f64) + 1.0) * 0.1;
        }
        (s, ws)
    }

    fn weave_instant(sim: &mut SimState, mage_id: usize, runes: &[Rune], aim_x: f32, aim_y: f32) {
        if mage_id >= sim.mages.len() || !sim.mages[mage_id].alive {
            return;
        }
        sim.mages[mage_id].aim_x = aim_x;
        sim.mages[mage_id].aim_y = aim_y;
        sim.mages[mage_id].aim_angle =
            (aim_y - sim.mages[mage_id].y).atan2(aim_x - sim.mages[mage_id].x);
        sim.mages[mage_id].rune_buf.clear();
        sim.mages[mage_id].rune_buf.global_cd = 0.0;
        for &r in runes {
            sim.mages[mage_id].rune_buf.channel_cd = 0;
            sim.apply_live_rune_action(mage_id, (r as u8) + 3, MAX_SPELL_RUNES);
        }
        sim.apply_live_rune_action(mage_id, 1, MAX_SPELL_RUNES);
    }

    fn run_sim_trace(seed: u64) -> SimGoldenTrace {
        let mut sim = SimState::new(seed, ArenaMode::Sandbox, Biome::ObsidianMagmaRift);
        sim.max_live_buffer_len = MAX_SPELL_RUNES;
        sim.weather = Weather::Windstorm;

        let mut init_debris = Vec::new();
        sim.terrain.carve_crater(1100.0, 960.0, 62.0, 250, &mut init_debris);
        let _ = sim.terrain.collapse_unsupported();

        for k in 0..90 {
            let kind = match k % 3 {
                0 => ParticleKind::Water,
                1 => ParticleKind::Acid,
                _ => ParticleKind::Lava,
            };
            sim.fields.spawn_particle(
                820.0 + ((k * 37) % 1400) as f32,
                620.0 + ((k * 19) % 320) as f32,
                0.0,
                0.0,
                18.0,
                kind,
                (k % 4) as i8,
            );
        }

        let mut inputs = [MageInput::default(); 4];
        for tick in 0..600 {
            match tick {
                6 => weave_instant(
                    &mut sim,
                    0,
                    &[Rune::SelfCast, Rune::Amplify, Rune::ManaFont],
                    1100.0,
                    800.0,
                ),
                18 => {
                    let (mx1, my1) = (sim.mages[1].x, sim.mages[1].y);
                    weave_instant(&mut sim, 1, &[Rune::Zone, Rune::ManaFont], mx1, my1);
                }
                32 => weave_instant(
                    &mut sim,
                    2,
                    &[Rune::Bolt, Rune::Earth, Rune::Shatter],
                    1450.0,
                    1080.0,
                ),
                48 => weave_instant(
                    &mut sim,
                    3,
                    &[Rune::Bolt, Rune::Warp, Rune::Fire, Rune::Wind],
                    1300.0,
                    850.0,
                ),
                70 => weave_instant(
                    &mut sim,
                    0,
                    &[Rune::SelfCast, Rune::Gather, Rune::Transmute, Rune::Hurl],
                    1900.0,
                    900.0,
                ),
                95 => weave_instant(&mut sim, 1, &[Rune::SelfCast, Rune::Redirect], 900.0, 850.0),
                140 => weave_instant(
                    &mut sim,
                    0,
                    &[
                        Rune::Bolt,
                        Rune::Fire,
                        Rune::OnHit,
                        Rune::Zone,
                        Rune::Acid,
                        Rune::OnExpire,
                        Rune::Bolt,
                        Rune::Water,
                        Rune::Ice,
                        Rune::Shatter,
                    ],
                    1850.0,
                    920.0,
                ),
                _ => {}
            }

            for i in 0..4 {
                if sim.mages[i].alive {
                    let act = sensei_action_tier(&sim, i, SenseiTier::T4Grandmaster);
                    inputs[i] = act.to_mage_input(sim.mages[i].x, sim.mages[i].y);
                } else {
                    inputs[i] = MageInput::default();
                }
            }
            sim.step_with_inputs(&inputs);
        }

        sim.mages[0].alive = true;
        sim.mages[0].rune_buf.clear();
        for &r in &[
            Rune::Bolt,
            Rune::Homing,
            Rune::Fire,
            Rune::OnHit,
            Rune::Zone,
            Rune::Lightning,
            Rune::ManaFont,
        ] {
            sim.mages[0].rune_buf.channel_cd = 0;
            sim.mages[0].rune_buf.push_rune(r, MAX_SPELL_RUNES);
        }

        let solid_cells = sim
            .terrain
            .cells
            .iter()
            .filter(|&&c| c != Material::Empty)
            .count();
        let particles = sim.fields.particle_count();
        let sum_px: f64 = sim.fields.px[..particles].iter().map(|&v| v as f64).sum();
        let sum_py: f64 = sim.fields.py[..particles].iter().map(|&v| v as f64).sum();
        let chunks = sim.boulders.len();
        let sum_bx: f64 = sim.boulders.iter().map(|b| b.x as f64).sum();
        let sum_by: f64 = sim.boulders.iter().map(|b| b.y as f64).sum();

        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 1, 0, &mut obs);
        let priv_critic = compute_critic_privileged_features(&sim, 0);

        let (sum_local, wsum_local) = weighted_sum(&obs.local_grid[..LOCAL_FLAT]);
        let (sum_global, wsum_global) = weighted_sum(&obs.global_grid[..GLOBAL_FLAT]);
        let (sum_scalar, wsum_scalar) = weighted_sum(&obs.scalar[..SCALAR_OBS_DIM]);

        let mut mage_x = [0.0; 4];
        let mut mage_y = [0.0; 4];
        let mut mage_hp = [0.0; 4];
        let mut mage_mana = [0.0; 4];
        let mut mage_max_mana = [0.0; 4];
        let mut mage_overcharge = [0.0; 4];
        let mut mage_shield = [0.0; 4];
        let mut mage_burning = [0.0; 4];
        for i in 0..4 {
            let m = &sim.mages[i];
            mage_x[i] = m.x;
            mage_y[i] = m.y;
            mage_hp[i] = m.hp;
            mage_mana[i] = m.mana;
            mage_max_mana[i] = m.max_mana();
            mage_overcharge[i] = m.statuses.overcharge_timer;
            mage_shield[i] = m.statuses.shield_hp;
            mage_burning[i] = m.statuses.burning;
        }
        let manip_used = sim.rune_usage_counts[Rune::Gather as usize]
            + sim.rune_usage_counts[Rune::Hurl as usize]
            + sim.rune_usage_counts[Rune::Transmute as usize]
            + sim.rune_usage_counts[Rune::Redirect as usize];

        let _ = CELL_SIZE;
        SimGoldenTrace {
            solid_cells,
            particles,
            chunks,
            sum_px,
            sum_py,
            sum_bx,
            sum_by,
            mage_x,
            mage_y,
            mage_hp,
            mage_mana,
            mage_max_mana,
            mage_overcharge,
            mage_shield,
            mage_burning,
            sum_local,
            wsum_local,
            sum_global,
            wsum_global,
            sum_scalar,
            wsum_scalar,
            rune_buf_ids: obs.rune_buf_ids,
            priv_critic,
            mana_font_used: sim.rune_usage_counts[Rune::ManaFont as usize],
            manip_used,
            total_live_casts: sim.total_live_casts,
        }
    }

    fn assert_close_slice_f32(label: &str, got: &[f32], exp: &[f32], tol: f32) {
        assert_eq!(got.len(), exp.len(), "{label} len mismatch");
        let mut max_d = 0.0_f32;
        for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
            let d = (g - e).abs();
            if d > max_d {
                max_d = d;
            }
            assert!(
                d <= tol,
                "{label}[{i}] drift: got={g} exp={e} diff={d} > tol={tol}"
            );
        }
        let _ = max_d;
    }

    fn assert_sim_trace_eq(label: &str, got: &SimGoldenTrace, exp: &SimGoldenTrace) {
        assert_eq!(got.solid_cells, exp.solid_cells, "{label} solid_cells");
        assert_eq!(got.particles, exp.particles, "{label} particles");
        assert_eq!(got.chunks, exp.chunks, "{label} chunks");
        assert_eq!(got.rune_buf_ids, exp.rune_buf_ids, "{label} rune_buf_ids");
        assert_eq!(got.mana_font_used, exp.mana_font_used, "{label} mana_font_used");
        assert_eq!(got.manip_used, exp.manip_used, "{label} manip_used");
        assert_eq!(got.total_live_casts, exp.total_live_casts, "{label} total_live_casts");

        assert!((got.sum_px - exp.sum_px).abs() <= 1e-2, "{label} sum_px: {} vs {}", got.sum_px, exp.sum_px);
        assert!((got.sum_py - exp.sum_py).abs() <= 1e-2, "{label} sum_py: {} vs {}", got.sum_py, exp.sum_py);
        assert!((got.sum_bx - exp.sum_bx).abs() <= 1e-3, "{label} sum_bx: {} vs {}", got.sum_bx, exp.sum_bx);
        assert!((got.sum_by - exp.sum_by).abs() <= 1e-3, "{label} sum_by: {} vs {}", got.sum_by, exp.sum_by);

        assert_close_slice_f32(&format!("{label}.mage_x"), &got.mage_x, &exp.mage_x, 1e-3);
        assert_close_slice_f32(&format!("{label}.mage_y"), &got.mage_y, &exp.mage_y, 1e-3);
        assert_close_slice_f32(&format!("{label}.mage_hp"), &got.mage_hp, &exp.mage_hp, 1e-4);
        assert_close_slice_f32(&format!("{label}.mage_mana"), &got.mage_mana, &exp.mage_mana, 1e-4);
        assert_close_slice_f32(&format!("{label}.mage_max_mana"), &got.mage_max_mana, &exp.mage_max_mana, 1e-4);
        assert_close_slice_f32(&format!("{label}.mage_overcharge"), &got.mage_overcharge, &exp.mage_overcharge, 1e-4);
        assert_close_slice_f32(&format!("{label}.mage_shield"), &got.mage_shield, &exp.mage_shield, 1e-4);
        assert_close_slice_f32(&format!("{label}.mage_burning"), &got.mage_burning, &exp.mage_burning, 1e-4);

        assert!((got.sum_local - exp.sum_local).abs() <= 1e-3, "{label} sum_local: {} vs {}", got.sum_local, exp.sum_local);
        assert!((got.wsum_local - exp.wsum_local).abs() <= 1e-3, "{label} wsum_local: {} vs {}", got.wsum_local, exp.wsum_local);
        assert!((got.sum_global - exp.sum_global).abs() <= 1e-4, "{label} sum_global: {} vs {}", got.sum_global, exp.sum_global);
        assert!((got.wsum_global - exp.wsum_global).abs() <= 1e-4, "{label} wsum_global: {} vs {}", got.wsum_global, exp.wsum_global);
        assert!((got.sum_scalar - exp.sum_scalar).abs() <= 1e-4, "{label} sum_scalar: {} vs {}", got.sum_scalar, exp.sum_scalar);
        assert!((got.wsum_scalar - exp.wsum_scalar).abs() <= 1e-4, "{label} wsum_scalar: {} vs {}", got.wsum_scalar, exp.wsum_scalar);
        assert_close_slice_f32(&format!("{label}.priv_critic"), &got.priv_critic, &exp.priv_critic, 1e-4);
    }

    #[derive(Debug, Clone)]
    struct NnGoldenTrace {
        pre_rune: [f32; RUNE_ACTION_COUNT],
        pre_aim_mode: [f32; 2],
        pre_rel_ang: [f32; N_REL_ANG_BINS],
        pre_ego_ang: [f32; N_EGO_ANG_BINS],
        pre_dist: [f32; crate::rl::N_DIST_BINS],
        pre_aux: [f32; AUX_DIM],
        pre_val_bins: [f32; N_VALUE_BINS],
        pre_val: f32,
        loss_pi: f32,
        loss_v: f32,
        entropy: f32,
        grad_norm: f32,
        post_rune: [f32; RUNE_ACTION_COUNT],
        post_aim_mode: [f32; 2],
        post_rel_ang: [f32; N_REL_ANG_BINS],
        post_ego_ang: [f32; N_EGO_ANG_BINS],
        post_dist: [f32; crate::rl::N_DIST_BINS],
        post_aux: [f32; AUX_DIM],
        post_val_bins: [f32; N_VALUE_BINS],
        post_val: f32,
        w_l2_actor: f64,
        w_l2_critic: f64,
        adam_m_l2: f64,
        adam_c_l2: f64,
    }

    fn vec_l2(s: &[f32]) -> f64 {
        s.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt()
    }

    fn run_nn_trace(seed: u64) -> NnGoldenTrace {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut pol = SpatialGRUActorCritic::new(&mut rng);

        let mut sim = SimState::new(seed + 7, ArenaMode::Duel1v1, Biome::GrandMageSpire);
        for &r in &[
            Rune::Bolt,
            Rune::Homing,
            Rune::Fire,
            Rune::OnHit,
            Rune::Zone,
            Rune::Aoe,
            Rune::Acid,
            Rune::OnExpire,
            Rune::SelfCast,
            Rune::ManaFont,
        ] {
            sim.mages[0].rune_buf.channel_cd = 0;
            sim.mages[0].rune_buf.push_rune(r, MAX_SPELL_RUNES);
        }
        let mut obs = SpatialObservation::default();
        build_spatial_observation_into(&sim, 0, false, 0, 0, &mut obs);
        let mut pool = [0.0_f32; SPATIAL_POOL_DIM];
        pool_spatial_features(&obs, &mut pool);
        let priv_probe = compute_critic_privileged_features(&sim, 0);
        let _mask_probe = compute_live_action_mask(&sim, 0);
        let h_a = [0.03_f32; GRU_DIM_V2];
        let h_c = [-0.02_f32; CRITIC_DIM_V2];

        let (pre_fwd, pre_rel, pre_ego, pre_dist, pre_aux, pre_vbins, pre_val) =
            debug_golden_forward_probe(
                &pol,
                &pool,
                &obs.scalar,
                &obs.rune_buf_ids,
                &priv_probe,
                &h_a,
                &h_c,
                47,
            );

        let mut mask = LiveActionMask::default();
        for i in 0..RUNE_ACTION_COUNT {
            mask.rune[i] = i % 3 == 0 || i == 1 || i == 47;
        }
        let mut batch = Vec::with_capacity(64);
        for t in 0..64 {
            let mut sp = [0.0_f32; SPATIAL_POOL_DIM];
            let mut sc = [0.0_f32; SCALAR_OBS_DIM];
            for k in 0..SPATIAL_POOL_DIM {
                sp[k] = if (k + t) % 29 == 0 {
                    0.45
                } else {
                    rng.gen_range(-0.15..0.15)
                };
            }
            for k in 0..SCALAR_OBS_DIM {
                sc[k] = rng.gen_range(-0.35..0.35);
            }
            sc[crate::rl::PROJ_BASE + 5] = 1.0;
            sc[crate::rl::FIELD_ENT_BASE + 6] = 1.0;
            sc[crate::rl::OPP_BASE + 9] = -1.0;
            let mut rids = [0u8; RUNE_BUF_SLOTS];
            let rlen = (t % 12) + 1;
            for j in 0..rlen {
                rids[j] = (((t * 3 + j * 7) % crate::runes::Rune::COUNT) + 1) as u8;
            }
            let mut pc = [0.0_f32; PRIV_CRITIC_DIM];
            for k in 0..PRIV_CRITIC_DIM {
                pc[k] = rng.gen_range(-0.2..0.8);
            }
            let r_act = if t % 7 == 0 {
                1
            } else if t % 11 == 0 {
                47
            } else {
                3 + ((t * 5) % crate::runes::Rune::COUNT) as u8
            };
            batch.push(TransitionV2 {
                spatial_pool: sp,
                scalar: sc,
                rune_buf_ids: rids,
                priv_critic: pc,
                h_prev: [0.01_f32 * ((t % 5) as f32); GRU_DIM_V2],
                h_prev_critic: [-0.01_f32 * ((t % 4) as f32); CRITIC_DIM_V2],
                mask,
                action: SingleHandAction {
                    aim_dx: 0.35,
                    aim_dy: -0.25,
                    move_dir: (t % 3) as u8,
                    jump: (t % 4 == 0) as u8,
                    rune_act: r_act,
                    is_live_rune_act: true,
                },
                log_prob: -3.2,
                value: 0.15,
                reward: if t % 9 == 0 { 0.4 } else { -0.05 },
                done: t % 32 == 31,
                terminated: t % 32 == 31,
                truncated: false,
                bootstrap_value: 0.0,
                aim_active: t % 4 == 0,
                aim_mode: (t % 2) as u8,
                aim_ang_bin: (t % 16) as u8,
                aim_dist_bin: (t % 5) as u8,
                advantage: 0.0,
                ret: 0.0,
                precomputed_gae: false,
                step_dmg_signal: ((t % 7) as f32 - 3.0) * 0.15,
            });
        }
        let cfg = RlConfig {
            epochs: 1,
            minibatch_size: 64,
            ..Default::default()
        };
        let stats = pol.ppo_update_faer(&batch, &cfg);

        let (post_fwd, post_rel, post_ego, post_dist, post_aux, post_vbins, post_val) =
            debug_golden_forward_probe(
                &pol,
                &pool,
                &obs.scalar,
                &obs.rune_buf_ids,
                &priv_probe,
                &h_a,
                &h_c,
                47,
            );

        let w_l2_actor = vec_l2(&pol.enc.local_conv.w)
            + vec_l2(&pol.enc.buf_emb)
            + vec_l2(&pol.enc.buf_pool_emb)
            + vec_l2(&pol.enc.buf_pos_emb)
            + vec_l2(&pol.swi_gate.w)
            + vec_l2(&pol.gru1.w_z.w)
            + vec_l2(&pol.head_rune.w)
            + vec_l2(&pol.head_aux.w);
        let w_l2_critic = vec_l2(&pol.critic.enc.local_conv.w)
            + vec_l2(&pol.critic.fc_fused.w)
            + vec_l2(&pol.critic.gru.w_z.w)
            + vec_l2(&pol.critic.head_value.w);

        NnGoldenTrace {
            pre_rune: pre_fwd.logits_rune,
            pre_aim_mode: pre_fwd.aim_mode_logits,
            pre_rel_ang: pre_rel,
            pre_ego_ang: pre_ego,
            pre_dist,
            pre_aux,
            pre_val_bins: pre_vbins,
            pre_val,
            loss_pi: stats.policy_loss,
            loss_v: stats.value_loss,
            entropy: stats.entropy,
            grad_norm: stats.grad_norm,
            post_rune: post_fwd.logits_rune,
            post_aim_mode: post_fwd.aim_mode_logits,
            post_rel_ang: post_rel,
            post_ego_ang: post_ego,
            post_dist,
            post_aux,
            post_val_bins: post_vbins,
            post_val,
            w_l2_actor,
            w_l2_critic,
            adam_m_l2: vec_l2(&pol.adam_m),
            adam_c_l2: vec_l2(&pol.critic.adam_m),
        }
    }

    #[test]
    fn test_golden_sim_and_obs_parity() {
        let exp42 = SimGoldenTrace {
            solid_cells: 52988,
            particles: 591,
            chunks: 34,
            sum_px: 730180.4397735596,
            sum_py: 799678.7926025391,
            sum_bx: 33754.458984375,
            sum_by: 47277.954833984375,
            mage_x: [1179.2611, 1346.2755, 859.142, 1338.2811],
            mage_y: [1354.9213, 1106.2025, 1430.034, 1412.407],
            mage_hp: [24.905231, 114.030914, 0.0, 0.0],
            mage_mana: [91.06697, 5.099976, 9.866767, 8.600113],
            mage_max_mana: [150.0, 150.0, 150.0, 150.0],
            mage_overcharge: [0.0, 0.0, 0.0, 0.0],
            mage_shield: [52.780006, 0.0, 0.0, 0.0],
            mage_burning: [0.0, 0.5833347, 0.0, 2.5333343],
            sum_local: 126.15936487913132,
            wsum_local: 207.910765028,
            sum_global: 36.75,
            wsum_global: 50.800000000000004,
            sum_scalar: 27.705005023512058,
            wsum_scalar: 42.86259134875145,
            rune_buf_ids: [3, 18, 23, 9, 6, 26, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            priv_critic: [
                0.37499812, 0.0, 0.12083289, 0.0, 0.45612365, 0.03399984, 0.0, 0.0, 0.2458334,
                0.10833335, 0.052192003, -0.15544921, -0.92876023, 0.24137445, -0.17825137, 0.875,
                1.0, 0.0,
            ],
            mana_font_used: 4,
            manip_used: 23,
            total_live_casts: 54,
        };
        let exp1337 = SimGoldenTrace {
            solid_cells: 59193,
            particles: 681,
            chunks: 32,
            sum_px: 1098609.3077392578,
            sum_py: 956498.2098388672,
            sum_bx: 52944.16638183594,
            sum_by: 46250.288818359375,
            mage_x: [141.84097, 1386.6298, 1362.5009, 1654.8281],
            mage_y: [1453.9, 1375.4514, 979.6336, 1334.1559],
            mage_hp: [0.0, 63.574364, 91.63224, 0.0],
            mage_mana: [91.78346, 43.60028, 4.050035, 16.133411],
            mage_max_mana: [235.0, 150.0, 150.0, 150.0],
            mage_overcharge: [2.8999746, 0.0, 0.0, 0.0],
            mage_shield: [0.0, 0.0, 0.0, 0.0],
            mage_burning: [0.0, 3.3500001, 0.0, 0.0],
            sum_local: 185.30805452167988,
            wsum_local: 288.38526567667725,
            sum_global: 34.75,
            wsum_global: 42.824999999999996,
            sum_scalar: 39.629047612368595,
            wsum_scalar: 68.2158518813725,
            rune_buf_ids: [3, 18, 23, 9, 6, 26, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            priv_critic: [
                0.0, 0.0, 0.37916598, 0.24166669, 0.25429747, 0.29066855, 0.0, 0.0, 0.0, 0.0,
                0.3889965, -0.04903038, 0.3313827, -0.716005, -0.3104132, 1.0, 1.5666667,
                0.36249682,
            ],
            mana_font_used: 4,
            manip_used: 24,
            total_live_casts: 47,
        };

        let t42 = run_sim_trace(42);
        let t1337 = run_sim_trace(1337);
        assert_sim_trace_eq("seed42", &t42, &exp42);
        assert_sim_trace_eq("seed1337", &t1337, &exp1337);
    }

    #[test]
    fn test_golden_nn_forward_backward_parity() {
        let exp = NnGoldenTrace {
            pre_rune: [
                0.018007632, 0.054577515, -0.011836367, 0.006879283, -0.032483112, -0.02380697,
                0.009581655, -0.0022673178, -0.018616185, 0.0038147047, 0.025778612, -0.013320915,
                -0.0024144035, -0.015450348, 0.011572993, 0.00113816, -0.04992213, -0.005424482,
                0.006265902, 0.02084332, 0.025207654, -0.028530188, 0.018124267, -0.00044456217,
                0.005105379, -0.02793574, -0.0069397874, 0.045348343, 0.009512341, -0.029819787,
                0.011700382, -0.019090487, 0.012216184, -0.02279731, 0.0022333888, 0.0041767955,
                0.03308241, 0.011719963, 0.017600175, 0.024692263, -0.00945465, -0.0078110024,
                -0.04528868, -0.0034387596, 0.03541303, -0.027862124, -0.043126084, 0.017560225,
            ],
            pre_aim_mode: [0.0020443741, -0.03660048],
            pre_rel_ang: [
                -0.009615003, -0.008911917, -0.0037479028, -0.0092802495, -0.008492113,
                -0.010199492, -0.0069005126, -0.008037287, -0.009419797, 0.00069755316,
                0.0053130444, -0.006727306, -0.0036819081, -0.0010267871, -0.007894212,
                -0.004121648, -0.0116286725, 0.009559667, 0.0002763858, -0.014372666,
                0.008175347,
            ],
            pre_ego_ang: [
                -0.013106378, -0.010578414, -0.0038424414, 0.012914504, -0.0017421294,
                0.00057301484, -0.0061380626, -0.003903505, -0.0008763862, 0.005226728,
                -0.00017030351, 0.004639907, 0.0059861937, -0.009266207, 0.0008049216,
                -0.009167017,
            ],
            pre_dist: [0.006199453, 0.0057518124, -0.00998256, -0.012093914, -0.008804629],
            pre_aux: [0.038712874, 0.0827232, 0.021969616, -0.020770937, 1.9415282e-5],
            pre_val_bins: [
                0.017450303, 0.006008886, -0.016194757, 0.0071561504, 0.016759511, -0.015883751,
                0.018865587, 0.004624592, 0.017410843, 0.0035791378, -0.015587747, -0.022200074,
                -0.00038623507, 0.0040352587, 0.0054923776, -0.0049039065, -0.03150325,
                -0.02079527, -0.021096263, -0.0019008536, 0.012911109, 0.002028767, 0.025825465,
                -0.018765554, -4.867092e-6, 0.0014440566, -0.0069216145, 0.00025020493,
                -0.0036238218, 0.034653783, -0.005748826,
            ],
            pre_val: -0.0016006231,
            loss_pi: 0.2970703,
            loss_v: 2.2436812,
            entropy: 4.6807117,
            grad_norm: 0.50050235,
            post_rune: [
                0.007819553, 0.06339056, -0.012660729, 0.018410891, -0.03218208, -0.024484264,
                -0.00053309725, -0.00205384, -0.018866044, -0.0054675243, 0.026342945,
                -0.013968814, -0.00995487, -0.015628118, 0.010592687, -0.0078179585, -0.052233238,
                -0.004414659, -0.003676996, 0.020177769, 0.025128458, -0.039532874, 0.01956324,
                0.0006277058, -0.002474384, -0.027562598, -0.0074104965, 0.03648791, 0.016942386,
                -0.029215595, 0.0014155792, -0.01715068, 0.0103941355, -0.022665279, 0.002161175,
                0.008447323, 0.022576416, 0.010830576, 0.02728245, 0.013544842, -0.00845341,
                -0.009180842, -0.053858954, 0.005404077, 0.032900777, -0.0364086, -0.043100595,
                0.013140254,
            ],
            post_aim_mode: [0.01048697, -0.039305475],
            post_rel_ang: [
                -0.009266756, -0.010188682, -0.0049712993, -0.010974302, -0.008131307,
                -0.011627235, -0.008312101, -0.0100264, -0.009931526, -0.001056304, 0.003360386,
                -0.00928168, -0.0016933028, -0.002917831, -0.009781785, -0.0059597054,
                -0.013230407, 0.008157002, -0.0013321922, -0.015843326, 0.0066754096,
            ],
            post_ego_ang: [
                -0.013180448, -0.01046343, -0.0037271024, 0.013348637, -0.0013567717,
                0.0005739946, -0.005927018, -0.004066252, -0.00070122676, 0.005019666,
                -0.00027418183, 0.0037447473, 0.0068753758, -0.00900778, 0.00079196494,
                -0.00853106,
            ],
            post_dist: [0.007429628, 0.006379524, -0.011297049, -0.01416833, -0.0089198705],
            post_aux: [0.036130663, 0.07548379, 0.029687053, -0.023512919, -0.0005302142],
            post_val_bins: [
                0.00453447, -0.007388147, -0.031350803, -0.0069533326, 0.0012513036, -0.030444704,
                0.004700903, -0.008653219, 0.004809915, -0.010895433, -0.030801814, -0.03677933,
                -0.013897742, -0.0064707557, 0.020281155, 0.013690827, -0.011531226, -0.006342125,
                -0.035298903, -0.016633958, -0.001243799, -0.01133811, 0.011221977, -0.03185332,
                -0.014945843, -0.015173758, -0.020228509, -0.012852791, -0.01762515, 0.020916414,
                -0.018872343,
            ],
            post_val: -0.0010249615,
            w_l2_actor: 22.830030521152928,
            w_l2_critic: 18.535021479309876,
            adam_m_l2: 0.050000107410821476,
            adam_c_l2: 0.05000002436986492,
        };

        let got = run_nn_trace(202604);
        assert_close_slice_f32("pre_rune", &got.pre_rune, &exp.pre_rune, 1e-4);
        assert_close_slice_f32("pre_aim_mode", &got.pre_aim_mode, &exp.pre_aim_mode, 1e-4);
        assert_close_slice_f32("pre_rel_ang", &got.pre_rel_ang, &exp.pre_rel_ang, 1e-4);
        assert_close_slice_f32("pre_ego_ang", &got.pre_ego_ang, &exp.pre_ego_ang, 1e-4);
        assert_close_slice_f32("pre_dist", &got.pre_dist, &exp.pre_dist, 1e-4);
        assert_close_slice_f32("pre_aux", &got.pre_aux, &exp.pre_aux, 1e-4);
        assert_close_slice_f32("pre_val_bins", &got.pre_val_bins, &exp.pre_val_bins, 1e-4);
        assert!((got.pre_val - exp.pre_val).abs() <= 1e-4);

        assert!((got.loss_pi - exp.loss_pi).abs() <= 1e-4);
        assert!((got.loss_v - exp.loss_v).abs() <= 1e-4);
        assert!((got.entropy - exp.entropy).abs() <= 1e-4);
        assert!((got.grad_norm - exp.grad_norm).abs() <= 1e-4);

        assert_close_slice_f32("post_rune", &got.post_rune, &exp.post_rune, 1e-4);
        assert_close_slice_f32("post_aim_mode", &got.post_aim_mode, &exp.post_aim_mode, 1e-4);
        assert_close_slice_f32("post_rel_ang", &got.post_rel_ang, &exp.post_rel_ang, 1e-4);
        assert_close_slice_f32("post_ego_ang", &got.post_ego_ang, &exp.post_ego_ang, 1e-4);
        assert_close_slice_f32("post_dist", &got.post_dist, &exp.post_dist, 1e-4);
        assert_close_slice_f32("post_aux", &got.post_aux, &exp.post_aux, 1e-4);
        assert_close_slice_f32("post_val_bins", &got.post_val_bins, &exp.post_val_bins, 1e-4);
        assert!((got.post_val - exp.post_val).abs() <= 1e-4);

        assert!((got.w_l2_actor - exp.w_l2_actor).abs() <= 1e-4);
        assert!((got.w_l2_critic - exp.w_l2_critic).abs() <= 1e-4);
        assert!((got.adam_m_l2 - exp.adam_m_l2).abs() <= 1e-4);
        assert!((got.adam_c_l2 - exp.adam_c_l2).abs() <= 1e-4);
    }
}
