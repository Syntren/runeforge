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
            solid_cells: 61057,
            particles: 359,
            chunks: 13,
            sum_px: 495130.126373291,
            sum_py: 487251.7863769531,
            sum_bx: 17599.294067382813,
            sum_by: 18330.201049804688,
            mage_x: [229.90477, 622.0652, 459.05234, 1310.2402],
            mage_y: [1241.0737, 676.1783, 953.22656, 1293.3756],
            mage_hp: [113.39936, 107.27084, 165.454, 0.0],
            mage_mana: [77.90116, 10.900525, 50.583855, 42.583813],
            mage_max_mana: [235.0, 150.0, 150.0, 150.0],
            mage_overcharge: [5.866665, 0.0, 0.0, 0.0],
            mage_shield: [55.0, 0.0, 0.0, 0.0],
            mage_burning: [0.0, 0.0, 0.0, 3.2333336],
            sum_local: 185.427111774683,
            wsum_local: 290.3634246125818,
            sum_global: 37.0,
            wsum_global: 53.475,
            sum_scalar: 33.700925244251266,
            wsum_scalar: 53.26869929092935,
            rune_buf_ids: [3, 18, 23, 9, 6, 26, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            priv_critic: [
                0.37499812, 0.0, 0.12083289, 0.03333327, 0.661816, 0.3372257, 0.0, 0.20208162, 0.0,
                0.0, 0.07160862, -0.17990448, 0.32770354, 0.72481406, -0.318651, 0.375, 1.5666667,
                0.7333331,
            ],
            mana_font_used: 4,
            manip_used: 22,
            total_live_casts: 56,
        };
        let exp1337 = SimGoldenTrace {
            solid_cells: 62608,
            particles: 304,
            chunks: 7,
            sum_px: 469807.9474182129,
            sum_py: 428821.11029052734,
            sum_bx: 9891.626220703125,
            sum_by: 9914.536254882813,
            mage_x: [610.7815, 1278.4674, 839.6859, 970.0321],
            mage_y: [934.0324, 888.68005, 887.51337, 957.6085],
            mage_hp: [0.0, 143.91647, 59.86402, 75.9496],
            mage_mana: [36.833694, 30.233757, 11.333477, 119.10123],
            mage_max_mana: [235.0, 210.0, 150.0, 235.0],
            mage_overcharge: [5.6166615, 4.933319, 0.0, 0.91664314],
            mage_shield: [0.0, 0.0, 0.0, 55.0],
            mage_burning: [2.0, 2.5666673, 1.95, 0.0],
            sum_local: 113.73290151357651,
            wsum_local: 190.98853421062242,
            sum_global: 35.75,
            wsum_global: 48.07500000000002,
            sum_scalar: 52.84485965000931,
            wsum_scalar: 80.6723190704826,
            rune_buf_ids: [3, 18, 23, 9, 6, 26, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            priv_critic: [
                0.0, 0.0, 0.18958282, 0.26666668, 0.23945609, 0.07555652, 0.0, 0.0, 0.0, 0.0,
                0.07153263, -0.029074403, -0.5317609, 1.9043251, -0.5594602, 0.125, 1.5666667,
                0.7020827,
            ],
            mana_font_used: 6,
            manip_used: 31,
            total_live_casts: 62,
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
                -0.0075045023, 0.005535923, -0.026879348, 0.009673421, 0.008520421, 0.021563945,
                0.024283066, -0.04238173, 0.024578124, -0.032117814, -0.0062747356, -0.045758225,
                0.027240518, -0.027436532, -0.0043779714, -0.030800877, 0.024916483, 0.019902963,
                0.007111624, 0.01083279, 0.0077186404, 0.015727917, 0.022452395, 0.010295404,
                0.022651132, -0.034243118, -0.006385479, -0.049566988, 0.028946904, -0.035462275,
                0.045740426, -0.0039327834, 0.006062409, -0.0011970457, 0.0059784306, 0.03888233,
                -0.022562597, 0.007157279, 0.014696609, 0.050645404, -0.016705872, 0.014204692,
                -0.0027906497, 0.018448334, -0.0033584647, 0.04481723, 0.05717101, 0.03309599,
                -0.011089791, -0.05676847, 0.040928036, 0.08086171, -0.02178838, -0.0054466296,
                -0.04164889, -0.015911765, 0.061594732, 0.04131338, 0.028243307, -0.02108853,
                0.017714247, 0.006005775, 0.039612517, -0.009028786, 0.024920657, -0.014986078,
                0.03298379, 0.03356559, 0.015168657, 0.005608836, 0.03182825, 0.035941705,
            ],
            pre_aim_mode: [-0.019957721, 0.018332817],
            pre_rel_ang: [
                0.010015719, 0.01485511, -0.012544328, -0.00033164676, 0.0077949027, -0.0035900394,
                -0.016050491, 0.011384325, 0.011360868, -0.0017427746, 0.00597947, 0.002653807,
                0.0044736257, 0.014088331, -0.0019162204, -0.0068330653, -0.012079452,
                -0.0039214566, 0.017554287, 0.010062456, -0.0014006342,
            ],
            pre_ego_ang: [
                -0.02631635, 0.011124458, 0.0044145463, -0.0063953027, 0.004622382, -0.00019921316,
                -0.0038794135, 0.01158599, 0.011335073, 0.005620789, -0.008371055, 0.009417654,
                -0.002173951, 0.01191253, 0.018680677, 0.019205334,
            ],
            pre_dist: [-0.0023157867, -0.006324946, -0.021497384, -0.0031924855, -0.0027301451],
            pre_aux: [0.009063672, 0.030270606, -0.008561448, 0.02106689, 0.023720633],
            pre_val_bins: [
                -0.021251861, 0.013656504, -0.0056606093, 0.027355095, -0.0057520345, -0.033262298,
                -0.0055939863, -0.012470875, 0.0038350727, 0.0149331745, -0.004497276,
                -7.280521e-5, 0.012829642, -0.033586428, 0.010643812, -0.016430318, 0.017260835,
                -0.03302218, 0.018439718, -0.018739525, 0.029578965, -0.0024750908, -0.047713067,
                0.0389938, -0.010476308, 0.0032270295, -0.002374093, 0.011553692, 0.025140602,
                -0.02853705, -0.01161523,
            ],
            pre_val: 0.001773119,
            loss_pi: 0.3122846,
            loss_v: 2.2357645,
            entropy: 5.0484395,
            grad_norm: 0.3053156,
            post_rune: [
                -0.011782266, 0.014250694, -0.02643245, 0.002131408, 0.008237809, 0.023001518,
                0.017981164, -0.04141365, 0.023608085, -0.036912605, -0.0064112656, -0.04098692,
                0.021575306, -0.027588032, -0.003318807, -0.034648575, 0.024375036, 0.020720854,
                0.0016498007, 0.009204596, 0.007487963, 0.008815352, 0.025293067, 0.009953245,
                0.025897484, -0.033237077, -0.0060996497, -0.052609354, 0.02982491, -0.035247907,
                0.04206381, -0.004455286, 0.008894161, -0.0076116524, 0.0057335133, 0.040461715,
                -0.026991855, 0.0069248285, 0.013707902, 0.046930417, -0.016652223, 0.014600271,
                -0.009805366, 0.02844332, -0.0020558536, 0.04198975, 0.05593248, 0.032549232,
                -0.00203001, -0.055480592, 0.040840838, 0.07693745, -0.021842148, -0.0050864164,
                -0.04528468, -0.016115192, 0.06426372, 0.035314534, 0.03022854, -0.014005797,
                0.0121572, 0.009502956, 0.03954022, -0.0139905, 0.024852348, -0.015314806,
                0.03346411, 0.03308239, 0.013247173, 0.0072922823, 0.030917566, 0.035466008,
            ],
            post_aim_mode: [-0.019137228, 0.018862745],
            post_rel_ang: [
                0.009972516, 0.014600856, -0.012752576, -0.0006630338, 0.008766163, -0.0039266013,
                -0.015998127, 0.01085944, 0.011244476, -0.0017300948, 0.005661125, 0.0021604595,
                0.0040191957, 0.013129225, -0.0024174172, -0.0068897805, -0.012100231,
                -0.0042159166, 0.01727063, 0.009706002, -0.0017567924,
            ],
            post_ego_ang: [
                -0.025763806, 0.010788824, 0.0042183977, -0.0062457, 0.004976766, -0.0003934761,
                -0.0040189675, 0.011484351, 0.010954897, 0.005387443, -0.008225249, 0.00910536,
                -0.0014214449, 0.011921594, 0.018638495, 0.018923778,
            ],
            post_dist: [-0.001855355, -0.006346239, -0.021341572, -0.003268902, -0.0035353487],
            post_aux: [-0.0017944813, 0.027498255, 0.005735478, 0.015647922, 0.022126492],
            post_val_bins: [
                -0.033334155, 0.00019257041, -0.019234052, 0.013800782, -0.0187134, -0.04668233,
                -0.019463304, -0.026434407, -0.008943384, 0.0026500532, -0.01735822, -0.013818409,
                -0.0008230098, -0.04692246, 0.02063445, -8.460425e-5, 0.033136092, -0.01878629,
                0.0042068725, -0.031087682, 0.016449606, -0.014989481, -0.06161637, 0.026397437,
                -0.024810357, -0.009114793, -0.016425682, -0.0026867609, 0.012105214, -0.04069933,
                -0.025776396,
            ],
            post_val: 0.0021635294,
            w_l2_actor: 23.741093849677224,
            w_l2_critic: 18.437131267684876,
            adam_m_l2: 0.030531577733507485,
            adam_c_l2: 0.05000001671825302,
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
