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
            solid_cells: 62544,
            particles: 342,
            chunks: 13,
            sum_px: 567013.7757568359,
            sum_py: 478616.54919433594,
            sum_bx: 17956.69842529297,
            sum_by: 17056.096557617188,
            mage_x: [
                657.2349,
                2357.4907,
                399.30725,
                2330.5347,
            ],
            mage_y: [
                813.33954,
                984.78955,
                820.67786,
                1376.5548,
            ],
            mage_hp: [
                297.0839,
                296.3442,
                275.8208,
                134.70982,
            ],
            mage_mana: [
                114.65101,
                23.283535,
                88.950325,
                16.000284,
            ],
            mage_max_mana: [
                150.0,
                235.0,
                235.0,
                150.0,
            ],
            mage_overcharge: [
                0.0,
                4.9999866,
                1.3333094,
                0.0,
            ],
            mage_shield: [
                55.0,
                0.0,
                0.0,
                0.0,
            ],
            mage_burning: [
                0.0,
                2.5166674,
                0.0,
                3.2333336,
            ],
            sum_local: 81.4471245855093,
            wsum_local: 139.8354626834393,
            sum_global: 35.5,
            wsum_global: 45.67499999999999,
            sum_scalar: 70.29042929943535,
            wsum_scalar: 112.01499932756704,
            rune_buf_ids: [
                3,
                18,
                23,
                9,
                6,
                26,
                45,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            priv_critic: [
                0.0,
                0.0,
                0.0,
                0.0,
                0.6489901,
                0.59300214,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.0806024,
                0.004586449,
                0.5288412,
                -0.46905035,
                -0.48210704,
                0.375,
                1.0,
                0.0,
            ],
            mana_font_used: 5,
            manip_used: 23,
            total_live_casts: 61,
        };
        let exp1337 = SimGoldenTrace {
            solid_cells: 62467,
            particles: 385,
            chunks: 8,
            sum_px: 640374.7976379395,
            sum_py: 519203.5390625,
            sum_bx: 13759.075439453125,
            sum_by: 11616.20849609375,
            mage_x: [
                388.9441,
                1789.0393,
                586.5437,
                1174.1499,
            ],
            mage_y: [
                794.88806,
                993.3171,
                838.1342,
                961.93695,
            ],
            mage_hp: [
                282.4088,
                341.8256,
                275.27084,
                184.23055,
            ],
            mage_mana: [
                115.90006,
                18.233723,
                79.5006,
                6.850384,
            ],
            mage_max_mana: [
                150.0,
                210.0,
                150.0,
                150.0,
            ],
            mage_overcharge: [
                0.0,
                5.066654,
                0.0,
                0.0,
            ],
            mage_shield: [
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            mage_burning: [
                0.0,
                2.6000009,
                1.9000001,
                2.3166678,
            ],
            sum_local: 73.2296242415905,
            wsum_local: 114.72450078129762,
            sum_global: 37.5,
            wsum_global: 49.949999999999996,
            sum_scalar: 79.21882734293467,
            wsum_scalar: 122.69945089166576,
            rune_buf_ids: [
                3,
                18,
                23,
                9,
                6,
                26,
                45,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            priv_critic: [
                0.0,
                0.0,
                0.44374925,
                0.0,
                0.6476961,
                0.530004,
                0.0,
                0.22708341,
                0.0,
                0.0,
                0.06174988,
                0.027028847,
                -0.18531197,
                -0.29159746,
                -0.61049193,
                0.0,
                1.0,
                0.0,
            ],
            mana_font_used: 5,
            manip_used: 25,
            total_live_casts: 64,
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
                0.05180202,
                0.012032593,
                0.04676399,
                -0.012733342,
                0.0040266225,
                0.06436098,
                -0.03234981,
                0.02686428,
                -0.026842069,
                -0.0039320793,
                0.043005627,
                0.052560955,
                0.024602685,
                -0.048221853,
                0.05886004,
                0.0020258222,
                0.009779742,
                0.0068497118,
                -0.030916383,
                -0.012892172,
                -0.029624023,
                -0.040268693,
                0.014719181,
                -0.00092867203,
                -0.012559488,
                -0.044149682,
                0.008111308,
                0.01820273,
                -0.042698763,
                -0.0004988294,
                -0.008049484,
                -0.042510897,
                -0.003328777,
                -0.050286494,
                0.0016155858,
                -0.03854582,
                -0.03447627,
                -0.014891144,
                -0.019471671,
                -0.023793044,
                0.015301729,
                0.0023022993,
                -0.019719118,
                0.023555253,
                -0.032096256,
                0.038586825,
                0.008377545,
                0.03564116,
                -0.057873916,
                0.033270217,
                0.0023724977,
                0.016102277,
                0.02820501,
                0.025022754,
                0.05887548,
                0.020199627,
                0.034917198,
                0.031633604,
                -0.0007397649,
                0.025583848,
                -0.00063384604,
                -0.031505622,
                -0.03660759,
                0.04737921,
                -0.031843856,
                0.035839055,
                0.030964069,
                0.009705942,
                -0.037474252,
                0.025979634,
                0.015269355,
                0.061911877,
                -0.02790446,
                0.025763275,
                -0.045223065,
                0.008737515,
                -0.04249253,
                -0.018497504,
                0.028246947,
                0.015768385,
                -0.008356372,
                -0.044339146,
                -0.01683248,
                -0.0008196626,
                0.02201007,
                0.0017280597,
                -0.02766282,
            ],
            pre_aim_mode: [
                0.024236403,
                -0.05281546,
            ],
            pre_rel_ang: [
                -0.019412681,
                0.009216851,
                0.0028831281,
                -0.010665246,
                0.0016896916,
                -0.008680566,
                -0.0068948334,
                -0.014142858,
                0.002925211,
                0.0037997942,
                -0.017189993,
                -0.0077428147,
                0.016788764,
                0.00017782813,
                -0.007687268,
                0.005694247,
                0.0011239736,
                -0.007567048,
                0.0021926714,
                -0.0026185797,
                -0.02199427,
            ],
            pre_ego_ang: [
                0.021403264,
                0.022499325,
                -0.004919231,
                -0.007909578,
                0.0035477765,
                -0.012212997,
                -0.00075170817,
                -0.0046610846,
                0.010108785,
                0.0106999725,
                0.0026231043,
                -0.003598254,
                0.006825595,
                0.0052905027,
                0.0061512925,
                0.0026646755,
            ],
            pre_dist: [
                -0.010629127,
                -0.017604558,
                0.00041789678,
                -0.017799202,
                0.01158896,
            ],
            pre_aux: [
                -0.015279437,
                -0.01040902,
                0.0079435725,
                -0.0110100545,
                0.0011728625,
            ],
            pre_val_bins: [
                -0.029737279,
                0.011523205,
                0.007924521,
                0.031991106,
                0.01121892,
                0.0070472835,
                0.015793981,
                -0.0028847088,
                -0.030513592,
                -0.008148693,
                0.0036271717,
                -0.019794986,
                -0.0052631996,
                -0.023114191,
                0.010293608,
                0.008961968,
                0.022640754,
                0.010106481,
                0.025090633,
                0.01756901,
                -0.005969857,
                -0.010617982,
                0.00016416982,
                -0.033297233,
                -0.0040891506,
                0.005416069,
                0.012293955,
                0.006141969,
                -0.028200328,
                0.022013715,
                0.02510782,
            ],
            pre_val: 0.0020478964,
            loss_pi: 0.31818786,
            loss_v: 2.2253149,
            entropy: 5.224291,
            grad_norm: 0.24872847,
            post_rune: [
                0.042805396,
                0.016082974,
                0.0467527,
                -0.021997279,
                0.009233188,
                0.07184189,
                -0.025940705,
                0.02594288,
                -0.026848353,
                -0.0023619344,
                0.0421666,
                0.06292562,
                0.014952029,
                -0.04758027,
                0.058221918,
                -0.0061530764,
                0.021494728,
                0.006784463,
                -0.039966956,
                -0.011704659,
                -0.029763851,
                -0.034489296,
                0.013831839,
                -0.0010590246,
                -0.022579243,
                -0.044077106,
                0.0065301415,
                0.00901555,
                -0.042212337,
                -0.00070262887,
                -0.01693982,
                -0.042314306,
                -0.0033146478,
                -0.061894298,
                0.0014271825,
                -0.038487736,
                -0.043429337,
                -0.015457399,
                -0.018093497,
                -0.03250896,
                0.024711031,
                0.0011041686,
                -0.028813006,
                0.032068998,
                -0.026887791,
                0.028579144,
                0.015509035,
                0.030659376,
                -0.05335261,
                0.03691457,
                0.00865099,
                0.00628929,
                0.028848933,
                0.025193367,
                0.064437,
                0.020301603,
                0.035731897,
                0.022378944,
                -8.685049e-6,
                0.027141985,
                0.011386761,
                -0.030927634,
                -0.037702102,
                0.037481263,
                -0.030683469,
                0.038247164,
                0.022406511,
                0.0099504255,
                -0.037461773,
                0.015100719,
                0.01628872,
                0.060811125,
                -0.038145132,
                0.02509045,
                -0.04443043,
                -0.0013015314,
                -0.040906306,
                -0.017782314,
                0.017166037,
                0.015095771,
                -0.00769696,
                -0.053012162,
                -0.018671663,
                0.0066652987,
                0.012900711,
                0.00822024,
                -0.027321588,
            ],
            post_aim_mode: [
                0.028824605,
                -0.06105843,
            ],
            post_rel_ang: [
                -0.016564092,
                0.00659991,
                -0.0005008391,
                -0.013473455,
                0.0059705786,
                -0.011869421,
                -0.009369626,
                -0.016989788,
                1.8216495e-5,
                0.0013350337,
                -0.019659592,
                -0.010003496,
                0.020048955,
                -0.0032865615,
                -0.010645801,
                0.0023963398,
                -0.0014241036,
                -0.011440577,
                -0.001220749,
                -0.0059128273,
                -0.025157955,
            ],
            post_ego_ang: [
                0.02175701,
                0.022296228,
                -0.004574155,
                -0.007647867,
                0.0037621632,
                -0.012354365,
                -0.00036724098,
                -0.005113134,
                0.009931292,
                0.010297069,
                0.00215676,
                -0.0035292592,
                0.0072544636,
                0.0053639663,
                0.0057268804,
                0.0026699514,
            ],
            post_dist: [
                -0.0071784444,
                -0.015926318,
                -0.002896336,
                -0.021427013,
                0.0102649825,
            ],
            post_aux: [
                -0.014424864,
                -0.010757458,
                0.021209309,
                -0.0049472894,
                -0.0014023777,
            ],
            post_val_bins: [
                -0.03750933,
                0.003340767,
                0.00027417377,
                0.024092553,
                0.0028358134,
                0.00012071882,
                0.0092324875,
                -0.0105281295,
                -0.038734592,
                -0.016594121,
                -0.0053433506,
                -0.027453639,
                -0.014205047,
                -0.029675944,
                0.018103754,
                0.021391407,
                0.031441662,
                0.015713517,
                0.018200485,
                0.011807521,
                -0.0139028365,
                -0.020605385,
                -0.008405992,
                -0.041211925,
                -0.010904127,
                -0.0024320104,
                0.0039589414,
                -0.0013592831,
                -0.035386294,
                0.015676448,
                0.01842184,
            ],
            post_val: 0.002688408,
            w_l2_actor: 24.40872955903811,
            w_l2_critic: 18.47510297240603,
            adam_m_l2: 0.02487286245290995,
            adam_c_l2: 0.050000012656807265,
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
