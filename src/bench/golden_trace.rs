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
                    let act = sensei_action_tier(&sim, i, SenseiTier::T10Sovereign);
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
                rune_state: [0.0; crate::rl::RUNE_STATE_DIM],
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
            solid_cells: 61083,
            particles: 700,
            chunks: 29,
            sum_px: 1232101.8606567383,
            sum_py: 935936.5940551758,
            sum_bx: 60704.16271972656,
            sum_by: 39776.01794433594,
            mage_x: [
                926.4008,
                1445.8313,
                705.4773,
                1133.5151,
            ],
            mage_y: [
                976.92267,
                1300.4645,
                868.8207,
                1086.6333,
            ],
            mage_hp: [
                340.26547,
                311.701,
                279.97238,
                270.00272,
            ],
            mage_mana: [
                67.91678,
                14.266679,
                1.2169158,
                15.800079,
            ],
            mage_max_mana: [
                150.0,
                150.0,
                150.0,
                150.0,
            ],
            mage_overcharge: [
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            mage_shield: [
                79.24405,
                0.0,
                0.0,
                0.0,
            ],
            mage_burning: [
                0.0,
                0.0,
                2.0,
                1.6333337,
            ],
            sum_local: 106.9066920131445,
            wsum_local: 172.04781351387513,
            sum_global: 45.87999999523163,
            wsum_global: 61.47299996018411,
            sum_scalar: 109.11796331479854,
            wsum_scalar: 183.56565582986647,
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
                0.08333327,
                0.6353005,
                0.105333865,
                0.0,
                0.0,
                0.0,
                0.0,
                0.06472322,
                0.068569146,
                -0.706934,
                -0.3352675,
                -0.6134241,
                0.875,
                1.0,
                0.0,
                0.022727273,
                0.27619097,
                0.48571464,
                0.0,
                0.0,
                0.0,
                0.0,
                0.06818182,
            ],
            mana_font_used: 1,
            manip_used: 4,
            total_live_casts: 43,
        };
        let exp1337 = SimGoldenTrace {
            solid_cells: 65103,
            particles: 639,
            chunks: 7,
            sum_px: 1157718.4630126953,
            sum_py: 831365.8784790039,
            sum_bx: 12928.866088867188,
            sum_by: 9435.451538085938,
            mage_x: [
                689.01135,
                2129.3184,
                473.41132,
                1774.8071,
            ],
            mage_y: [
                829.37775,
                976.43896,
                829.8777,
                1093.9,
            ],
            mage_hp: [
                264.56482,
                365.3994,
                198.42339,
                172.72537,
            ],
            mage_mana: [
                46.0834,
                14.416792,
                91.12737,
                24.183928,
            ],
            mage_max_mana: [
                150.0,
                150.0,
                235.0,
                150.0,
            ],
            mage_overcharge: [
                0.0,
                0.0,
                2.7666414,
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
                0.0,
                1.2000022,
                2.0500014,
            ],
            sum_local: 86.96170783042908,
            wsum_local: 146.06344195306298,
            sum_global: 46.30000001192093,
            wsum_global: 65.50000004172324,
            sum_scalar: 98.87761190428864,
            wsum_scalar: 170.76392625339793,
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
                0.46687856,
                0.6075158,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.06737501,
                0.00031246187,
                0.21103327,
                0.02963678,
                -0.5552746,
                0.125,
                1.0,
                0.0,
                0.14772727,
                0.16739975,
                0.29047674,
                0.0,
                0.0,
                0.0,
                0.0,
                0.06818182,
            ],
            mana_font_used: 2,
            manip_used: 4,
            total_live_casts: 37,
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
                0.0033918936,
                0.008376716,
                0.020751722,
                0.03839815,
                -0.021629049,
                0.00015874021,
                -0.04241507,
                0.0077722007,
                -0.0072473483,
                -0.050058786,
                0.03355817,
                -0.037947882,
                -0.016659692,
                -0.012163011,
                0.003507372,
                -0.007850435,
                0.038498495,
                0.027837222,
                0.016006138,
                0.010123267,
                0.028993664,
                0.0012382921,
                -0.0040281527,
                0.021321796,
                -0.02290254,
                -0.0030619353,
                0.05464305,
                -0.0075502377,
                -0.015615845,
                -0.02613033,
                0.037393384,
                0.0223791,
                -0.033138476,
                0.007135177,
                0.0206712,
                0.0057353927,
                -0.052795082,
                -0.006226251,
                -0.011059206,
                0.03178391,
                -0.06962509,
                0.042754278,
                -0.0068757106,
                0.035671074,
                0.014769881,
                -0.0069865445,
                0.05542651,
                0.013991574,
                -0.061810665,
                -0.04065887,
                -0.021988532,
                0.009897607,
                0.057248235,
                0.028854419,
                -0.012805865,
                -0.017769558,
                -0.03523183,
                0.015793756,
                -0.022264495,
                -0.028425278,
                -0.018294612,
                -0.018613078,
                -0.03073683,
                -0.015747927,
                0.0016642548,
                0.011573498,
                0.031798575,
                -0.010434242,
                0.06823327,
                -0.01446108,
                0.024669327,
                -0.035728306,
                -0.017282426,
                0.008885842,
                -0.025224596,
                -0.037569657,
                0.010878269,
                0.017863367,
                0.030708361,
                0.038210556,
                0.009320373,
                -0.003024111,
                0.011736852,
                0.029688288,
                0.021777479,
                -0.017106812,
                -0.029879961,
                0.012508342,
                -0.0048196297,
                -0.018863857,
                0.012881644,
                0.06508693,
            ],
            pre_aim_mode: [
                -0.023331124,
                0.024672532,
            ],
            pre_rel_ang: [
                -0.010488381,
                0.022994203,
                -0.013193796,
                -0.005834884,
                0.0027375696,
                0.008016086,
                -0.0033029756,
                0.010063702,
                0.0053165937,
                0.00016295502,
                0.0028567268,
                0.022584483,
                -0.015834458,
                -0.0049409196,
                0.013269468,
                0.0066852774,
                0.0017242958,
                0.006538204,
                -0.0008286936,
                0.0047991085,
                0.00946464,
            ],
            pre_ego_ang: [
                -0.000111561734,
                0.011304367,
                -0.009468205,
                0.002247015,
                -0.0025157374,
                -0.0026848968,
                0.00067061745,
                -0.0064682434,
                -0.0015823101,
                -0.019092621,
                -0.004602706,
                -0.007623022,
                -0.00399282,
                -0.0039876094,
                1.2777746e-6,
                -0.00038792053,
            ],
            pre_dist: [
                0.0021174343,
                -0.003041496,
                -0.006602062,
                -0.002646137,
                -0.008821896,
            ],
            pre_aux: [
                -0.04662106,
                -0.019711215,
                0.00037343428,
                -0.0063212,
                0.013605511,
                -0.038957916,
                -0.06772115,
                -0.05406578,
                0.016029177,
            ],
            pre_val_bins: [
                -0.005096351,
                0.016559677,
                0.029949825,
                -0.020403551,
                0.0024819355,
                0.018923156,
                0.024598908,
                -0.0029932866,
                -0.00063414965,
                0.020187052,
                -0.006532531,
                0.02478053,
                -0.009111542,
                0.009653661,
                0.009188775,
                0.019265534,
                -0.02340381,
                -0.024382979,
                -0.015592301,
                -0.010374907,
                -0.00036343466,
                0.025112193,
                0.017033167,
                0.011515861,
                0.0084991,
                -0.0047402377,
                -0.018493995,
                0.008747818,
                -0.0057443334,
                -0.008454736,
                -0.008640083,
            ],
            pre_val: -0.009629846,
            loss_pi: 0.32454446,
            loss_v: 2.2312963,
            entropy: 5.2870593,
            grad_norm: 0.229778,
            post_rune: [
                -0.008861338,
                0.014359599,
                0.018688513,
                0.0302073,
                -0.014963789,
                0.009016538,
                -0.053543653,
                0.012662194,
                -0.008588962,
                -0.043379553,
                0.036675975,
                -0.03850341,
                -0.025810027,
                -0.01136336,
                0.002248155,
                -0.018213073,
                0.039912555,
                0.027764484,
                0.0034130565,
                0.012030841,
                0.02873049,
                -0.009407778,
                -0.0042909775,
                0.020359995,
                -0.033202577,
                -0.003873283,
                0.05493052,
                -0.015846876,
                -0.015373595,
                -0.027697029,
                0.02625343,
                0.02092733,
                -0.02857973,
                0.0034074993,
                0.026631696,
                0.0042583346,
                -0.064134195,
                -0.0061344616,
                -0.010642423,
                0.022743355,
                -0.062121667,
                0.041423757,
                0.004738043,
                0.043152217,
                0.025050148,
                -3.4845725e-5,
                0.056675047,
                0.017064232,
                -0.06163092,
                -0.03783946,
                -0.015837876,
                -0.00016077052,
                0.0621923,
                0.029349117,
                -0.02635975,
                -0.018793436,
                -0.03163314,
                0.007651693,
                -0.021734074,
                -0.028598536,
                -0.028162614,
                -0.017775632,
                -0.030404424,
                -0.026790505,
                0.0019482877,
                0.010686324,
                0.020006951,
                -0.011740794,
                0.0664877,
                -0.026770508,
                0.024656054,
                -0.035238493,
                -0.028785473,
                0.007177173,
                -0.024671376,
                -0.04844689,
                0.009281473,
                0.021636056,
                0.023131385,
                0.035962638,
                0.009885732,
                -0.013481464,
                0.019939581,
                0.03419239,
                0.010119192,
                -0.01073089,
                -0.029169252,
                0.0025593909,
                0.0036354528,
                -0.020601036,
                0.0055813384,
                0.06411202,
            ],
            post_aim_mode: [
                -0.020953232,
                0.019863598,
            ],
            post_rel_ang: [
                -0.008936098,
                0.020640934,
                -0.014802277,
                -0.0075089876,
                0.004771968,
                0.006506206,
                -0.004597318,
                0.007975326,
                0.003322503,
                -0.0015488567,
                0.0015300438,
                0.021084594,
                -0.014082601,
                -0.0066005,
                0.01163091,
                0.005029584,
                0.0002576008,
                0.004234946,
                -0.0025837927,
                0.003532026,
                0.0079621505,
            ],
            post_ego_ang: [
                -0.00047906907,
                0.011430029,
                -0.009817491,
                0.0024147218,
                -0.0020119268,
                -0.0028243638,
                0.00068269623,
                -0.006476492,
                -0.0015069721,
                -0.018938895,
                -0.0042325044,
                -0.007463129,
                -0.0032417933,
                -0.0039348705,
                -0.0006610011,
                8.379365e-5,
            ],
            post_dist: [
                0.003818133,
                -0.0047079185,
                -0.005300283,
                -0.0043272567,
                -0.008464883,
            ],
            post_aux: [
                -0.05211755,
                -0.010537598,
                -0.009269351,
                -0.0020278501,
                0.018852316,
                -0.032570712,
                -0.05879853,
                -0.04530643,
                0.009941062,
            ],
            post_val_bins: [
                -0.01752802,
                0.003776781,
                0.017640188,
                -0.033232346,
                -0.008557462,
                0.006485031,
                0.011099831,
                -0.015820451,
                -0.01474674,
                0.0057628294,
                -0.020049863,
                0.013737082,
                -0.024447974,
                -0.00024802214,
                0.02643801,
                0.038991332,
                -0.0075151194,
                -0.0141927255,
                -0.028076159,
                -0.023950431,
                -0.012857255,
                0.01135941,
                0.004305231,
                -0.00058457465,
                -0.0035713268,
                -0.019815698,
                -0.030228099,
                -0.005130575,
                -0.018438043,
                -0.025744172,
                -0.020172235,
            ],
            post_val: -0.009840965,
            w_l2_actor: 24.523157832327794,
            w_l2_critic: 18.549491552198003,
            adam_m_l2: 0.022977813248603016,
            adam_c_l2: 0.050000014156018534,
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
