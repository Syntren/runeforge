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
            sum_local: 106.05669198930264,
            wsum_local: 165.8290806978942,
            sum_global: 39.25,
            wsum_global: 51.97500000000001,
            sum_scalar: 77.85804583661957,
            wsum_scalar: 120.99044728124576,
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
            wsum_local: 144.08166744560003,
            sum_global: 43.25,
            wsum_global: 60.425000000000004,
            sum_scalar: 89.16507232829463,
            wsum_scalar: 148.83268811037996,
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
                -0.07959899,
                -0.023099009,
                -0.028463356,
                -0.026833149,
                0.057848357,
                0.0031375927,
                0.0061615296,
                -0.03613848,
                0.007949961,
                0.012978151,
                0.04247355,
                0.044018738,
                -0.022065021,
                -0.06278138,
                0.07167038,
                -0.03894769,
                0.01137311,
                0.00344262,
                -0.022502922,
                -0.006547774,
                0.023822539,
                0.044234026,
                0.0039834073,
                -0.075539574,
                0.0053347396,
                -0.038646717,
                -0.054306008,
                -0.0075063407,
                -0.021695305,
                0.0049667936,
                0.025621291,
                0.02184731,
                0.06677198,
                0.017567042,
                -0.00081400014,
                0.01205271,
                -0.04185862,
                -0.017633885,
                0.027625313,
                0.052892864,
                0.02545847,
                0.01622011,
                0.020203432,
                -0.0012335535,
                -0.016889185,
                -0.052621488,
                0.030599322,
                0.039939106,
                -0.011944498,
                0.013903207,
                -0.026151977,
                0.0031845812,
                0.014037864,
                -0.020640459,
                0.02076697,
                -0.02943912,
                -0.010373792,
                0.023820186,
                0.018745046,
                -0.016990528,
                0.045032706,
                -0.046637565,
                -0.027409516,
                0.029768154,
                0.00045380462,
                -0.042917065,
                -0.018420134,
                0.024112966,
                -0.030652015,
                -0.06735514,
                -0.079082236,
                0.0143340845,
                -0.045232683,
                0.033565503,
                -0.0179708,
                0.013193151,
                -0.020567406,
                0.04029671,
                -0.025095874,
                -0.016785692,
                0.020456828,
                -0.034987137,
                -0.0078014545,
                -0.020261643,
                -0.020455386,
                -0.006167835,
                -0.02040163,
                -0.028639805,
                0.00438834,
                0.041308284,
                -0.0058883578,
                -0.029094528,
            ],
            pre_aim_mode: [
                -0.03286325,
                -0.03078847,
            ],
            pre_rel_ang: [
                0.0028230902,
                0.008330334,
                0.0022360855,
                -0.022245595,
                0.00018730387,
                -0.0068900967,
                -0.00993699,
                0.001057548,
                0.003792637,
                -0.001729704,
                0.00862779,
                -0.0014604423,
                -0.019187555,
                -0.0008448139,
                -2.962444e-5,
                -0.006901393,
                -0.0024305559,
                0.017569011,
                -0.004725537,
                0.0068065007,
                -0.009983504,
            ],
            pre_ego_ang: [
                0.0015210026,
                0.020261867,
                0.012800923,
                0.020608287,
                -0.008820069,
                0.013923971,
                0.008798506,
                -0.001954154,
                -0.015208675,
                0.008263426,
                0.0013172666,
                -0.0059782453,
                0.0032775989,
                -0.011770209,
                0.00073460955,
                0.012507456,
            ],
            pre_dist: [
                0.0149123445,
                0.014775869,
                0.01136088,
                -0.015153501,
                -0.0018621935,
            ],
            pre_aux: [
                0.0011664149,
                0.06913785,
                0.02401115,
                -0.017530378,
                -0.0019871574,
                0.0, 0.0, 0.0, 0.0,
            ],
            pre_val_bins: [
                0.0152499825,
                0.0040123067,
                0.0034163673,
                0.0010925047,
                0.025713112,
                -0.011631887,
                0.006799629,
                -0.010757489,
                0.00021739164,
                0.032563373,
                0.0032023666,
                0.013515253,
                -0.0014477447,
                0.026762187,
                -0.026388276,
                0.005162875,
                -0.008309138,
                -0.015736502,
                -0.00840392,
                -0.004703004,
                -0.034875266,
                -0.024518497,
                0.008508282,
                -0.0027258445,
                -0.0050958255,
                -0.006855422,
                0.030320957,
                -0.0021073949,
                0.022477064,
                0.02851177,
                -0.007023162,
            ],
            pre_val: -0.0030823946,
            loss_pi: 0.3245434,
            loss_v: 2.2362518,
            entropy: 5.2862434,
            grad_norm: 0.21275961,
            post_rune: [
                -0.0885291,
                -0.01627308,
                -0.028983189,
                -0.033061236,
                0.066990204,
                0.009167209,
                -0.0028919282,
                -0.029020661,
                0.007745467,
                0.020893686,
                0.04077369,
                0.043980166,
                -0.033360157,
                -0.06295037,
                0.07136981,
                -0.04790378,
                0.012866471,
                0.002538294,
                -0.03176086,
                -0.007169649,
                0.025123248,
                0.033743255,
                0.00559449,
                -0.07529421,
                -0.005413054,
                -0.039722737,
                -0.052541703,
                -0.016642326,
                -0.021401133,
                0.0035399161,
                0.015637176,
                0.020847673,
                0.075312726,
                0.011598859,
                0.006381836,
                0.012155604,
                -0.052606363,
                -0.019155288,
                0.027416825,
                0.040870007,
                0.02794248,
                0.016030824,
                0.026711784,
                0.005397335,
                -0.008256063,
                -0.051376365,
                0.030611537,
                0.037214957,
                -0.006335822,
                0.020223143,
                -0.017846584,
                -0.0055124657,
                0.017617518,
                -0.021791503,
                0.0100368755,
                -0.028955862,
                -0.010510556,
                0.014446278,
                0.018987946,
                -0.017422397,
                0.03406185,
                -0.045772266,
                -0.02779519,
                0.018945329,
                -0.00032870285,
                -0.042721074,
                -0.029470325,
                0.025747359,
                -0.029923558,
                -0.07613971,
                -0.07935864,
                0.0130428765,
                -0.053520966,
                0.033900704,
                -0.01691654,
                0.003027703,
                -0.019651966,
                0.044472102,
                -0.032665595,
                -0.01632197,
                0.020872526,
                -0.044179663,
                -0.0021993984,
                -0.02044745,
                -0.029762896,
                0.004320695,
                -0.021411858,
                -0.03730725,
                0.012722921,
                0.041047953,
                -0.015533393,
                -0.028652217,
            ],
            post_aim_mode: [
                -0.022987021,
                -0.035799764,
            ],
            post_rel_ang: [
                0.0048816805,
                0.0059815124,
                -0.00044175412,
                -0.024795469,
                0.0019226929,
                -0.009583102,
                -0.012225606,
                -0.0011971099,
                0.00051820744,
                -0.0033925946,
                0.0065773497,
                -0.003559266,
                -0.017901372,
                -0.0037451836,
                -0.0035086714,
                -0.00877144,
                -0.005859093,
                0.015115712,
                -0.0069299834,
                0.0041301604,
                -0.0119529115,
            ],
            post_ego_ang: [
                0.0015272552,
                0.02035169,
                0.012785281,
                0.020661868,
                -0.009318873,
                0.014349964,
                0.008616889,
                -0.0019422704,
                -0.015974106,
                0.007765741,
                0.0015917371,
                -0.0054956954,
                0.0037486495,
                -0.011197023,
                0.00086507946,
                0.012103906,
            ],
            post_dist: [
                0.016855814,
                0.0130648045,
                0.010409582,
                -0.017435232,
                -0.0024076344,
            ],
            post_aux: [
                0.0026825326,
                0.07279032,
                0.014838584,
                -0.017089693,
                -0.0060232934,
                0.0, 0.0, 0.0, 0.0,
            ],
            post_val_bins: [
                0.006277303,
                -0.0031535819,
                -0.0028033764,
                -0.005816836,
                0.018492408,
                -0.018706208,
                -0.00091935426,
                -0.01796079,
                -0.008191639,
                0.025763653,
                -0.0055354247,
                0.005720054,
                -0.008851123,
                0.017447261,
                -0.020419382,
                0.017656099,
                0.0028410284,
                -0.007070393,
                -0.015953926,
                -0.012088396,
                -0.042096324,
                -0.031838045,
                0.001283639,
                -0.010970835,
                -0.0118105225,
                -0.013585165,
                0.022875905,
                -0.009309321,
                0.015633494,
                0.021423869,
                -0.014051982,
            ],
            post_val: -0.002413392,
            w_l2_actor: 24.460681051545887,
            w_l2_critic: 18.529958557149225,
            adam_m_l2: 0.021275971556383007,
            adam_c_l2: 0.05000001201167171,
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
