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
                0.0061647776,
                0.009624173,
                0.072105855,
                -0.008333794,
                -0.024632445,
                -0.0072468193,
                0.006061716,
                -0.042167757,
                -0.01950612,
                -0.009006493,
                -0.037640747,
                -0.015116979,
                -0.058529906,
                -0.03492646,
                -0.033837046,
                0.00024349988,
                -0.03997367,
                0.041960716,
                0.004078986,
                0.017829474,
                0.008631678,
                0.052591957,
                -0.016939843,
                -0.056542985,
                0.014409533,
                -0.040999386,
                -0.0071666483,
                -0.005065798,
                0.01208319,
                -0.036505915,
                0.006546545,
                -0.013882327,
                -0.035366997,
                -0.0029039443,
                0.041936588,
                0.020754874,
                0.010672324,
                0.020404369,
                0.02723905,
                -0.029657794,
                -0.030404096,
                0.08024271,
                0.0142281875,
                0.04230155,
                0.018014248,
                -0.015683668,
                -0.015370381,
                -0.02044092,
                0.017661124,
                -0.0042463955,
                0.031513564,
                0.0072041918,
                -0.011593169,
                0.010251841,
                -0.001664456,
                0.017333534,
                0.007548934,
                0.0011810041,
                -0.01622885,
                -0.012039713,
                0.0024223372,
                -0.045115553,
                -0.018227652,
                -0.028351087,
                -0.02836766,
                -0.036003187,
                -0.031985,
                0.018234951,
                0.013052785,
                0.008264421,
                0.004876144,
                -0.014757406,
                0.02207859,
                -0.018315211,
                -0.036263615,
                -0.0027696863,
                0.020737361,
                -7.074699e-5,
                -0.016616484,
                0.033723854,
                0.015541768,
                -0.022635756,
                0.023915937,
                0.0076057743,
                0.010607146,
                0.023884932,
                -0.03750012,
                0.0007327348,
                0.05530442,
                -0.007583908,
                -0.007774232,
                0.04360538,
            ],
            pre_aim_mode: [
                -0.027211413,
                -0.03265556,
            ],
            pre_rel_ang: [
                0.005838665,
                0.0019992392,
                0.010739567,
                0.011121297,
                0.0067497957,
                0.0070200246,
                -0.0021133684,
                -0.0017678081,
                -0.006589867,
                -0.0022286954,
                -0.012211608,
                0.009783857,
                -0.013507654,
                -0.018279618,
                -0.0067888256,
                0.005467341,
                -0.009581737,
                0.0027825942,
                0.005461747,
                0.016326895,
                -0.003501568,
            ],
            pre_ego_ang: [
                0.0042495197,
                0.01081226,
                0.004922569,
                -0.010134551,
                -0.001231553,
                0.01690856,
                0.003219626,
                -0.005271075,
                0.003954683,
                -0.009343432,
                -0.0072456924,
                0.009966567,
                0.011653012,
                0.020141518,
                -0.0074780956,
                0.017327331,
            ],
            pre_dist: [
                0.008653294,
                -0.0021441476,
                -0.015471792,
                -0.004881007,
                0.006841623,
            ],
            pre_aux: [
                -0.023016986,
                -0.009504493,
                0.0023874287,
                0.041437928,
                -0.037538044,
                -0.02849736,
                0.030368194,
                -0.011169077,
                -0.0038007665,
            ],
            pre_val_bins: [
                -0.0015996033,
                -0.022205207,
                -0.01800721,
                0.0022965241,
                0.00815977,
                -0.0124254245,
                -0.020579446,
                0.018214481,
                -0.004895346,
                0.009225988,
                -0.025511026,
                0.024581593,
                0.011758136,
                -0.029714081,
                0.013162105,
                -0.013554445,
                -0.023940638,
                0.02022238,
                -0.018189844,
                0.015909925,
                -0.014539333,
                -0.0073850835,
                -0.0017641205,
                0.003624281,
                0.013021219,
                0.036793552,
                -0.020114223,
                -0.023324551,
                -0.036615588,
                0.019311653,
                -0.022349093,
            ],
            pre_val: 0.00016701221,
            loss_pi: 0.32575238,
            loss_v: 2.234787,
            entropy: 5.286535,
            grad_norm: 0.21384104,
            post_rune: [
                0.00045751646,
                0.018727493,
                0.073191226,
                -0.013257059,
                -0.02246961,
                -0.005704494,
                -0.0007556194,
                -0.041442543,
                -0.019390116,
                -0.008846071,
                -0.036687627,
                -0.014534658,
                -0.065579034,
                -0.03485696,
                -0.033447336,
                -0.0070330272,
                -0.039049044,
                0.041632608,
                -0.003828598,
                0.017342359,
                0.007354103,
                0.047312837,
                -0.01600467,
                -0.056753863,
                0.009805947,
                -0.041678976,
                -0.008233426,
                -0.010191796,
                0.011992477,
                -0.036786243,
                0.0015372946,
                -0.01563637,
                -0.032133292,
                -0.006966023,
                0.044243615,
                0.021231782,
                0.0062086717,
                0.021175742,
                0.02688979,
                -0.0324413,
                -0.027833967,
                0.081515364,
                0.01547666,
                0.046792585,
                0.026343778,
                -0.0148350345,
                -0.015369613,
                -0.021266643,
                0.020662736,
                0.001801127,
                0.03775866,
                0.001481549,
                -0.0039922073,
                0.011088841,
                -0.007648451,
                0.016560514,
                0.008487055,
                -0.0046519334,
                -0.016927937,
                -0.012695901,
                -0.002461559,
                -0.044489197,
                -0.01870181,
                -0.03322624,
                -0.027980635,
                -0.03517487,
                -0.037867963,
                0.019895945,
                0.01280971,
                0.0014811505,
                0.0041962257,
                -0.014465459,
                0.017064003,
                -0.018789232,
                -0.035126515,
                -0.007779372,
                0.021266412,
                0.0015467023,
                -0.024687316,
                0.034040798,
                0.016018607,
                -0.028811947,
                0.023107713,
                0.011955377,
                0.004186022,
                0.03205318,
                -0.037558034,
                -0.0026932848,
                0.06021322,
                -0.0077343006,
                -0.013045516,
                0.04222376,
            ],
            post_aim_mode: [
                -0.025405737,
                -0.034927838,
            ],
            post_rel_ang: [
                0.0057770694,
                0.0008980686,
                0.009476032,
                0.010075257,
                0.007551685,
                0.0062367665,
                -0.003504499,
                -0.0027425997,
                -0.0062062973,
                -0.0037812141,
                -0.013394806,
                0.008615471,
                -0.013151673,
                -0.019709252,
                -0.0072440063,
                0.0043506203,
                -0.010627537,
                0.001773815,
                0.0040129554,
                0.014945159,
                -0.0050868704,
            ],
            post_ego_ang: [
                0.004540148,
                0.010687802,
                0.0052660345,
                -0.010295996,
                -0.0014841813,
                0.016922856,
                0.0036012297,
                -0.0053598536,
                0.0037063383,
                -0.009288758,
                -0.0074213212,
                0.009913448,
                0.011497259,
                0.020299284,
                -0.0073091574,
                0.017235393,
            ],
            post_dist: [
                0.008909106,
                -0.0035504738,
                -0.014858037,
                -0.0063414397,
                0.0075068106,
            ],
            post_aux: [
                -0.028825352,
                -0.016937139,
                0.010842942,
                0.037752874,
                -0.033259526,
                -0.026973696,
                0.029877309,
                -0.0040213633,
                -0.015773475,
            ],
            post_val_bins: [
                -0.0044849627,
                -0.027079176,
                -0.022669794,
                -0.0028623056,
                0.0039330786,
                -0.016489869,
                -0.024477808,
                0.015021746,
                -0.011380469,
                0.0051897997,
                -0.028776951,
                0.020290308,
                0.0076599894,
                -0.03442484,
                0.01914837,
                -0.0031979673,
                -0.014885288,
                0.024480563,
                -0.021768246,
                0.0106421,
                -0.017442683,
                -0.010294962,
                -0.006146771,
                -0.0019702755,
                0.009679393,
                0.032851163,
                -0.023181666,
                -0.027250838,
                -0.03955521,
                0.01717434,
                -0.024686288,
            ],
            post_val: 0.0012543201,
            w_l2_actor: 24.482068176669237,
            w_l2_critic: 18.50869326747915,
            adam_m_l2: 0.0213841148765745,
            adam_c_l2: 0.05000001258006573,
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

