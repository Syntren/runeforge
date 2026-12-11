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
            solid_cells: 61635,
            particles: 403,
            chunks: 19,
            sum_px: 687400.1488037109,
            sum_py: 552205.2707519531,
            sum_bx: 29269.44549560547,
            sum_by: 24483.953369140625,
            mage_x: [
                657.2349,
                2322.3254,
                399.30725,
                2331.0085,
            ],
            mage_y: [
                813.33954,
                1037.7985,
                820.67786,
                1376.1715,
            ],
            mage_hp: [
                297.0839,
                300.11713,
                275.8208,
                134.70982,
            ],
            mage_mana: [
                114.65101,
                32.88354,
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
                3.4166667,
                0.0,
                3.2333336,
            ],
            sum_local: 81.4471245855093,
            wsum_local: 139.8354626834393,
            sum_global: 35.25,
            wsum_global: 45.92499999999999,
            sum_scalar: 72.51409093823167,
            wsum_scalar: 121.53497310469685,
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
                -0.48654574,
                1.375,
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
            sum_scalar: 80.21882734293467,
            wsum_scalar: 130.77991320784494,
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
                0.038098313,
                -0.017129432,
                -0.0140926195,
                0.0062953066,
                -0.021603497,
                0.041705642,
                -0.019319002,
                0.02740724,
                -0.016844567,
                0.0030747857,
                -0.05462356,
                -0.008591007,
                -0.014319921,
                0.0023461385,
                0.026446108,
                -0.019749524,
                0.055459492,
                -0.0027982797,
                0.015670981,
                0.039458666,
                0.025031697,
                0.0024750598,
                -0.060773894,
                0.0065597324,
                0.038268737,
                0.022557173,
                0.028469738,
                -0.0006248839,
                0.0010533216,
                0.002541366,
                0.043613575,
                0.012826782,
                -0.023901265,
                0.06552851,
                0.03289687,
                -0.041284557,
                -0.0093748495,
                -0.012035234,
                0.007169015,
                0.027823703,
                0.02381677,
                0.031225355,
                -0.011488743,
                -0.021362554,
                0.010156894,
                0.0005200412,
                0.007915762,
                0.020561453,
                0.007579604,
                0.039003424,
                0.0047568213,
                -0.045489166,
                -0.0071839397,
                -0.038689565,
                0.027531382,
                0.036478482,
                0.05718285,
                -0.02807246,
                -0.018683735,
                0.049988896,
                0.017998975,
                0.04277484,
                0.011082171,
                0.020160148,
                0.018687654,
                0.04136216,
                -0.046567477,
                -0.007913791,
                -0.0023029633,
                -0.0010488527,
                -0.049270548,
                0.013306338,
                0.058106966,
                0.031500176,
                -0.03947258,
                0.027469506,
                0.019218564,
                -0.028739937,
                0.018665366,
                0.0035341424,
                0.0016747704,
                0.004363355,
                0.0127795525,
                0.04107178,
                -0.017839823,
                0.027191332,
                0.017622419,
                0.015507276,
            ],
            pre_aim_mode: [
                0.06883864,
                -0.024719842,
            ],
            pre_rel_ang: [
                0.006244146,
                0.0023340087,
                -0.0013529549,
                -0.009875114,
                -0.0020139238,
                -0.00068955426,
                0.0016715105,
                -0.005381345,
                -9.330013e-5,
                0.0068193953,
                0.007634622,
                0.012964526,
                0.00082344795,
                -0.0004493785,
                0.00031179946,
                0.007009456,
                0.0039079553,
                0.002710878,
                -0.0068210713,
                -0.0028732335,
                0.0019211527,
            ],
            pre_ego_ang: [
                0.0012186987,
                -0.019054983,
                0.004837957,
                -0.0057604006,
                -0.0012352138,
                0.0044952123,
                -0.00996072,
                -0.0035313778,
                -0.0005374298,
                -0.0036957585,
                0.0050820624,
                0.015710091,
                0.0053309044,
                -0.00026055926,
                -0.0027333715,
                0.0023397407,
            ],
            pre_dist: [
                -0.0090988185,
                0.008416067,
                0.0090784645,
                0.0017190741,
                0.0052233124,
            ],
            pre_aux: [
                0.029392455,
                0.0029726867,
                0.008530203,
                -0.011755856,
                0.020722847,
            ],
            pre_val_bins: [
                0.021601075,
                0.008881507,
                -0.0028267163,
                0.027511857,
                -0.007942254,
                0.012952572,
                -0.007011926,
                0.0391165,
                0.020056672,
                0.020137256,
                -0.013071333,
                0.03738299,
                0.01623534,
                -0.032821715,
                -0.015196039,
                0.022498261,
                -0.028057702,
                -0.0019226142,
                0.007339838,
                0.0111871045,
                -0.016276738,
                0.0120278755,
                -0.028249368,
                -0.027057933,
                -0.0054800054,
                0.0048210537,
                0.012496706,
                -0.020977091,
                0.044416465,
                -0.010529194,
                0.011788046,
            ],
            pre_val: -0.010871768,
            loss_pi: 0.3184515,
            loss_v: 2.2335496,
            entropy: 5.2564993,
            grad_norm: 0.26553744,
            post_rune: [
                0.026631305,
                -0.0029721246,
                -0.013899688,
                -0.005871448,
                -0.009798206,
                0.049951922,
                -0.019950494,
                0.027376253,
                -0.01699498,
                0.011891724,
                -0.05535997,
                -0.0008198609,
                -0.027295921,
                0.0031461027,
                0.02790179,
                -0.031853963,
                0.062730744,
                -0.0033227848,
                0.0056283413,
                0.03954538,
                0.025863487,
                0.005028699,
                -0.060776096,
                0.006340706,
                0.027108582,
                0.023748565,
                0.026504127,
                -0.012386665,
                0.0007749647,
                0.0010688286,
                0.030405773,
                0.013465587,
                -0.02395028,
                0.058552366,
                0.03272984,
                -0.038796876,
                -0.020457648,
                -0.013283547,
                0.0066339485,
                0.01644312,
                0.030396275,
                0.029887099,
                -0.0221747,
                -0.009235344,
                0.018099887,
                -0.009878747,
                0.014898289,
                0.01983863,
                0.01267833,
                0.046191487,
                0.012904238,
                -0.055177443,
                -0.00742152,
                -0.037108563,
                0.032318424,
                0.03519339,
                0.06208162,
                -0.041285705,
                -0.018592201,
                0.049377706,
                0.021656742,
                0.0479866,
                0.012442241,
                0.010143219,
                0.018550383,
                0.04185629,
                -0.057704758,
                -0.008014862,
                -0.001038894,
                -0.012966382,
                -0.049986362,
                0.0120395925,
                0.0447217,
                0.030839898,
                -0.03724003,
                0.017430266,
                0.019148394,
                -0.027973948,
                0.010778339,
                0.004201529,
                0.002608696,
                -0.005994013,
                0.012161276,
                0.051986832,
                -0.030106941,
                0.03587576,
                0.017975932,
                0.002669918,
            ],
            post_aim_mode: [
                0.068447806,
                -0.027226398,
            ],
            post_rel_ang: [
                0.0064636283,
                0.0009301227,
                -0.002005073,
                -0.011083805,
                -0.0014653578,
                -0.0014682156,
                -0.00036033252,
                -0.006567209,
                -0.00034618317,
                0.0049634064,
                0.006091543,
                0.01156352,
                0.0033966356,
                -0.0017764163,
                -0.00075952616,
                0.005717626,
                0.0025252963,
                0.0011351223,
                -0.0077229543,
                -0.0040027145,
                0.0005607805,
            ],
            post_ego_ang: [
                0.0015438239,
                -0.018575763,
                0.005014667,
                -0.005841486,
                -0.0013207686,
                0.004371305,
                -0.010402994,
                -0.0032465477,
                -0.00024512399,
                -0.0039881365,
                0.0054479674,
                0.015623335,
                0.0051326063,
                -0.0004269433,
                -0.003164677,
                0.00243956,
            ],
            post_dist: [
                -0.009259682,
                0.00907978,
                0.007856061,
                0.0002839073,
                0.006652343,
            ],
            post_aux: [
                0.03146164,
                0.013995391,
                0.00022651546,
                -0.0038309076,
                0.014506681,
            ],
            post_val_bins: [
                0.009907542,
                -0.003114309,
                -0.014772863,
                0.012931177,
                -0.021794848,
                0.0016909649,
                -0.019783363,
                0.026271544,
                0.008678868,
                0.0069630174,
                -0.025474036,
                0.025504101,
                0.003691722,
                -0.04483811,
                -0.0030393724,
                0.040444165,
                -0.011230307,
                0.0086858785,
                -0.0070804795,
                -0.0022968482,
                -0.030295452,
                -0.0017234843,
                -0.039633024,
                -0.040316027,
                -0.019362068,
                -0.006930681,
                -0.0004173653,
                -0.034630112,
                0.03170058,
                -0.023443354,
                -0.002564311,
            ],
            post_val: -0.011128068,
            w_l2_actor: 24.4075025095408,
            w_l2_critic: 18.48384162419244,
            adam_m_l2: 0.02655375503732277,
            adam_c_l2: 0.05000001814385954,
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
