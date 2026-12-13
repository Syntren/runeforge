pub mod golden_trace;

use crate::rl::{
    build_spatial_observation_cached, compute_live_action_mask, fill_arena_global_grid,
    pool_spatial_features, sensei_action, DualHandAction, LiveActionMask, RlConfig,
    SpatialGRUActorCritic, SpatialObservation, TransitionV2, CRITIC_DIM_V2, GLOBAL_FLAT,
    GRU_DIM_V2, SPATIAL_POOL_DIM,
};
use crate::sim::{
    ArenaMode, Biome, MageInput, ParticleKind, SimState, Weather, FIXED_DT,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
pub struct BenchConfig {
    pub runs: usize,
    pub seed: u64,
}

fn stats_ms(samples: &mut [f64]) -> (f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let median = samples[n / 2];
    let p95_idx = ((n as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let p95 = samples[p95_idx];
    (median, p95)
}

fn bench_arena_chaos_4m(seed: u64, ticks: usize) -> f64 {
    let mut sim = SimState::new(seed, ArenaMode::Sandbox, Biome::GrandMageSpire);
    sim.max_live_buffer_len = crate::runes::MAX_SPELL_RUNES;
    let mut inputs = [MageInput::default(); 4];
    let t0 = Instant::now();
    for _ in 0..ticks {
        for i in 0..4 {
            if !sim.mages[i].alive {
                sim.mages[i].alive = true;
                sim.mages[i].hp = sim.mages[i].max_hp();
                let (sx, sy) = sim
                    .terrain
                    .find_safe_spawn(700.0 + (i as f32) * 550.0, 950.0, 18.0);
                sim.mages[i].x = sx;
                sim.mages[i].y = sy;
            }
            let act = sensei_action(&sim, i);
            inputs[i] = act.to_mage_input(sim.mages[i].x, sim.mages[i].y);
        }
        sim.step_with_inputs(&inputs);
    }
    t0.elapsed().as_secs_f64() * 1000.0
}

fn bench_elemental_stress(seed: u64, ticks: usize) -> f64 {
    let mut sim = SimState::new(seed, ArenaMode::Sandbox, Biome::SunkenFloodedTemple);
    sim.weather = Weather::Windstorm;
    for i in 0..2800 {
        let kind = match i % 4 {
            0 => ParticleKind::Water,
            1 => ParticleKind::Fire,
            2 => ParticleKind::Acid,
            _ => ParticleKind::Lava,
        };
        let x = 300.0 + ((i * 73) % 2600) as f32;
        let y = 400.0 + ((i * 41) % 900) as f32;
        sim.fields.spawn_particle(
            x,
            y,
            ((i % 11) as f32 - 5.0) * 30.0,
            -40.0,
            20.0,
            kind,
            0,
        );
    }
    let mut debris = Vec::new();
    let t0 = Instant::now();
    for t in 0..ticks {
        if t % 20 == 0 {
            let cx = 600.0 + ((t * 97) % 2000) as f32;
            let cy = 950.0 + ((t * 31) % 350) as f32;
            sim.terrain.carve_crater(cx, cy, 24.0, 50, &mut debris);
            debris.clear();
            sim.trigger_lightning_strike(912.0, 960.0, 18.0, Some(0));
            sim.fields.add_wind_impulse(cx, cy, 140.0, 380.0, -180.0, 120.0);
        }
        sim.step();
    }
    t0.elapsed().as_secs_f64() * 1000.0
}

fn bench_parallel_rollout_bo3(seed: u64, total_arena_steps: usize) -> f64 {
    let num_arenas = 16usize;
    let ticks_per_arena = (total_arena_steps / num_arenas).max(1);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let policy = SpatialGRUActorCritic::new(&mut rng);
    let mut arenas: Vec<SimState> = (0..num_arenas)
        .map(|i| {
            SimState::new(
                seed + i as u64,
                ArenaMode::Ffa4,
                Biome::ALL[i % Biome::ALL.len()],
            )
        })
        .collect();

    let t0 = Instant::now();
    arenas.par_iter_mut().enumerate().for_each(|(aid, sim)| {
        let mut local_rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ (aid as u64 * 0x9E3779B9));
        let mut h = [[0.0_f32; GRU_DIM_V2]; 4];
        let mut obs: [SpatialObservation; 4] = std::array::from_fn(|_| SpatialObservation::default());
        let mut masks = [LiveActionMask::default(); 4];
        let mut inputs = [MageInput::default(); 4];
        for _ in 0..ticks_per_arena {
            if sim.round_over {
                *sim = SimState::new(seed + aid as u64 + sim.tick, ArenaMode::Ffa4, sim.biome);
            }
            let mut shared_global = [0.0_f32; GLOBAL_FLAT];
            fill_arena_global_grid(sim, &mut shared_global);
            for slot in 0..4 {
                build_spatial_observation_cached(sim, slot, false, 0, 0, &shared_global, &mut obs[slot]);
                masks[slot] = compute_live_action_mask(sim, slot);
            }
            let (acts, _lps, _vs, h_next) =
                policy.sample_action_batch4(&obs, &h, &masks, &mut local_rng);
            h = h_next;
            for slot in 0..4 {
                inputs[slot] = acts[slot].to_mage_input(sim.mages[slot].x, sim.mages[slot].y);
            }
            sim.step_with_inputs(&inputs);
        }
    });
    t0.elapsed().as_secs_f64() * 1000.0
}

fn bench_ppo_update_v2(seed: u64) -> f64 {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut policy = SpatialGRUActorCritic::new(&mut rng);
    let mut batch = Vec::with_capacity(8192);
    let mut mask = LiveActionMask::default();
    for i in 0..15 {
        mask.rune[i] = true;
    }
    let act = DualHandAction {
        aim_dx: 0.4,
        aim_dy: -0.2,
        move_dir: 2,
        jump: 0,
        rune_act: 5,
        is_live_rune_act: true,
    };
    for i in 0..8192 {
        let mut scalar = [0.0_f32; crate::rl::SCALAR_OBS_DIM];
        scalar[i % crate::rl::SCALAR_OBS_DIM] = 0.5;
        let mut pool = [0.0_f32; SPATIAL_POOL_DIM];
        pool[i % SPATIAL_POOL_DIM] = 0.3;
        batch.push(TransitionV2 {
            spatial_pool: pool,
            scalar,
            rune_buf_ids: [0; crate::rl::RUNE_BUF_SLOTS],
            rune_state: [0.0; crate::rl::RUNE_STATE_DIM],
            priv_critic: [0.0; crate::rl::PRIV_CRITIC_DIM],
            h_prev: [0.0; GRU_DIM_V2],
            h_prev_critic: [0.0; CRITIC_DIM_V2],
            mask,
            action: act,
            log_prob: -4.2,
            value: 0.4,
            reward: if i % 17 == 0 { 0.3 } else { -0.01 },
            done: i % 256 == 255,
            terminated: i % 256 == 255,
            truncated: false,
            bootstrap_value: 0.0,
            aim_active: i % 8 == 0,
            aim_mode: 0,
            aim_ang_bin: 10,
            aim_dist_bin: 2,
            advantage: 0.0,
            ret: 0.0,
            precomputed_gae: false,
            step_dmg_signal: 0.0,
        });
    }
    let cfg = RlConfig {
        epochs: 4,
        minibatch_size: 256,
        ..Default::default()
    };
    let t0 = Instant::now();
    let stats = policy.ppo_update(&batch, &cfg);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    std::hint::black_box(stats);
    ms
}

fn run_phase_profile_v2(seed: u64) {
    let mut sim = SimState::new(seed, ArenaMode::Sandbox, Biome::SunkenFloodedTemple);
    for i in 0..1200 {
        let kind = match i % 4 {
            0 => ParticleKind::Water,
            1 => ParticleKind::Fire,
            2 => ParticleKind::Acid,
            _ => ParticleKind::Lava,
        };
        sim.fields.spawn_particle(
            400.0 + ((i * 59) % 2400) as f32,
            500.0 + ((i * 29) % 800) as f32,
            0.0,
            0.0,
            20.0,
            kind,
            0,
        );
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let policy = SpatialGRUActorCritic::new(&mut rng);
    let mut h = [[0.0_f32; GRU_DIM_V2]; 4];
    let mut obs: [SpatialObservation; 4] = std::array::from_fn(|_| SpatialObservation::default());
    let mut pooled = [0.0_f32; SPATIAL_POOL_DIM];

    let steps = 400usize;
    let mut t_terrain = 0.0_f64;
    let mut t_fields = 0.0_f64;
    let mut t_particles = 0.0_f64;
    let mut t_spatial_grid = 0.0_f64;
    let mut t_mask = 0.0_f64;
    let mut t_spatial_enc = 0.0_f64;
    let mut t_gru_heads = 0.0_f64;

    for _ in 0..steps {
        let t0 = Instant::now();
        sim.terrain.step_cellular();
        t_terrain += t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        sim.fields.step_fields(FIXED_DT, sim.weather, sim.time);
        t_fields += t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        sim.fields.step_particles(FIXED_DT, &mut sim.terrain);
        t_particles += t2.elapsed().as_secs_f64() * 1000.0;

        let t3 = Instant::now();
        let mut shared_global = [0.0_f32; GLOBAL_FLAT];
        fill_arena_global_grid(&sim, &mut shared_global);
        for m in 0..4 {
            build_spatial_observation_cached(&sim, m, false, 0, 0, &shared_global, &mut obs[m]);
        }
        t_spatial_grid += t3.elapsed().as_secs_f64() * 1000.0;

        let t4 = Instant::now();
        let mut masks = [LiveActionMask::default(); 4];
        for m in 0..4 {
            masks[m] = compute_live_action_mask(&sim, m);
        }
        t_mask += t4.elapsed().as_secs_f64() * 1000.0;

        let t5 = Instant::now();
        for m in 0..4 {
            pool_spatial_features(&obs[m], &mut pooled);
        }
        t_spatial_enc += t5.elapsed().as_secs_f64() * 1000.0;

        let t6 = Instant::now();
        let (_acts, _lps, _vs, hn) = policy.sample_action_batch4(&obs, &h, &masks, &mut rng);
        h = hn;
        t_gru_heads += t6.elapsed().as_secs_f64() * 1000.0;
        sim.time += FIXED_DT;
    }

    let tot = (t_terrain + t_fields + t_particles + t_spatial_grid + t_mask + t_spatial_enc + t_gru_heads).max(1e-6);
    println!("\n--- Per-Phase Profile v2.0 (avg over {steps} ticks, 4 mages) ---");
    for (name, v) in [
        ("terrain_grid", t_terrain),
        ("fluid_wind_fields", t_fields),
        ("particles_physics", t_particles),
        ("spatial_grid_build", t_spatial_grid),
        ("grammar_masking", t_mask),
        ("spatial_encoder_fwd", t_spatial_enc),
        ("gru_and_heads_fwd", t_gru_heads),
    ] {
        println!(
            "  {:<24} {:>8.4} ms/step  ({:>5.1}%)",
            name,
            v / steps as f64,
            (v / tot) * 100.0
        );
    }
}

pub fn run_benchmarks(cfg: BenchConfig) {
    println!(
        "=== RuneForge v2.0 Benchmark Suite (1 warmup + {} runs, seed={}) ===",
        cfg.runs, cfg.seed
    );

    let mut s1 = Vec::with_capacity(cfg.runs);
    for r in 0..=cfg.runs {
        let ms = bench_arena_chaos_4m(cfg.seed, 4000);
        if r > 0 {
            s1.push(ms);
        }
    }
    let (m1, p1) = stats_ms(&mut s1);
    println!(
        "Arena_Chaos_4M       (4000 ticks): median = {:>8.2} ms | p95 = {:>8.2} ms | {:>7.0} steps/s | {:.4} ms/step",
        m1, p1, 4000.0 / (m1 / 1000.0), m1 / 4000.0
    );

    let mut s2 = Vec::with_capacity(cfg.runs);
    for r in 0..=cfg.runs {
        let ms = bench_elemental_stress(cfg.seed, 3000);
        if r > 0 {
            s2.push(ms);
        }
    }
    let (m2, p2) = stats_ms(&mut s2);
    println!(
        "Elemental_Stress     (3000 ticks): median = {:>8.2} ms | p95 = {:>8.2} ms | {:>7.0} steps/s | {:.4} ms/step",
        m2, p2, 3000.0 / (m2 / 1000.0), m2 / 3000.0
    );

    let mut s3 = Vec::with_capacity(cfg.runs);
    for r in 0..=cfg.runs {
        let ms = bench_parallel_rollout_bo3(cfg.seed, 2000);
        if r > 0 {
            s3.push(ms);
        }
    }
    let (m3, p3) = stats_ms(&mut s3);
    println!(
        "Parallel_Rollout_Bo3 (2000 steps): median = {:>8.2} ms | p95 = {:>8.2} ms | {:>7.0} steps/s | {:.4} ms/step",
        m3, p3, 2000.0 / (m3 / 1000.0), m3 / 2000.0
    );

    let mut s4 = Vec::with_capacity(cfg.runs);
    for r in 0..=cfg.runs {
        let ms = bench_ppo_update_v2(cfg.seed);
        if r > 0 {
            s4.push(ms);
        }
    }
    let (m4, p4) = stats_ms(&mut s4);
    println!(
        "PPO_Update_v2        (8192 trans): median = {:>8.2} ms | p95 = {:>8.2} ms | {:.2} ms/update",
        m4, p4, m4
    );

    run_phase_profile_v2(cfg.seed);
}
