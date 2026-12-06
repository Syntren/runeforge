use crate::rl::{
    build_observation_into, compute_action_mask, sensei_action, ActionMask, DualHandAction,
    PolicyNet, RlConfig, Transition, HIDDEN_DIM, OBS_DIM,
};
use crate::runes::{Grimoire, OffHandMode, Rune, SpellFormula};
use crate::sim::{
    ArenaMode, Biome, MageInput, ParticleKind, SimState, Weather, FIXED_DT, WORLD_H, WORLD_W,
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
    let p95_idx = ((n as f64 * 0.95).ceil() as usize).saturating_sub(1).min(n - 1);
    let p95 = samples[p95_idx];
    (median, p95)
}

fn chaos_grimoire(idx: usize) -> Grimoire {
    match idx % 4 {
        0 => Grimoire {
            name: "Chaos-Pyro".to_string(),
            slots: [
                SpellFormula::new(vec![Rune::Bolt, Rune::Amplify, Rune::Fire, Rune::OnHit, Rune::Aoe, Rune::Shatter]),
                SpellFormula::new(vec![Rune::Beam, Rune::Fire, Rune::OnHit, Rune::Delay, Rune::Earth]),
                SpellFormula::new(vec![Rune::Bolt, Rune::Split, Rune::Wind, Rune::OnHit, Rune::ForcePush]),
                SpellFormula::new(vec![Rune::SelfCast, Rune::Duration, Rune::Shield, Rune::Reflect]),
            ],
        },
        1 => Grimoire {
            name: "Chaos-Storm".to_string(),
            slots: [
                SpellFormula::new(vec![Rune::Bolt, Rune::Split, Rune::Water, Rune::OnHit, Rune::Aoe, Rune::Ice]),
                SpellFormula::new(vec![Rune::Beam, Rune::Amplify, Rune::Lightning, Rune::Chain, Rune::ManaDrain]),
                SpellFormula::new(vec![Rune::Bolt, Rune::Accelerate, Rune::Lightning, Rune::OnHit, Rune::Siphon]),
                SpellFormula::new(vec![Rune::SelfCast, Rune::Duration, Rune::Reflect]),
            ],
        },
        2 => Grimoire {
            name: "Chaos-Alch".to_string(),
            slots: [
                SpellFormula::new(vec![Rune::Orb, Rune::Aoe, Rune::Acid, Rune::Pulse, Rune::Shatter]),
                SpellFormula::new(vec![Rune::Zone, Rune::Duration, Rune::GravityWell, Rune::OnExpire, Rune::Fire]),
                SpellFormula::new(vec![Rune::Bolt, Rune::Bounce, Rune::Ice, Rune::OnHit, Rune::Water]),
                SpellFormula::new(vec![Rune::SelfCast, Rune::Heal, Rune::Cleanse]),
            ],
        },
        _ => Grimoire {
            name: "Chaos-Grav".to_string(),
            slots: [
                SpellFormula::new(vec![Rune::Bolt, Rune::Homing, Rune::Earth, Rune::OnHit, Rune::Fire, Rune::Shatter]),
                SpellFormula::new(vec![Rune::Orb, Rune::GravityWell, Rune::OnExpire, Rune::ForcePush]),
                SpellFormula::new(vec![Rune::Bolt, Rune::Pierce, Rune::Fire, Rune::OnHit, Rune::Wind]),
                SpellFormula::new(vec![Rune::SelfCast, Rune::Shield, Rune::Cleanse]),
            ],
        },
    }
}

fn bench_arena_chaos_4m(seed: u64, ticks: usize) -> f64 {
    let mut sim = SimState::new(seed, ArenaMode::Sandbox, Biome::GrandMageSpire);
    for i in 0..4 {
        sim.mages[i].set_grimoire(chaos_grimoire(i));
    }
    let mut inputs = [MageInput::default(); 4];
    let t0 = Instant::now();
    for _ in 0..ticks {
        for i in 0..4 {
            // Keep mages alive for full 4000-tick chaos stress
            if !sim.mages[i].alive {
                sim.mages[i].alive = true;
                sim.mages[i].hp = 250.0;
                sim.mages[i].x = 700.0 + (i as f32) * 550.0;
                sim.mages[i].y = 850.0;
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
    // Seed 2,800 elemental particles (Water, Fire, Acid, Lava)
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

fn bench_parallel_rollout_4m(seed: u64, total_arena_steps: usize) -> f64 {
    let num_arenas = 16usize;
    let ticks_per_arena = (total_arena_steps / num_arenas).max(1);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let policy = PolicyNet::new(&mut rng);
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
        let mut h = [[0.0_f32; HIDDEN_DIM]; 4];
        let mut obs4 = [[0.0_f32; OBS_DIM]; 4];
        let mut masks4 = [ActionMask::default(); 4];
        let mut inputs = [MageInput::default(); 4];
        for _ in 0..ticks_per_arena {
            if sim.round_over {
                *sim = SimState::new(seed + aid as u64 + sim.tick, ArenaMode::Ffa4, sim.biome);
                h = [[0.0; HIDDEN_DIM]; 4];
            }
            for slot in 0..4 {
                build_observation_into(sim, slot, &mut obs4[slot]);
                masks4[slot] = compute_action_mask(sim, slot);
            }
            let (acts, _lps, _vs, h_next) =
                policy.sample_action_batch4(&obs4, &h, &masks4, &mut local_rng);
            h = h_next;
            for slot in 0..4 {
                inputs[slot] = acts[slot].to_mage_input(sim.mages[slot].x, sim.mages[slot].y);
            }
            sim.step_with_inputs(&inputs);
        }
    });
    t0.elapsed().as_secs_f64() * 1000.0
}

fn bench_ppo_update(seed: u64) -> f64 {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut policy = PolicyNet::new(&mut rng);
    let mut batch = Vec::with_capacity(8192);
    let mask = ActionMask::default();
    let act = DualHandAction {
        aim_dx: 0.4,
        aim_dy: -0.2,
        move_dir: 2,
        jump: 0,
        main_hand: 1,
        off_hand: 1,
        is_live_rune_act: false,
        off_hand_mode: OffHandMode::Converge,
    };
    for i in 0..8192 {
        let mut obs = [0.0_f32; OBS_DIM];
        obs[i % OBS_DIM] = 0.5;
        obs[7] = 0.85;
        batch.push(Transition {
            obs,
            h_prev: [0.0; HIDDEN_DIM],
            mask,
            action: act,
            log_prob: -3.2,
            value: 0.4,
            reward: if i % 17 == 0 { 0.3 } else { -0.01 },
            done: i % 256 == 255,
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

fn run_phase_profile(seed: u64) {
    let mut sim = SimState::new(seed, ArenaMode::Sandbox, Biome::SunkenFloodedTemple);
    for i in 0..4 {
        sim.mages[i].set_grimoire(chaos_grimoire(i));
    }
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
    let policy = PolicyNet::new(&mut rng);
    let mut h = [[0.0_f32; HIDDEN_DIM]; 4];
    let mut obs = [0.0_f32; OBS_DIM];

    let steps = 500usize;
    let mut t_terrain = 0.0_f64;
    let mut t_fields = 0.0_f64;
    let mut t_particles = 0.0_f64;
    let mut t_lightning = 0.0_f64;
    let mut t_runes = 0.0_f64;
    let mut t_obs = 0.0_f64;
    let mut t_nn = 0.0_f64;

    for s in 0..steps {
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
        if s % 5 == 0 {
            sim.trigger_lightning_strike(912.0, 960.0, 10.0, Some(0));
        }
        t_lightning += t3.elapsed().as_secs_f64() * 1000.0;

        let t4 = Instant::now();
        for m in 0..4 {
            let act = sensei_action(&sim, m);
            let inp = act.to_mage_input(sim.mages[m].x, sim.mages[m].y);
            if inp.main_hand_cast == 1 {
                sim.cast_spell(m, 0, inp.off_hand_mode);
            }
            if inp.off_hand_cast == 1 {
                sim.cast_spell(m, 2, inp.off_hand_mode);
            }
        }
        sim.step_spells();
        t_runes += t4.elapsed().as_secs_f64() * 1000.0;

        let t5 = Instant::now();
        for m in 0..4 {
            build_observation_into(&sim, m, &mut obs);
            let _ = compute_action_mask(&sim, m);
        }
        t_obs += t5.elapsed().as_secs_f64() * 1000.0;

        let t6 = Instant::now();
        let obs4 = [obs; 4];
        let masks4 = [ActionMask::default(); 4];
        let (_a, _lp, _v, hn) = policy.sample_action_batch4(&obs4, &h, &masks4, &mut rng);
        h = hn;
        t_nn += t6.elapsed().as_secs_f64() * 1000.0;
        sim.time += FIXED_DT;
        let _ = (WORLD_W, WORLD_H);
    }

    let tot = (t_terrain + t_fields + t_particles + t_lightning + t_runes + t_obs + t_nn).max(1e-6);
    println!("\n--- Per-Phase Profile (avg over {steps} ticks) ---");
    for (name, v) in [
        ("terrain_grid", t_terrain),
        ("fluid_wind_fields", t_fields),
        ("particles_physics", t_particles),
        ("lightning_conductivity", t_lightning),
        ("rune_and_clash_exec", t_runes),
        ("obs_build", t_obs),
        ("nn_batch_infer", t_nn),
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
        "=== RuneForge Benchmark Suite (1 warmup + {} runs, seed={}) ===",
        cfg.runs, cfg.seed
    );

    // 1. Arena_Chaos_4M (4000 ticks)
    let mut s1 = Vec::with_capacity(cfg.runs);
    for r in 0..=cfg.runs {
        let ms = bench_arena_chaos_4m(cfg.seed, 4000);
        if r > 0 {
            s1.push(ms);
        }
    }
    let (m1, p1) = stats_ms(&mut s1);
    println!(
        "Arena_Chaos_4M      (4000 ticks): median = {:>8.2} ms | p95 = {:>8.2} ms | {:>7.0} steps/s | {:.4} ms/step",
        m1,
        p1,
        4000.0 / (m1 / 1000.0),
        m1 / 4000.0
    );

    // 2. Elemental_Stress (3000 ticks)
    let mut s2 = Vec::with_capacity(cfg.runs);
    for r in 0..=cfg.runs {
        let ms = bench_elemental_stress(cfg.seed, 3000);
        if r > 0 {
            s2.push(ms);
        }
    }
    let (m2, p2) = stats_ms(&mut s2);
    println!(
        "Elemental_Stress    (3000 ticks): median = {:>8.2} ms | p95 = {:>8.2} ms | {:>7.0} steps/s | {:.4} ms/step",
        m2,
        p2,
        3000.0 / (m2 / 1000.0),
        m2 / 3000.0
    );

    // 3. Parallel_Rollout_4M (16 arenas x 64 agents, 2000 arena-steps)
    let mut s3 = Vec::with_capacity(cfg.runs);
    for r in 0..=cfg.runs {
        let ms = bench_parallel_rollout_4m(cfg.seed, 2000);
        if r > 0 {
            s3.push(ms);
        }
    }
    let (m3, p3) = stats_ms(&mut s3);
    println!(
        "Parallel_Rollout_4M (2000 steps): median = {:>8.2} ms | p95 = {:>8.2} ms | {:>7.0} steps/s | {:.4} ms/step",
        m3,
        p3,
        2000.0 / (m3 / 1000.0),
        m3 / 2000.0
    );

    // 4. PPO_Update (8192 transitions, 4 epochs, mb=256)
    let mut s4 = Vec::with_capacity(cfg.runs);
    for r in 0..=cfg.runs {
        let ms = bench_ppo_update(cfg.seed);
        if r > 0 {
            s4.push(ms);
        }
    }
    let (m4, p4) = stats_ms(&mut s4);
    println!(
        "PPO_Update          (8192 trans): median = {:>8.2} ms | p95 = {:>8.2} ms | {:.2} ms/update",
        m4, p4, m4
    );

    run_phase_profile(cfg.seed);
}
