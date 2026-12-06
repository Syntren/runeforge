use crate::sim::{ArenaMode, Biome, SimState};
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
pub struct BenchConfig {
    pub runs: usize,
    pub seed: u64,
}

pub fn run_benchmarks(cfg: BenchConfig) {
    println!(
        "RuneForge Benchmark Harness (runs={}, seed={})",
        cfg.runs, cfg.seed
    );
    let mut times_ms = Vec::with_capacity(cfg.runs);
    for run in 0..=cfg.runs {
        let mut sim = SimState::new(cfg.seed, ArenaMode::Ffa4, Biome::GrandMageSpire);
        let t0 = Instant::now();
        for _ in 0..4000 {
            sim.step();
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if run > 0 {
            times_ms.push(elapsed_ms);
        }
    }
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let median = times_ms[times_ms.len() / 2];
    println!(
        "Stage 1 Smoke (4000 ticks, 4-Mage): median = {:.2} ms ({:.0} steps/sec)",
        median,
        4000.0 / (median / 1000.0)
    );
}
