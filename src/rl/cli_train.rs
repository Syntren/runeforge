use crate::rl::{LeagueManager, TrainMode};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct CliTrainConfig {
    pub updates: usize,
    pub save_path: PathBuf,
    pub resume_path: Option<PathBuf>,
    pub reset_optimizer: bool,
    pub sensei_warmup_steps: usize,
    pub mode: TrainMode,
    pub envs: usize,
    pub autosave_every: usize,
    pub seed: u64,
}

pub fn run_cli_training(cfg: CliTrainConfig) -> Result<(), String> {
    let mut league = LeagueManager::new(8, cfg.seed);
    league.train_mode = cfg.mode;

    if let Some(ref resume_p) = cfg.resume_path {
        let meta = league.load_and_resume_from_path(resume_p, cfg.reset_optimizer)?;
        league.train_mode = cfg.mode;
        println!(
            "[CLI] Resumed '{}' ({:?}) | Gen {} | {} steps | {} updates | Elo {:.0} | reset_opt={}",
            meta.name,
            meta.kind,
            league.generation,
            league.total_env_steps,
            league.ppo_updates,
            meta.elo,
            cfg.reset_optimizer
        );
    } else {
        println!(
            "[CLI] Starting fresh RuneForge v2.0.1 training | mode={:?} | envs={} | updates={} | save={}",
            cfg.mode,
            cfg.envs,
            cfg.updates,
            cfg.save_path.display()
        );
    }

    if cfg.sensei_warmup_steps > 0 {
        let steps_per_ep = 150usize;
        let episodes = (cfg.sensei_warmup_steps / steps_per_ep).max(1);
        println!(
            "[CLI] Running Sensei Warmup ({} episodes x {} steps)...",
            episodes, steps_per_ep
        );
        league.run_sensei_warmup(episodes, steps_per_ep);
        println!(
            "[CLI] Sensei Warmup done | total_steps={} | policy_loss={:.4}",
            league.total_env_steps, league.last_ppo_stats.policy_loss
        );
    }

    // Install graceful Ctrl+C handler
    let interrupted = Arc::new(AtomicBool::new(false));
    let flag_clone = interrupted.clone();
    let _ = ctrlc::set_handler(move || {
        flag_clone.store(true, Ordering::SeqCst);
        eprintln!("\n[CLI] SIGINT received — finishing current update and saving checkpoint...");
    });

    let t_start = Instant::now();
    let envs = cfg.envs.max(1);
    let steps_per_arena = 80usize;

    for u in 1..=cfg.updates {
        let t0 = Instant::now();
        league.run_parallel_training_round(envs, steps_per_arena);
        let dt = t0.elapsed().as_secs_f64().max(1e-4);
        let sps = (envs * steps_per_arena) as f64 / dt;

        let top_idx = league.top_agent_index();
        let top_elo = league.agents[top_idx].elo;
        let mean_len = if league.total_live_casts > 0 {
            league.total_live_spell_len as f64 / league.total_live_casts as f64
        } else {
            0.0
        };

        if u == 1 || u % 5 == 0 || u == cfg.updates || interrupted.load(Ordering::SeqCst) {
            println!(
                "[Update {:>4}/{}] Gen {:>3} | Steps {:>8} | {:>6.0} steps/s | TopElo {:>6.1} | PLoss {:>7.4} | VLoss {:>7.4} | MaxRunes {} | AvgSpell {:.2}",
                u,
                cfg.updates,
                league.generation,
                league.total_env_steps,
                sps,
                top_elo,
                league.last_ppo_stats.policy_loss,
                league.last_ppo_stats.value_loss,
                league.curriculum_max_runes(),
                mean_len
            );
        }

        if cfg.autosave_every > 0 && u % cfg.autosave_every == 0 {
            if let Err(e) = league.autosave_default() {
                eprintln!("[CLI] Autosave warning: {e}");
            }
        }

        if interrupted.load(Ordering::SeqCst) {
            break;
        }
    }

    // Evaluate final winrate vs Sensei v2
    let wr_sensei = league.evaluate_vs_sensei(4);
    league.last_sensei_winrate = wr_sensei;

    // Save requested checkpoint
    let save_name = cfg
        .save_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("cli_trained")
        .to_string();
    league.save_full_league_rfv2(
        &save_name,
        &format!("CLI trained ({:?}, {} updates)", cfg.mode, league.ppo_updates),
        &cfg.save_path,
    )?;
    let _ = league.autosave_default();

    let top_runes = league.top_used_runes(5);
    let top_runes_str: Vec<String> = top_runes
        .iter()
        .map(|(r, c)| format!("{}({})", r.name(), c))
        .collect();
    let top_elo = league.agents[league.top_agent_index()].elo;

    println!("\n=== RuneForge v2.0.1 CLI Training Summary ===");
    println!("  Saved checkpoint : {}", cfg.save_path.display());
    println!("  Elapsed          : {:.2} s", t_start.elapsed().as_secs_f64());
    println!("  Generation       : {}", league.generation);
    println!("  PPO Updates      : {}", league.ppo_updates);
    println!("  Total Env Steps  : {}", league.total_env_steps);
    println!("  Top Elo          : {:.1}", top_elo);
    println!("  Winrate vs Sensei: {:.1}%", wr_sensei * 100.0);
    println!(
        "  Top-5 Runes      : {}",
        if top_runes_str.is_empty() {
            "none yet".to_string()
        } else {
            top_runes_str.join(", ")
        }
    );

    Ok(())
}
