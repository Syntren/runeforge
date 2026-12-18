use crate::rl::checkpoint::migrate_checkpoint_v46_to_v47;
use crate::rl::checkpoint::{format_sim_time, format_sim_time_long, migrate_checkpoint_v44_to_v45, migrate_checkpoint_v45_to_v46};
use crate::rl::{LeagueManager, SenseiSetting, TrainMode, TrainStepProfile, LEAGUE_SIZE};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct CliTrainConfig {
    pub updates: Option<usize>,
    pub time_budget_secs: u64,
    pub profile_train: bool,
    pub save_path: PathBuf,
    pub resume_path: Option<PathBuf>,
    pub reset_optimizer: bool,
    pub bc_steps: usize,
    pub bc_epochs: usize,
    pub mode: TrainMode,
    pub envs: usize,
    pub autosave_every: usize,
    pub seed: u64,
    pub sensei: SenseiSetting,
    pub drills_enabled: bool,
}


pub const DEFAULT_AUTOSAVE_PATH: &str = "models/autosave_latest.rfv2";

/// Returns `true` when `save_path` targets the default `models/autosave_latest.rfv2` checkpoint.
pub fn is_default_autosave_path(save_path: &Path) -> bool {
    let default_p = Path::new(DEFAULT_AUTOSAVE_PATH);
    if save_path == default_p {
        return true;
    }
    save_path
        .strip_prefix(".")
        .map(|p| p == default_p)
        .unwrap_or(false)
}

/// Saves a periodic CLI autosave strictly to `save_path`.
/// When `--save <custom_path>` is used, NEVER overwrites `models/autosave_latest.rfv2`.
pub fn save_cli_periodic_checkpoint(league: &LeagueManager, save_path: &Path) -> Result<(), String> {
    if is_default_autosave_path(save_path) {
        league.autosave_default()
    } else {
        let save_name = save_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("cli_trained");
        league.save_full_league_rfv2(
            save_name,
            &format!("Periodic CLI v4.7.2 autosave ({} upd)", league.ppo_updates),
            save_path,
        )
            .map(|_| ())
    }
}

pub fn run_cli_migrate_v44(src_path: &Path, dst_path: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    let rep = migrate_checkpoint_v44_to_v45(src_path, dst_path)?;
    println!(
        "[MIGRATE] v44 -> v45 ({:?}) saved to {} in {:.2}s",
        rep.kind,
        dst_path.display(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  Agents: {} | HoF: {} ({} policies migrated) | Gen {} | SimTime {} ({} ticks) | TopElo {:.1} | Tier T{} | MaxRunes {}",
        rep.agent_count,
        rep.hof_total,
        rep.hof_migrated,
        rep.generation,
        format_sim_time(rep.total_sim_ticks),
        rep.total_sim_ticks,
        rep.top_elo,
        rep.sensei_tier,
        rep.curriculum_max_runes
    );
    println!(
        "  Params transferred: {} -> {} per agent ({} total v44 params preserved bit-exact, AdamW reset, kl_anchor=None)",
        rep.old_params_per_agent,
        rep.new_params_per_agent,
        rep.total_params_transferred
    );
    Ok(())
}


pub fn run_cli_migrate_v45(src_path: &Path, dst_path: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    let rep = migrate_checkpoint_v45_to_v46(src_path, dst_path)?;
    println!(
        "[MIGRATE] v45 -> v46 ({:?}) saved to {} in {:.2}s",
        rep.kind,
        dst_path.display(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  Agents: {} | HoF: {} ({} policies migrated) | Gen {} | SimTime {} ({} ticks) | TopElo {:.1} | Tier T{} | MaxRunes {}",
        rep.agent_count,
        rep.hof_total,
        rep.hof_migrated,
        rep.generation,
        format_sim_time(rep.total_sim_ticks),
        rep.total_sim_ticks,
        rep.top_elo,
        rep.sensei_tier,
        rep.curriculum_max_runes
    );
    println!(
        "  Params transferred: {} -> {} per agent ({} total v45 params preserved bit-exact, FieldEnc 7->10 & fc_fused +12 zero-init, AdamW reset, kl_anchor=None)",
        rep.old_params_per_agent,
        rep.new_params_per_agent,
        rep.total_params_transferred
    );
    Ok(())
}

pub fn run_cli_migrate_v46(src_path: &Path, dst_path: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    let rep = migrate_checkpoint_v46_to_v47(src_path, dst_path)?;
    println!(
        "[MIGRATE] v46 -> v47 ({:?}) saved to {} in {:.2}s",
        rep.kind,
        dst_path.display(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  Agents: {} | HoF: {} ({} policies migrated) | Gen {} | SimTime {} ({} ticks) | TopElo {:.1} | Tier T{} | MaxRunes {}",
        rep.agent_count,
        rep.hof_total,
        rep.hof_migrated,
        rep.generation,
        format_sim_time(rep.total_sim_ticks),
        rep.total_sim_ticks,
        rep.top_elo,
        rep.sensei_tier,
        rep.curriculum_max_runes
    );
    println!(
        "  Params transferred: {} -> {} per agent ({} total v46 params preserved bit-exact, +4 scalars zero-init, POP bias=-1.8, AdamW preserved)",
        rep.old_params_per_agent,
        rep.new_params_per_agent,
        rep.total_params_transferred
    );
    Ok(())
}

pub fn run_cli_eval(path: &Path) -> Result<(), String> {
    let mut league = LeagueManager::new(LEAGUE_SIZE, 42);
    let meta = league.load_and_resume_from_path(path, false)?;
    let t0 = Instant::now();
    let report = league.evaluate_top_30_matches();
    report.print_report(&format!(
        "{} | Gen {} | {} steps | Sim {} | {:.2}s",
        meta.name,
        meta.generation,
        meta.total_env_steps,
        format_sim_time(meta.total_sim_ticks),
        t0.elapsed().as_secs_f64()
    ));
    Ok(())
}


pub fn run_cli_arena(path_a: &Path, path_b: &Path) -> Result<(), String> {
    let (pol_a, name_a) = crate::rl::checkpoint::load_arena_policy_any_version(path_a)?;
    let (pol_b, name_b) = crate::rl::checkpoint::load_arena_policy_any_version(path_b)?;
    let label_a = path_a
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&name_a);
    let label_b = path_b
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&name_b);
    let t0 = Instant::now();
    let report = crate::rl::league::evaluate_arena_1v1(
        &pol_a,
        label_a,
        &pol_b,
        label_b,
        16,
    );
    report.print_report(t0.elapsed().as_secs_f64());
    Ok(())
}

pub fn run_cli_training(cfg: CliTrainConfig) -> Result<(), String> {
    let mut league = LeagueManager::new(LEAGUE_SIZE, cfg.seed);
    league.train_mode = cfg.mode;
    league.drills_enabled = cfg.drills_enabled;
    league.sensei_setting = cfg.sensei;
    if let SenseiSetting::Fixed(t) = cfg.sensei {
        league.sensei_tier = t as u8;
    }

    let mode_banner = match cfg.mode {
        TrainMode::All => "all (1v1/2v2/FFA/3v1)",
        TrainMode::Bo3_1v1 => "1v1 (Duel)",
        TrainMode::Ffa4 => "ffa4 (4-Mage FFA)",
        TrainMode::VsSensei => "sensei (1v1 vs Sensei)",
        TrainMode::Boss3v1 => "3v1 (Boss/Clutch)",
        TrainMode::Drills => "3-Tier Combat Drills (Move/Sustain/Abyss)",
    };

    if let Some(ref resume_p) = cfg.resume_path {
        let meta = league.load_and_resume_from_path(resume_p, cfg.reset_optimizer)?;
        league.train_mode = cfg.mode;
        league.drills_enabled = cfg.drills_enabled;
    league.drills_enabled = cfg.drills_enabled;
        league.sensei_setting = cfg.sensei;
        if let SenseiSetting::Fixed(t) = cfg.sensei {
            league.sensei_tier = t as u8;
        }
        println!(
            "[CLI] Resumed RuneForge v4.7.2 '{}' ({:?}) | Gen {} | {} steps | {} updates | Elo {:.0} | Mode: {} | Biomes: All 7 | reset_opt={}",
            meta.name,
            meta.kind,
            league.generation,
            league.total_env_steps,
            league.ppo_updates,
            meta.elo,
            mode_banner,
            cfg.reset_optimizer
        );
    } else {
        let upd_str = if cfg.updates.is_none() && cfg.time_budget_secs == 0 {
            "unlimited (Ctrl+C)".to_string()
        } else if cfg.time_budget_secs > 0 {
            format!("{}s budget", cfg.time_budget_secs)
        } else {
            format!("{} updates", cfg.updates.unwrap_or(0))
        };
        println!(
            "[CLI] Starting fresh RuneForge v4.7.2 training | pop={} | Mode: {} | Biomes: All 7 | envs={} | {} | bc_steps={} | save={}",
            LEAGUE_SIZE,
            mode_banner,
            cfg.envs,
            upd_str,
            cfg.bc_steps,
            cfg.save_path.display()
        );
    }

    if cfg.bc_steps > 0 {
        println!(
            "[CLI] Running Universal Behavioral Cloning (BC) from 10-Tier Sensei (100% Universal T1–T10, 40% Arena-Draft + 60% Full-88, 88/88 runes, {} samples, {} epochs, Left+Right symmetric)...",
            cfg.bc_steps, cfg.bc_epochs
        );
        let t_bc = Instant::now();
        let (bc_loss, bc_acc, wr_tot, wr_l, wr_r) =
            league.run_sensei_bc_pretrain(cfg.bc_steps, cfg.bc_epochs);
        println!(
            "[CLI] BC Pretrain done in {:.2}s | BC_Loss={:.4} | Rune_Acc={:.1}% | WR vs Sensei={:.1}% (Left {:.1}% / Right {:.1}%)",
            t_bc.elapsed().as_secs_f64(),
            bc_loss,
            bc_acc * 100.0,
            wr_tot * 100.0,
            wr_l * 100.0,
            wr_r * 100.0
        );
    }

    let interrupted = Arc::new(AtomicBool::new(false));
    let flag_clone = interrupted.clone();
    let _ = ctrlc::set_handler(move || {
        flag_clone.store(true, Ordering::SeqCst);
        eprintln!("\n[CLI] SIGINT received — finishing current update and saving checkpoint...");
    });

    let t_start = Instant::now();
    let envs = cfg.envs.max(1);
    let steps_per_arena = 360usize;
    let mut agg_prof = TrainStepProfile::default();
    let max_updates = match cfg.updates {
        Some(n) => n,
        None => usize::MAX,
    };
    let mut done_updates = 0usize;

    for u in 1..=max_updates {
        if cfg.time_budget_secs > 0 && t_start.elapsed().as_secs() >= cfg.time_budget_secs {
            break;
        }
        let t0 = Instant::now();
        league.run_parallel_training_round(envs, steps_per_arena);
        let mut io_ms = 0.0_f64;
        if cfg.autosave_every > 0 && u % cfg.autosave_every == 0 {
            let tio = Instant::now();
            if let Err(e) = save_cli_periodic_checkpoint(&league, &cfg.save_path) {
                eprintln!("[CLI] Autosave warning: {e}");
            }
            io_ms = tio.elapsed().as_secs_f64() * 1000.0;
        }
        let dt = t0.elapsed().as_secs_f64().max(1e-4);
        let p = &league.last_profile;
        agg_prof.sim_step_ms += p.sim_step_ms;
        agg_prof.obs_spatial_ms += p.obs_spatial_ms;
        agg_prof.policy_fwd_ms += p.policy_fwd_ms;
        agg_prof.ppo_backward_ms += p.ppo_backward_ms;
        agg_prof.sensei_eval_ms += p.sensei_eval_ms;
        agg_prof.checkpoint_io_ms += io_ms;
        agg_prof.arena_steps += p.arena_steps;
        agg_prof.agent_steps += p.agent_steps;
        done_updates = u;

        let arena_sps = p.arena_steps as f64 / dt;
        let agent_sps = p.agent_steps as f64 / dt;
        let top_idx = league.top_agent_index();
        let top_elo = league.agents[top_idx].elo;
        let mean_len = if league.total_live_casts > 0 {
            league.total_live_spell_len as f64 / league.total_live_casts as f64
        } else {
            0.0
        };

        if u == 1
            || u % 5 == 0
            || u == max_updates
            || interrupted.load(Ordering::SeqCst)
            || (cfg.time_budget_secs > 0 && t_start.elapsed().as_secs() >= cfg.time_budget_secs)
        {
            println!(
                "[Upd {:>4}] Gen {:>3} | Sim {:>7} | T{} | {:>6.0} arena_st/s ({:>6.0} agent_st/s) | TopElo {:>6.1} | PLoss {:>7.4} | VLoss {:>7.4} | MaxRunes {} | AvgSpell {:.2}",
                u,
                league.generation,
                format_sim_time(league.total_sim_ticks),
                league.sensei_tier,
                arena_sps,
                agent_sps,
                top_elo,
                league.last_ppo_stats.policy_loss,
                league.last_ppo_stats.value_loss,
                league.curriculum_max_runes(),
                mean_len
            );
        }

        if interrupted.load(Ordering::SeqCst) {
            break;
        }
    }

    let train_elapsed = t_start.elapsed().as_secs_f64().max(1e-4);
    let e2e_arena_sps = agg_prof.arena_steps as f64 / train_elapsed;
    let e2e_agent_sps = agg_prof.agent_steps as f64 / train_elapsed;

    if cfg.profile_train {
        agg_prof.print_summary(&format!("{done_updates} updates, envs={envs}"));
    }

    // Run deterministic 50-Match Eval Suite (T1–T10, 5 matches/tier across all 7 biomes)
    let report = league.evaluate_top_30_matches();
    league.last_sensei_winrate = report.sensei_wr_50;
    league.last_sensei_wr_left = report.left_wr;
    league.last_sensei_wr_right = report.right_wr;

    let save_name = cfg
        .save_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("cli_trained")
        .to_string();
    league.save_full_league_rfv2(
        &save_name,
        &format!(
            "CLI v4.7.2 ({:?}, {} upd, WR50 {:.0}%)",
            cfg.mode,
            league.ppo_updates,
            report.sensei_wr_50 * 100.0
        ),
        &cfg.save_path,
    )?;
    let is_default_autosave = cfg.save_path == PathBuf::from("models/autosave_latest.rfv2");
    if is_default_autosave && report.sensei_wr_50 >= league.best_sensei_winrate && report.sensei_wr_50 > 0.0 {
        let _ = league.save_best_champion(report.sensei_wr_50);
    }

    let mode_tot: u64 = league.rounds_played_by_mode.iter().sum();
    let biome_tot: u64 = league.rounds_played_by_biome.iter().sum();
    let pct = |n: u64, d: u64| -> f64 {
        if d > 0 { (n as f64) * 100.0 / (d as f64) } else { 0.0 }
    };
    let heal_casts = league.rune_usage_totals[crate::runes::Rune::Heal as usize];
    let shield_casts = league.rune_usage_totals[crate::runes::Rune::Shield as usize];
    let warp_casts = league.rune_usage_totals[crate::runes::Rune::Warp as usize];
    let drill_total: u64 = league.drill_rounds_by_kind.iter().sum();

    println!("\n=== RuneForge v4.7.2 CLI Training Summary ===");
    println!("  Saved checkpoint : {}", cfg.save_path.display());
    println!("  Train Elapsed    : {:.2} s ({} updates)", train_elapsed, done_updates);
    println!(
        "  End-to-End Speed : {:.0} arena_steps/s | {:.0} agent_steps/s",
        e2e_arena_sps, e2e_agent_sps
    );
    println!("  Generation / Stp : Gen {} | {} env steps", league.generation, league.total_env_steps);
    println!("  Simulated Time   : {} ({} ticks)", format_sim_time_long(league.total_sim_ticks), league.total_sim_ticks);
    println!(
        "  Modes Played     : 1v1 {:.0}% | 2v2 {:.0}% | FFA {:.0}% | 3v1 {:.0}% ({} rounds)",
        pct(league.rounds_played_by_mode[0], mode_tot),
        pct(league.rounds_played_by_mode[1], mode_tot),
        pct(league.rounds_played_by_mode[2], mode_tot),
        pct(league.rounds_played_by_mode[3], mode_tot),
        mode_tot
    );
    println!(
        "  Biomes Played    : Spire {:.0}% | Magma {:.0}% | Temple {:.0}% | Sky {:.0}% | Vault {:.0}% | Glacier {:.0}% | Sanctum {:.0}% ({} rounds)",
        pct(league.rounds_played_by_biome[0], biome_tot),
        pct(league.rounds_played_by_biome[1], biome_tot),
        pct(league.rounds_played_by_biome[2], biome_tot),
        pct(league.rounds_played_by_biome[3], biome_tot),
        pct(league.rounds_played_by_biome[4], biome_tot),
        pct(league.rounds_played_by_biome[5], biome_tot),
        pct(league.rounds_played_by_biome[6], biome_tot),
        biome_tot
    );
    println!(
        "  Draft Rounds     : {:.1}% ({}/{})",
        pct(league.draft_rounds_played, league.total_rounds_played),
        league.draft_rounds_played,
        league.total_rounds_played
    );
    let drill_arenas = LeagueManager::adaptive_drill_arenas_for_gen(league.drill_tiers, league.drill_family_emas, league.generation);
    println!(
        "  Drill Rounds     : {:.1}% [{}/16] (Move {} T{}/{:.0}% | Sustain {} T{}/{:.0}% | Abyss {} T{}/{:.0}%)",
        pct(drill_total, league.total_rounds_played),
        drill_arenas,
        league.drill_rounds_by_kind[0],
        league.drill_tiers[0],
        league.drill_family_emas[0] * 100.0,
        league.drill_rounds_by_kind[1],
        league.drill_tiers[1],
        league.drill_family_emas[1] * 100.0,
        league.drill_rounds_by_kind[2],
        league.drill_tiers[2],
        league.drill_family_emas[2] * 100.0,
    );
    println!(
        "  Tactical / POP   : Heal {} | Shield {} | Warp {} | POP {} (total live casts: {})",
        heal_casts, shield_casts, warp_casts, league.total_pops, league.total_live_casts
    );
    report.print_report("Post-Train Top Agent");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_save_custom_path_does_not_overwrite_autosave() {
        assert!(is_default_autosave_path(Path::new("models/autosave_latest.rfv2")));
        assert!(is_default_autosave_path(Path::new("./models/autosave_latest.rfv2")));
        assert!(!is_default_autosave_path(Path::new("models/custom_exp.rfv2")));
        assert!(!is_default_autosave_path(Path::new("/tmp/runeforge_custom_test.rfv2")));

        let default_p = Path::new(DEFAULT_AUTOSAVE_PATH);
        let default_meta_before = std::fs::metadata(default_p).ok().and_then(|m| m.modified().ok());
        let default_len_before = std::fs::metadata(default_p).ok().map(|m| m.len());

        let tmp_dir = std::env::temp_dir().join("runeforge_cli_save_isolation_test");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let custom_path = tmp_dir.join("isolated_exp.rfv2");
        let _ = std::fs::remove_file(&custom_path);

        let league = LeagueManager::new(LEAGUE_SIZE, 371);
        save_cli_periodic_checkpoint(&league, &custom_path)
            .expect("Periodic save to custom path must succeed");
        assert!(custom_path.is_file(), "Custom checkpoint file must be created");

        // Verify default autosave_latest.rfv2 was NOT created or modified
        let default_meta_after = std::fs::metadata(default_p).ok().and_then(|m| m.modified().ok());
        let default_len_after = std::fs::metadata(default_p).ok().map(|m| m.len());
        assert_eq!(
            default_meta_before, default_meta_after,
            "models/autosave_latest.rfv2 mtime must remain untouched when --save <custom> is used"
        );
        assert_eq!(
            default_len_before, default_len_after,
            "models/autosave_latest.rfv2 size must remain untouched when --save <custom> is used"
        );

        let _ = std::fs::remove_file(&custom_path);
        let _ = std::fs::remove_dir(&tmp_dir);
    }
}
