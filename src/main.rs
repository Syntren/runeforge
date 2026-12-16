#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use clap::Parser;
use runeforge::bench::{run_benchmarks, BenchConfig};
use runeforge::render::run_app;
use runeforge::rl::{
    find_best_checkpoint_in_dir, resolve_model_path, run_cli_arena, run_cli_eval, run_cli_migrate_v44, run_cli_migrate_v45, run_cli_migrate_v46, run_cli_training,
    CliTrainConfig, SenseiSetting, SenseiTier, TrainMode,
};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "runeforge",
    version,
    about = "RuneForge v4.6.0: Dark Arcane Visual Polish & Brain v51 (Omniscient Vision & 3-Tier Combat Drills)"
)]
struct Cli {
    /// Migrate a v46 checkpoint to v47 (POP/Unweave + 4 perception channels) preserving all weights, AdamW & SimTime
    #[arg(long = "migrate-v46", num_args = 2, value_names = ["SRC_V46", "DST_V47"])]
    migrate_v46: Option<Vec<String>>,

    /// Migrate a v45 (69-rune) checkpoint to v46 (84-rune + FieldEnc 10x10) preserving all weights & SimTime
    #[arg(long = "migrate-v45", num_args = 2, value_names = ["SRC_V45", "DST_V46"])]
    migrate_v45: Option<Vec<String>>,

    /// Migrate a v44 (45-rune) checkpoint to v45 (69-rune) preserving all weights & SimTime
    #[arg(long = "migrate-v44", num_args = 2, value_names = ["SRC_V44", "DST_V45"])]
    migrate_v44: Option<Vec<String>>,

    /// Run reproducible headless benchmarks instead of launching the GUI
    #[arg(long)]
    bench: bool,

    /// Number of measured runs per benchmark scenario
    #[arg(long, default_value_t = 5)]
    runs: usize,

    /// Direct 42-match 1v1 sparring arena between two checkpoints (7 biomes x 6: 3L + 3R, seed=42)
    #[arg(long, num_args = 2, value_names = ["MODEL_A", "MODEL_B"])]
    arena: Option<Vec<String>>,

    /// Run 50-Match Gauntlet Eval Suite (T1–T10). Optional model name (e.g. `--eval pro1` or bare `--eval` for latest/best)
    #[arg(long, alias = "eval-model", num_args = 0..=1, default_missing_value = "")]
    eval: Option<String>,

    /// Run headless CLI training on 100% CPU (auto-resumes models/autosave_latest.rfv2 unless --fresh)
    #[arg(long)]
    train: bool,

    /// Force a brand-new 4-agent session with automatic Sensei BC warmup (10k steps)
    #[arg(long)]
    fresh: bool,

    /// Print detailed end-to-end per-phase timing breakdown (ms & %) during CLI training
    #[arg(long)]
    profile_train: bool,

    /// Wall-clock training budget in minutes (e.g. `--minutes 10`)
    #[arg(long)]
    minutes: Option<u64>,

    /// Optional wall-clock training time budget in seconds (0 = unlimited until Ctrl+C unless --updates)
    #[arg(long, default_value_t = 0)]
    time_budget: u64,

    /// Optional number of PPO updates (omit to run continuously until Ctrl+C)
    #[arg(long)]
    updates: Option<usize>,

    /// Output model name or path (e.g. `pro1` -> `models/pro1.rfv2`)
    #[arg(long)]
    save: Option<String>,

    /// Existing checkpoint name or path to resume from (e.g. `pro1` -> `models/pro1.rfv2`)
    #[arg(long)]
    resume: Option<String>,

    /// Reset AdamW optimizer state when resuming (useful for fine-tuning with a new LR)
    #[arg(long)]
    reset_optimizer: bool,

    /// Supervised Behavioral Cloning (BC) samples from 10-Tier Sensei (T4–T10) before PPO
    #[arg(long, alias = "sensei-warmup")]
    bc_steps: Option<usize>,

    /// Supervised BC training epochs
    #[arg(long, default_value_t = 6)]
    bc_epochs: usize,

    /// Training arena mode: all (default mix of 1v1/2v2/FFA4/3v1 + Drills), 1v1, ffa4, 3v1, sensei, or drills
    #[arg(long, default_value = "all")]
    mode: String,

    /// Disable the 2/16 (12.5%) 3-Tier Combat Drill arenas during `--mode all` training
    #[arg(long)]
    no_drills: bool,

    /// Number of parallel arenas during CLI rollouts
    #[arg(long, default_value_t = 16)]
    envs: usize,

    /// Auto-save models/autosave_latest.rfv2 every N updates (0 disables)
    #[arg(long, default_value_t = 100)]
    autosave_every: usize,

    /// Sensei difficulty ladder: auto (default T1->T10), or 1..=10 (Novice..Sovereign)
    #[arg(long, alias = "sensei-tier", default_value = "auto")]
    sensei: String,

    /// Deterministic PRNG seed
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn main() {
    let cli = Cli::parse();
    if let Some(ref paths) = cli.migrate_v46 {
        let src = resolve_model_path(&paths[0]);
        let dst = resolve_model_path(&paths[1]);
        if let Err(err) = run_cli_migrate_v46(&src, &dst) {
            eprintln!("RuneForge v46->v47 migration error: {err}");
            std::process::exit(1);
        }
    } else if let Some(ref paths) = cli.migrate_v45 {
        let src = resolve_model_path(&paths[0]);
        let dst = resolve_model_path(&paths[1]);
        if let Err(err) = run_cli_migrate_v45(&src, &dst) {
            eprintln!("RuneForge v45->v46 migration error: {err}");
            std::process::exit(1);
        }
    } else if let Some(ref paths) = cli.migrate_v44 {
        let src = resolve_model_path(&paths[0]);
        let dst = resolve_model_path(&paths[1]);
        if let Err(err) = run_cli_migrate_v44(&src, &dst) {
            eprintln!("RuneForge migration error: {err}");
            std::process::exit(1);
        }
    } else if cli.bench {
        run_benchmarks(BenchConfig {
            runs: cli.runs.max(1),
            seed: cli.seed,
        });
    } else if let Some(ref paths) = cli.arena {
        let path_a = resolve_model_path(&paths[0]);
        let path_b = resolve_model_path(&paths[1]);
        if let Err(err) = run_cli_arena(&path_a, &path_b) {
            eprintln!("RuneForge arena error: {err}");
            std::process::exit(1);
        }
    } else if let Some(eval_arg) = cli.eval {
        let eval_path = if eval_arg.trim().is_empty() {
            let auto = PathBuf::from("models/autosave_latest.rfv2");
            if auto.is_file() {
                auto
            } else if let Some(best) = find_best_checkpoint_in_dir("models") {
                best.file_path.unwrap_or(auto)
            } else {
                eprintln!("RuneForge eval error: no checkpoints found in models/");
                std::process::exit(1);
            }
        } else {
            resolve_model_path(&eval_arg)
        };
        if let Err(err) = run_cli_eval(&eval_path) {
            eprintln!("RuneForge eval error: {err}");
            std::process::exit(1);
        }
    } else if cli.train {
        let mode = match cli.mode.to_lowercase().as_str() {
            "1v1" | "duel" | "bo3" => TrainMode::Bo3_1v1,
            "ffa4" | "ffa" | "4m" => TrainMode::Ffa4,
            "3v1" | "1v3" | "boss" | "boss3v1" => TrainMode::Boss3v1,
            "sensei" | "vs-sensei" | "vssensei" => TrainMode::VsSensei,
            "drills" | "drill" => TrainMode::Drills,
            _ => TrainMode::All,
        };
        let auto_latest = PathBuf::from("models/autosave_latest.rfv2");
        let resume_path = if cli.fresh {
            None
        } else if let Some(ref r) = cli.resume {
            Some(resolve_model_path(r))
        } else if auto_latest.is_file() {
            println!("[CLI] Auto-resuming from models/autosave_latest.rfv2 (pass --fresh to start anew)");
            Some(auto_latest.clone())
        } else {
            None
        };
        let save_path = match cli.save {
            Some(ref s) => resolve_model_path(s),
            None => auto_latest,
        };
        // Smart default BC warmup: 10,000 steps on fresh start unless explicitly overridden
        let bc_steps = match cli.bc_steps {
            Some(n) => n,
            None => {
                if resume_path.is_none() {
                    10_000
                } else {
                    0
                }
            }
        };
        let time_budget_secs = cli
            .minutes
            .map(|m| m.saturating_mul(60))
            .unwrap_or(cli.time_budget);
        let updates = cli.updates;

        let sensei_setting = match cli.sensei.to_lowercase().as_str() {
            "1" | "t1" | "novice" => SenseiSetting::Fixed(SenseiTier::T1Novice),
            "2" | "t2" | "apprentice" => SenseiSetting::Fixed(SenseiTier::T2Apprentice),
            "3" | "t3" | "adept" => SenseiSetting::Fixed(SenseiTier::T3Adept),
            "4" | "t4" | "battlemage" => SenseiSetting::Fixed(SenseiTier::T4Battlemage),
            "5" | "t5" | "elementalist" => SenseiSetting::Fixed(SenseiTier::T5Elementalist),
            "6" | "t6" | "tactician" => SenseiSetting::Fixed(SenseiTier::T6Tactician),
            "7" | "t7" | "archmage" => SenseiSetting::Fixed(SenseiTier::T7Archmage),
            "8" | "t8" | "mythic" | "mythic-weaver" => SenseiSetting::Fixed(SenseiTier::T8MythicWeaver),
            "9" | "t9" | "grandmaster" => SenseiSetting::Fixed(SenseiTier::T9Grandmaster),
            "10" | "t10" | "sovereign" => SenseiSetting::Fixed(SenseiTier::T10Sovereign),
            _ => SenseiSetting::Auto,
        };
        let cfg = CliTrainConfig {
            updates,
            time_budget_secs,
            profile_train: cli.profile_train,
            save_path,
            resume_path,
            reset_optimizer: cli.reset_optimizer,
            bc_steps,
            bc_epochs: cli.bc_epochs.max(1),
            mode,
            envs: cli.envs.max(1),
            autosave_every: cli.autosave_every,
            seed: cli.seed,
            sensei: sensei_setting,
            drills_enabled: !cli.no_drills,
        };
        if let Err(err) = run_cli_training(cfg) {
            eprintln!("RuneForge CLI training error: {err}");
            std::process::exit(1);
        }
    } else if let Err(err) = run_app(cli.seed) {
        eprintln!("RuneForge application error: {err}");
        std::process::exit(1);
    }
}
