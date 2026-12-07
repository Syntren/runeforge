#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use clap::Parser;
use runeforge::bench::{run_benchmarks, BenchConfig};
use runeforge::render::run_app;
use runeforge::rl::{run_cli_eval, run_cli_training, CliTrainConfig, TrainMode};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "runeforge",
    version,
    about = "RuneForge v2.2.0: 2D Deep RL Mage Arena with Live 40-Rune Weaving, 2D Spatial Vision & Experimental RL Lab"
)]
struct Cli {
    /// Run reproducible headless benchmarks instead of launching the GUI
    #[arg(long)]
    bench: bool,

    /// Number of measured runs per benchmark scenario
    #[arg(long, default_value_t = 5)]
    runs: usize,

    /// Run deterministic 30-Match Eval Suite (15 Left + 15 Right across all 5 biomes vs Sensei v2)
    #[arg(long)]
    eval_model: Option<PathBuf>,

    /// Run headless CLI training / resuming on 100% CPU without launching the GUI
    #[arg(long)]
    train: bool,

    /// Print detailed end-to-end per-phase timing breakdown (ms & %) during CLI training
    #[arg(long)]
    profile_train: bool,

    /// Optional wall-clock training time budget in seconds (0 = use --updates)
    #[arg(long, default_value_t = 0)]
    time_budget: u64,

    /// Number of PPO updates to execute in CLI training mode
    #[arg(long, default_value_t = 100)]
    updates: usize,

    /// Output checkpoint path (.rfv2) for CLI training
    #[arg(long, default_value = "models/cli_trained.rfv2")]
    save: PathBuf,

    /// Existing checkpoint path (.rfv2 or .rfmodel.json) to resume training from
    #[arg(long)]
    resume: Option<PathBuf>,

    /// Reset AdamW optimizer state when resuming (useful for fine-tuning with a new LR)
    #[arg(long)]
    reset_optimizer: bool,

    /// Supervised Behavioral Cloning (BC) samples from Sighted Sensei v2 before PPO
    #[arg(long, alias = "sensei-warmup", default_value_t = 0)]
    bc_steps: usize,

    /// Supervised BC training epochs
    #[arg(long, default_value_t = 6)]
    bc_epochs: usize,

    /// Training arena mode: all (default mix of 1v1/2v2/FFA4 + HoF + Sensei), 1v1, ffa4, or sensei
    #[arg(long, default_value = "all")]
    mode: String,

    /// Number of parallel arenas during CLI rollouts
    #[arg(long, default_value_t = 16)]
    envs: usize,

    /// Auto-save models/autosave_latest.rfv2 every N updates (0 disables)
    #[arg(long, default_value_t = 25)]
    autosave_every: usize,

    /// Deterministic PRNG seed
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn main() {
    let cli = Cli::parse();
    if cli.bench {
        run_benchmarks(BenchConfig {
            runs: cli.runs.max(1),
            seed: cli.seed,
        });
    } else if let Some(eval_path) = cli.eval_model {
        if let Err(err) = run_cli_eval(&eval_path) {
            eprintln!("RuneForge eval error: {err}");
            std::process::exit(1);
        }
    } else if cli.train {
        let mode = match cli.mode.to_lowercase().as_str() {
            "1v1" | "duel" | "bo3" => TrainMode::Bo3_1v1,
            "ffa4" | "ffa" | "4m" => TrainMode::Ffa4,
            "sensei" | "vs-sensei" | "vssensei" => TrainMode::VsSensei,
            _ => TrainMode::All,
        };
        let cfg = CliTrainConfig {
            updates: cli.updates.max(1),
            time_budget_secs: cli.time_budget,
            profile_train: cli.profile_train,
            save_path: cli.save,
            resume_path: cli.resume,
            reset_optimizer: cli.reset_optimizer,
            bc_steps: cli.bc_steps,
            bc_epochs: cli.bc_epochs.max(1),
            mode,
            envs: cli.envs.max(1),
            autosave_every: cli.autosave_every,
            seed: cli.seed,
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
