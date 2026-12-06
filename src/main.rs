#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use clap::Parser;
use runeforge::bench::{run_benchmarks, BenchConfig};
use runeforge::render::run_app;
use runeforge::rl::{run_cli_training, CliTrainConfig, TrainMode};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "runeforge",
    version,
    about = "RuneForge v2.0.1: 2D Deep RL Mage Arena with Live 40-Rune Weaving, 2D Spatial Vision & CLI/GUI Training"
)]
struct Cli {
    /// Run reproducible headless benchmarks instead of launching the GUI
    #[arg(long)]
    bench: bool,

    /// Number of measured runs per benchmark scenario
    #[arg(long, default_value_t = 5)]
    runs: usize,

    /// Run headless CLI training / resuming on 100% CPU without launching the GUI
    #[arg(long)]
    train: bool,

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

    /// Optional Sensei warmup steps before PPO self-play
    #[arg(long, default_value_t = 0)]
    sensei_warmup: usize,

    /// Training arena mode: 1v1, ffa4, or sensei
    #[arg(long, default_value = "1v1")]
    mode: String,

    /// Number of parallel arenas during CLI rollouts
    #[arg(long, default_value_t = 16)]
    envs: usize,

    /// Auto-save models/autosave_league.rfv2 every N updates (0 disables)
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
    } else if cli.train {
        let mode = match cli.mode.to_lowercase().as_str() {
            "ffa4" | "ffa" | "4m" => TrainMode::Ffa4,
            "sensei" | "vs-sensei" | "vssensei" => TrainMode::VsSensei,
            _ => TrainMode::Bo3_1v1,
        };
        let cfg = CliTrainConfig {
            updates: cli.updates.max(1),
            save_path: cli.save,
            resume_path: cli.resume,
            reset_optimizer: cli.reset_optimizer,
            sensei_warmup_steps: cli.sensei_warmup,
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
