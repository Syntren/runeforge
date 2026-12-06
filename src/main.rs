#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use clap::Parser;
use runeforge::bench::{run_benchmarks, BenchConfig};
use runeforge::render::run_app;

#[derive(Parser, Debug)]
#[command(
    name = "runeforge",
    version,
    about = "RuneForge: 2D Deep RL Mage Arena with Dual-Hand 40-Rune Magic & Elemental Physics"
)]
struct Cli {
    /// Run reproducible headless benchmarks instead of launching the GUI
    #[arg(long)]
    bench: bool,

    /// Number of measured runs per benchmark scenario
    #[arg(long, default_value_t = 5)]
    runs: usize,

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
    } else {
        if let Err(err) = run_app(cli.seed) {
            eprintln!("RuneForge application error: {err}");
            std::process::exit(1);
        }
    }
}
