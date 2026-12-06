mod compare;
mod e2e;

use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser)]
#[command(name = "asset-tools", about = "Asset pipeline and E2E verification tools")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Render two headless modes and output brightness/diff stats + preview.png
    Compare(compare::CompareArgs),
    /// Run end-to-end unit, asset, and headless parity checks
    E2e(e2e::E2eArgs),
}

fn find_repo_root() -> Result<PathBuf, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("Failed to get cwd: {e}"))?;
    for dir in cwd.ancestors() {
        if dir.join("Cargo.toml").is_file() && dir.join("assets").is_dir() {
            return Ok(dir.to_path_buf());
        }
    }
    Err("Could not locate repository root (missing Cargo.toml + assets/)".to_string())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let repo_root = match find_repo_root() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let res = match cli.command {
        Commands::Compare(args) => compare::run(args, &repo_root),
        Commands::E2e(args) => e2e::run(args, &repo_root),
    };

    if let Err(e) = res {
        eprintln!("Error: {e}");
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
