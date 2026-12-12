mod align;
mod assert_seamless;
mod compare;
mod e2e;
mod glb;
mod optimize_3d;
mod optimize_impostors;
mod world;

use std::{path::PathBuf, process::ExitCode};

use clap::{Parser, Subcommand};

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
	/// Align GLB meshes uniformly along Y so global min Y == 0
	Align(align::AlignArgs),
	/// Assert hexagonal mangrove tile GLBs are geometrically seamless
	AssertSeamless(assert_seamless::AssertSeamlessArgs),
	/// Optimize assets/source/*.glb into assets/3d/*.glb using glb-opt
	#[command(name = "optimize-3d")]
	Optimize3d(optimize_3d::Optimize3dArgs),
	/// Optimize 3D .glb assets into impostors by trimming small triangles and compacting
	OptimizeImpostors(optimize_impostors::OptimizeImpostorsArgs),
	/// Build a procedural world from params and report connectivity, fallbacks, and class mix
	#[command(name = "validate-world")]
	ValidateWorld(world::ValidateWorldArgs),
	/// Dump biome mask channels (savanna/shelf/mud) to PNGs for tuning
	#[command(name = "dump-biome")]
	DumpBiome(world::DumpBiomeArgs),
	/// Report bab archetype coverage (missing derived signatures, unused
	/// variants) and river-mouth-to-sea connections for a built world
	#[command(name = "bab-coverage")]
	BabCoverage(world::BabCoverageArgs),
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
		},
	};

	let res = match cli.command {
		Commands::Compare(args) => compare::run(args, &repo_root),
		Commands::E2e(args) => e2e::run(args, &repo_root),
		Commands::Align(args) => align::run(args, &repo_root),
		Commands::AssertSeamless(args) => assert_seamless::run(args, &repo_root),
		Commands::Optimize3d(args) => optimize_3d::run(args, &repo_root),
		Commands::OptimizeImpostors(args) => optimize_impostors::run(args, &repo_root),
		Commands::ValidateWorld(args) => world::validate(args, &repo_root),
		Commands::DumpBiome(args) => world::dump_biome(args, &repo_root),
		Commands::BabCoverage(args) => world::bab_coverage(args, &repo_root),
	};

	if let Err(e) = res {
		eprintln!("Error: {e}");
		ExitCode::FAILURE
	} else {
		ExitCode::SUCCESS
	}
}
