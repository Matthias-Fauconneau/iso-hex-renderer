#![feature(slice_from_ptr_range, more_float_constants)]

mod app;
mod cli;
mod headless;
mod modes;
mod renderer;
mod world;

use std::path::{Path, PathBuf};

use clap::Parser;
use notify::{EventKind, RecursiveMode, Watcher};
use ui::{Result, new_trigger, run_with_trigger_and_gpu, trigger};
use app::App;
use cli::CliConfig;
use headless::run_headless;
use world::{
	DEFAULT_WORLD_PARAMS_PATH, DEFAULT_WORLD_RADIUS, build_river_grid, generate_limestone_decal_rgba, generate_mangrove_mud_decal_rgba, generate_sand_shelf_decal_rgba, generate_seagrass_decal_rgba, generate_swale_decal_rgba, generate_turf_algae_decal_rgba, print_used_tiles,
};

fn main() -> Result {
	let cfg = CliConfig::parse();

	if cfg.list_tiles {
		let cells = build_river_grid(DEFAULT_WORLD_RADIUS);
		print_used_tiles(&cells);
		return Ok(());
	}

	if let Some(ref out_dir) = cfg.export_decals {
		std::fs::create_dir_all(out_dir)?;
		let decals: [(&str, Vec<u8>); 12] = [
			("limestone_01", generate_limestone_decal_rgba(256, 256, 0xC04A_A001)),
			("limestone_02", generate_limestone_decal_rgba(256, 256, 0xC04A_B002)),
			("swale_01", generate_swale_decal_rgba(256, 256, 0x5A1E_A001)),
			("swale_02", generate_swale_decal_rgba(256, 256, 0x5A1E_B002)),
			("mangrove_mud_01", generate_mangrove_mud_decal_rgba(256, 256, 0xE0D1_A001)),
			("mangrove_mud_02", generate_mangrove_mud_decal_rgba(256, 256, 0xE0D1_B002)),
			("sand_shelf_01", generate_sand_shelf_decal_rgba(256, 256, 0x5A4D_A001)),
			("sand_shelf_02", generate_sand_shelf_decal_rgba(256, 256, 0x5A4D_B002)),
			("turf_algae_01", generate_turf_algae_decal_rgba(256, 256, 0x70AF_A001)),
			("turf_algae_02", generate_turf_algae_decal_rgba(256, 256, 0x70AF_B002)),
			("seagrass_01", generate_seagrass_decal_rgba(256, 256, 0x5EA6_A001)),
			("seagrass_02", generate_seagrass_decal_rgba(256, 256, 0x5EA6_B002)),
		];
		for (name, rgba) in decals {
			let img = image::RgbaImage::from_raw(256, 256, rgba).ok_or("Invalid decal buffer size")?;
			img.save(out_dir.join(format!("{name}.png")))?;
		}
		return Ok(());
	}

	if cfg.interactive {
		let wakeup = new_trigger()?;
		let watch_wakeup = wakeup.try_clone()?;
		let watch_path = PathBuf::from(DEFAULT_WORLD_PARAMS_PATH);
		let watch_name = watch_path.file_name().map(|n| n.to_os_string());
		let watch_dir = watch_path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new(".")).to_path_buf();
		let mut watcher = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
			let Ok(event) = res else { return };
			if !matches!(event.kind, EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_)) {
				return;
			}
			let matches_file = event.paths.iter().any(|p| p.file_name().map(|n| n.to_os_string()) == watch_name);
			if matches_file {
				let _ = trigger(&watch_wakeup);
			}
		})?;
		watcher.watch(&watch_dir, RecursiveMode::NonRecursive)?;
		run_with_trigger_and_gpu(
			wakeup,
			"iso-hex-renderer",
			cfg.app.renderer_mode.preferred_gpu(),
			Box::new(move |context, commands| {
				let app = App::new(context, commands, &cfg.app)?;
				Ok(Box::new(app))
			}),
		)
	} else {
		run_headless(&cfg)
	}
}
