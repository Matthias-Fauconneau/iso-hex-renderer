use std::path::{Path, PathBuf};

use clap::Parser;
use notify::{EventKind, RecursiveMode, Watcher};
use ui::{Result, new_trigger, run_with_trigger_and_gpu, trigger};

use iso_hex_renderer::{
	app::{self, App},
	cli::CliConfig,
	headless::run_headless,
	world::{
		DEFAULT_WORLD_PARAMS_PATH, DEFAULT_WORLD_RADIUS, ProceduralParams, ProceduralWorld, build_river_grid, export_world_map, generate_mangrove_mud_decal_rgba, generate_seagrass_decal_rgba, generate_swale_decal_rgba, generate_turf_algae_decal_rgba, print_used_tiles,
	},
};

/// First GLB's stored align offset (GLB units), mirroring HexRenderer.
fn read_align_y_offset() -> f32 {
	let first = iso_hex_renderer::world::catalogue::registry().names().first().copied().unwrap_or("water_00_open");
	let path = Path::new("assets/3d").join(format!("{first}.glb"));
	let Ok(bytes) = std::fs::read(&path) else { return 0.52 };
	if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
		return 0.52;
	}
	let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
	let Ok(json) = serde_json::from_slice::<serde_json::Value>(&bytes[20..20 + len.min(bytes.len().saturating_sub(20))]) else { return 0.52 };
	json.get("asset")
		.and_then(|a| a.get("extras"))
		.and_then(|e| e.get("align_y_offset"))
		.and_then(|v| v.as_f64())
		.map(|v| v as f32)
		.unwrap_or(0.52)
}

fn main() -> Result {
	let mut cfg = CliConfig::parse();

	if cfg.list_tiles {
		let cells = build_river_grid(DEFAULT_WORLD_RADIUS);
		print_used_tiles(&cells);
		return Ok(());
	}

	if let Some(ref out_dir) = cfg.export_world_map {
		std::fs::create_dir_all(out_dir)?;
		let mut params = ProceduralParams::load_or_default(cfg.app.world_params.as_deref().unwrap_or(Path::new(DEFAULT_WORLD_PARAMS_PATH)));
		if let Some(layout) = cfg.app.world_layout {
			params.layout = layout;
		}
		params.resolve_reference_definition();
		let (eff_yaw, eff_zoom, eff_pan, _) = cfg.app.effective_camera(&params);
		cfg.app.initial_yaw_deg = eff_yaw;
		cfg.app.zoom = eff_zoom;
		cfg.app.pan = eff_pan;
		let mut world = ProceduralWorld::with_params_and_align(params, read_align_y_offset());
		if cfg.world_map_match_render {
			// Same streaming generation as the headless render at the CLI
			// view params, so per-hex variant/yaw/height match the frame.
			let (w, h) = (cfg.resolution[0] as f32, cfg.resolution[1] as f32);
			let tile_px = app::REF_TILE_PX * (h / app::REF_HEIGHT) * cfg.app.zoom;
			let px_per_world = tile_px / 3f32.sqrt();
			let pitch = std::f32::consts::FRAC_PI_4;
			let view_angle = cfg.app.initial_yaw_deg.to_radians();
			let (sa, ca) = view_angle.sin_cos();
			let uy = cfg.app.pan[1] / pitch.sin().max(1e-4);
			let rotated = [cfg.app.pan[0] * ca - uy * sa, (cfg.app.pan[0] * sa + uy * ca) * pitch.sin()];
			let cam_off = [rotated[0] * (h / app::REF_HEIGHT) * cfg.app.zoom, rotated[1] * (h / app::REF_HEIGHT) * cfg.app.zoom];
			world.extend_for_view(w, h, px_per_world, pitch.sin(), view_angle, cam_off);
		} else {
			world.extend_radius(cfg.world_map_radius);
		}
		let data = world.world_map_data();
		export_world_map(&data, out_dir)?;
		println!("Exported world map ({} cells, radius {}) to {}", data.len(), cfg.world_map_radius, out_dir.display());
		return Ok(());
	}

	if let Some(ref out_dir) = cfg.export_decals {
		std::fs::create_dir_all(out_dir)?;
		let decals: [(&str, Vec<u8>); 8] = [
			("swale_01", generate_swale_decal_rgba(256, 256, 0x5A1E_A001)),
			("swale_02", generate_swale_decal_rgba(256, 256, 0x5A1E_B002)),
			("mangrove_mud_01", generate_mangrove_mud_decal_rgba(256, 256, 0xE0D1_A001)),
			("mangrove_mud_02", generate_mangrove_mud_decal_rgba(256, 256, 0xE0D1_B002)),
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

	if let Some(ref batch_path) = cfg.batch {
		return iso_hex_renderer::batch::run(&cfg, batch_path);
	}

	if cfg.interactive {
		let wakeup = new_trigger()?;
		let watch_wakeup = wakeup.try_clone()?;
		let watch_path = cfg.app.world_params.clone().unwrap_or_else(|| PathBuf::from(DEFAULT_WORLD_PARAMS_PATH));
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
		// Interactive frames are fully repainted, so skip the color clear instead of
		// spending bandwidth on a background nobody sees. Headless keeps the magenta
		// clear so hole detection is unambiguous.
		let mut app_cfg = cfg.app.clone();
		app_cfg.skip_clear = true;
		app_cfg.interactive = true;
		run_with_trigger_and_gpu(
			wakeup,
			"iso-hex-renderer",
			cfg.app.renderer_mode.preferred_gpu(),
			Box::new(move |context, commands| {
				let app = App::new(context, commands, &app_cfg)?;
				Ok(Box::new(app))
			}),
		)
	} else {
		run_headless(&cfg)
	}
}
