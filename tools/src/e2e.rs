use std::{path::{Path, PathBuf}, process::Command};

use clap::Args;

use crate::compare::{compute_stats, ensure_release_binary, foreground_centroid, load_rgb, run_render, save_preview, split_args};

#[derive(Args, Debug, Clone)]
pub struct E2eArgs {
	/// Skip `cargo test`
	#[arg(long)]
	pub skip_cargo_test: bool,

	/// Skip baked asset & metadata checks
	#[arg(long)]
	pub skip_assets: bool,

	/// Skip headless GPU parity checks
	#[arg(long)]
	pub skip_gpu: bool,

	/// Skip `cargo build --release` and use existing target/release/iso-hex-renderer
	#[arg(long)]
	pub no_build: bool,

	/// Filter GPU test cases by substring
	#[arg(long)]
	pub filter: Option<String>,

	/// Headless render resolution WxH
	#[arg(long, default_value = "1280x720")]
	pub resolution: String,

	/// Directory for failure previews (and artifacts when --keep-artifacts is set)
	#[arg(long, default_value = "/tmp/iso-hex-e2e")]
	pub out_dir: PathBuf,

	/// Keep rendered PNGs and previews even when checks pass
	#[arg(long)]
	pub keep_artifacts: bool,

	/// Fast renderer smoke test: skip cargo tests/assets/hole checks and run only
	/// a small parity subset that exercises every renderer mode
	#[arg(long)]
	pub quick: bool,

	/// Maximum concurrent headless renders (each render is an independent process)
	#[arg(long, default_value_t = 4)]
	pub jobs: usize,
}

/// Representative parity subset for `--quick`: every renderer mode, near/far
/// zoom, feature scatter vs sprite, and a close-up coast case.
const QUICK_CASES: &[&str] = &[
	"debug_sprite_vs_3d_origin",
	"debug_impostor_vs_3d_pan_y",
	"debug_scatter_vs_3d_pan_y",
	"mangrove_impostor_vs_3d_pan_y",
	"acacia_scatter_mesh_vs_sprite",
	"mouth_cw_sprite_vs_3d_zoom4",
];

struct ParityCase {
	name: &'static str,
	a_args: &'static str,
	b_args: &'static str,
	common_args: &'static str,
	max_pct_differ: f64,
	max_mae: f64,
}

const PARITY_CASES: &[ParityCase] = &[
	ParityCase { name: "debug_sprite_vs_3d_origin", a_args: "--renderer sprite", b_args: "--renderer 3d --3d-shadow map", common_args: "--debug-world --pan 0,0", max_pct_differ: 6., max_mae: 1.5 },
	ParityCase { name: "debug_sprite_vs_3d_pan_y", a_args: "--renderer sprite", b_args: "--renderer 3d --3d-shadow map", common_args: "--debug-world --pan 0,120", max_pct_differ: 6., max_mae: 1.5 },
	ParityCase {
		name: "debug_sprite_vs_3d_yaw15_pan",
		a_args: "--renderer sprite",
		b_args: "--renderer 3d --3d-shadow map",
		common_args: "--debug-world --yaw 15 --pan 40,-80",
		max_pct_differ: 10.,
		max_mae: 2.5,
	},
	ParityCase {
		name: "debug_sprite_vs_3d_albedo",
		a_args: "--renderer sprite",
		b_args: "--renderer 3d --3d-shadow map",
		common_args: "--debug-world --lighting albedo --pan 0,120",
		max_pct_differ: 6.,
		max_mae: 1.5,
	},
	ParityCase {
		name: "debug_impostor_vs_3d_pan_y",
		a_args: "--renderer impostor",
		b_args: "--renderer 3d --3d-shadow map",
		common_args: "--debug-world --pan 0,120",
		max_pct_differ: 8.,
		max_mae: 2.,
	},
	ParityCase {
		name: "debug_impostor_vs_3d_albedo",
		a_args: "--renderer impostor",
		b_args: "--renderer 3d --3d-shadow map",
		common_args: "--debug-world --lighting albedo --pan 0,0",
		max_pct_differ: 8.5,
		max_mae: 2.2,
	},
	ParityCase {
		name: "debug_scatter_vs_3d_pan_y",
		a_args: "--renderer scatter",
		b_args: "--renderer 3d --3d-shadow map",
		common_args: "--debug-world --pan 0,120",
		max_pct_differ: 10.,
		max_mae: 2.5,
	},
	ParityCase {
		name: "debug_scatter_vs_3d_albedo",
		a_args: "--renderer scatter",
		b_args: "--renderer 3d --3d-shadow map",
		common_args: "--debug-world --lighting albedo --pan 0,0",
		max_pct_differ: 6.,
		max_mae: 1.5,
	},
	ParityCase {
		name: "debug_scatter_vs_3d_yaw15_pan",
		a_args: "--renderer scatter",
		b_args: "--renderer 3d --3d-shadow map",
		common_args: "--debug-world --yaw 15 --pan 40,-80",
		max_pct_differ: 12.,
		max_mae: 3.,
	},
	ParityCase { name: "mangrove_sprite_vs_3d_origin", a_args: "--renderer sprite", b_args: "--renderer 3d --3d-shadow map", common_args: "--pan 0,0", max_pct_differ: 75., max_mae: 16. },
	ParityCase { name: "mangrove_sprite_vs_3d_pan_y", a_args: "--renderer sprite", b_args: "--renderer 3d --3d-shadow map", common_args: "--pan 0,120", max_pct_differ: 75., max_mae: 16. },
	ParityCase { name: "mangrove_scatter_vs_3d_pan_y", a_args: "--renderer scatter", b_args: "--renderer 3d --3d-shadow map", common_args: "--pan 0,120", max_pct_differ: 75., max_mae: 16. },
	ParityCase { name: "mangrove_impostor_vs_3d_pan_y", a_args: "--renderer impostor", b_args: "--renderer 3d --3d-shadow map", common_args: "--pan 0,120", max_pct_differ: 75., max_mae: 16. },
	ParityCase {
		name: "shrub_scatter_mesh_vs_sprite",
		a_args: "--renderer scatter --impostor-shading mesh",
		b_args: "--renderer sprite",
		common_args: "--shrub-world --zoom 2.0",
		max_pct_differ: 15.,
		max_mae: 3.,
	},
	ParityCase {
		name: "acacia_scatter_mesh_vs_sprite",
		a_args: "--renderer scatter --impostor-shading mesh",
		b_args: "--renderer sprite",
		common_args: "--pan 0,-700 --zoom 2.0",
		max_pct_differ: 33.,
		max_mae: 5.5,
	},
	ParityCase {
		name: "acacia_scatter_mesh_vs_sprite_odd_pan_diffuse",
		a_args: "--renderer scatter --impostor-shading mesh",
		b_args: "--renderer sprite",
		common_args: "--pan 0,-701 --zoom 2.0 --lighting diffuse",
		max_pct_differ: 30.,
		max_mae: 5.,
	},
	ParityCase { name: "shrub_sprite_vs_3d_zoom_out", a_args: "--renderer sprite", b_args: "--renderer 3d --3d-shadow map", common_args: "--shrub-world --zoom 0.25", max_pct_differ: 3., max_mae: 1. },
	ParityCase {
		name: "acacia_scatter_mesh_vs_sprite_zoom_out",
		a_args: "--renderer scatter --impostor-shading mesh",
		b_args: "--renderer sprite",
		common_args: "--pan 0,-700 --zoom 0.25",
		max_pct_differ: 22.,
		max_mae: 4.5,
	},
	ParityCase {
		name: "mouth_cw_sprite_vs_3d_zoom4",
		a_args: "--renderer sprite",
		b_args: "--renderer 3d --3d-shadow map",
		common_args: "--zoom 4 --pan 7600,0",
		max_pct_differ: 30.,
		max_mae: 8.,
	},
];

/// Map `f` over `items` on up to `jobs` rayon threads, preserving item order.
/// Each GPU case is a separate process, so this overlaps Vulkan init and
/// baked-asset loading (the dominant cost of a parity run).
fn par_map<T: Sync, R: Send>(items: &[T], jobs: usize, f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
	use rayon::prelude::*;
	match rayon::ThreadPoolBuilder::new().num_threads(jobs.max(1)).build() {
		Ok(pool) => pool.install(|| items.par_iter().map(f).collect()),
		Err(_) => items.iter().map(f).collect(),
	}
}

fn check_baked_assets(repo_root: &Path) -> Result<usize, String> {
	let baked_root = repo_root.join("assets/baked");
	if !baked_root.is_dir() {
		return Err(format!("Missing baked directory: {}", baked_root.display()));
	}

	let mut tile_dirs: Vec<PathBuf> = Vec::new();
	for entry in std::fs::read_dir(&baked_root).map_err(|e| format!("Failed to read {}: {e}", baked_root.display()))? {
		let path = entry.map_err(|e| format!("Failed to read entry in {}: {e}", baked_root.display()))?.path();
		if !path.is_dir() {
			continue;
		}
		if path.file_name().and_then(|n| n.to_str()) == Some("features") {
			for sub in std::fs::read_dir(&path).map_err(|e| format!("Failed to read {}: {e}", path.display()))? {
				let sub_path = sub.map_err(|e| format!("Failed to read entry in {}: {e}", path.display()))?.path();
				if sub_path.is_dir() {
					tile_dirs.push(sub_path);
				}
			}
		} else {
			tile_dirs.push(path);
		}
	}
	tile_dirs.sort();

	if tile_dirs.is_empty() {
		return Err(format!("No tile directories in {}", baked_root.display()));
	}

	let mut checked_files = 0usize;
	for dir in &tile_dirs {
		for meta_name in ["pitch", "sun_elev", "height_scale"] {
			let p = dir.join(meta_name);
			let txt = std::fs::read_to_string(&p).map_err(|e| format!("Missing/unreadable {}: {e}", p.display()))?;
			txt.trim().parse::<f32>().map_err(|e| format!("Invalid float in {}: {e}", p.display()))?;
		}

		for yaw in (0..=300).step_by(60) {
			let mut ktx2_files = vec![format!("{yaw}_albedo.ktx2"), format!("{yaw}_normal.ktx2"), format!("{yaw}_height.ktx2")];
			for sun_rel in 0..6 {
				ktx2_files.push(format!("{yaw}_shadow_{sun_rel}.ktx2"));
			}

			for name in ktx2_files {
				let p = dir.join(&name);
				let bytes = std::fs::read(&p).map_err(|e| format!("Missing/unreadable {}: {e}", p.display()))?;
				let reader = ktx2::Reader::new(bytes.as_slice()).map_err(|e| format!("Invalid KTX2 {}: {e:?}", p.display()))?;
				let w = reader.header().pixel_width.max(1);
				let h = reader.header().pixel_height.max(1);
				let expected_levels = (w.max(h).ilog2() + 1).min(7);
				let levels = reader.header().level_count;
				if levels != expected_levels {
					return Err(format!("{}: expected {expected_levels} mip levels ({w}x{h}), found {levels}", p.display()));
				}
				checked_files += 1;
			}

			let fol_path = dir.join(format!("{yaw}_foliage.bin"));
			if fol_path.exists() {
				let bytes = std::fs::read(&fol_path).map_err(|e| format!("Failed to read {}: {e}", fol_path.display()))?;
				if bytes.len() < 8 || &bytes[0..4] != b"FOL1" {
					return Err(format!("{}: invalid FOL1 header", fol_path.display()));
				}
				let mip_count = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
				if mip_count == 0 || mip_count > 7 {
					return Err(format!("{}: expected 1..=7 mip levels, found {mip_count}", fol_path.display()));
				}
				checked_files += 1;
			}
		}
	}

	Ok(checked_files)
}

/// Always disable close-zoom auto-switching to 3D in E2E renders so each mode is tested directly.
fn run_e2e_render(bin_path: &Path, extra_args: &[String], common_args: &[String], resolution: &str, out_path: &Path, quiet: bool) -> Result<(), String> {
	let mut with_flag = Vec::with_capacity(common_args.len() + 2);
	with_flag.push("--3d-tile-px".to_string());
	with_flag.push("0".to_string());
	with_flag.extend_from_slice(common_args);
	run_render(bin_path, extra_args, &with_flag, resolution, out_path, quiet)
}

fn check_pan_direction_mode(bin_path: &Path, args: &E2eArgs, (mode_name, mode_flags): &(&str, &str)) -> Result<String, String> {
	let case_dir = args.out_dir.join(format!("pan_direction_{mode_name}"));
	std::fs::create_dir_all(&case_dir).map_err(|e| format!("Failed to create {}: {e}", case_dir.display()))?;
	let a_path = case_dir.join("a.png");
	let b_path = case_dir.join("b.png");

	let common = split_args(&format!("{mode_flags} --debug-world"));
	run_e2e_render(bin_path, &split_args("--pan 0,0"), &common, &args.resolution, &a_path, true)?;
	run_e2e_render(bin_path, &split_args("--pan 0,120"), &common, &args.resolution, &b_path, true)?;

	let img_a = load_rgb(&a_path)?;
	let img_b = load_rgb(&b_path)?;
	let height = img_a.height() as f64;
	let expected_shift = 120. * (height / 2400.);
	let (_, cy_a, count_a) = foreground_centroid(&img_a).ok_or_else(|| format!("pan_direction_{mode_name}: no foreground pixels in pan 0,0"))?;
	let (_, cy_b, count_b) = foreground_centroid(&img_b).ok_or_else(|| format!("pan_direction_{mode_name}: no foreground pixels in pan 0,120"))?;
	let dy = cy_b - cy_a;

	if (dy + expected_shift).abs() > 2.5 {
		let preview = case_dir.join("preview.png");
		let _ = save_preview(&img_a, &img_b, 480, &preview);
		return Err(format!(
			"pan_direction_{mode_name} failed: expected upward shift dy≈-{expected_shift:.2}px, got dy={dy:.2}px \
             (cy_a={cy_a:.2} [{count_a}px], cy_b={cy_b:.2} [{count_b}px]); preview: {}",
			preview.display()
		));
	}

	if !args.keep_artifacts {
		let _ = std::fs::remove_dir_all(&case_dir);
	}
	Ok(format!("[PASS] pan_direction_{mode_name} (dy = {dy:+.2}px, shifted upward)"))
}

fn check_upright_and_culling(bin_path: &Path, args: &E2eArgs) -> Result<(), String> {
	let case_dir = args.out_dir.join("upright_and_culling");
	std::fs::create_dir_all(&case_dir).map_err(|e| format!("Failed to create {}: {e}", case_dir.display()))?;
	let out_path = case_dir.join("3d_albedo.png");

	run_e2e_render(bin_path, &split_args("--renderer 3d --3d-shadow map --lighting albedo --debug-world --pan 0,0"), &[], &args.resolution, &out_path, true)?;

	let img = load_rgb(&out_path)?;
	let (w, h) = img.dimensions();
	// Sample around the center tile's East pillar (cx=3.6, cz=0.0 in GLB):
	// at 1280x720, base is around (686, 360) and orange tip is around (686, 319).
	let sx = w as f64 / 1280.;
	let sy = h as f64 / 720.;
	let x0 = ((678. * sx).round() as u32).min(w.saturating_sub(1));
	let x1 = ((694. * sx).round() as u32).min(w);
	let y0 = ((310. * sy).round() as u32).min(h.saturating_sub(1));
	let y1 = ((370. * sy).round() as u32).min(h);

	let mut blue_front = 0usize;
	let mut yellow_back = 0usize;
	let mut orange_sum_y = 0f64;
	let mut orange_cnt = 0usize;
	let mut blue_sum_y = 0f64;

	for y in y0..y1 {
		for x in x0..x1 {
			let p = img.get_pixel(x, y);
			let (r, g, b) = (p[0], p[1], p[2]);
			// Front-facing South wall (wall_pz: 0.25, 0.45, 0.95)
			if b > 150 && b > r.saturating_add(60) {
				blue_front += 1;
				blue_sum_y += y as f64;
			}
			// Back-facing North wall (wall_nz: 0.95, 0.90, 0.20)
			if r > 180 && g > 170 && b < 90 {
				yellow_back += 1;
			}
			// Top cap (linear 1.0, 0.55, 0.15 -> sRGB ~255, 194, 107)
			if r > 200 && g > 140 && g < 225 && b < 135 {
				orange_sum_y += y as f64;
				orange_cnt += 1;
			}
		}
	}

	if blue_front < 10 || yellow_back > 5 {
		return Err(format!(
			"upright_and_culling (culling) failed: expected front-facing blue wall_pz without back-facing yellow wall_nz; \
             got blue_front={blue_front}, yellow_back={yellow_back} (image: {})",
			out_path.display()
		));
	}
	if orange_cnt == 0 {
		return Err(format!("upright_and_culling (upright) failed: no orange pillar tip found in {} (image: {})", "east_pillar ROI", out_path.display()));
	}
	let orange_mean_y = orange_sum_y / orange_cnt as f64;
	let blue_mean_y = blue_sum_y / blue_front as f64;
	if orange_mean_y >= blue_mean_y {
		return Err(format!("upright_and_culling (upright) failed: orange tip (y={orange_mean_y:.1}) should be above blue base/wall (y={blue_mean_y:.1}) (image: {})", out_path.display()));
	}

	if !args.keep_artifacts {
		let _ = std::fs::remove_dir_all(&case_dir);
	}
	println!("[PASS] upright_and_culling (blue_front={blue_front}, yellow_back={yellow_back}, tip_y={orange_mean_y:.1} < wall_y={blue_mean_y:.1})");
	Ok(())
}

fn check_no_holes_3d(bin_path: &Path, args: &E2eArgs, name: &str, cli_flags: &str, roi: (f64, f64, f64, f64)) -> Result<String, String> {
	let case_dir = args.out_dir.join(name);
	std::fs::create_dir_all(&case_dir).map_err(|e| format!("Failed to create {}: {e}", case_dir.display()))?;
	let out_path = case_dir.join(format!("{name}.png"));

	run_e2e_render(bin_path, &split_args(cli_flags), &[], &args.resolution, &out_path, true)?;

	let img = load_rgb(&out_path)?;
	let (w, h) = img.dimensions();
	let x0 = ((w as f64) * roi.0).round() as u32;
	let x1 = ((w as f64) * roi.1).round() as u32;
	let y0 = ((h as f64) * roi.2).round() as u32;
	let y1 = ((h as f64) * roi.3).round() as u32;

	let mut hole_pixels = 0usize;
	let mut first_hole: Option<(u32, u32, [u8; 3])> = None;
	for y in y0..y1 {
		for x in x0..x1 {
			let p = img.get_pixel(x, y);
			let (r, g, b) = (p[0], p[1], p[2]);
			// Background clear color is sRGB #FF00FF (magenta), a hue no asset uses.
			if (r as i32 - 255).abs() <= 6 && g as i32 <= 6 && (b as i32 - 255).abs() <= 6 {
				hole_pixels += 1;
				if first_hole.is_none() {
					first_hole = Some((x, y, [r, g, b]));
				}
			}
		}
	}

	if hole_pixels > 0 {
		let (hx, hy, rgb) = first_hole.unwrap();
		return Err(format!(
			"{name} failed: detected {hole_pixels} background/hole pixels in ROI \
             (first at ({hx},{hy}) rgb={rgb:?}; image: {})",
			out_path.display()
		));
	}

	if !args.keep_artifacts {
		let _ = std::fs::remove_dir_all(&case_dir);
	}
	Ok(format!("[PASS] {name} (0 hole pixels)"))
}

fn check_mouth_water_seamless(bin_path: &Path, args: &E2eArgs) -> Result<(), String> {
	let name = "mouth_water_seamless_3d";
	let case_dir = args.out_dir.join(name);
	std::fs::create_dir_all(&case_dir).map_err(|e| format!("Failed to create {}: {e}", case_dir.display()))?;
	let out_path = case_dir.join(format!("{name}.png"));

	run_e2e_render(bin_path, &split_args("--renderer 3d --lighting albedo --pan 400,0 --zoom 6"), &[], &args.resolution, &out_path, true)?;

	let img = load_rgb(&out_path)?;
	let (w, h) = img.dimensions();
	let is_water = |x: u32, y: u32| -> bool {
		let p = img.get_pixel(x, y);
		p[0] < 72 && p[2] as i32 - p[0] as i32 > 22 && p[1] as i32 - p[0] as i32 > 15 && p[2] > p[1]
	};
	let luma = |x: u32, y: u32| -> i32 {
		let p = img.get_pixel(x, y);
		p[0] as i32 + p[1] as i32 + p[2] as i32
	};

	let mut seam_pixels = 0usize;
	let mut first_seam: Option<(u32, u32, &str)> = None;
	for y in 4..h.saturating_sub(4) {
		for x in 4..w.saturating_sub(4) {
			if is_water(x, y) {
				let cur_l = luma(x, y);
				let vert_ridge = is_water(x, y - 2) && is_water(x, y + 2) && cur_l - luma(x, y - 2) > 26 && cur_l - luma(x, y + 2) > 26;
				let horiz_ridge = is_water(x - 2, y) && is_water(x + 2, y) && cur_l - luma(x - 2, y) > 26 && cur_l - luma(x + 2, y) > 26;
				if vert_ridge || horiz_ridge {
					seam_pixels += 1;
					if first_seam.is_none() {
						first_seam = Some((x, y, "overlap"));
					}
				}
			} else {
				let p = img.get_pixel(x, y);
				// Dark submerged mud gap (not green mangrove leaves/branches): low saturation, dark.
				if p[0] < 95 && p[1] < 95 && p[2] < 95 && (p[2] as i32 - p[0] as i32).abs() < 15 {
					let vert_sandwiched = (1..=3).any(|d| is_water(x, y - d)) && (1..=3).any(|d| is_water(x, y + d));
					let horiz_sandwiched = (1..=3).any(|d| is_water(x - d, y)) && (1..=3).any(|d| is_water(x + d, y));
					if vert_sandwiched || horiz_sandwiched {
						seam_pixels += 1;
						if first_seam.is_none() {
							first_seam = Some((x, y, "gap"));
						}
					}
				}
			}
		}
	}

	if seam_pixels > 0 {
		let (sx, sy, kind) = first_seam.unwrap();
		return Err(format!("{name} failed: detected {seam_pixels} water {kind} seam pixels (first at ({sx},{sy}); image: {})", out_path.display()));
	}

	if !args.keep_artifacts {
		let _ = std::fs::remove_dir_all(&case_dir);
	}
	println!("[PASS] {name} (0 water seam pixels)");
	Ok(())
}

fn run_parity_case(bin_path: &Path, args: &E2eArgs, case: &ParityCase) -> Result<String, String> {
	let case_dir = args.out_dir.join(case.name);
	std::fs::create_dir_all(&case_dir).map_err(|e| format!("{}: mkdir failed: {e}", case.name))?;
	let a_path = case_dir.join("a.png");
	let b_path = case_dir.join("b.png");
	let common = split_args(case.common_args);

	let res_a = run_e2e_render(bin_path, &split_args(case.a_args), &common, &args.resolution, &a_path, true);
	let res_b = run_e2e_render(bin_path, &split_args(case.b_args), &common, &args.resolution, &b_path, true);
	let (img_a, img_b) = match (res_a, res_b) {
		(Ok(()), Ok(())) => (load_rgb(&a_path)?, load_rgb(&b_path)?),
		(Err(e), _) | (_, Err(e)) => return Err(format!("{}: {e}", case.name)),
	};
	let stats = compute_stats(&img_a, &img_b)?;
	if stats.pct_differ > case.max_pct_differ || stats.mae > case.max_mae {
		let preview = case_dir.join("preview.png");
		let _ = save_preview(&img_a, &img_b, 480, &preview);
		return Err(format!(
			"{}: diff={:.2}% (limit {:.2}%), mae={:.2} (limit {:.2}); preview: {}",
			case.name,
			stats.pct_differ,
			case.max_pct_differ,
			stats.mae,
			case.max_mae,
			preview.display()
		));
	}
	if args.keep_artifacts {
		let _ = save_preview(&img_a, &img_b, 480, &case_dir.join("preview.png"));
	} else {
		let _ = std::fs::remove_dir_all(&case_dir);
	}
	Ok(format!("[PASS] {} (diff={:.2}%, mae={:.2})", case.name, stats.pct_differ, stats.mae))
}

pub fn run(args: E2eArgs, repo_root: &Path) -> Result<(), String> {
	let mut failures: Vec<String> = Vec::new();

	if !args.skip_cargo_test && !args.quick {
		println!("== Tier 1: cargo test ==");
		let status = Command::new("cargo").args(["test", "-p", "iso-hex-renderer"]).current_dir(repo_root).status().map_err(|e| format!("Failed to invoke cargo test: {e}"))?;
		if !status.success() {
			failures.push(format!("cargo test failed with {status}"));
		}
	}

	if !args.skip_assets && !args.quick {
		println!("== Tier 2: asset & baked invariants ==");
		for rel in ["assets/source", "assets/3d", "assets/impostors"] {
			let dir = repo_root.join(rel);
			if dir.is_dir() {
				match crate::assert_seamless::assert_directory_seamless(&dir, 0.005, 0.03, 0.005) {
					Ok(rep) if rep.tiles_checked > 0 => {
						println!("[PASS] seamless {rel} ({} tiles)", rep.tiles_checked);
					},
					Ok(_) => {},
					Err(e) => {
						eprintln!("[FAIL] seamless {rel}: {e}");
						failures.push(e);
					},
				}
			}
		}
		match check_baked_assets(repo_root) {
			Ok(n) => println!("[PASS] baked assets ({n} KTX2/FOL1 files verified at 7 mips)"),
			Err(e) => {
				eprintln!("[FAIL] baked assets: {e}");
				failures.push(e);
			},
		}
	}

	if !args.skip_gpu {
		println!("== Tier 3: headless GPU parity ==");
		let bin_path = ensure_release_binary(repo_root, args.no_build)?;
		let filter = args.filter.as_deref();

		if !args.quick {
			let modes = [("sprite", "--renderer sprite"), ("3d", "--renderer 3d --3d-shadow map"), ("impostor", "--renderer impostor"), ("scatter", "--renderer scatter")];
			let modes: Vec<(&str, &str)> = modes
				.into_iter()
				.filter(|(mode_name, _)| filter.is_none_or(|f| format!("pan_direction_{mode_name}").contains(f)))
				.collect();
			for result in par_map(&modes, args.jobs, |mode| check_pan_direction_mode(&bin_path, &args, mode)) {
				match result {
					Ok(msg) => println!("{msg}"),
					Err(msg) => {
						eprintln!("[FAIL] {msg}");
						failures.push(msg);
					},
				}
			}

			if filter.is_none_or(|f| "upright_and_culling".contains(f)) {
				if let Err(e) = check_upright_and_culling(&bin_path, &args) {
					eprintln!("[FAIL] {e}");
					failures.push(e);
				}
			}

			// At zoom=6, the radius=1 waterworld covers the frame and its 4 inner tile
			// triple-junctions lie well inside the central ROI.
			let hole_cases: Vec<(&str, &str, (f64, f64, f64, f64))> = [
				("waterworld_closeup_3d", "--renderer 3d --3d-shadow map --water-world --zoom 6", (0.10, 0.90, 0.15, 0.85)),
				("land_closeup_3d", "--renderer 3d --zoom 16 --pan 400,-200", (0., 1., 0., 1.)),
			]
			.into_iter()
			.filter(|(name, _, _)| filter.is_none_or(|f| name.contains(f)))
			.collect();
			for result in par_map(&hole_cases, args.jobs, |(name, cli, roi)| check_no_holes_3d(&bin_path, &args, name, cli, *roi)) {
				match result {
					Ok(msg) => println!("{msg}"),
					Err(msg) => {
						eprintln!("[FAIL] {msg}");
						failures.push(msg);
					},
				}
			}

			if filter.is_none_or(|f| "mouth_water_seamless_3d".contains(f)) {
				if let Err(e) = check_mouth_water_seamless(&bin_path, &args) {
					eprintln!("[FAIL] {e}");
					failures.push(e);
				}
			}
		}

		let mut cases: Vec<&ParityCase> = PARITY_CASES.iter().filter(|c| filter.is_none_or(|f| c.name.contains(f))).collect();
		if args.quick {
			cases.retain(|c| QUICK_CASES.contains(&c.name));
		}
		let results = par_map(&cases, args.jobs, |case| run_parity_case(&bin_path, &args, case));
		for result in results {
			match result {
				Ok(msg) => println!("{msg}"),
				Err(msg) => {
					eprintln!("[FAIL] {msg}");
					failures.push(msg);
				},
			}
		}
	}

	if failures.is_empty() {
		println!("All E2E checks passed.");
		Ok(())
	} else {
		Err(format!("{} E2E check(s) failed", failures.len()))
	}
}
