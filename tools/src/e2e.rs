use std::{collections::{BTreeMap, HashMap}, path::{Path, PathBuf}, process::Command};

use clap::Args;
use image::RgbImage;

use crate::compare::{compute_stats, ensure_release_binary, foreground_centroid, load_rgb, save_preview, split_args};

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

	/// Maximum concurrent batch processes (jobs sharing a world selection are
	/// grouped into one process per shard, each loading Vulkan/assets once)
	#[arg(long, default_value_t = 4)]
	pub jobs: usize,
}

/// Representative parity subset for `--quick`: every renderer mode at the
/// def view, fractional yaw, feature scatter, and the mouth close-up — all
/// on the reference world, so quick stays a single batch group.
const QUICK_CASES: &[&str] = &[
	"reference_sprite_vs_3d",
	"reference_scatter_vs_3d",
	"reference_impostor_vs_3d",
	"reference_scatter_vs_3d_yaw15",
	"reference_scatter_mesh_vs_sprite_zoom2",
	"reference_mouth_sprite_vs_3d_zoom4",
];

struct ParityCase {
	name: &'static str,
	a_args: &'static str,
	b_args: &'static str,
	common_args: &'static str,
	max_pct_differ: f64,
	max_mae: f64,
}

/// Cross-renderer agreement cases, all on the reference world
/// (`worlds/reference.json`; its definition camera unless a case overrides
/// it). One shared world keeps every parity render in a single batch group
/// and exercises the benchmark geography (delta distributaries, mangroves,
/// reef shelf, islet) in every mode. Axes, one case each:
///
/// - def view: sprite / scatter / impostor vs 3D (mode-pair baselines).
/// - fractional yaw 15: scatter (free yaw) vs 3D off-axis.
/// - albedo lighting: sprite vs 3D without shadows (textures/geometry).
/// - zoom 2 scatter (mesh shading) vs sprite at odd pan (-590,-835, one
///   pixel off the def pan): foliage points vs baked sprites on the delta
///   front; the odd pan guards scatter alignment at odd pixel offsets.
/// - zoom 0.25: far-zoom agreement across the whole strait.
/// - zoom 4 delta front: tightest canary — coast/mouth tiles where sprite
///   terrain rasterization and its world-Y water-depth encoding diverge
///   most from the 3D mesh/clip-depth path at close zoom.
///
/// Limits sit ~1.35x (diff) / ~1.4x (mae) above the measured disagreement
/// at calibration time. On the reference world the wide reef shelf makes
/// `pct_differ` high: water is never baked (all modes draw the same runtime
/// hex-fan planes), but sprite reconstructs water depth from world-Y to
/// match its tile depth encoding while 3D uses clip-space depth, so tint
/// differs slightly over huge flat areas — mae is the primary canary there.
/// After an intentional visual change, re-measure with `compare`, update
/// the limit with the reason in the commit — never widen blindly.
///
/// The non-parity checks below keep their purpose-built worlds (debug tile
/// for pan sign and the upright/culling ROI, open-water for holes, the
/// default procedural layout for the mouth-seam view): they assert
/// structural properties the reference world cannot isolate.
const PARITY_CASES: &[ParityCase] = &[
	ParityCase { name: "reference_sprite_vs_3d", a_args: "--renderer sprite", b_args: "--renderer 3d --3d-shadow map", common_args: "--world-params worlds/reference.json", max_pct_differ: 56.0, max_mae: 11.0 },
	ParityCase { name: "reference_scatter_vs_3d", a_args: "--renderer scatter", b_args: "--renderer 3d --3d-shadow map", common_args: "--world-params worlds/reference.json", max_pct_differ: 56.0, max_mae: 11.0 },
	ParityCase { name: "reference_impostor_vs_3d", a_args: "--renderer impostor", b_args: "--renderer 3d --3d-shadow map", common_args: "--world-params worlds/reference.json", max_pct_differ: 38.0, max_mae: 9.5 },
	ParityCase { name: "reference_scatter_vs_3d_yaw15", a_args: "--renderer scatter", b_args: "--renderer 3d --3d-shadow map", common_args: "--world-params worlds/reference.json --yaw 15 --pan 40,-80", max_pct_differ: 29.0, max_mae: 6.5 },
	ParityCase { name: "reference_sprite_vs_3d_albedo", a_args: "--renderer sprite", b_args: "--renderer 3d --3d-shadow map", common_args: "--world-params worlds/reference.json --lighting albedo", max_pct_differ: 42.0, max_mae: 7.5 },
	ParityCase { name: "reference_scatter_mesh_vs_sprite_zoom2", a_args: "--renderer scatter --impostor-shading mesh", b_args: "--renderer sprite", common_args: "--world-params worlds/reference.json --zoom 2.0 --pan -590,-835", max_pct_differ: 31.0, max_mae: 7.0 },
	ParityCase { name: "reference_sprite_vs_3d_zoom_out", a_args: "--renderer sprite", b_args: "--renderer 3d --3d-shadow map", common_args: "--world-params worlds/reference.json --zoom 0.25", max_pct_differ: 74.0, max_mae: 16.0 },
	ParityCase { name: "reference_mouth_sprite_vs_3d_zoom4", a_args: "--renderer sprite", b_args: "--renderer 3d --3d-shadow map", common_args: "--world-params worlds/reference.json --zoom 4.0 --pan -590,-500", max_pct_differ: 58.0, max_mae: 11.0 },
];

/// Map `f` over `items` on up to `jobs` rayon threads, preserving item order.
/// Used to run batch-render shards concurrently so their Vulkan init and
/// baked-asset loads overlap.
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

/// One queued headless render. `world` holds world-selection flags, which are
/// fixed per batch process; `args` are that view's per-render flags.
struct QueuedRender {
	output: PathBuf,
	world: Vec<String>,
	args: Vec<String>,
}

const WORLD_FLAGS: &[&str] = &["--debug-world", "--water-world", "--shrub-world"];
const WORLD_VALUE_FLAGS: &[&str] = &["--world-params", "--world-layout"];

/// Split flags into world selection (one batch process per combination) and
/// per-view flags (one job each).
pub(crate) fn split_world_args(args: &[String]) -> (Vec<String>, Vec<String>) {
	let mut world = Vec::new();
	let mut view = Vec::new();
	let mut i = 0;
	while i < args.len() {
		let arg = &args[i];
		let name = arg.split_once('=').map_or(arg.as_str(), |(name, _)| name);
		if WORLD_FLAGS.contains(&name) {
			world.push(arg.clone());
			i += 1;
		} else if WORLD_VALUE_FLAGS.contains(&name) {
			world.push(arg.clone());
			if !arg.contains('=') && i + 1 < args.len() {
				world.push(args[i + 1].clone());
				i += 2;
			} else {
				i += 1;
			}
		} else {
			view.push(arg.clone());
			i += 1;
		}
	}
	(world, view)
}

/// Always disable close-zoom auto-switching to 3D in E2E renders so each mode is
/// tested directly, then queue `common + extra` as one job.
fn queue_render(queue: &mut Vec<QueuedRender>, output: PathBuf, extra: &[String], common: &[String]) {
	let mut args = Vec::with_capacity(extra.len() + common.len() + 2);
	args.push("--3d-tile-px".to_string());
	args.push("0".to_string());
	args.extend_from_slice(common);
	args.extend_from_slice(extra);
	let (world, args) = split_world_args(&args);
	queue.push(QueuedRender { output, world, args });
}

/// Render every queued job. Jobs sharing world selection go to one batch
/// process (one Vulkan device and baked-asset load); the total shard count
/// is capped at about `--jobs` — a group is subdivided only when there are
/// fewer groups than workers, splitting the group with the most renders per
/// shard first — so duplicate loads stay bounded while workers stay busy.
/// Shards run on a shared rayon pool. Returns render errors keyed by output
/// path so each check reports independently.
fn execute_queue(queue: &[QueuedRender], bin_path: &Path, out_dir: &Path, resolution: &str, jobs: usize) -> Result<HashMap<PathBuf, String>, String> {
	let mut groups: BTreeMap<Vec<String>, Vec<&QueuedRender>> = BTreeMap::new();
	for job in queue {
		groups.entry(job.world.clone()).or_default().push(job);
	}
	let groups: Vec<(&Vec<String>, &Vec<&QueuedRender>)> = groups.iter().collect();

	// One shard per group, then keep splitting the group with the most
	// renders per shard until the shard budget (≈ --jobs) is exhausted.
	let budget = jobs.max(1);
	let mut counts: Vec<usize> = vec![1; groups.len()];
	while counts.iter().sum::<usize>() < budget {
		let Some(best) = (0..groups.len())
			.filter(|&i| counts[i] < groups[i].1.len())
			.max_by_key(|&i| (groups[i].1.len() * 1024 / counts[i], groups[i].1.len()))
		else {
			break;
		};
		counts[best] += 1;
	}

	let mut shards: Vec<(usize, Vec<String>, Vec<&QueuedRender>)> = Vec::new();
	for ((world, group), &count) in groups.iter().zip(&counts) {
		for offset in 0..count {
			let selected = group.iter().skip(offset).step_by(count).copied().collect();
			shards.push((shards.len(), (*world).clone(), selected));
		}
	}

	let shard_dir = out_dir.join("_batch");
	std::fs::create_dir_all(&shard_dir).map_err(|e| format!("Failed to create {}: {e}", shard_dir.display()))?;
	let shard_jobs = jobs.max(1);
	let results = par_map(&shards, shard_jobs, |(index, world, selected)| -> (Vec<PathBuf>, Option<String>) {
		let outputs: Vec<PathBuf> = selected.iter().map(|job| job.output.clone()).collect();
		let file = shard_dir.join(format!("shard-{index}.jsonl"));
		let mut text = String::new();
		for job in selected {
			text.push_str(&serde_json::json!({ "output": &job.output, "args": &job.args }).to_string());
			text.push('\n');
		}
		if let Err(e) = std::fs::write(&file, text) {
			return (outputs, Some(format!("Failed to write {}: {e}", file.display())));
		}
		match Command::new(bin_path).arg("--resolution").arg(resolution).args(world).arg("--batch").arg(&file).output() {
			Ok(out) if out.status.success() => (outputs, None),
			Ok(out) => {
				let stderr = String::from_utf8_lossy(&out.stderr);
				let lines: Vec<&str> = stderr.lines().collect();
				let tail = lines[lines.len().saturating_sub(12)..].join("\n");
				(outputs, Some(format!("batch process failed ({} {}): {tail}", out.status, world.join(" "))))
			},
			Err(e) => (outputs, Some(format!("Failed to run {}: {e}", bin_path.display()))),
		}
	});

	let mut failures = HashMap::new();
	for (outputs, error) in results {
		if let Some(error) = error {
			for output in outputs {
				failures.insert(output, error.clone());
			}
		}
	}
	Ok(failures)
}

fn load_rendered(path: &Path, failures: &HashMap<PathBuf, String>) -> Result<RgbImage, String> {
	if let Some(error) = failures.get(path) {
		return Err(error.clone());
	}
	load_rgb(path)
}

fn report(result: Result<String, String>, failures: &mut Vec<String>) {
	match result {
		Ok(message) => println!("{message}"),
		Err(message) => {
			eprintln!("[FAIL] {message}");
			failures.push(message);
		},
	}
}

struct PanRender {
	mode_name: &'static str,
	case_dir: PathBuf,
	a_path: PathBuf,
	b_path: PathBuf,
}

fn queue_pan_direction(queue: &mut Vec<QueuedRender>, args: &E2eArgs, mode_name: &'static str, mode_flags: &'static str) -> Result<PanRender, String> {
	let case_dir = args.out_dir.join(format!("pan_direction_{mode_name}"));
	std::fs::create_dir_all(&case_dir).map_err(|e| format!("Failed to create {}: {e}", case_dir.display()))?;
	let a_path = case_dir.join("a.png");
	let b_path = case_dir.join("b.png");

	let common = split_args(&format!("{mode_flags} --debug-world"));
	queue_render(queue, a_path.clone(), &split_args("--pan 0,0"), &common);
	queue_render(queue, b_path.clone(), &split_args("--pan 0,120"), &common);
	Ok(PanRender { mode_name, case_dir, a_path, b_path })
}

fn eval_pan_direction(args: &E2eArgs, render: &PanRender, failures: &HashMap<PathBuf, String>) -> Result<String, String> {
	let mode_name = render.mode_name;
	let case_dir = &render.case_dir;
	let img_a = load_rendered(&render.a_path, failures)?;
	let img_b = load_rendered(&render.b_path, failures)?;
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
		let _ = std::fs::remove_dir_all(case_dir);
	}
	Ok(format!("[PASS] pan_direction_{mode_name} (dy = {dy:+.2}px, shifted upward)"))
}

fn queue_upright_and_culling(queue: &mut Vec<QueuedRender>, args: &E2eArgs) -> Result<(PathBuf, PathBuf), String> {
	let case_dir = args.out_dir.join("upright_and_culling");
	std::fs::create_dir_all(&case_dir).map_err(|e| format!("Failed to create {}: {e}", case_dir.display()))?;
	let out_path = case_dir.join("3d_albedo.png");
	queue_render(queue, out_path.clone(), &split_args("--renderer 3d --3d-shadow map --lighting albedo --debug-world --pan 0,0"), &[]);
	Ok((case_dir, out_path))
}

fn eval_upright_and_culling(args: &E2eArgs, case_dir: &Path, out_path: &Path, failures: &HashMap<PathBuf, String>) -> Result<String, String> {
	let img = load_rendered(out_path, failures)?;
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
		let _ = std::fs::remove_dir_all(case_dir);
	}
	Ok(format!("[PASS] upright_and_culling (blue_front={blue_front}, yellow_back={yellow_back}, tip_y={orange_mean_y:.1} < wall_y={blue_mean_y:.1})"))
}

fn queue_no_holes_3d(queue: &mut Vec<QueuedRender>, args: &E2eArgs, name: &str, cli_flags: &str) -> Result<(PathBuf, PathBuf), String> {
	let case_dir = args.out_dir.join(name);
	std::fs::create_dir_all(&case_dir).map_err(|e| format!("Failed to create {}: {e}", case_dir.display()))?;
	let out_path = case_dir.join(format!("{name}.png"));
	queue_render(queue, out_path.clone(), &split_args(cli_flags), &[]);
	Ok((case_dir, out_path))
}

fn eval_no_holes_3d(args: &E2eArgs, name: &str, case_dir: &Path, out_path: &Path, roi: (f64, f64, f64, f64), failures: &HashMap<PathBuf, String>) -> Result<String, String> {
	let img = load_rendered(out_path, failures)?;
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
		let _ = std::fs::remove_dir_all(case_dir);
	}
	Ok(format!("[PASS] {name} (0 hole pixels)"))
}

fn queue_mouth_water_seamless(queue: &mut Vec<QueuedRender>, args: &E2eArgs) -> Result<(PathBuf, PathBuf), String> {
	let name = "mouth_water_seamless_3d";
	let case_dir = args.out_dir.join(name);
	std::fs::create_dir_all(&case_dir).map_err(|e| format!("Failed to create {}: {e}", case_dir.display()))?;
	let out_path = case_dir.join(format!("{name}.png"));
	queue_render(queue, out_path.clone(), &split_args("--renderer 3d --lighting albedo --pan 400,0 --zoom 6"), &[]);
	Ok((case_dir, out_path))
}

fn eval_mouth_water_seamless(args: &E2eArgs, case_dir: &Path, out_path: &Path, failures: &HashMap<PathBuf, String>) -> Result<String, String> {
	let name = "mouth_water_seamless_3d";
	let img = load_rendered(out_path, failures)?;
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
		let _ = std::fs::remove_dir_all(case_dir);
	}
	Ok(format!("[PASS] {name} (0 water seam pixels)"))
}

struct TintRender {
	case_dir: PathBuf,
	scatter_a: PathBuf,
	scatter_b: PathBuf,
	sprite_a: PathBuf,
	sprite_b: PathBuf,
}

/// Queue the tint-stability probe: scatter and sprite at yaw 0 vs yaw 0.01
/// (geometry shift is sub-pixel, so any canopy colour change is the
/// per-instance tint hash re-randomizing — it must hash by stable world
/// origin, not view-rotated position).
fn queue_tint_stable(queue: &mut Vec<QueuedRender>, args: &E2eArgs) -> Result<TintRender, String> {
	let case_dir = args.out_dir.join("tint_stable");
	std::fs::create_dir_all(&case_dir).map_err(|e| format!("Failed to create {}: {e}", case_dir.display()))?;
	let scatter_a = case_dir.join("scatter_yaw0.png");
	let scatter_b = case_dir.join("scatter_yaw001.png");
	let sprite_a = case_dir.join("sprite_yaw0.png");
	let sprite_b = case_dir.join("sprite_yaw001.png");
	let common = split_args("--world-params worlds/reference.json --zoom 2.0 --pan -590,-836");
	queue_render(queue, scatter_a.clone(), &split_args("--renderer scatter --yaw 0"), &common);
	queue_render(queue, scatter_b.clone(), &split_args("--renderer scatter --yaw 0.01"), &common);
	queue_render(queue, sprite_a.clone(), &split_args("--renderer sprite --yaw 0"), &common);
	queue_render(queue, sprite_b.clone(), &split_args("--renderer sprite --yaw 0.01"), &common);
	Ok(TintRender { case_dir, scatter_a, scatter_b, sprite_a, sprite_b })
}

fn canopy_mae(a: &RgbImage, b: &RgbImage) -> Result<f64, String> {
	let (w, h) = a.dimensions();
	if b.dimensions() != (w, h) {
		return Err(format!("dimension mismatch: {:?} vs {:?}", a.dimensions(), b.dimensions()));
	}
	let (x0, x1) = (w / 4, w * 3 / 4);
	let (y0, y1) = (h / 4, h * 3 / 4);
	let mut sum = 0f64;
	let mut count = 0usize;
	for y in y0..y1 {
		for x in x0..x1 {
			let (pa, pb) = (a.get_pixel(x, y), b.get_pixel(x, y));
			// Canopy (feature foliage) pixels: green-dominant in either frame.
			if pa[1] > pa[0].saturating_add(8) || pb[1] > pb[0].saturating_add(8) {
				sum += (0..3).map(|c| (pa[c] as i32 - pb[c] as i32).unsigned_abs() as f64).sum::<f64>() / 3.0;
				count += 1;
			}
		}
	}
	if count < 1000 {
		return Err(format!("only {count} canopy pixels in centre crop — probe view is wrong"));
	}
	Ok(sum / count as f64)
}

fn eval_tint_stable(args: &E2eArgs, render: &TintRender, failures: &HashMap<PathBuf, String>) -> Result<String, String> {
	let (s0, s1) = (load_rendered(&render.scatter_a, failures)?, load_rendered(&render.scatter_b, failures)?);
	let (p0, p1) = (load_rendered(&render.sprite_a, failures)?, load_rendered(&render.sprite_b, failures)?);
	let scatter_mae = canopy_mae(&s0, &s1)?;
	let sprite_mae = canopy_mae(&p0, &p1)?;
	// Limits calibrated between the buggy build (scatter 5.09, sprite 7.90:
	// tint hash re-randomizes on any yaw change) and the fixed build
	// (scatter 0.35; sprite 4.87 — at yaw 0.01 sprite auto-transitions
	// through the scatter path, so its baseline is cross-path rendering
	// divergence, not tint).
	const SCATTER_LIMIT: f64 = 3.5;
	const SPRITE_LIMIT: f64 = 6.0;
	if scatter_mae > SCATTER_LIMIT || sprite_mae > SPRITE_LIMIT {
		let preview = render.case_dir.join("preview.png");
		let _ = save_preview(&s0, &s1, 480, &preview);
		return Err(format!(
			"tint_stable failed: per-tree tint changed between yaw 0 and yaw 0.01 (scatter mae={scatter_mae:.2} limit {SCATTER_LIMIT}, sprite mae={sprite_mae:.2} limit {SPRITE_LIMIT}); preview: {}",
			preview.display()
		));
	}
	if !args.keep_artifacts {
		let _ = std::fs::remove_dir_all(&render.case_dir);
	}
	Ok(format!("[PASS] tint_stable (scatter mae={scatter_mae:.2} <= {SCATTER_LIMIT}, sprite mae={sprite_mae:.2} <= {SPRITE_LIMIT})"))
}

fn queue_parity_case(queue: &mut Vec<QueuedRender>, args: &E2eArgs, case: &ParityCase) -> Result<(PathBuf, PathBuf, PathBuf), String> {
	let case_dir = args.out_dir.join(case.name);
	std::fs::create_dir_all(&case_dir).map_err(|e| format!("{}: mkdir failed: {e}", case.name))?;
	let a_path = case_dir.join("a.png");
	let b_path = case_dir.join("b.png");
	let common = split_args(case.common_args);
	queue_render(queue, a_path.clone(), &split_args(case.a_args), &common);
	queue_render(queue, b_path.clone(), &split_args(case.b_args), &common);
	Ok((case_dir, a_path, b_path))
}

fn eval_parity_case(args: &E2eArgs, case: &ParityCase, case_dir: &Path, a_path: &Path, b_path: &Path, failures: &HashMap<PathBuf, String>) -> Result<String, String> {
	let res_a = load_rendered(a_path, failures);
	let res_b = load_rendered(b_path, failures);
	let (img_a, img_b) = match (res_a, res_b) {
		(Ok(a), Ok(b)) => (a, b),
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
		let _ = std::fs::remove_dir_all(case_dir);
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

		// Queue every render first, then execute them as batch shards (one
		// device/asset load per shard). Evaluation order below is unchanged.
		let mut queue: Vec<QueuedRender> = Vec::new();
		let mut pan_renders: Vec<PanRender> = Vec::new();
		let mut upright_render: Option<(PathBuf, PathBuf)> = None;
		let mut hole_renders: Vec<(&'static str, (f64, f64, f64, f64), PathBuf, PathBuf)> = Vec::new();
		let mut mouth_render: Option<(PathBuf, PathBuf)> = None;
		let mut tint_render: Option<TintRender> = None;
		let mut parity_renders: Vec<(&ParityCase, PathBuf, PathBuf, PathBuf)> = Vec::new();

		if !args.quick {
			let modes = [("sprite", "--renderer sprite"), ("3d", "--renderer 3d --3d-shadow map"), ("impostor", "--renderer impostor"), ("scatter", "--renderer scatter")];
			for (mode_name, mode_flags) in modes.into_iter().filter(|(mode_name, _)| filter.is_none_or(|f| format!("pan_direction_{mode_name}").contains(f))) {
				match queue_pan_direction(&mut queue, &args, mode_name, mode_flags) {
					Ok(render) => pan_renders.push(render),
					Err(e) => {
						eprintln!("[FAIL] {e}");
						failures.push(e);
					},
				}
			}

			if filter.is_none_or(|f| "upright_and_culling".contains(f)) {
				match queue_upright_and_culling(&mut queue, &args) {
					Ok(render) => upright_render = Some(render),
					Err(e) => {
						eprintln!("[FAIL] {e}");
						failures.push(e);
					},
				}
			}

			// At zoom=6, the radius=1 waterworld covers the frame and its 4 inner tile
			// triple-junctions lie well inside the central ROI.
			let hole_cases: Vec<(&'static str, &'static str, (f64, f64, f64, f64))> = [
				("waterworld_closeup_3d", "--renderer 3d --3d-shadow map --water-world --zoom 6", (0.10, 0.90, 0.15, 0.85)),
				("land_closeup_3d", "--renderer 3d --zoom 16 --pan 400,-200", (0., 1., 0., 1.)),
			]
			.into_iter()
			.filter(|(name, _, _)| filter.is_none_or(|f| name.contains(f)))
			.collect();
			for (name, cli, roi) in hole_cases {
				match queue_no_holes_3d(&mut queue, &args, name, cli) {
					Ok((case_dir, out_path)) => hole_renders.push((name, roi, case_dir, out_path)),
					Err(e) => {
						eprintln!("[FAIL] {e}");
						failures.push(e);
					},
				}
			}

			if filter.is_none_or(|f| "mouth_water_seamless_3d".contains(f)) {
				match queue_mouth_water_seamless(&mut queue, &args) {
					Ok(render) => mouth_render = Some(render),
					Err(e) => {
						eprintln!("[FAIL] {e}");
						failures.push(e);
					},
				}
			}

			if filter.is_none_or(|f| "tint_stable".contains(f)) {
				match queue_tint_stable(&mut queue, &args) {
					Ok(render) => tint_render = Some(render),
					Err(e) => {
						eprintln!("[FAIL] {e}");
						failures.push(e);
					},
				}
			}
		}

		let mut cases: Vec<&ParityCase> = PARITY_CASES.iter().filter(|c| filter.is_none_or(|f| c.name.contains(f))).collect();
		if args.quick {
			cases.retain(|c| QUICK_CASES.contains(&c.name));
		}
		for case in &cases {
			match queue_parity_case(&mut queue, &args, case) {
				Ok((case_dir, a_path, b_path)) => parity_renders.push((case, case_dir, a_path, b_path)),
				Err(e) => {
					eprintln!("[FAIL] {e}");
					failures.push(e);
				},
			}
		}

		let render_failures = execute_queue(&queue, &bin_path, &args.out_dir, &args.resolution, args.jobs)?;
		for render in &pan_renders {
			report(eval_pan_direction(&args, render, &render_failures), &mut failures);
		}
		if let Some((case_dir, out_path)) = &upright_render {
			report(eval_upright_and_culling(&args, case_dir, out_path, &render_failures), &mut failures);
		}
		for (name, roi, case_dir, out_path) in &hole_renders {
			report(eval_no_holes_3d(&args, name, case_dir, out_path, *roi, &render_failures), &mut failures);
		}
		if let Some((case_dir, out_path)) = &mouth_render {
			report(eval_mouth_water_seamless(&args, case_dir, out_path, &render_failures), &mut failures);
		}
		if let Some(render) = &tint_render {
			report(eval_tint_stable(&args, render, &render_failures), &mut failures);
		}
		for (case, case_dir, a_path, b_path) in &parity_renders {
			report(eval_parity_case(&args, case, case_dir, a_path, b_path, &render_failures), &mut failures);
		}
		if !args.keep_artifacts {
			let _ = std::fs::remove_dir_all(args.out_dir.join("_batch"));
		}
	}

	if failures.is_empty() {
		println!("All E2E checks passed.");
		Ok(())
	} else {
		Err(format!("{} E2E check(s) failed", failures.len()))
	}
}
