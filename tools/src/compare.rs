use std::{path::{Path, PathBuf}, process::Command};

use clap::Args;
use image::{ImageBuffer, Rgb, RgbImage, imageops::FilterType};
use iso_hex_world::{DEFAULT_WORLD_PARAMS_PATH, ProceduralParams, WorldLayout};

#[derive(Args, Debug, Clone)]
pub struct CompareArgs {
	/// CLI flags for render A
	#[arg(long, default_value = "--renderer scatter", allow_hyphen_values = true)]
	pub a: String,

	/// CLI flags for render B
	#[arg(long, default_value = "--renderer 3d --3d-shadow map", allow_hyphen_values = true)]
	pub b: String,

	/// Extra CLI flags passed to both renders (e.g. '--debug-world --yaw 15')
	#[arg(long, default_value = "", allow_hyphen_values = true)]
	pub common: String,

	/// Headless render resolution WxH
	#[arg(long, default_value = "1280x720")]
	pub resolution: String,

	/// Width of each panel in preview.png
	#[arg(long, default_value_t = 480)]
	pub preview_width: u32,

	/// Directory for a.png, b.png, and preview.png
	#[arg(long, default_value = "/tmp/iso-hex-compare")]
	pub out_dir: PathBuf,

	/// Skip 'cargo build --release' and use existing target/release/iso-hex-renderer
	#[arg(long)]
	pub no_build: bool,

	/// Crop rectangle X,Y,W,H to also stat + save (repeatable, clamped to frame)
	#[arg(long = "crop", value_name = "X,Y,W,H", value_parser = parse_crop)]
	pub crop: Vec<[u32; 4]>,
}

fn parse_crop(s: &str) -> Result<[u32; 4], String> {
	let parts: Vec<&str> = s.split(',').collect();
	if parts.len() != 4 {
		return Err(format!("Invalid --crop '{s}'. Expected X,Y,W,H"));
	}
	let mut out = [0u32; 4];
	for (i, p) in parts.iter().enumerate() {
		out[i] = p.trim().parse().map_err(|_| format!("Invalid --crop '{s}'. Expected X,Y,W,H as unsigned integers"))?;
	}
	if out[2] == 0 || out[3] == 0 {
		return Err(format!("Invalid --crop '{s}'. W and H must be > 0"));
	}
	Ok(out)
}

#[derive(Debug, Clone, Copy)]
pub struct CompareStats {
	pub bright_a: f64,
	pub bright_b: f64,
	pub pct_differ: f64,
	pub mae: f64,
}

/// Split whitespace-separated CLI flag strings (supports simple single/double quotes).
pub fn split_args(s: &str) -> Vec<String> {
	let mut out = Vec::new();
	let mut cur = String::new();
	let mut quote: Option<char> = None;
	for ch in s.chars() {
		match quote {
			Some(q) if ch == q => quote = None,
			Some(_) => cur.push(ch),
			None if ch == '\'' || ch == '"' => quote = Some(ch),
			None if ch.is_whitespace() => {
				if !cur.is_empty() {
					out.push(std::mem::take(&mut cur));
				}
			},
			None => cur.push(ch),
		}
	}
	if !cur.is_empty() {
		out.push(cur);
	}
	out
}

pub fn ensure_release_binary(repo_root: &Path, no_build: bool) -> Result<PathBuf, String> {
	let bin_path = repo_root.join("target/release/iso-hex-renderer");
	if !no_build {
		let status = Command::new("cargo").args(["build", "--release"]).current_dir(repo_root).status().map_err(|e| format!("Failed to invoke cargo build --release: {e}"))?;
		if !status.success() {
			return Err(format!("cargo build --release failed with {status}"));
		}
	} else if !bin_path.exists() {
		return Err(format!("Missing binary: {}", bin_path.display()));
	}
	Ok(bin_path)
}

pub fn run_render(bin_path: &Path, extra_args: &[String], common_args: &[String], resolution: &str, out_path: &Path, quiet: bool) -> Result<(), String> {
	let mut cmd = Command::new(bin_path);
	cmd.args(["--resolution", resolution]).args(common_args).args(extra_args).arg("-o").arg(out_path);
	if quiet {
		let output = cmd.output().map_err(|e| format!("Failed to run {}: {e}", bin_path.display()))?;
		if !output.status.success() {
			let stderr = String::from_utf8_lossy(&output.stderr);
			return Err(format!("Render failed ({}): {}", output.status, stderr.trim()));
		}
	} else {
		let status = cmd.status().map_err(|e| format!("Failed to run {}: {e}", bin_path.display()))?;
		if !status.success() {
			return Err(format!("Render failed ({status})"));
		}
	}
	Ok(())
}

pub fn compute_stats(img_a: &RgbImage, img_b: &RgbImage) -> Result<CompareStats, String> {
	if img_a.dimensions() != img_b.dimensions() {
		return Err(format!("Dimension mismatch: {:?} vs {:?}", img_a.dimensions(), img_b.dimensions()));
	}
	let a_raw = img_a.as_raw();
	let b_raw = img_b.as_raw();
	let pixel_count = (a_raw.len() / 3).max(1) as f64;
	let channel_count = a_raw.len().max(1) as f64;

	let mut sum_a = 0f64;
	let mut sum_b = 0f64;
	let mut sum_abs = 0f64;
	let mut differ_pixels = 0usize;

	for (pa, pb) in a_raw.chunks_exact(3).zip(b_raw.chunks_exact(3)) {
		let mut p_diff = 0f64;
		for c in 0..3 {
			let va = pa[c] as f64;
			let vb = pb[c] as f64;
			sum_a += va;
			sum_b += vb;
			let d = (va - vb).abs();
			sum_abs += d;
			p_diff += d;
		}
		if (p_diff / 3.) > 5. {
			differ_pixels += 1;
		}
	}

	Ok(CompareStats { bright_a: sum_a / channel_count, bright_b: sum_b / channel_count, pct_differ: (differ_pixels as f64 / pixel_count) * 100., mae: sum_abs / channel_count })
}

pub fn save_preview(img_a: &RgbImage, img_b: &RgbImage, preview_width: u32, preview_path: &Path) -> Result<(), String> {
	let (w, h) = img_a.dimensions();
	let pw = preview_width.max(1);
	let ph = (((h as f64) * (pw as f64 / w.max(1) as f64)).round() as u32).max(1);

	let mut diff_img: RgbImage = ImageBuffer::new(w, h);
	for (dst, (pa, pb)) in diff_img.as_mut().chunks_exact_mut(3).zip(img_a.as_raw().chunks_exact(3).zip(img_b.as_raw().chunks_exact(3))) {
		for c in 0..3 {
			let d = (pa[c] as i32 - pb[c] as i32).abs() * 4;
			dst[c] = d.clamp(0, 255) as u8;
		}
	}

	let panel_a = image::imageops::resize(img_a, pw, ph, FilterType::Lanczos3);
	let panel_b = image::imageops::resize(img_b, pw, ph, FilterType::Lanczos3);
	let panel_d = image::imageops::resize(&diff_img, pw, ph, FilterType::Lanczos3);

	let mut strip: RgbImage = ImageBuffer::new(pw * 3, ph);
	for y in 0..ph {
		for x in 0..pw {
			strip.put_pixel(x, y, *panel_a.get_pixel(x, y));
			strip.put_pixel(pw + x, y, *panel_b.get_pixel(x, y));
			strip.put_pixel(pw * 2 + x, y, *panel_d.get_pixel(x, y));
		}
	}
	if let Some(parent) = preview_path.parent() {
		std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
	}
	strip.save(preview_path).map_err(|e| format!("Failed to save {}: {e}", preview_path.display()))
}

pub fn load_rgb(path: &Path) -> Result<RgbImage, String> { image::open(path).map(|img| img.to_rgb8()).map_err(|e| format!("Failed to load {}: {e}", path.display())) }

/// Compute the `(x, y)` centroid of pixels differing from the top-left background pixel.
pub fn foreground_centroid(img: &RgbImage) -> Option<(f64, f64, usize)> {
	let (w, h) = img.dimensions();
	if w == 0 || h == 0 {
		return None;
	}
	let bg: Rgb<u8> = *img.get_pixel(0, 0);
	let mut sum_x = 0f64;
	let mut sum_y = 0f64;
	let mut count = 0usize;
	for y in 0..h {
		for x in 0..w {
			let p = img.get_pixel(x, y);
			let diff = (p[0] as i32 - bg[0] as i32).abs() + (p[1] as i32 - bg[1] as i32).abs() + (p[2] as i32 - bg[2] as i32).abs();
			if diff > 12 {
				sum_x += x as f64;
				sum_y += y as f64;
				count += 1;
			}
		}
	}
	if count == 0 { None } else { Some((sum_x / count as f64, sum_y / count as f64, count)) }
}

fn resolve_world_params_path(raw: &str, repo_root: &Path) -> PathBuf {
	let p = Path::new(raw);
	if p.is_absolute() || p.exists() { p.to_path_buf() } else { repo_root.join(p) }
}

/// Refuse comparing a `sprite`-mode render at a yaw that is not a 60° multiple:
/// `sprite` only has 6 baked yaw steps and silently snaps unaligned angles to
/// the nearest step, which would misalign it against free-yaw modes.
fn validate_sprite_yaw(label: &str, args: &[String], repo_root: &Path) -> Result<(), String> {
	let mut renderer: Option<&str> = None;
	let mut yaw_str: Option<&str> = None;
	let mut world_params: Option<&str> = None;
	let mut world_layout: Option<&str> = None;
	let mut is_non_procedural_world = false;

	let mut i = 0;
	while i < args.len() {
		let arg = &args[i];
		if let Some((name, val)) = arg.split_once('=') {
			match name {
				"--renderer" => renderer = Some(val),
				"--yaw" => yaw_str = Some(val),
				"--world-params" => world_params = Some(val),
				"--world-layout" => world_layout = Some(val),
				_ => {},
			}
			i += 1;
		} else {
			match arg.as_str() {
				"--renderer" if i + 1 < args.len() => {
					renderer = Some(&args[i + 1]);
					i += 2;
				},
				"--yaw" if i + 1 < args.len() => {
					yaw_str = Some(&args[i + 1]);
					i += 2;
				},
				"--world-params" if i + 1 < args.len() => {
					world_params = Some(&args[i + 1]);
					i += 2;
				},
				"--world-layout" if i + 1 < args.len() => {
					world_layout = Some(&args[i + 1]);
					i += 2;
				},
				"--debug-world" | "--water-world" | "--shrub-world" => {
					is_non_procedural_world = true;
					i += 1;
				},
				_ => i += 1,
			}
		}
	}

	// `iso-hex-renderer` defaults to `--renderer sprite` when omitted.
	if !renderer.is_none_or(|r| r.eq_ignore_ascii_case("sprite")) {
		return Ok(());
	}

	let (yaw_deg, source) = if let Some(raw) = yaw_str {
		let deg: f64 = raw.trim().parse().map_err(|_| format!("Invalid --yaw '{raw}' for {label}. Expected a finite angle in degrees"))?;
		if !deg.is_finite() {
			return Err(format!("Invalid --yaw '{raw}' for {label}. Expected a finite angle in degrees"));
		}
		(deg, "explicit --yaw")
	} else if !is_non_procedural_world {
		let params_path = world_params.map_or_else(|| repo_root.join(DEFAULT_WORLD_PARAMS_PATH), |p| resolve_world_params_path(p, repo_root));
		let params = ProceduralParams::load_or_default(&params_path);
		let is_reference = match world_layout {
			Some(l) => l.eq_ignore_ascii_case("reference"),
			None => params.layout == WorldLayout::Reference,
		};
		if is_reference {
			if let Some(def) = &params.reference { (def.camera_yaw_deg as f64, "world definition camera_yaw_deg") } else { (0.0, "default") }
		} else {
			(0.0, "default")
		}
	} else {
		(0.0, "default")
	};

	let snapped_deg = (yaw_deg / 60.0).round() * 60.0;
	if (yaw_deg - snapped_deg).abs() >= 1e-3 {
		return Err(format!(
			"Refusing non-60° yaw ({yaw_deg}°, from {source}) in sprite mode for {label}: sprite mode snaps to 60° steps (nearest {snapped_deg}°), which would misalign the comparison. Pass a multiple of 60° via --yaw or use --renderer scatter/impostor/3d."
		));
	}
	Ok(())
}

pub fn run(args: CompareArgs, repo_root: &Path) -> Result<(), String> {
	let common_args = split_args(&args.common);
	let a_args = split_args(&args.a);
	let b_args = split_args(&args.b);

	let a_full: Vec<String> = [common_args.as_slice(), a_args.as_slice()].concat();
	let b_full: Vec<String> = [common_args.as_slice(), b_args.as_slice()].concat();
	validate_sprite_yaw("render A", &a_full, repo_root)?;
	validate_sprite_yaw("render B", &b_full, repo_root)?;

	let bin_path = ensure_release_binary(repo_root, args.no_build)?;
	std::fs::create_dir_all(&args.out_dir).map_err(|e| format!("Failed to create {}: {e}", args.out_dir.display()))?;

	let a_path = args.out_dir.join("a.png");
	let b_path = args.out_dir.join("b.png");
	let preview_path = args.out_dir.join("preview.png");

	// Batched path: when A and B share world selection, render both in one
	// --batch process (world/Vulkan/assets loaded once). Differing worlds
	// cannot share a batch process, so fall back to two single renders.
	let (common_world, common_view) = crate::e2e::split_world_args(&common_args);
	let (a_world, a_view) = crate::e2e::split_world_args(&a_args);
	let (b_world, b_view) = crate::e2e::split_world_args(&b_args);
	if a_world == b_world {
		let a_job_args: Vec<String> = [common_view.clone(), a_view].concat();
		let b_job_args: Vec<String> = [common_view, b_view].concat();
		let jobs = [
			serde_json::json!({ "output": a_path, "args": a_job_args }),
			serde_json::json!({ "output": b_path, "args": b_job_args }),
		];
		let jobs_path = args.out_dir.join("jobs.jsonl");
		let text = jobs.iter().map(|j| j.to_string()).collect::<Vec<_>>().join("\n") + "\n";
		std::fs::write(&jobs_path, text).map_err(|e| format!("Failed to write {}: {e}", jobs_path.display()))?;
		let mut world_flags = common_world;
		world_flags.extend(a_world);
		let output = Command::new(&bin_path)
			.args(["--resolution", &args.resolution])
			.args(&world_flags)
			.args(["--batch", &jobs_path.to_string_lossy()])
			.output()
			.map_err(|e| format!("Failed to run {}: {e}", bin_path.display()))?;
		if !output.status.success() {
			let stderr = String::from_utf8_lossy(&output.stderr);
			let lines: Vec<&str> = stderr.lines().collect();
			let tail = lines[lines.len().saturating_sub(12)..].join("\n");
			return Err(format!("Batch render failed ({}): {tail}", output.status));
		}
		if !output.stdout.is_empty() {
			print!("{}", String::from_utf8_lossy(&output.stdout));
		}
	} else {
		run_render(&bin_path, &a_args, &common_args, &args.resolution, &a_path, false)?;
		run_render(&bin_path, &b_args, &common_args, &args.resolution, &b_path, false)?;
	}

	let img_a = load_rgb(&a_path)?;
	let img_b = load_rgb(&b_path)?;
	let stats = compute_stats(&img_a, &img_b)?;

	println!("A ({}): mean brightness = {:.2}", args.a, stats.bright_a);
	println!("B ({}): mean brightness = {:.2}", args.b, stats.bright_b);
	println!("Diff: {:.2}% pixels > 5/255, mean abs diff = {:.2}", stats.pct_differ, stats.mae);

	save_preview(&img_a, &img_b, args.preview_width, &preview_path)?;
	println!("Saved preview (A | B | 4x diff): {}", preview_path.display());

	let (img_w, img_h) = img_a.dimensions();
	for (i, crop) in args.crop.iter().enumerate() {
		let [x, y, w, h] = *crop;
		if x >= img_w || y >= img_h {
			return Err(format!("--crop[{i}] {crop:?} starts outside {}x{} frame", img_w, img_h));
		}
		let (cw, ch) = (w.min(img_w - x), h.min(img_h - y));
		let ca = image::imageops::crop_imm(&img_a, x, y, cw, ch).to_image();
		let cb = image::imageops::crop_imm(&img_b, x, y, cw, ch).to_image();
		let cs = compute_stats(&ca, &cb)?;
		println!("Crop[{i}] x={x} y={y} w={cw} h={ch}: bright A={:.2} B={:.2} diff={:.2}% mae={:.2}", cs.bright_a, cs.bright_b, cs.pct_differ, cs.mae);
		ca.save(args.out_dir.join(format!("crop{i}_a.png"))).map_err(|e| format!("Failed to save crop{i}_a.png: {e}"))?;
		cb.save(args.out_dir.join(format!("crop{i}_b.png"))).map_err(|e| format!("Failed to save crop{i}_b.png: {e}"))?;
		save_preview(&ca, &cb, args.preview_width, &args.out_dir.join(format!("crop{i}_preview.png")))?;
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;

	fn repo_root() -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf() }

	#[test]
	fn sprite_yaw_rejects_non_60_deg() {
		let root = repo_root();
		assert!(validate_sprite_yaw("render A", &split_args("--renderer sprite --yaw 15"), &root).is_err());
		assert!(validate_sprite_yaw("render A", &split_args("--renderer=sprite --yaw=0.01"), &root).is_err());
		assert!(validate_sprite_yaw("render A", &split_args("--yaw -30"), &root).is_err());
		// Reference world camera_yaw_deg is 225.0 when --yaw is omitted.
		assert!(validate_sprite_yaw("render A", &split_args("--renderer sprite --world-params worlds/reference.json"), &root).is_err());
	}

	#[test]
	fn sprite_yaw_allows_60_deg_steps_and_other_renderers() {
		let root = repo_root();
		for yaw in [-120, -60, 0, 60, 120, 180, 240, 300, 360] {
			let args = split_args(&format!("--renderer sprite --yaw {yaw}"));
			assert!(validate_sprite_yaw("render A", &args, &root).is_ok(), "yaw {yaw} should be allowed");
		}
		assert!(validate_sprite_yaw("render A", &split_args("--renderer sprite --world-params worlds/reference.json --yaw 240"), &root).is_ok());
		assert!(validate_sprite_yaw("render A", &split_args("--renderer scatter --yaw 15"), &root).is_ok());
		assert!(validate_sprite_yaw("render B", &split_args("--renderer 3d --world-params worlds/reference.json"), &root).is_ok());
	}
}
