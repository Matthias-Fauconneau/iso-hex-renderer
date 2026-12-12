use std::path::{Path, PathBuf};

use clap::Args;
use serde_json::json;

use crate::{
	assert_seamless::assert_directory_seamless,
	glb::{GlbDoc, count_glb_triangles, format_bytes, prune_empty_primitives, remap_accessors_and_repack_bin, resolve_glb_opt, run_glb_opt},
};

fn parse_glob_pattern(value: &str) -> Result<glob::Pattern, String> { glob::Pattern::new(value).map_err(|e| format!("Invalid glob pattern '{value}': {e}")) }

#[derive(Args, Debug, Clone)]
pub struct Optimize3dArgs {
	/// Input .glb files (default: all *.glb in assets/source/)
	pub inputs: Vec<PathBuf>,

	/// Output directory (default: assets/3d)
	#[arg(short = 'o', long)]
	pub output_dir: Option<PathBuf>,

	/// Lower triangle ratio floor for glb-opt so --error governs simplification
	#[arg(long, default_value_t = 0.1)]
	pub ratio: f64,

	/// Maximum normalized geometric error for glb-opt
	#[arg(long, default_value_t = 0.001)]
	pub error: f64,

	/// Do not pass --preserve-colors to glb-opt
	#[arg(long)]
	pub no_preserve_colors: bool,

	/// Ignore primitives whose material name matches any of these globs (pass `--ignore-material=` to disable)
	#[arg(long = "ignore-material", value_name = "GLOB", value_delimiter = ',', default_value = "*_water", value_parser = parse_glob_pattern)]
	pub ignore_materials: Vec<glob::Pattern>,

	/// Maximum allowed vertical deviation (in GLB units) when fitting a plane to ignored water primitives
	#[arg(long, default_value_t = 0.15)]
	pub max_plane_error: f64,

	/// Path to glb-opt binary (default: auto-detect)
	#[arg(long)]
	pub glb_opt: Option<String>,

	/// Rebuild even when output is newer than input
	#[arg(short = 'f', long)]
	pub force: bool,

	/// Print planned actions without writing files
	#[arg(short = 'n', long)]
	pub dry_run: bool,
}

#[derive(Debug, Clone, Copy)]
struct WaterPlane {
	fan_y: [f64; 7], // [center, c0, c1, c2, c3, c4, c5]
	max_error: f64,
	rms_error: f64,
}

fn should_ignore_material(mat_name: Option<&str>, ignore_globs: &[glob::Pattern]) -> bool {
	let Some(name) = mat_name else {
		return false;
	};
	ignore_globs.iter().any(|pat| !pat.as_str().is_empty() && pat.matches(name))
}

fn hex_corners_xz() -> [[f64; 2]; 6] {
	let a = 6.0;
	let r = (2.0 * a) / 3.0f64.sqrt();
	let h = r * 0.5;
	[[a, h], [0.0, r], [-a, h], [-a, -h], [0.0, -r], [a, -h]]
}

fn eval_fan_y(fan_y: &[f64; 7], x: f64, z: f64) -> f64 {
	let corners = hex_corners_xz();
	for t in 0..6 {
		let p1 = corners[t];
		let p2 = corners[(t + 1) % 6];
		let det = p1[0] * p2[1] - p2[0] * p1[1];
		if det.abs() < 1e-12 {
			continue;
		}
		let w1 = (x * p2[1] - z * p2[0]) / det;
		let w2 = (p1[0] * z - p1[1] * x) / det;
		let w0 = 1.0 - w1 - w2;
		if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
			return w0 * fan_y[0] + w1 * fan_y[1 + t] + w2 * fan_y[1 + ((t + 1) % 6)];
		}
	}
	fan_y[0]
}

fn fit_water_plane(points: &[[f32; 3]]) -> WaterPlane {
	let n = points.len() as f64;
	let (mut sxx, mut sxz, mut sx, mut szz, mut sz) = (0.0, 0.0, 0.0, 0.0, 0.0);
	let (mut sxy, mut szy, mut sy) = (0.0, 0.0, 0.0);
	for &[x, y, z] in points {
		let (x, y, z) = (x as f64, y as f64, z as f64);
		sxx += x * x;
		sxz += x * z;
		sx += x;
		szz += z * z;
		sz += z;
		sxy += x * y;
		szy += z * y;
		sy += y;
	}

	let (a, b, c) = solve_3x3([[sxx, sxz, sx], [sxz, szz, sz], [sx, sz, n]], [sxy, szy, sy]).unwrap_or((0.0, 0.0, sy / n.max(1.0)));

	let mut max_error = 0.0f64;
	let mut sq_sum = 0.0f64;
	for &[x, y, z] in points {
		let pred = a * (x as f64) + b * (z as f64) + c;
		let err = ((y as f64) - pred).abs();
		max_error = max_error.max(err);
		sq_sum += err * err;
	}
	let rms_error = (sq_sum / n.max(1.0)).sqrt();
	let corners = hex_corners_xz();
	if max_error <= 0.025 {
		// Sample actual mesh heights at centre/corners when available so
		// shared corners match neighbours' meshes exactly (plane-fit
		// extrapolation drifts per tile and steps at joins).
		let nearest_y = |qx: f64, qz: f64, fallback: f64| -> f64 {
			let mut best: Option<(f64, f64)> = None;
			for &[x, y, z] in points {
				let d2 = (x as f64 - qx).powi(2) + (z as f64 - qz).powi(2);
				if best.map_or(true, |(bd, _)| d2 < bd) {
					best = Some((d2, y as f64));
				}
			}
			match best {
				Some((d2, y)) if d2 < 1.0 => y,
				_ => fallback,
			}
		};
		let mut fan_y = [0.0; 7];
		for i in 0..6 {
			let pred = a * corners[i][0] + b * corners[i][1] + c;
			fan_y[1 + i] = nearest_y(corners[i][0], corners[i][1], pred);
		}
		// Centre as corner average: fan surface is then determined purely
		// by (canonical) corner heights, continuous across seams by
		// construction when corners match neighbours.
		fan_y[0] = fan_y[1..].iter().sum::<f64>() / 6.0;
		return WaterPlane { fan_y, max_error, rms_error };
	}

	// Non-planar transition (e.g. river mouth): fit a 6-triangle hex fan pinning each active
	// boundary edge to its observed water height so adjacent river/sea tiles stay seamless.
	let mean_y = sy / n.max(1.0);
	let (mut c_sum, mut c_cnt) = (0.0, 0usize);
	for &[x, y, z] in points {
		if (x as f64).hypot(z as f64) < 0.6 {
			c_sum += y as f64;
			c_cnt += 1;
		}
	}
	let center_y = if c_cnt > 0 { c_sum / c_cnt as f64 } else { mean_y };

	let mut edge_y = [None; 6];
	for e in 0..6 {
		let p0 = corners[e];
		let p1 = corners[(e + 1) % 6];
		let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
		let dx = p1[0] - p0[0];
		let dz = p1[1] - p0[1];
		let len = dx.hypot(dz);
		let (tx, tz) = (dx / len, dz / len);
		let (nx, nz) = (tz, -tx);
		let (mut sum, mut cnt) = (0.0, 0usize);
		for &[x, y, z] in points {
			let vx = x as f64 - mid[0];
			let vz = z as f64 - mid[1];
			if (vx * nx + vz * nz).abs() < 0.15 && (vx * tx + vz * tz).abs() < 0.5 * len {
				sum += y as f64;
				cnt += 1;
			}
		}
		if cnt > 0 {
			edge_y[e] = Some(sum / cnt as f64);
		}
	}

	let mut fan_y = [center_y; 7];
	for i in 0..6 {
		fan_y[1 + i] = match (edge_y[(i + 5) % 6], edge_y[i]) {
			(Some(a), Some(b)) => a.max(b),
			(Some(y), None) | (None, Some(y)) => y,
			(None, None) => center_y,
		};
	}
	fan_y[0] = fan_y[1..].iter().sum::<f64>() / 6.0;

	let mut fan_max = 0.0f64;
	let mut fan_sq = 0.0f64;
	for &[x, y, z] in points {
		let pred = eval_fan_y(&fan_y, x as f64, z as f64);
		let err = ((y as f64) - pred).abs();
		fan_max = fan_max.max(err);
		fan_sq += err * err;
	}
	WaterPlane { fan_y, max_error: fan_max, rms_error: (fan_sq / n.max(1.0)).sqrt() }
}

fn solve_3x3(mut m: [[f64; 3]; 3], mut rhs: [f64; 3]) -> Option<(f64, f64, f64)> {
	for col in 0..3 {
		let mut piv = col;
		let mut best = m[col][col].abs();
		for r in (col + 1)..3 {
			let v = m[r][col].abs();
			if v > best {
				best = v;
				piv = r;
			}
		}
		if best < 1e-12 {
			return None;
		}
		if piv != col {
			m.swap(col, piv);
			rhs.swap(col, piv);
		}
		let diag = m[col][col];
		for r in (col + 1)..3 {
			let f = m[r][col] / diag;
			for c in col..3 {
				m[r][c] -= f * m[col][c];
			}
			rhs[r] -= f * rhs[col];
		}
	}
	let x2 = rhs[2] / m[2][2];
	let x1 = (rhs[1] - m[1][2] * x2) / m[1][1];
	let x0 = (rhs[0] - m[0][1] * x1 - m[0][2] * x2) / m[0][0];
	Some((x0, x1, x2))
}

fn filter_visible_water_verts(water_verts: &[[f32; 3]], ground_verts: &[[f32; 3]]) -> Vec<[f32; 3]> {
	if ground_verts.is_empty() {
		return water_verts.to_vec();
	}
	// Spatial grid over XZ so nearest-ground-vertex lookup is O(1) per water vertex.
	const CELL: f32 = 0.5;
	let mut grid: std::collections::HashMap<(i32, i32), Vec<[f32; 3]>> = std::collections::HashMap::new();
	for &g in ground_verts {
		let cx = (g[0] / CELL).floor() as i32;
		let cz = (g[2] / CELL).floor() as i32;
		grid.entry((cx, cz)).or_default().push(g);
	}
	let mut visible = Vec::with_capacity(water_verts.len());
	for &w in water_verts {
		let cx = (w[0] / CELL).floor() as i32;
		let cz = (w[2] / CELL).floor() as i32;
		let mut best_d2 = f32::INFINITY;
		let mut best_gy = f32::NEG_INFINITY;
		for dx in -1..=1 {
			for dz in -1..=1 {
				if let Some(bucket) = grid.get(&(cx + dx, cz + dz)) {
					for &g in bucket {
						let d2 = (g[0] - w[0]) * (g[0] - w[0]) + (g[2] - w[2]) * (g[2] - w[2]);
						if d2 < best_d2 {
							best_d2 = d2;
							best_gy = g[1];
						}
					}
				}
			}
		}
		if !best_d2.is_finite() || w[1] >= best_gy - 0.005 {
			visible.push(w);
		}
	}
	visible
}

fn strip_ignored_materials(doc: &mut GlbDoc, ignore_globs: &[glob::Pattern], max_plane_error: f64, path: &Path) -> Result<(bool, Option<WaterPlane>, bool, Option<f64>), String> {
	let align_y_offset = doc.json.get("asset").and_then(|a| a.get("extras")).and_then(|e| e.get("align_y_offset")).and_then(|v| v.as_f64());
	let mats = doc.json.get("materials").and_then(|v| v.as_array()).cloned().unwrap_or_default();
	let mesh_count = doc.json.get("meshes").and_then(|v| v.as_array()).map(|m| m.len()).unwrap_or(0);

	let mut ignored_verts: Vec<[f32; 3]> = Vec::new();
	let mut ground_verts: Vec<[f32; 3]> = Vec::new();
	let mut has_ground = false;

	for m_idx in 0..mesh_count {
		let prims = doc.json["meshes"][m_idx].get("primitives").and_then(|v| v.as_array()).cloned().unwrap_or_default();
		let mut kept_prims = Vec::with_capacity(prims.len());
		for prim in prims {
			let mat_name = prim.get("material").and_then(|v| v.as_u64()).and_then(|i| mats.get(i as usize)).and_then(|m| m.get("name")).and_then(|n| n.as_str());
			if should_ignore_material(mat_name, ignore_globs) {
				if let Some(pos_idx) = prim.get("attributes").and_then(|a| a.get("POSITION")).and_then(|v| v.as_u64()).map(|v| v as usize) {
					ignored_verts.extend(doc.read_vec3_f32(pos_idx)?);
				}
				continue;
			}
			if mat_name == Some("receiver_ground") {
				has_ground = true;
				if let Some(pos_idx) = prim.get("attributes").and_then(|a| a.get("POSITION")).and_then(|v| v.as_u64()).map(|v| v as usize) {
					ground_verts.extend(doc.read_vec3_f32(pos_idx)?);
				}
			}
			kept_prims.push(prim);
		}
		doc.json["meshes"][m_idx]["primitives"] = json!(kept_prims);
	}

	if ignored_verts.is_empty() {
		return Ok((false, None, has_ground, align_y_offset));
	}

	let visible_verts = filter_visible_water_verts(&ignored_verts, &ground_verts);
	if visible_verts.is_empty() {
		return Ok((true, None, has_ground, align_y_offset));
	}
	let plane = fit_water_plane(&visible_verts);
	if plane.max_error > max_plane_error {
		return Err(format!(
			"{}: ignored water geometry is not well-approximated by a plane (max_error={:.4} > {:.4}, rms_error={:.4})",
			path.display(),
			plane.max_error,
			max_plane_error,
			plane.rms_error
		));
	}
	if !has_ground {
		return Err(format!("{}: tile has water removed but no receiver_ground underwater ground", path.display()));
	}

	// Canonical fan corners for Bab tiles: corner height is a deterministic
	// function of the two adjacent edge states (sea > W > N > land), so
	// neighbouring tiles' fans agree at shared corners of the same pair
	// type instead of drifting with per-tile plane fits. Centre = the
	// channel water level at tile centre (W > N > sea, matching ulam wl
	// at the centre point): a corner-average centre sags below the
	// centreline level on pure-channel tiles and bands pale at joins.
	// Corner i sits between edges i and i+1 (fan_y[1+i] at hex_corners_xz()[i]).
	let mut plane = plane;
	if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
		if stem.starts_with("bab_") {
			if let Ok(entry) = std::fs::read_to_string(format!("assets/river/{stem}.ulam")) {
				let state_of = |i: usize| -> Option<u8> {
					let needle = format!("s{i}:");
					let pos = entry.find(&needle)?;
					entry[pos + needle.len()..].trim_start().chars().next()?.to_digit(10).map(|d| d as u8)
				};
				if let (Some(s0), Some(s1), Some(s2), Some(s3), Some(s4), Some(s5)) =
					(state_of(0), state_of(1), state_of(2), state_of(3), state_of(4), state_of(5))
				{
					let states = [s0, s1, s2, s3, s4, s5];
					let off = align_y_offset.unwrap_or(0.3909);
					let level = |a: u8, b: u8| -> f64 {
						if a == 5 || b == 5 {
							-0.03 + off
						} else if a == 4 || b == 4 {
							0.06 + off
						} else if a == 3 || b == 3 {
							0.075 + off
						} else {
							0.06 + off
						}
					};
					let mut fan_y = [0.0; 7];
					for i in 0..6 {
						fan_y[1 + i] = level(states[i], states[(i + 1) % 6]);
					}
					fan_y[0] = if states.contains(&4) {
						0.06 + off
					} else if states.contains(&3) {
						0.075 + off
					} else if states.contains(&5) {
						-0.03 + off
					} else {
						0.06 + off
					};
					plane.fan_y = fan_y;
				}
			}
		}
	}

	Ok((true, Some(plane), has_ground, align_y_offset))
}

fn write_water_plane_metadata(path: &Path, plane: Option<WaterPlane>, align_y_offset: Option<f64>) -> Result<(), String> {
	if plane.is_none() && align_y_offset.is_none() {
		return Ok(());
	}
	let mut doc = GlbDoc::read(path)?;
	if doc.json.get("asset").is_none() {
		doc.json["asset"] = json!({ "version": "2.0" });
	}
	if !doc.json["asset"]["extras"].is_object() {
		doc.json["asset"]["extras"] = json!({});
	}
	if let Some(off) = align_y_offset {
		doc.json["asset"]["extras"]["align_y_offset"] = json!(off);
	}
	if let Some(p) = plane {
		doc.json["asset"]["extras"]["water_plane"] = json!({
			"fan_y": p.fan_y,
			"max_error": p.max_error,
			"rms_error": p.rms_error,
		});
	}
	doc.write(path)
}

fn optimize_one(
	src: &Path,
	dst: &Path,
	glb_opt: &str,
	ratio: f64,
	error: f64,
	preserve_colors: bool,
	ignore_materials: &[glob::Pattern],
	max_plane_error: f64,
	force: bool,
	dry_run: bool,
) -> Result<(usize, usize, u64, u64, Option<WaterPlane>, bool), String> {
	let src_bytes = std::fs::metadata(src).map_err(|e| format!("Failed to stat {}: {e}", src.display()))?.len();

	let mut doc = GlbDoc::read(src)?;
	let (stripped_any, water_plane, _has_ground, align_y_offset) = strip_ignored_materials(&mut doc, ignore_materials, max_plane_error, src)?;

	if !force && dst.exists() {
		let src_mtime = std::fs::metadata(src).and_then(|m| m.modified()).ok();
		let dst_mtime = std::fs::metadata(dst).and_then(|m| m.modified()).ok();
		if let (Some(sm), Some(dm)) = (src_mtime, dst_mtime) {
			if dm >= sm {
				return Ok((count_glb_triangles(src)?, count_glb_triangles(dst)?, src_bytes, std::fs::metadata(dst).map(|m| m.len()).unwrap_or(0), water_plane, true));
			}
		}
	}

	let src_tris = count_glb_triangles(src)?;
	if dry_run {
		println!("DRY-RUN: {glb_opt} --ratio {ratio:.4} --error {error}{} {} {}", if preserve_colors { " --preserve-colors" } else { "" }, src.display(), dst.display());
		return Ok((src_tris, src_tris, src_bytes, 0, water_plane, false));
	}

	if let Some(parent) = dst.parent() {
		std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
	}
	let tmp_stripped = dst.with_extension("stripped.glb.tmp");
	let tmp_opt = dst.with_extension("opt.glb.tmp");

	let work = (|| -> Result<(), String> {
		let opt_input = if stripped_any {
			remap_accessors_and_repack_bin(&mut doc.json, &mut doc.bin)?;
			doc.write(&tmp_stripped)?;
			prune_empty_primitives(&tmp_stripped)?;
			tmp_stripped.as_path()
		} else {
			src
		};
		run_glb_opt(glb_opt, opt_input, &tmp_opt, ratio, error, preserve_colors)?;
		prune_empty_primitives(&tmp_opt)?;
		write_water_plane_metadata(&tmp_opt, water_plane, align_y_offset)?;
		std::fs::rename(&tmp_opt, dst).map_err(|e| format!("Failed to move {} -> {}: {e}", tmp_opt.display(), dst.display()))
	})();

	let _ = std::fs::remove_file(&tmp_stripped);
	if work.is_err() {
		let _ = std::fs::remove_file(&tmp_opt);
	}
	work?;

	let dst_tris = count_glb_triangles(dst)?;
	let dst_bytes = std::fs::metadata(dst).map(|m| m.len()).unwrap_or(0);
	Ok((src_tris, dst_tris, src_bytes, dst_bytes, water_plane, false))
}

fn collect_glb_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
	for entry in std::fs::read_dir(dir).map_err(|e| format!("Failed to read {}: {e}", dir.display()))? {
		let path = entry.map_err(|e| e.to_string())?.path();
		if path.is_dir() {
			collect_glb_files_recursive(&path, out)?;
		} else if path.extension().and_then(|s| s.to_str()) == Some("glb") {
			out.push(path);
		}
	}
	Ok(())
}

pub fn run(args: Optimize3dArgs, repo_root: &Path) -> Result<(), String> {
	if !(0. < args.ratio && args.ratio <= 1.) {
		return Err(format!("--ratio must be in (0, 1], got {}", args.ratio));
	}

	let output_dir = args.output_dir.unwrap_or_else(|| repo_root.join("assets/3d"));
	// Default inputs walk assets/source recursively (features live in
	// subdirectories and were previously silently skipped, leaving
	// stale GLBs in assets/3d/features). Explicit inputs keep the
	// historical flat output-dir join.
	let source_dir = repo_root.join("assets/source");
	let pairs: Vec<(PathBuf, PathBuf)> = if args.inputs.is_empty() {
		let mut files = Vec::new();
		collect_glb_files_recursive(&source_dir, &mut files)?;
		files
			.iter()
			.map(|p| {
				let rel = p.strip_prefix(&source_dir).unwrap_or(p.as_path());
				(p.clone(), output_dir.join(rel))
			})
			.collect()
	} else {
		args.inputs
			.iter()
			.map(|p| (p.clone(), output_dir.join(p.file_name().unwrap_or_default())))
			.collect()
	};
	if pairs.is_empty() {
		return Err("No input .glb files found.".to_string());
	}

	let glb_opt = if args.dry_run && args.glb_opt.is_none() { "glb-opt".to_string() } else { resolve_glb_opt(args.glb_opt.as_deref(), repo_root)? };
	let preserve_colors = !args.no_preserve_colors;

	let mut total_src_tris = 0usize;
	let mut total_dst_tris = 0usize;
	let mut total_src_bytes = 0u64;
	let mut total_dst_bytes = 0u64;

	for (src, dst) in &pairs {
		if !src.is_file() {
			eprintln!("Skipping missing file: {}", src.display());
			continue;
		}
		let name = src.file_name().and_then(|s| s.to_str()).ok_or_else(|| format!("Invalid file name: {}", src.display()))?;
		if let Some(parent) = dst.parent() {
			std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
		}
		let (src_tris, dst_tris, src_bytes, dst_bytes, water_plane, skipped) =
			optimize_one(src, &dst, &glb_opt, args.ratio, args.error, preserve_colors, &args.ignore_materials, args.max_plane_error, args.force, args.dry_run)?;
		total_src_tris += src_tris;
		total_dst_tris += dst_tris;
		total_src_bytes += src_bytes;
		total_dst_bytes += dst_bytes;

		let tag = if skipped {
			"skipped (up-to-date)"
		} else if args.dry_run {
			"dry-run"
		} else {
			"optimized"
		};
		let pct = if src_tris > 0 { 100. * (dst_tris as f64) / (src_tris as f64) } else { 0. };
		let water_info = if let Some(wp) = water_plane {
			format!("  water(center={:.3}, max={:.4}, rms={:.4})", wp.fan_y[0], wp.max_error, wp.rms_error)
		} else {
			String::new()
		};
		println!("{name:<28} {src_tris:>7} -> {dst_tris:>7} tris ({pct:5.1}%)  {:>8} -> {:>8}  [{tag}]{water_info}", format_bytes(src_bytes), format_bytes(dst_bytes));
	}

	if total_src_tris > 0 {
		let pct = 100. * (total_dst_tris as f64) / (total_src_tris as f64);
		println!("{:<28} {total_src_tris:>7} -> {total_dst_tris:>7} tris ({pct:5.1}%)  {:>8} -> {:>8}", "TOTAL", format_bytes(total_src_bytes), format_bytes(total_dst_bytes));
	}

	if !args.dry_run {
		let rep = assert_directory_seamless(&output_dir, 0.005, 0.03, 0.005)?;
		if rep.tiles_checked > 0 {
			println!("Seamless check OK ({}): {} tiles (max_land_diff={:.5}, max_river_diff={:.5})", rep.directory.display(), rep.tiles_checked, rep.max_land_diff, rep.max_river_diff);
		}
	}
	Ok(())
}
