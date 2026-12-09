use std::{collections::BTreeSet, path::{Path, PathBuf}};

use clap::Args;
use serde_json::json;

use crate::{assert_seamless::assert_directory_seamless, glb::{GlbDoc, collect_glb_files}};

#[derive(Args, Debug, Clone)]
pub struct AlignArgs {
	/// GLB files or directories (defaults to assets/source/{dense,tile}_*.glb and ulam/mangrove/*.glb)
	pub paths: Vec<PathBuf>,

	/// Only inspect and report global minimum Y without modifying files
	#[arg(short = 'n', long)]
	pub dry_run: bool,

	/// Explicit Y offset instead of -global_orig_min_y (e.g. 0.52)
	#[arg(long)]
	pub offset: Option<f64>,
}

fn get_prev_offset(doc: &GlbDoc) -> f64 { doc.json.get("asset").and_then(|a| a.get("extras")).and_then(|e| e.get("align_y_offset")).and_then(|v| v.as_f64()).unwrap_or(0.) }

fn set_offset_metadata(doc: &mut GlbDoc, offset: f64) {
	if doc.json.get("asset").is_none() {
		doc.json["asset"] = json!({ "version": "2.0" });
	}
	if !doc.json["asset"]["extras"].is_object() {
		doc.json["asset"]["extras"] = json!({});
	}
	doc.json["asset"]["extras"]["align_y_offset"] = json!(offset);
}

/// `water_plane.fan_y` is authored in the same frame as the mesh vertices, so it must move
/// with them whenever the alignment offset changes. Otherwise the runtime water surface
/// stays behind the terrain and exposes the submerged bed (most visibly at river mouths).
fn shift_water_plane_json(root: &mut serde_json::Value, delta: f64) {
	if delta == 0. {
		return;
	}
	let Some(fan_y) = root.get_mut("asset").and_then(|a| a.get_mut("extras")).and_then(|e| e.get_mut("water_plane")).and_then(|w| w.get_mut("fan_y")).and_then(|v| v.as_array_mut()) else {
		return;
	};
	for y in fan_y {
		if let Some(v) = y.as_f64() {
			*y = json!(v + delta);
		}
	}
}

fn shift_water_plane(doc: &mut GlbDoc, delta: f64) { shift_water_plane_json(&mut doc.json, delta); }

fn inspect_y_state(path: &Path) -> Result<(f64, f64), String> {
	let doc = GlbDoc::read(path)?;
	let mut min_y = f64::INFINITY;
	for (_, offset, count) in doc.position_accessors(path)? {
		for i in 0..count {
			let p = offset + i * 12 + 4;
			let y = f32::from_le_bytes(doc.bin[p..p + 4].try_into().unwrap()) as f64;
			min_y = min_y.min(y);
		}
	}
	Ok((min_y, get_prev_offset(&doc)))
}

fn apply_target_offset(path: &Path, target_offset: f64) -> Result<(f64, f64, f64), String> {
	let mut doc = GlbDoc::read(path)?;
	let prev_offset = get_prev_offset(&doc);
	let delta = target_offset - prev_offset;
	let mut file_min_y = f64::INFINITY;
	let mut file_max_y = f64::NEG_INFINITY;

	let accessors = doc.position_accessors(path)?;
	for (acc_idx, offset, count) in accessors {
		let mut lo_y = f64::INFINITY;
		let mut hi_y = f64::NEG_INFINITY;
		for i in 0..count {
			let p = offset + i * 12 + 4;
			let cur = f32::from_le_bytes(doc.bin[p..p + 4].try_into().unwrap()) as f64;
			let next = (cur + delta) as f32;
			doc.bin[p..p + 4].copy_from_slice(&next.to_le_bytes());
			let y = next as f64;
			lo_y = lo_y.min(y);
			hi_y = hi_y.max(y);
		}
		if count > 0 {
			let acc = &mut doc.json["accessors"][acc_idx];
			if acc.get("min").is_some() {
				acc["min"][1] = json!(lo_y);
			}
			if acc.get("max").is_some() {
				acc["max"][1] = json!(hi_y);
			}
			file_min_y = file_min_y.min(lo_y);
			file_max_y = file_max_y.max(hi_y);
		}
	}

	shift_water_plane(&mut doc, delta);
	set_offset_metadata(&mut doc, target_offset);
	doc.write(path)?;
	Ok((delta, file_min_y, file_max_y))
}

pub fn resolve_targets(inputs: &[PathBuf], repo_root: &Path) -> Result<Vec<PathBuf>, String> {
	let mut out = BTreeSet::new();
	if inputs.is_empty() {
		let src = repo_root.join("assets/source");
		if src.is_dir() {
			for p in collect_glb_files(&src)? {
				let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
				if name.starts_with("dense_") || name.starts_with("tile_") {
					out.insert(p);
				}
			}
		}
		let ulam_mangrove = repo_root.join("ulam/mangrove");
		if ulam_mangrove.is_dir() {
			for p in collect_glb_files(&ulam_mangrove)? {
				out.insert(p);
			}
		}
	} else {
		for raw in inputs {
			let p = if raw.is_absolute() { raw.clone() } else { repo_root.join(raw) };
			if p.is_dir() {
				for f in collect_glb_files(&p)? {
					out.insert(f);
				}
			} else if p.is_file() {
				out.insert(p);
			} else {
				return Err(format!("No matching GLB file or directory: {}", raw.display()));
			}
		}
	}
	Ok(out.into_iter().collect())
}

pub fn run(args: AlignArgs, repo_root: &Path) -> Result<(), String> {
	let targets = resolve_targets(&args.paths, repo_root)?;
	if targets.is_empty() {
		return Err("No GLB files found.".to_string());
	}

	let mut global_orig_min_y = f64::INFINITY;
	let mut states = Vec::with_capacity(targets.len());
	for path in &targets {
		let (cur_min_y, prev_offset) = inspect_y_state(path)?;
		let orig_min_y = cur_min_y - prev_offset;
		global_orig_min_y = global_orig_min_y.min(orig_min_y);
		states.push((path.clone(), cur_min_y, prev_offset));
	}

	let target_offset = args.offset.unwrap_or(-global_orig_min_y);
	let to_update: Vec<_> = states.iter().filter(|(_, _, prev)| (target_offset - *prev).abs() >= 1e-7).collect();

	println!("Checked {} GLB file(s). Original global min Y = {global_orig_min_y:.9}, target offset = {target_offset:+.9}", targets.len());

	let dirs: BTreeSet<PathBuf> = targets.iter().filter_map(|p| p.parent().map(Path::to_path_buf)).collect();

	if to_update.is_empty() {
		println!("All files are already at the target offset; no changes needed.");
		if !args.dry_run {
			for d in dirs {
				let rep = assert_directory_seamless(&d, 0.005, 0.03, 0.005)?;
				if rep.tiles_checked > 0 {
					println!("Seamless check OK ({}): {} tiles (max_land_diff={:.5}, max_river_diff={:.5})", rep.directory.display(), rep.tiles_checked, rep.max_land_diff, rep.max_river_diff);
				}
			}
		}
		return Ok(());
	}

	if args.dry_run {
		println!("Dry run: would update {} file(s) to offset {target_offset:+.9}.", to_update.len());
		return Ok(());
	}

	let mut new_global_min_y = f64::INFINITY;
	for (path, _, _) in &to_update {
		let (_, lo, _) = apply_target_offset(path, target_offset)?;
		new_global_min_y = new_global_min_y.min(lo);
	}
	for (_, cur, prev) in &states {
		if (target_offset - *prev).abs() < 1e-7 {
			new_global_min_y = new_global_min_y.min(*cur);
		}
	}

	println!("Updated {} GLB file(s) to offset {target_offset:+.9} (stored in asset.extras.align_y_offset). Global min Y = {new_global_min_y:.9}", to_update.len());

	for d in dirs {
		let rep = assert_directory_seamless(&d, 0.005, 0.03, 0.005)?;
		if rep.tiles_checked > 0 {
			println!("Seamless check OK ({}): {} tiles (max_land_diff={:.5}, max_river_diff={:.5})", rep.directory.display(), rep.tiles_checked, rep.max_land_diff, rep.max_river_diff);
		}
	}

	Ok(())
}

#[cfg(test)]
mod tests {
	use super::shift_water_plane_json;
	use serde_json::json;

	#[test]
	fn water_plane_fan_moves_with_align_delta() {
		let mut root = json!({ "asset": { "extras": { "align_y_offset": 0.3908879202604294, "water_plane": { "fan_y": [0.361, 0.361, 0.531, 0.531, 0.531, 0.531, 0.361] } } } });
		shift_water_plane_json(&mut root, 0.52 - 0.3908879202604294);
		let fan = root["asset"]["extras"]["water_plane"]["fan_y"].as_array().unwrap();
		let expect = [0.4901120797395706, 0.4901120797395706, 0.6601120797395706, 0.6601120797395706, 0.6601120797395706, 0.6601120797395706, 0.4901120797395706];
		for (got, want) in fan.iter().zip(expect) {
			assert!((got.as_f64().unwrap() - want).abs() < 1e-12);
		}
	}

	#[test]
	fn water_plane_shift_is_noop_without_fan_or_delta() {
		let mut no_fan = json!({ "asset": { "extras": { "align_y_offset": 0.39 } } });
		shift_water_plane_json(&mut no_fan, 0.13);
		assert_eq!(no_fan["asset"]["extras"], json!({ "align_y_offset": 0.39 }));

		let mut root = json!({ "asset": { "extras": { "water_plane": { "fan_y": [1.0, 2.0] } } } });
		shift_water_plane_json(&mut root, 0.);
		assert_eq!(root["asset"]["extras"]["water_plane"]["fan_y"], json!([1.0, 2.0]));
	}
}
