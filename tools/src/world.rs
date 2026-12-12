//! Read-only world generation diagnostics: build a procedural world from a
//! params file and report connectivity/fallback status, or dump the biome
//! channel masks for tuning.

use std::path::{Path, PathBuf};

use clap::Args;
use iso_hex_world::{ProceduralParams, ProceduralWorld, WorldLayout, export_world_map, validate_connectivity};

#[derive(Args, Debug, Clone)]
pub struct WorldArgs {
	/// World params file to load
	#[arg(long, default_value = "world.json", value_name = "PATH")]
	pub world_params: PathBuf,
	/// Override the layout stored in the params file
	#[arg(long, value_enum)]
	pub layout: Option<WorldLayout>,
	/// Hex radius to generate around the origin
	#[arg(long, default_value_t = 16)]
	pub radius: i32,
}

fn resolve_params_path(args: &WorldArgs, repo_root: &Path) -> PathBuf {
	if args.world_params.is_absolute() || args.world_params.exists() {
		args.world_params.clone()
	} else {
		repo_root.join(&args.world_params)
	}
}

fn load_world(args: &WorldArgs, repo_root: &Path) -> Result<ProceduralWorld, String> {
	let path = resolve_params_path(args, repo_root);
	let mut params = ProceduralParams::load(&path)?;
	if let Some(layout) = args.layout {
		params.layout = layout;
	}
	// Resolve the reference definition before generation so layout-dependent
	// paths (rivers, delta, camera) match the runtime world exactly.
	params.resolve_reference_definition();
	let mut world = ProceduralWorld::with_params(params);
	world.extend_radius(args.radius);
	Ok(world)
}

#[derive(Args, Debug)]
pub struct ValidateWorldArgs {
	#[command(flatten)]
	pub world: WorldArgs,
	/// Also write variants.png / classification.png / biome.png / cells.csv here
	#[arg(long, value_name = "DIR")]
	pub export_dir: Option<PathBuf>,
	/// Report fallback placements but do not fail on them
	#[arg(long)]
	pub allow_fallback: bool,
}

pub fn validate(args: ValidateWorldArgs, repo_root: &Path) -> Result<(), String> {
	let mut world = load_world(&args.world, repo_root)?;
	let layout = world.params().layout;
	let seed = world.params().seed;
	let feature_cells = world.cells().iter().filter(|c| c.variant_index >= iso_hex_world::catalogue::FEATURE_VARIANT_START).count();
	let cells = world.world_map_data();

	let mut fallbacks = Vec::new();
	let mut class_counts = [0usize; 7];
	let mut variants = std::collections::HashSet::new();
	for cell in &cells {
		class_counts[(cell.classification as usize).min(6)] += 1;
		variants.insert(cell.variant_index);
		if cell.bab_fallback {
			fallbacks.push((cell.q, cell.r, cell.variant_index, cell.yaw_index));
		}
	}

	let terrain_cells = cells.len();
	let water = class_counts[1] + class_counts[2] + class_counts[3] + class_counts[4];
	let land = class_counts[0] + class_counts[5] + class_counts[6];
	let pct = |n: usize| 100.0 * n as f64 / terrain_cells.max(1) as f64;

	println!("World params: {} (layout {:?}, seed 0x{:X}, radius {})", resolve_params_path(&args.world, repo_root).display(), layout, seed, args.world.radius);
	println!("Hexes: {} terrain + {} feature overlays ({:.1}% water, {:.1}% land)", terrain_cells, feature_cells, pct(water), pct(land));
	println!(
		"Classification: land {} | water {} | estuary {} | mouth {} | river {} | mudzone {} | sabkha {}",
		class_counts[0], class_counts[1], class_counts[2], class_counts[3], class_counts[4], class_counts[5], class_counts[6]
	);
	println!("Variants used: {} of {}", variants.len(), iso_hex_world::catalogue::TILE_VARIANT_DIRS.len());

	let connectivity = validate_connectivity(world.cells());
	match &connectivity {
		Ok(()) => println!("Connectivity: OK"),
		Err(e) => println!("Connectivity: FAIL\n  {e}"),
	}
	if fallbacks.is_empty() {
		println!("Bab fallbacks: 0");
	} else {
		println!("Bab fallbacks: {} (mask/archetype mismatches resolved by fallback)", fallbacks.len());
		for (q, r, variant, yaw) in fallbacks.iter().take(32) {
			println!("  ({q}, {r}) -> variant {variant} yaw {yaw}");
		}
		if fallbacks.len() > 32 {
			println!("  … {} more", fallbacks.len() - 32);
		}
	}

	if let Some(dir) = &args.export_dir {
		std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
		export_world_map(&cells, dir)?;
		println!("Exported variants.png, classification.png, biome.png, cells.csv to {}", dir.display());
	}

	if connectivity.is_err() {
		return Err("connectivity validation failed".to_string());
	}
	if !fallbacks.is_empty() && !args.allow_fallback {
		return Err(format!("{} bab fallback placements (see list above; pass --allow-fallback to ignore)", fallbacks.len()));
	}
	Ok(())
}

#[derive(Args, Debug)]
pub struct BabCoverageArgs {
	#[command(flatten)]
	pub world: WorldArgs,
	/// Also write the machine-readable coverage report (missing signatures,
	/// mouth connections, unused variants) as JSON to FILE
	#[arg(long, value_name = "FILE")]
	pub json: Option<PathBuf>,
	/// Report missing signatures / disconnected mouths but do not fail
	#[arg(long)]
	pub allow_fallback: bool,
}

/// Lexicographically smallest rotation of a derived signature: the
/// canonical form new archetypes are authored under.
fn normalize_signature(states: [u8; 6]) -> [u8; 6] {
	(0..6).map(|yaw| iso_hex_world::bab_rotate_states(states, yaw)).min().unwrap_or(states)
}

pub fn bab_coverage(args: BabCoverageArgs, repo_root: &Path) -> Result<(), String> {
	let mut world = load_world(&args.world, repo_root)?;
	let cells = world.world_map_data();
	let by_hex: std::collections::HashMap<(i32, i32), &iso_hex_world::WorldMapCell> = cells.iter().map(|c| ((c.q, c.r), c)).collect();
	let bab_start = iso_hex_world::catalogue::BAB_VARIANT_START;
	let bab_end = bab_start + iso_hex_world::catalogue::BAB_VARIANT_COUNT;

	let mut used_variants = std::collections::HashSet::new();
	for cell in &cells {
		if (bab_start..bab_end).contains(&cell.variant_index) {
			used_variants.insert(cell.variant_index);
		}
	}
	let unused_variants: Vec<usize> = (bab_start..bab_end).filter(|v| !used_variants.contains(v)).collect();

	// Missing signatures: derived states with no exact catalogue match
	// under any rotation (these are the fallback placements).
	let mut missing: std::collections::BTreeMap<[u8; 6], Vec<(i32, i32)>> = std::collections::BTreeMap::new();
	let mut fallback_hexes: Vec<(i32, i32)> = Vec::new();
	for (&hex, &states) in world.bab_derived_states() {
		if iso_hex_world::resolve_bab_variant(states, 0).is_none() {
			missing.entry(normalize_signature(states)).or_default().push(hex);
			if by_hex.get(&hex).is_some_and(|c| c.bab_fallback) {
				fallback_hexes.push(hex);
			}
		}
	}
	for hexes in missing.values_mut() {
		hexes.sort();
	}
	let missing_count: usize = missing.values().map(Vec::len).sum();

	// Mouth connection report: a mouth connects when the hex beyond its
	// seaward edge is open water and the derived seaward edge state is a
	// channel (4) or sea (5) edge — i.e. the tile geometry opens to the sea.
	struct MouthReport {
		hex: (i32, i32),
		inland_dir: usize,
		seaward_state: Option<u8>,
		placed_seaward_state: Option<u8>,
		beyond: (i32, i32),
		beyond_classification: Option<u8>,
		connected: bool,
		reason: String,
	}
	let mut mouth_reports = Vec::new();
	for (hex, idir) in world.bab_mouths() {
		let sd = (idir + 3) % 6;
		let (dq, dr) = iso_hex_world::HEX_DIRS[sd];
		let beyond = (hex.0 + dq, hex.1 + dr);
		let seaward_state = world.bab_derived_states().get(&hex).map(|s| s[sd]);
		// Placed state = what the resolved archetype actually draws on
		// the seaward edge (differs from derived on fallback hexes).
		let placed_seaward_state = by_hex.get(&hex).and_then(|c| {
			if (bab_start..bab_end).contains(&c.variant_index) {
				let canon = iso_hex_world::CANONICAL_BAB_SPECS[c.variant_index - bab_start].1;
				Some(iso_hex_world::bab_rotate_states(canon, c.yaw_index)[sd])
			} else {
				None
			}
		});
		let beyond_classification = by_hex.get(&beyond).map(|c| c.classification);
		let (connected, reason) = match (beyond_classification, placed_seaward_state.or(seaward_state)) {
			(None, _) => (false, "hex beyond mouth not generated at this radius".to_string()),
			(Some(1), Some(4 | 5)) => (true, String::new()),
			(Some(1), Some(s)) => (false, format!("placed seaward edge state {s} is not channel(4)/sea(5)")),
			(Some(1), None) => (false, "mouth hex did not resolve to a bab archetype".to_string()),
			(Some(class), _) => {
				let variant = by_hex.get(&beyond).map_or("?".to_string(), |c| format!("{} yaw {}", iso_hex_world::catalogue::TILE_VARIANT_DIRS[c.variant_index], c.yaw_index));
				(false, format!("hex beyond mouth is classification {class} ({variant}), not open water"))
			},
		};
		mouth_reports.push(MouthReport { hex, inland_dir: idir, seaward_state, placed_seaward_state, beyond, beyond_classification, connected, reason });
	}

	// Per-river endpoint report for the hand-authored reference graph:
	// replay the path sampling the generator uses and check each river
	// actually terminates in a registered mouth (a river whose points
	// run through open water commits no edges and forms no mouth).
	struct RiverReport {
		name: String,
		status: String,
		connected: bool,
	}
	let mut river_reports = Vec::new();
	if let Some(def) = &world.params().reference {
		let mouth_set: std::collections::HashSet<(i32, i32)> = world.bab_mouths().iter().map(|&(h, _)| h).collect();
		for river in &def.rivers {
			let mut path: Vec<(i32, i32)> = Vec::new();
			for w in river.points.windows(2) {
				let (ax, az) = (w[0][0], w[0][1]);
				let (bx, bz) = (w[1][0], w[1][1]);
				let len = ((bx - ax).powi(2) + (bz - az).powi(2)).sqrt();
				let steps = ((len / 0.3).ceil() as i32).max(1);
				for i in 0..=steps {
					let h = iso_hex_world::world_to_nearest_hex(ax + (bx - ax) * i as f64 / steps as f64, az + (bz - az) * i as f64 / steps as f64);
					if path.last() != Some(&h) {
						path.push(h);
					}
				}
			}
			let is_land = |h: &(i32, i32)| by_hex.get(h).is_some_and(|c| c.classification != 1);
			let first_water = path.iter().position(|h| !is_land(h));
			let (status, connected) = match first_water {
				None => {
					// Feeder rivers (stem/tributary) legitimately end inland
					// at a junction hex of the river network.
					let last = path.last().copied().unwrap_or((0, 0));
					let last_class = by_hex.get(&last).map_or(9, |c| c.classification);
					if matches!(last_class, 2 | 3 | 4) {
						(format!("ends inland in river network at ({},{}) (feeder/junction)", last.0, last.1), true)
					} else {
						(format!("no mouth: path never reaches water ({} hexes, ends at ({},{}) class {last_class})", path.len(), last.0, last.1), false)
					}
				},
				Some(0) => ("no mouth: path starts in open water (points must begin inland)".to_string(), false),
				Some(1) => ("no mouth: path exits land after one hex (interior points are in open water)".to_string(), false),
				Some(mi) => {
					let mouth = path[mi - 1];
					let prev = path[mi - 2];
					let adjacent = iso_hex_world::HEX_DIRS.iter().any(|&(dq, dr)| (mouth.0 + dq, mouth.1 + dr) == prev);
					if !adjacent {
						(format!("no mouth: last land hex ({},{}) is not adjacent to its predecessor ({},{})", mouth.0, mouth.1, prev.0, prev.1), false)
					} else if mouth_set.contains(&mouth) {
						(format!("mouth ({},{}) registered", mouth.0, mouth.1), true)
					} else {
						(format!("mouth candidate ({},{}) not registered as a mouth tile", mouth.0, mouth.1), false)
					}
				},
			};
			river_reports.push(RiverReport { name: river.name.clone(), status, connected });
		}
	}
	let rivers_disconnected = river_reports.iter().filter(|r| !r.connected).count();
	let disconnected: Vec<&MouthReport> = mouth_reports.iter().filter(|m| !m.connected).collect();

	println!("World params: {} (layout {:?}, radius {})", resolve_params_path(&args.world, repo_root).display(), world.params().layout, args.world.radius);
	println!("Bab archetypes used: {} of {} ({} unused)", used_variants.len(), bab_end - bab_start, unused_variants.len());
	if !unused_variants.is_empty() {
		let names: Vec<&str> = unused_variants.iter().map(|&v| iso_hex_world::catalogue::TILE_VARIANT_DIRS[v]).collect();
		println!("  unused: {}", names.join(", "));
	}
	println!("Bab hexes attempted: {} ({} fallback placements)", world.bab_derived_states().len(), fallback_hexes.len());
	if missing.is_empty() {
		println!("Missing signatures: 0 — every derived signature has an exact archetype");
	} else {
		println!("Missing signatures: {} signature(s) across {} hex(es) — author via scripts/add_archetypes.py", missing.len(), missing_count);
		for (sig, hexes) in &missing {
			let first = hexes[0];
			println!("  derived={sig:?} count={} e.g. ({},{})  frame: --frame-hex {},{}", hexes.len(), first.0, first.1, first.0, first.1);
		}
	}
	println!("Mouths: {} total, {} disconnected", mouth_reports.len(), disconnected.len());
	for m in &mouth_reports {
		let state = m.seaward_state.map_or("?".to_string(), |s| s.to_string());
		let placed = m.placed_seaward_state.map_or("?".to_string(), |s| s.to_string());
		if m.connected {
			println!("  ({},{}) dir {} seaward state {} (placed {}) -> beyond ({},{}) water CONNECTED", m.hex.0, m.hex.1, m.inland_dir, state, placed, m.beyond.0, m.beyond.1);
		} else {
			println!("  ({},{}) dir {} seaward state {} (placed {}) -> beyond ({},{}) DISCONNECTED: {}", m.hex.0, m.hex.1, m.inland_dir, state, placed, m.beyond.0, m.beyond.1, m.reason);
		}
	}
	if !river_reports.is_empty() {
		println!("Reference rivers: {} of {} terminate in a registered mouth", river_reports.iter().filter(|r| r.connected).count(), river_reports.len());
		for r in &river_reports {
			println!("  {}: {}", r.name, r.status);
		}
	}

	if let Some(path) = &args.json {
		let report = serde_json::json!({
			"missing": missing.iter().map(|(sig, hexes)| serde_json::json!({
				"signature": sig,
				"count": hexes.len(),
				"examples": hexes.iter().map(|h| serde_json::json!([h.0, h.1])).collect::<Vec<_>>(),
			})).collect::<Vec<_>>(),
			"mouths": mouth_reports.iter().map(|m| serde_json::json!({
				"hex": [m.hex.0, m.hex.1],
				"inland_dir": m.inland_dir,
				"seaward_state": m.seaward_state,
				"placed_seaward_state": m.placed_seaward_state,
				"beyond": [m.beyond.0, m.beyond.1],
				"beyond_classification": m.beyond_classification,
				"connected": m.connected,
				"reason": m.reason,
			})).collect::<Vec<_>>(),
			"rivers": river_reports.iter().map(|r| serde_json::json!({
				"name": r.name,
				"status": r.status,
				"connected": r.connected,
			})).collect::<Vec<_>>(),
			"unused_variants": unused_variants,
			"fallback_hexes": fallback_hexes.iter().map(|h| serde_json::json!([h.0, h.1])).collect::<Vec<_>>(),
		});
		std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| format!("write {}: {e}", path.display()))?;
		println!("Wrote coverage JSON to {}", path.display());
	}

	if args.allow_fallback {
		return Ok(());
	}
	if !missing.is_empty() {
		return Err(format!("{} derived bab signature(s) have no archetype ({} hexes); pass --allow-fallback to ignore", missing.len(), missing_count));
	}
	if !disconnected.is_empty() {
		return Err(format!("{} river mouth(s) do not connect to open water (see list above); pass --allow-fallback to ignore", disconnected.len()));
	}
	if rivers_disconnected > 0 {
		return Err(format!("{} reference river(s) do not terminate in a registered mouth (see list above); pass --allow-fallback to ignore", rivers_disconnected));
	}
	Ok(())
}

#[derive(Args, Debug)]
pub struct DumpBiomeArgs {
	#[command(flatten)]
	pub world: WorldArgs,
	/// Output directory (`biome_rgba.png`, per-channel grayscale, preview)
	#[arg(long, default_value = "biome", value_name = "DIR")]
	pub out_dir: PathBuf,
	/// Biome-map resolution in pixels per axis
	#[arg(long, default_value_t = 1024)]
	pub size: u32,
	/// Shrub-detail mode: short-wavelength noise instead of the world-space savanna field
	#[arg(long)]
	pub short_wavelength: bool,
}

pub fn dump_biome(args: DumpBiomeArgs, repo_root: &Path) -> Result<(), String> {
	let world = load_world(&args.world, repo_root)?;
	let (data, uv) = ProceduralWorld::build_biome_map(world.cells(), Some(&world), args.size, args.short_wavelength);
	let threshold = world.params().water_elev_threshold;

	let size = args.size as usize;
	let mut rgba = image::RgbaImage::new(args.size, args.size);
	let mut savanna = image::GrayImage::new(args.size, args.size);
	let mut shelf = image::GrayImage::new(args.size, args.size);
	let mut mud = image::GrayImage::new(args.size, args.size);
	let mut sand = image::GrayImage::new(args.size, args.size);
	let mut preview = image::RgbImage::new(args.size, args.size);
	let mut sums = [0u64; 4];
	let mut shelf_cov = 0usize;
	let mut underwater = 0usize;
	let mut mud_cov = 0usize;
	let mut sand_cov = 0usize;
	let span_x = 1.0 / f64::from(uv[0]);
	let span_z = 1.0 / f64::from(uv[1]);
	let min_x = -f64::from(uv[2]) / f64::from(uv[0]);
	let min_z = -f64::from(uv[3]) / f64::from(uv[1]);
	for py in 0..size {
		for px in 0..size {
			let i = (py * size + px) * 4;
			let (r, g, b, a) = (data[i], data[i + 1], data[i + 2], data[i + 3]);
			rgba.put_pixel(px as u32, py as u32, image::Rgba([r, g, b, a]));
			savanna.put_pixel(px as u32, py as u32, image::Luma([r]));
			shelf.put_pixel(px as u32, py as u32, image::Luma([g]));
			mud.put_pixel(px as u32, py as u32, image::Luma([b]));
			sand.put_pixel(px as u32, py as u32, image::Luma([a]));
			// Legible false-colour: savanna olive, shelf cyan, mud amber.
			let shade = |a: u8, b: u8| ((u16::from(a) * u16::from(b)) / 255) as u8;
			let (sav, shf, md) = (shade(r, 150), shade(g, 90), shade(b, 110));
			preview.put_pixel(
				px as u32,
				py as u32,
				image::Rgb([shade(r, 170).saturating_add(md), sav.saturating_add(shf), shf.saturating_add(md / 3)]),
			);
			sums[0] += u64::from(r);
			sums[1] += u64::from(g);
			sums[2] += u64::from(b);
			sums[3] += u64::from(a);
			let x = min_x + (px as f64 + 0.5) / size as f64 * span_x;
			let z = min_z + (py as f64 + 0.5) / size as f64 * span_z;
			if world.sample_water_field(x, z).0 < threshold {
				underwater += 1;
				if g > 96 {
					shelf_cov += 1;
				}
			}
			if b > 96 {
				mud_cov += 1;
			}
			if a > 96 {
				sand_cov += 1;
			}
		}
	}

	std::fs::create_dir_all(&args.out_dir).map_err(|e| format!("create {}: {e}", args.out_dir.display()))?;
	let save = |name: &str, img: &image::RgbaImage| -> Result<(), String> {
		img.save(args.out_dir.join(name)).map_err(|e| format!("save {name}: {e}"))
	};
	save("biome_rgba.png", &rgba)?;
	savanna.save(args.out_dir.join("savanna.png")).map_err(|e| e.to_string())?;
	shelf.save(args.out_dir.join("shelf.png")).map_err(|e| e.to_string())?;
	mud.save(args.out_dir.join("mud.png")).map_err(|e| e.to_string())?;
	sand.save(args.out_dir.join("sand.png")).map_err(|e| e.to_string())?;
	preview.save(args.out_dir.join("biome_preview.png")).map_err(|e| e.to_string())?;

	let total = (size * size) as f64;
	let mean = |i: usize| sums[i] as f64 / total;
	println!("Biome map {}x{} ({} cells, short_wavelength={})", args.size, args.size, world.cells().len(), args.short_wavelength);
	println!("  world bounds x [{min_x:.2}, {:.2}] z [{min_z:.2}, {:.2}]", min_x + span_x, min_z + span_z);
	println!("  world_to_biome_uv {uv:?}");
	println!(
		"  channels: savanna mean {:.3}; shelf {:.1}% of underwater pixels > 0.375 (mean {:.3}); mud mean {:.3} ({:.1}% > 0.375); sand mean {:.3} ({:.1}% > 0.375)",
		mean(0) / 255.0,
		100.0 * shelf_cov as f64 / underwater.max(1) as f64,
		mean(1) / 255.0,
		mean(2) / 255.0,
		100.0 * mud_cov as f64 / total,
		mean(3) / 255.0,
		100.0 * sand_cov as f64 / total
	);
	println!("  wrote biome_rgba.png, savanna.png, shelf.png, mud.png, sand.png, biome_preview.png to {}", args.out_dir.display());
	Ok(())
}
