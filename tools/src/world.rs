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
