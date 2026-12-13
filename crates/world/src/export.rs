use super::hex::HexCell;
use super::WorldMapCell;
use crate::catalogue::registry;

pub struct UsedTileSummary {
	pub variant_index: usize,
	pub name: &'static str,
	pub count: usize,
	pub yaw_counts: [usize; 6],
}

/// Summarize which tile variants (and yaw rotations) are used by a resolved hex grid.
pub fn summarize_used_tiles(cells: &[HexCell]) -> Vec<UsedTileSummary> {
	let mut counts = vec![0usize; registry().len()];
	let mut yaw_counts = vec![[0usize; 6]; registry().len()];

	for cell in cells {
		counts[cell.variant_index] += 1;
		yaw_counts[cell.variant_index][cell.yaw_index % 6] += 1;
	}

	registry()
		.names()
		.iter()
		.enumerate()
		.filter_map(|(variant_index, &name)| {
			let count = counts[variant_index];
			(count > 0).then(|| UsedTileSummary { variant_index, name, count, yaw_counts: yaw_counts[variant_index] })
		})
		.collect()
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (u8, u8, u8) {
	let h = h.fract() * 6.0;
	let c = v * s;
	let x = c * (1.0 - (h % 2.0 - 1.0).abs());
	let m = v - c;
	let (r, g, b) = match h as u32 {
		0 => (c, x, 0.0),
		1 => (x, c, 0.0),
		2 => (0.0, c, x),
		3 => (0.0, x, c),
		4 => (x, 0.0, c),
		_ => (c, 0.0, x),
	};
	(((r + m) * 255.0) as u8, ((g + m) * 255.0) as u8, ((b + m) * 255.0) as u8)
}

/// Rasterize world-map PNGs (variants, classification, biome channels)
/// plus cells.csv into `dir`. Hexagons use circumradius 1 world unit
/// (flat left/right edges, matching `hex_to_world`).
pub fn export_world_map(cells_data: &[WorldMapCell], dir: &std::path::Path) -> Result<(), String> {
	const CLASS_COLORS: [(u8, u8, u8); 7] = [
		(176, 160, 104), // 0 land
		(46, 109, 168),  // 1 water
		(31, 157, 138),  // 2 estuary
		(111, 206, 98),  // 3 mouth
		(122, 95, 176),  // 4 river channel
		(141, 90, 59),   // 5 mudzone
		(232, 217, 168), // 6 sabkha
	];
	const SIZE: usize = 2048;
	let (mut min_x, mut max_x, mut min_z, mut max_z) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
	for c in cells_data {
		min_x = min_x.min(c.world_x - 1.2);
		max_x = max_x.max(c.world_x + 1.2);
		min_z = min_z.min(c.world_z - 1.2);
		max_z = max_z.max(c.world_z + 1.2);
	}
	let scale = (SIZE as f32 / (max_x - min_x).max(1.0)).min(SIZE as f32 / (max_z - min_z).max(1.0));
	let to_px = |x: f32, z: f32| ((x - min_x) * scale, (z - min_z) * scale);

	let fill_hex = |img: &mut image::RgbImage, cx: f32, cz: f32, rgb: (u8, u8, u8)| {
		let corners: Vec<(f32, f32)> = (0..6)
			.map(|k| {
				let a = (k as f32 + 0.5) * std::f32::consts::FRAC_PI_3;
				to_px(cx + a.cos(), cz + a.sin())
			})
			.collect();
		let (x0, y0) = corners.iter().fold((f32::INFINITY, f32::INFINITY), |a, p| (a.0.min(p.0), a.1.min(p.1)));
		let (x1, y1) = corners.iter().fold((f32::NEG_INFINITY, f32::NEG_INFINITY), |a, p| (a.0.max(p.0), a.1.max(p.1)));
		let (xa, xb) = ((x0.floor() as i32).max(0), (x1.ceil() as i32).min(SIZE as i32 - 1));
		let (ya, yb) = ((y0.floor() as i32).max(0), (y1.ceil() as i32).min(SIZE as i32 - 1));
		for py in ya..=yb {
			for px in xa..=xb {
				let (fx, fy) = (px as f32 + 0.5, py as f32 + 0.5);
				let mut sign = 0i32;
				let mut inside = true;
				for k in 0..6 {
					let (ax, ay) = corners[k];
					let (bx, by) = corners[(k + 1) % 6];
					let cross = (bx - ax) * (fy - ay) - (by - ay) * (fx - ax);
					let s = if cross > 0.0 { 1 } else if cross < 0.0 { -1 } else { 0 };
					if s != 0 && sign == 0 {
						sign = s;
					} else if s != 0 && s != sign {
						inside = false;
						break;
					}
				}
				if inside {
					img.put_pixel(px as u32, py as u32, image::Rgb([rgb.0, rgb.1, rgb.2]));
				}
			}
		}
	};

	let mut variants_img = image::RgbImage::from_pixel(SIZE as u32, SIZE as u32, image::Rgb([24, 24, 24]));
	let mut class_img = image::RgbImage::from_pixel(SIZE as u32, SIZE as u32, image::Rgb([24, 24, 24]));
	let mut biome_img = image::RgbImage::from_pixel(SIZE as u32, SIZE as u32, image::Rgb([24, 24, 24]));
	for c in cells_data {
		let hue = (c.variant_index as f32 * 0.618_034).fract();
		let val = (0.62 + 0.38 * (c.variant_index as f32 * 0.754_877).fract()) * (0.72 + 0.05 * c.yaw_index as f32);
		fill_hex(&mut variants_img, c.world_x, c.world_z, hsv_to_rgb(hue, 0.62, val));
		fill_hex(&mut class_img, c.world_x, c.world_z, CLASS_COLORS[(c.classification as usize).min(6)]);
		let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
		fill_hex(&mut biome_img, c.world_x, c.world_z, (b(c.savanna), b(c.shelf), b(c.mud)));
	}
	variants_img.save(dir.join("variants.png")).map_err(|e| e.to_string())?;
	class_img.save(dir.join("classification.png")).map_err(|e| e.to_string())?;
	biome_img.save(dir.join("biome.png")).map_err(|e| e.to_string())?;

	let mut csv = String::from("q,r,world_x,world_y,world_z,variant,yaw,classification,savanna,shelf,mud,bab_fallback\n");
	for c in cells_data {
		csv.push_str(&format!(
			"{},{},{:.4},{:.4},{:.4},{},{},{},{:.4},{:.4},{:.4},{}\n",
			c.q, c.r, c.world_x, c.world_y, c.world_z, c.variant_index, c.yaw_index, c.classification, c.savanna, c.shelf, c.mud, c.bab_fallback as u8
		));
	}
	std::fs::write(dir.join("cells.csv"), csv).map_err(|e| e.to_string())?;
	Ok(())
}

/// Print a summary of all tile variants used after resolving a hex grid.
pub fn print_used_tiles(cells: &[HexCell]) {
	let summary = summarize_used_tiles(cells);
	println!("Used tiles: {} variants (out of {}), {} total hexes", summary.len(), registry().len(), cells.len());
	for entry in &summary {
		let yaws: Vec<String> = entry.yaw_counts.iter().enumerate().filter(|&(_, &c)| c > 0).map(|(y, &c)| format!("{}°x{}", y * 60, c)).collect();
		println!("  [{:2}] {:<24} {:>3} ({})", entry.variant_index, entry.name, entry.count, yaws.join(", "));
	}
}
