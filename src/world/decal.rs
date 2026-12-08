use vulkano::buffer::BufferContents;

use super::{CANONICAL_DUAL_BLOB_SPECS, HexCell, procedural::{ProceduralWorld, fbm2, hash_2d}};
use crate::renderer::{CORAL_OUTCROP_FEATURE_COUNT, CORAL_OUTCROP_FEATURE_START, FULL_LAND_VARIANTS, MANGROVE_ISLET_FEATURE_COUNT, MANGROVE_ISLET_FEATURE_START, UNDERWATER_ROCK_FEATURE_COUNT, UNDERWATER_ROCK_FEATURE_START, WATER_VARIANT_INDEX};

/// Conservative world-space outer radius of a unit hex tile (circumradius = 1.0).
const HEX_CULL_RADIUS: f32 = 1.05;
/// Maximum decals referenced by a single hex cell (packed in 8 bits of `decal_slice`).
const MAX_DECALS_PER_CELL: usize = 16;

/// GPU-side oriented ground decal evaluated in unrotated world-space XZ.
#[repr(C)]
#[derive(Clone, Copy, BufferContents)]
pub struct GroundDecal {
	pub center_xz: [f32; 2],
	pub inv_half_extents: [f32; 2],
	pub rot_sin_cos: [f32; 2],
	pub tex_id: u32,
	pub opacity: f32,
}

#[inline]
pub fn pack_decal_slice(offset: u32, count: u32) -> u32 { (offset & 0x00FF_FFFF) | ((count.min(255)) << 24) }

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
	let t = ((x - edge0) / (edge1 - edge0)).clamp(0., 1.);
	t * t * (3. - 2. * t)
}

#[inline]
fn linear_to_srgb_u8(c: f64) -> u8 {
	let c = c.clamp(0., 1.);
	let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1. / 2.4) - 0.055 };
	(s * 255. + 0.5).clamp(0., 255.) as u8
}

/// Minimal 2D cellular distance (F2 - F1) for pitted limestone / desiccation cracks.
fn cellular_edge(x: f64, y: f64, seed: u64) -> f64 {
	let ix = x.floor() as i32;
	let iy = y.floor() as i32;
	let fx = x - x.floor();
	let fy = y - y.floor();

	let mut d1 = f64::INFINITY;
	let mut d2 = f64::INFINITY;
	for dy in -1..=1 {
		for dx in -1..=1 {
			let h = hash_2d(ix + dx, iy + dy, seed);
			let ox = (h & 0xFFFF) as f64 / 65535.;
			let oy = ((h >> 16) & 0xFFFF) as f64 / 65535.;
			let px = dx as f64 + ox - fx;
			let py = dy as f64 + oy - fy;
			let d = (px * px + py * py).sqrt();
			if d < d1 {
				d2 = d1;
				d1 = d;
			} else if d < d2 {
				d2 = d;
			}
		}
	}
	(d2 - d1).max(0.)
}

/// Generate a procedural `width x height` RGBA8 sRGB weathered fossil-coral / limestone apron decal.
pub fn generate_limestone_decal_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
	let mut out = vec![0u8; (width * height * 4) as usize];
	for py in 0..height {
		let v = (py as f64 + 0.5) / height as f64 * 2. - 1.;
		for px in 0..width {
			let u = (px as f64 + 0.5) / width as f64 * 2. - 1.;

			let warp_x = fbm2(u * 2.4 + 3.1, v * 2.4 - 2.3, seed ^ 0x11, 3) * 0.22;
			let warp_y = fbm2(u * 2.4 - 4.7, v * 2.4 + 1.9, seed ^ 0x22, 3) * 0.22;
			let r = ((u + warp_x).powi(2) + (v + warp_y).powi(2)).sqrt();
			let detail = fbm2(u * 7.5 + 1.7, v * 7.5 - 3.1, seed ^ 0x33, 3) * 0.14;
			let alpha = 1. - smoothstep(0.55, 0.92, r + detail);

			let crack = cellular_edge(u * 4.8 + warp_x * 2., v * 4.8 + warp_y * 2., seed ^ 0x44);
			let pit = 1. - smoothstep(0.02, 0.12, crack);
			let grain = fbm2(u * 16., v * 16., seed ^ 0x55, 2) * 0.06;

			let base_r = 0.62 + grain - pit * 0.14;
			let base_g = 0.55 + grain - pit * 0.13;
			let base_b = 0.43 + grain - pit * 0.11;

			let idx = ((py * width + px) * 4) as usize;
			out[idx] = linear_to_srgb_u8(base_r);
			out[idx + 1] = linear_to_srgb_u8(base_g);
			out[idx + 2] = linear_to_srgb_u8(base_b);
			out[idx + 3] = (alpha * 255. + 0.5).clamp(0., 255.) as u8;
		}
	}
	out
}

/// Generate a procedural `width x height` RGBA8 sRGB damp halophyte swale silt decal.
pub fn generate_swale_decal_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
	let mut out = vec![0u8; (width * height * 4) as usize];
	for py in 0..height {
		let v = (py as f64 + 0.5) / height as f64 * 2. - 1.;
		for px in 0..width {
			let u = (px as f64 + 0.5) / width as f64 * 2. - 1.;

			let warp_x = fbm2(u * 2.2 - 1.5, v * 2.2 + 4.3, seed ^ 0xA1, 3) * 0.28;
			let warp_y = fbm2(u * 2.2 + 5.1, v * 2.2 - 2.9, seed ^ 0xB2, 3) * 0.28;
			let r = ((u + warp_x).powi(2) + (v + warp_y).powi(2)).sqrt();
			let detail = fbm2(u * 5.8 + 2.1, v * 5.8 - 1.4, seed ^ 0xC3, 3) * 0.12;
			let edge = r + detail;

			let alpha = 1. - smoothstep(0.58, 0.95, edge);
			let core_t = 1. - smoothstep(0.35, 0.68, edge);
			let mottle = fbm2(u * 12., v * 12., seed ^ 0xD4, 2) * 0.03;

			// Damp olive-brown rim -> dark wet organic silt core
			let rim_rgb = [0.19 + mottle, 0.16 + mottle, 0.11 + mottle];
			let core_rgb = [0.085 + mottle, 0.075 + mottle, 0.058 + mottle];

			let idx = ((py * width + px) * 4) as usize;
			out[idx] = linear_to_srgb_u8(rim_rgb[0] + (core_rgb[0] - rim_rgb[0]) * core_t);
			out[idx + 1] = linear_to_srgb_u8(rim_rgb[1] + (core_rgb[1] - rim_rgb[1]) * core_t);
			out[idx + 2] = linear_to_srgb_u8(rim_rgb[2] + (core_rgb[2] - rim_rgb[2]) * core_t);
			out[idx + 3] = (alpha * 255. + 0.5).clamp(0., 255.) as u8;
		}
	}
	out
}

/// Generate a procedural `width x height` RGBA8 sRGB dark organic mangrove mud decal for submerged nearshore beds.
pub fn generate_mangrove_mud_decal_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
	let mut out = vec![0u8; (width * height * 4) as usize];
	for py in 0..height {
		let v = (py as f64 + 0.5) / height as f64 * 2. - 1.;
		for px in 0..width {
			let u = (px as f64 + 0.5) / width as f64 * 2. - 1.;

			let warp_x = fbm2(u * 2.1 + 1.9, v * 2.1 - 3.7, seed ^ 0xE1, 3) * 0.30;
			let warp_y = fbm2(u * 2.1 - 4.3, v * 2.1 + 2.5, seed ^ 0xE2, 3) * 0.30;
			let r = ((u + warp_x).powi(2) + (v + warp_y).powi(2)).sqrt();
			let detail = fbm2(u * 6.2 - 1.3, v * 6.2 + 2.8, seed ^ 0xE3, 3) * 0.14;
			let edge = r + detail;

			let alpha = 1. - smoothstep(0.55, 0.96, edge);
			let core_t = 1. - smoothstep(0.30, 0.70, edge);
			let mottle = fbm2(u * 10.5, v * 10.5, seed ^ 0xE4, 2) * 0.025;

			// Dark anoxic mangrove silt core with olive-brown organic rim
			let rim_rgb = [0.095 + mottle, 0.082 + mottle, 0.058 + mottle];
			let core_rgb = [0.036 + mottle, 0.032 + mottle, 0.024 + mottle];

			let idx = ((py * width + px) * 4) as usize;
			out[idx] = linear_to_srgb_u8(rim_rgb[0] + (core_rgb[0] - rim_rgb[0]) * core_t);
			out[idx + 1] = linear_to_srgb_u8(rim_rgb[1] + (core_rgb[1] - rim_rgb[1]) * core_t);
			out[idx + 2] = linear_to_srgb_u8(rim_rgb[2] + (core_rgb[2] - rim_rgb[2]) * core_t);
			out[idx + 3] = (alpha * 255. + 0.5).clamp(0., 255.) as u8;
		}
	}
	out
}

/// Generate a procedural `width x height` RGBA8 sRGB pale coastal sand / carbonate shoal decal.
pub fn generate_sand_shelf_decal_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
	let mut out = vec![0u8; (width * height * 4) as usize];
	for py in 0..height {
		let v = (py as f64 + 0.5) / height as f64 * 2. - 1.;
		for px in 0..width {
			let u = (px as f64 + 0.5) / width as f64 * 2. - 1.;

			let warp_x = fbm2(u * 1.9 - 2.7, v * 1.9 + 3.1, seed ^ 0xF1, 3) * 0.28;
			let warp_y = fbm2(u * 1.9 + 3.5, v * 1.9 - 1.8, seed ^ 0xF2, 3) * 0.28;
			let r = ((u + warp_x).powi(2) + (v + warp_y).powi(2)).sqrt();
			let detail = fbm2(u * 5.0 + 1.2, v * 5.0 - 2.6, seed ^ 0xF3, 3) * 0.12;
			let edge = r + detail;

			let alpha = 1. - smoothstep(0.56, 0.96, edge);
			let core_t = 1. - smoothstep(0.28, 0.68, edge);
			let ripple = ((u * 11.0 + v * 4.5 + warp_x * 6.0).sin() * 0.025) + fbm2(u * 9.0, v * 9.0, seed ^ 0xF4, 2) * 0.03;

			// Warm submerged coastal sand core -> sandy-silt rim
			let rim_rgb = [0.22 + ripple, 0.21 + ripple, 0.14 + ripple];
			let core_rgb = [0.34 + ripple, 0.31 + ripple, 0.21 + ripple];

			let idx = ((py * width + px) * 4) as usize;
			out[idx] = linear_to_srgb_u8(rim_rgb[0] + (core_rgb[0] - rim_rgb[0]) * core_t);
			out[idx + 1] = linear_to_srgb_u8(rim_rgb[1] + (core_rgb[1] - rim_rgb[1]) * core_t);
			out[idx + 2] = linear_to_srgb_u8(rim_rgb[2] + (core_rgb[2] - rim_rgb[2]) * core_t);
			out[idx + 3] = (alpha * 255. + 0.5).clamp(0., 255.) as u8;
		}
	}
	out
}

/// Generate a procedural `width x height` RGBA8 sRGB intertidal green & brown turf algae scum decal
/// (filamentous *Enteromorpha*/*Ulva* and turf *Dictyota*/*Padina* waterline staining).
pub fn generate_turf_algae_decal_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
	let mut out = vec![0u8; (width * height * 4) as usize];
	for py in 0..height {
		let v = (py as f64 + 0.5) / height as f64 * 2. - 1.;
		for px in 0..width {
			let u = (px as f64 + 0.5) / width as f64 * 2. - 1.;

			let warp_x = fbm2(u * 2.6 + 2.3, v * 2.6 - 1.7, seed ^ 0xA401, 3) * 0.28;
			let warp_y = fbm2(u * 2.6 - 3.9, v * 2.6 + 2.1, seed ^ 0xA402, 3) * 0.28;
			let r = ((u + warp_x).powi(2) + (v + warp_y).powi(2)).sqrt();
			let detail = fbm2(u * 8.5 + 1.4, v * 8.5 - 2.9, seed ^ 0xA403, 3) * 0.16;
			let edge = r + detail;

			let alpha = (1. - smoothstep(0.48, 0.94, edge)) * (0.65 + 0.35 * smoothstep(-0.2, 0.4, fbm2(u * 5.2, v * 5.2, seed ^ 0xA404, 2)));
			let green_t = smoothstep(-0.18, 0.28, fbm2(u * 6.4 - 1.1, v * 6.4 + 3.2, seed ^ 0xA405, 3));
			let filament = fbm2(u * 18.0 + warp_x * 4.0, v * 18.0 + warp_y * 4.0, seed ^ 0xA406, 2) * 0.025;

			// Dark brown turf (Dictyota/Padina) -> olive-green filamentous scum (Enteromorpha/Ulva)
			let brown_rgb = [0.072 + filament, 0.062 + filament, 0.024 + filament * 0.5];
			let olive_rgb = [0.095 + filament, 0.135 + filament, 0.028 + filament * 0.5];

			let idx = ((py * width + px) * 4) as usize;
			out[idx] = linear_to_srgb_u8(brown_rgb[0] + (olive_rgb[0] - brown_rgb[0]) * green_t);
			out[idx + 1] = linear_to_srgb_u8(brown_rgb[1] + (olive_rgb[1] - brown_rgb[1]) * green_t);
			out[idx + 2] = linear_to_srgb_u8(brown_rgb[2] + (olive_rgb[2] - brown_rgb[2]) * green_t);
			out[idx + 3] = (alpha * 255. + 0.5).clamp(0., 255.) as u8;
		}
	}
	out
}

/// Generate a procedural `width x height` RGBA8 sRGB dwarf seagrass meadow carpet decal
/// (*Halodule uninervis* / *Halophila ovalis*) for shallow muddy-sand pockets.
pub fn generate_seagrass_decal_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
	let mut out = vec![0u8; (width * height * 4) as usize];
	for py in 0..height {
		let v = (py as f64 + 0.5) / height as f64 * 2. - 1.;
		for px in 0..width {
			let u = (px as f64 + 0.5) / width as f64 * 2. - 1.;

			let warp_x = fbm2(u * 1.8 + 4.1, v * 1.8 - 2.2, seed ^ 0x5E01, 3) * 0.30;
			let warp_y = fbm2(u * 1.8 - 2.8, v * 1.8 + 3.6, seed ^ 0x5E02, 3) * 0.30;
			let r = ((u + warp_x).powi(2) + (v + warp_y).powi(2)).sqrt();
			let detail = fbm2(u * 4.8 + 1.1, v * 4.8 - 1.9, seed ^ 0x5E03, 3) * 0.14;
			let edge = r + detail;

			let alpha = 1. - smoothstep(0.54, 0.96, edge);
			let core_t = 1. - smoothstep(0.25, 0.72, edge);
			let blades = fbm2(u * 15.0 + warp_x * 3.0, v * 15.0 + warp_y * 3.0, seed ^ 0x5E04, 2) * 0.022;

			// Soft emerald dwarf seagrass carpet with slightly warmer sandy-olive edges
			let rim_rgb = [0.062 + blades, 0.155 + blades, 0.068 + blades * 0.6];
			let core_rgb = [0.028 + blades, 0.142 + blades, 0.058 + blades * 0.6];

			let idx = ((py * width + px) * 4) as usize;
			out[idx] = linear_to_srgb_u8(rim_rgb[0] + (core_rgb[0] - rim_rgb[0]) * core_t);
			out[idx + 1] = linear_to_srgb_u8(rim_rgb[1] + (core_rgb[1] - rim_rgb[1]) * core_t);
			out[idx + 2] = linear_to_srgb_u8(rim_rgb[2] + (core_rgb[2] - rim_rgb[2]) * core_t);
			out[idx + 3] = (alpha * 255. + 0.5).clamp(0., 255.) as u8;
		}
	}
	out
}

/// Place ground decals for coral/limestone outcrops, damp halophyte swales,
/// intertidal turf algae, and nearshore coastal shelf mud/seagrass/sand patches,
/// and cull them per hex cell.
pub fn build_terrain_decals(
	cells: &[HexCell],
	world: &ProceduralWorld,
	limestone_tex_ids: &[u32],
	swale_tex_ids: &[u32],
	mud_tex_ids: &[u32],
	sand_tex_ids: &[u32],
	turf_tex_ids: &[u32],
	seagrass_tex_ids: &[u32],
	seed: u64,
) -> (Vec<GroundDecal>, Vec<u32>, Vec<u32>) {
	if cells.is_empty()
		|| (limestone_tex_ids.is_empty()
			&& swale_tex_ids.is_empty()
			&& mud_tex_ids.is_empty()
			&& sand_tex_ids.is_empty()
			&& turf_tex_ids.is_empty()
			&& seagrass_tex_ids.is_empty())
	{
		return (Vec::new(), Vec::new(), vec![0u32; cells.len()]);
	}

	let mut decals = Vec::new();
	let mut radii = Vec::new();
	let coral_end = CORAL_OUTCROP_FEATURE_START + CORAL_OUTCROP_FEATURE_COUNT;
	let rock_end = UNDERWATER_ROCK_FEATURE_START + UNDERWATER_ROCK_FEATURE_COUNT;
	let islet_end = MANGROVE_ISLET_FEATURE_START + MANGROVE_ISLET_FEATURE_COUNT;

	for cell in cells {
		let is_coast = (2..CANONICAL_DUAL_BLOB_SPECS.len()).contains(&cell.variant_index) && !FULL_LAND_VARIANTS.contains(&cell.variant_index);
		let is_coral = (CORAL_OUTCROP_FEATURE_START..coral_end).contains(&cell.variant_index);
		let is_rock = (UNDERWATER_ROCK_FEATURE_START..rock_end).contains(&cell.variant_index);
		let is_islet = (MANGROVE_ISLET_FEATURE_START..islet_end).contains(&cell.variant_index);

		if !limestone_tex_ids.is_empty() && is_coral {
			let h = hash_2d((cell.world_pos[0] * 100.).round() as i32, (cell.world_pos[2] * 100.).round() as i32, seed ^ 0xC04A_0001);
			let u0 = (h & 0xFFFF) as f32 / 65535.;
			let u1 = ((h >> 16) & 0xFFFF) as f32 / 65535.;
			let u2 = ((h >> 32) & 0xFFFF) as f32 / 65535.;

			let angle = u0 * std::f32::consts::TAU;
			let half_x = 0.65 + u1 * 0.30;
			let half_z = 0.55 + u2 * 0.30;
			let tex_id = limestone_tex_ids[(h as usize) % limestone_tex_ids.len()];

			decals.push(GroundDecal { center_xz: [cell.world_pos[0], cell.world_pos[2]], inv_half_extents: [1. / half_x, 1. / half_z], rot_sin_cos: [angle.sin(), angle.cos()], tex_id, opacity: 0.78 });
			radii.push((half_x * half_x + half_z * half_z).sqrt());
		} else if !swale_tex_ids.is_empty() && FULL_LAND_VARIANTS.contains(&cell.variant_index) {
			let swale = world.sample_swale_factor(cell.world_pos[0] as f64, cell.world_pos[2] as f64);
			if swale > 0.45 {
				let h = hash_2d(cell.q, cell.r, seed ^ 0x5A1E_0001);
				let u0 = (h & 0xFFFF) as f32 / 65535.;
				let u1 = ((h >> 16) & 0xFFFF) as f32 / 65535.;
				let u2 = ((h >> 32) & 0xFFFF) as f32 / 65535.;
				let u3 = ((h >> 48) & 0xFFFF) as f32 / 65535.;

				let angle = u0 * std::f32::consts::TAU;
				// Larger than a single hex radius so swale patches blend seamlessly across hex edges
				let half_x = 0.95 + u1 * 0.55;
				let half_z = 0.80 + u2 * 0.50;
				let ox = (u2 - 0.5) * 0.45;
				let oz = (u3 - 0.5) * 0.45;
				let tex_id = swale_tex_ids[(h as usize) % swale_tex_ids.len()];
				let strength = ((swale - 0.45) / 0.55).clamp(0., 1.);

				decals.push(GroundDecal {
					center_xz: [cell.world_pos[0] + ox, cell.world_pos[2] + oz],
					inv_half_extents: [1. / half_x, 1. / half_z],
					rot_sin_cos: [angle.sin(), angle.cos()],
					tex_id,
					opacity: 0.45 + 0.35 * strength,
				});
				radii.push((half_x * half_x + half_z * half_z).sqrt());
			}
		}

		// Intertidal green & brown turf algae staining along coastal ledges, rocks, and mangrove islets
		if !turf_tex_ids.is_empty() && (is_coast || is_coral || is_rock || is_islet) {
			let h = hash_2d((cell.world_pos[0] * 100.).round() as i32, (cell.world_pos[2] * 100.).round() as i32, seed ^ 0x70AF_0001);
			let roll = ((h >> 24) % 100) as u8;
			if is_coral || is_rock || is_islet || roll < 68 {
				let u0 = (h & 0xFFFF) as f32 / 65535.;
				let u1 = ((h >> 16) & 0xFFFF) as f32 / 65535.;
				let u2 = ((h >> 32) & 0xFFFF) as f32 / 65535.;
				let u3 = ((h >> 48) & 0xFFFF) as f32 / 65535.;
				let angle = u0 * std::f32::consts::TAU;
				let half_x = if is_coast { 0.85 + u1 * 0.45 } else { 0.48 + u1 * 0.25 };
				let half_z = if is_coast { 0.70 + u2 * 0.40 } else { 0.42 + u2 * 0.22 };
				let ox = if is_coast { (u2 - 0.5) * 0.40 } else { (u2 - 0.5) * 0.16 };
				let oz = if is_coast { (u3 - 0.5) * 0.40 } else { (u3 - 0.5) * 0.16 };
				let tex_id = turf_tex_ids[(h as usize) % turf_tex_ids.len()];
				decals.push(GroundDecal {
					center_xz: [cell.world_pos[0] + ox, cell.world_pos[2] + oz],
					inv_half_extents: [1. / half_x, 1. / half_z],
					rot_sin_cos: [angle.sin(), angle.cos()],
					tex_id,
					opacity: -(0.46 + 0.24 * u1),
				});
				radii.push((half_x * half_x + half_z * half_z).sqrt());
			}
		}

		if (!mud_tex_ids.is_empty() || !sand_tex_ids.is_empty() || !seagrass_tex_ids.is_empty()) && (cell.variant_index == WATER_VARIANT_INDEX || is_coast) {
			let shelf = world.sample_coastal_shelf_factor(cell.world_pos[0] as f64, cell.world_pos[2] as f64);
			if shelf > 0.28 {
				let h = hash_2d(cell.q, cell.r, seed ^ 0xBEEF_0001);
				let u0 = (h & 0xFFFF) as f32 / 65535.;
				let u1 = ((h >> 16) & 0xFFFF) as f32 / 65535.;
				let u2 = ((h >> 32) & 0xFFFF) as f32 / 65535.;
				let u3 = ((h >> 48) & 0xFFFF) as f32 / 65535.;
				let roll = ((h >> 24) % 100) as u8;
				let ring = if is_coast { 1 } else { world.water_shelf_ring(cell.q, cell.r) };

				// Mangrove mud hugs immediate outlets; dwarf seagrass carpets fill 1-4m muddy-sand pockets;
				// pale carbonate sandbars occupy the remaining shallow shelf.
				let use_mud = !mud_tex_ids.is_empty() && ((ring == 1 && roll < 38) || (sand_tex_ids.is_empty() && seagrass_tex_ids.is_empty()));
				let use_seagrass = !use_mud && !seagrass_tex_ids.is_empty() && ((ring <= 2 && shelf > 0.32 && shelf < 0.88 && roll < 76) || sand_tex_ids.is_empty());
				let tex_id = if use_mud {
					mud_tex_ids[(h as usize) % mud_tex_ids.len()]
				} else if use_seagrass {
					seagrass_tex_ids[(h as usize) % seagrass_tex_ids.len()]
				} else {
					sand_tex_ids[(h as usize) % sand_tex_ids.len()]
				};

				let angle = u0 * std::f32::consts::TAU;
				let half_x = 1.05 + u1 * 0.65;
				let half_z = 0.90 + u2 * 0.55;
				let ox = (u2 - 0.5) * 0.55;
				let oz = (u3 - 0.5) * 0.55;
				let strength = ((shelf - 0.28) / 0.72).clamp(0., 1.);
				// Negative opacity signals a seabed decal (applied where biome_weight is low).
				let opacity = -(if use_mud {
					0.45 + 0.32 * strength
				} else if use_seagrass {
					0.42 + 0.34 * strength
				} else {
					0.28 + 0.22 * strength
				});

				decals.push(GroundDecal {
					center_xz: [cell.world_pos[0] + ox, cell.world_pos[2] + oz],
					inv_half_extents: [1. / half_x, 1. / half_z],
					rot_sin_cos: [angle.sin(), angle.cos()],
					tex_id,
					opacity,
				});
				radii.push((half_x * half_x + half_z * half_z).sqrt());
			}
		}
	}

	let mut decal_indices = Vec::new();
	let mut per_cell_slices = Vec::with_capacity(cells.len());
	for cell in cells {
		let cx = cell.world_pos[0];
		let cz = cell.world_pos[2];
		let offset = decal_indices.len() as u32;
		let mut count = 0u32;
		for (i, d) in decals.iter().enumerate() {
			let max_r = HEX_CULL_RADIUS + radii[i];
			let dx = d.center_xz[0] - cx;
			let dz = d.center_xz[1] - cz;
			if dx * dx + dz * dz <= max_r * max_r {
				decal_indices.push(i as u32);
				count += 1;
				if count as usize >= MAX_DECALS_PER_CELL {
					break;
				}
			}
		}
		per_cell_slices.push(pack_decal_slice(offset, count));
	}

	(decals, decal_indices, per_cell_slices)
}
