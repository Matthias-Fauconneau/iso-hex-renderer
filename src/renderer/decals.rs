//! GPU ground-decal instances (swales, intertidal turf, drowned mangrove mud and
//! seagrass) placed from world-space factors and culled per hex cell.

use vulkano::buffer::BufferContents;

use iso_hex_world::{CANONICAL_DUAL_BLOB_SPECS, HexCell, ProceduralWorld, catalogue::{FULL_LAND_VARIANTS, MANGROVE_ISLET_FEATURE_COUNT, MANGROVE_ISLET_FEATURE_START, UNDERWATER_ROCK_FEATURE_COUNT, UNDERWATER_ROCK_FEATURE_START, WATER_VARIANT_INDEX}, hash_2d};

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

/// Place ground decals for damp halophyte swales,
/// intertidal turf algae, and nearshore coastal shelf mud/seagrass patches,
/// and cull them per hex cell.
pub fn build_terrain_decals(
	cells: &[HexCell],
	world: &ProceduralWorld,
	swale_tex_ids: &[u32],
	mud_tex_ids: &[u32],
	turf_tex_ids: &[u32],
	seagrass_tex_ids: &[u32],
	seed: u64,
) -> (Vec<GroundDecal>, Vec<u32>, Vec<u32>) {
	if cells.is_empty()
		|| (swale_tex_ids.is_empty()
			&& mud_tex_ids.is_empty()
			&& turf_tex_ids.is_empty()
			&& seagrass_tex_ids.is_empty())
	{
		return (Vec::new(), Vec::new(), vec![0u32; cells.len()]);
	}

	let mut decals = Vec::new();
	let mut radii = Vec::new();
	let rock_end = UNDERWATER_ROCK_FEATURE_START + UNDERWATER_ROCK_FEATURE_COUNT;
	let islet_end = MANGROVE_ISLET_FEATURE_START + MANGROVE_ISLET_FEATURE_COUNT;

	for cell in cells {
		let is_coast = (2..CANONICAL_DUAL_BLOB_SPECS.len()).contains(&cell.variant_index) && !FULL_LAND_VARIANTS.contains(&cell.variant_index);
		let is_rock = (UNDERWATER_ROCK_FEATURE_START..rock_end).contains(&cell.variant_index);
		let is_islet = (MANGROVE_ISLET_FEATURE_START..islet_end).contains(&cell.variant_index);

		if !swale_tex_ids.is_empty() && FULL_LAND_VARIANTS.contains(&cell.variant_index) {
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
		if !turf_tex_ids.is_empty() && (is_coast || is_rock || is_islet) {
			let h = hash_2d((cell.world_pos[0] * 100.).round() as i32, (cell.world_pos[2] * 100.).round() as i32, seed ^ 0x70AF_0001);
			let roll = ((h >> 24) % 100) as u8;
			if is_rock || is_islet || roll < 68 {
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

		if (!mud_tex_ids.is_empty() || !seagrass_tex_ids.is_empty()) && (cell.variant_index == WATER_VARIANT_INDEX || is_coast) {
			let shelf = world.sample_coastal_shelf_factor(cell.world_pos[0] as f64, cell.world_pos[2] as f64);
			if shelf > 0.28 {
				let h = hash_2d(cell.q, cell.r, seed ^ 0xBEEF_0001);
				let u0 = (h & 0xFFFF) as f32 / 65535.;
				let u1 = ((h >> 16) & 0xFFFF) as f32 / 65535.;
				let u2 = ((h >> 32) & 0xFFFF) as f32 / 65535.;
				let u3 = ((h >> 48) & 0xFFFF) as f32 / 65535.;
				let roll = ((h >> 24) % 100) as u8;
				let ring = if is_coast { 1 } else { world.water_shelf_ring(cell.q, cell.r) };

				// Mangrove mud hugs immediate outlets; dwarf seagrass carpets fill 1-4m muddy-sand pockets.
				let use_mud = !mud_tex_ids.is_empty() && ((ring == 1 && roll < 38) || seagrass_tex_ids.is_empty());
				let use_seagrass = !use_mud && !seagrass_tex_ids.is_empty() && ((ring <= 2 && shelf > 0.32 && shelf < 0.88 && roll < 76));
				let tex_id = if use_mud {
					mud_tex_ids[(h as usize) % mud_tex_ids.len()]
				} else if use_seagrass {
					seagrass_tex_ids[(h as usize) % seagrass_tex_ids.len()]
				} else {
					continue;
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
				} else {
					0.42 + 0.34 * strength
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
