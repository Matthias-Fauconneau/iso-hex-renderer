use super::hex::HexCell;
use super::ProceduralWorld;
use crate::catalogue::registry;

/// Build an axial hex grid of `radius` using the procedural dual-blob world.
pub fn build_river_grid(radius: i32) -> Vec<HexCell> {
	let mut world = ProceduralWorld::default();
	world.extend_radius(radius);
	world.cells().to_vec()
}

/// Build an axial hex grid of `radius` using the open water tile.
pub fn build_water_grid(radius: i32) -> Vec<HexCell> {
	let sqrt3 = 3f32.sqrt();
	let mut cells = Vec::new();
	for q in -radius..=radius {
		let r1 = (-radius).max(-q - radius);
		let r2 = radius.min(-q + radius);
		for r in r1..=r2 {
			let x = sqrt3 * (q as f32 + r as f32 * 0.5);
			let z = -1.5 * r as f32;
			let yaw_index = match (q, r) {
				(0, 0) => 0,
				(1, 0) => 1,
				(0, 1) => 2,
				(-1, 1) => 3,
				(-1, 0) => 4,
				(0, -1) => 5,
				(1, -1) => 0,
				_ => (q * 2 + r).rem_euclid(6) as usize,
			};
			cells.push(HexCell { q, r, world_pos: [x, 0., z], variant_index: registry().water_id(), yaw_index, caster_height: 1., decal_slice: 0 });
		}
	}
	cells.sort_by_key(|c| (-c.r, c.q));
	cells
}

/// Build an axial hex grid of `radius` using full-land shrub variants.
pub fn build_shrub_grid(radius: i32) -> Vec<HexCell> {
	let sqrt3 = 3f32.sqrt();
	let mut cells = Vec::new();
	for q in -radius..=radius {
		let r1 = (-radius).max(-q - radius);
		let r2 = radius.min(-q + radius);
		for r in r1..=r2 {
			let x = sqrt3 * (q as f32 + r as f32 * 0.5);
			let z = -1.5 * r as f32;
			let pick = (q * 7 + r * 13).rem_euclid(6) as usize;
			let variant_index = registry().full_land_ids()[pick % registry().full_land_ids().len()];
			let yaw_index = (q * 2 + r).rem_euclid(6) as usize;
			cells.push(HexCell { q, r, world_pos: [x, 0., z], variant_index, yaw_index, caster_height: 1., decal_slice: 0 });
		}
	}
	cells.sort_by_key(|c| (-c.r, c.q));
	cells
}

/// Build an axial hex grid of `radius` using the debug colored primitive tile.
pub fn build_debug_grid(radius: i32) -> Vec<HexCell> {
	let sqrt3 = 3f32.sqrt();
	let mut cells = Vec::new();
	for q in -radius..=radius {
		let r1 = (-radius).max(-q - radius);
		let r2 = radius.min(-q + radius);
		for r in r1..=r2 {
			let x = sqrt3 * (q as f32 + r as f32 * 0.5);
			let z = -1.5 * r as f32;
			let yaw_index = match (q, r) {
				(0, 0) => 0,
				(1, 0) => 1,
				(0, 1) => 2,
				(-1, 1) => 3,
				(-1, 0) => 4,
				(0, -1) => 5,
				(1, -1) => 0,
				_ => (q * 2 + r).rem_euclid(6) as usize,
			};
			cells.push(HexCell { q, r, world_pos: [x, 0., z], variant_index: registry().debug_id(), yaw_index, caster_height: 1., decal_slice: 0 });
		}
	}
	cells.sort_by_key(|c| (-c.r, c.q));
	cells
}
