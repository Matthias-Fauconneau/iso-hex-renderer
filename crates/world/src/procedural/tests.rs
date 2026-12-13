	use std::collections::HashMap;

	use super::*;
	

	#[test]
	fn tree_placement_respects_min_spacing_and_hex_ownership() {
		let mut world = ProceduralWorld::default();
		world.extend_radius(15);

		let terrain: HashMap<(i32, i32), usize> = world.cells().iter().filter(|c| !registry().is_feature(c.variant_index)).map(|c| ((c.q, c.r), c.variant_index)).collect();

		let acacias: Vec<&HexCell> = world.cells().iter().filter(|c| registry().in_feature_group(c.variant_index, "acacia")).collect();
		assert!(!acacias.is_empty(), "expected acacia trees in procedural world");

		let min_acacia_d2 = (world.params().acacia_min_dist as f32 - 1e-4).powi(2);
		for (i, a) in acacias.iter().enumerate() {
			let v = terrain[&(a.q, a.r)];
			assert!(registry().is_full_land(v), "acacia on non-full-land hex ({}, {}) variant {}", a.q, a.r, v);
			assert_eq!(world_to_nearest_hex(a.world_pos[0] as f32, a.world_pos[2] as f32), (a.q, a.r), "acacia world_pos does not map to owning hex ({}, {})", a.q, a.r);
			for b in &acacias[i + 1..] {
				let dx = a.world_pos[0] - b.world_pos[0];
				let dz = a.world_pos[2] - b.world_pos[2];
				assert!(dx * dx + dz * dz >= min_acacia_d2, "acacias too close: ({:?}) vs ({:?})", a.world_pos, b.world_pos);
			}
		}

		let mangroves: Vec<&HexCell> = world
			.cells()
			.iter()
			.filter(|c| {
				registry().in_feature_group(c.variant_index, "mangrove")
					|| registry().in_feature_group(c.variant_index, "mangrove_estuary")
					|| registry().in_feature_group(c.variant_index, "mangrove_shore")
					|| registry().in_feature_group(c.variant_index, "mangrove_bush")
			})
			.collect();
		assert!(!mangroves.is_empty(), "expected mangrove trees in procedural world");
		let bab_has = |v: usize, st: u8| registry().is_bab(v) && registry().bab_spec_by_id(v).1.iter().any(|&x| x == st);
		let mouth_mangroves = mangroves.iter().filter(|c| bab_has(terrain[&(c.q, c.r)], 4) && bab_has(terrain[&(c.q, c.r)], 5)).count();
		assert!(mouth_mangroves > 0, "expected mangrove features on river-mouth mud banks (mouth={mouth_mangroves}, total={})", mangroves.len());
		let river_mangroves = mangroves.iter().filter(|c| bab_has(terrain[&(c.q, c.r)], 4) && !bab_has(terrain[&(c.q, c.r)], 5)).count();
		assert!(river_mangroves > 0, "expected mangrove features on inland river mud banks (river={river_mangroves}, mouth={mouth_mangroves}, total={})", mangroves.len());
		let estuary_mangroves = mangroves.iter().filter(|c| bab_has(terrain[&(c.q, c.r)], 4)).count();
		assert!(estuary_mangroves > 0, "expected mangrove features on estuary mud banks (estuary={estuary_mangroves}, river={river_mangroves}, mouth={mouth_mangroves}, total={})", mangroves.len());

		let min_mangrove_d2 = (world.params().mangrove_min_dist as f32 - 1e-4).powi(2);
		for (i, a) in mangroves.iter().enumerate() {
			let v = terrain[&(a.q, a.r)];
			assert!((registry().dualblob_range().start + 2..registry().dualblob_range().end).contains(&v) || registry().is_bab(v), "mangrove on non-shoreline hex ({}, {}) variant {}", a.q, a.r, v);
			assert_eq!(world_to_nearest_hex(a.world_pos[0] as f32, a.world_pos[2] as f32), (a.q, a.r), "mangrove world_pos does not map to owning hex ({}, {})", a.q, a.r);
			for b in &mangroves[i + 1..] {
				let dx = a.world_pos[0] - b.world_pos[0];
				let dz = a.world_pos[2] - b.world_pos[2];
				assert!(dx * dx + dz * dz >= min_mangrove_d2, "mangroves too close: ({:?}) vs ({:?})", a.world_pos, b.world_pos);
			}
		}
	}


	#[test]
	fn bab_mirror_channel_and_mudflat_levels() {
		// bab_20 open estuary water (engine states [4,4,4,2,4,4]): center sits on the W bed.
		let states20 = [4u8, 4, 4, 2, 4, 4];
		let seed20 = 47 + 4 * 31 + 4 * 37 + 4 * 41 + 2 * 43 + 4 * 47 + 4 * 53 + 1103;
		let y = bob_height(seed20, 0.0, 0.0, states20, 0.0, GLB_APOTHEM);
		assert!((y - (-0.18)).abs() < 0.03, "open water bed {y} != -0.18");
		// bab_04 all-M interior sits at mudflat level.
		let seed4 = 47 + 2 * (31 + 37 + 41 + 43 + 47 + 53) + 1103;
		let y4 = bob_height(seed4, 0.0, 0.0, [2, 2, 2, 2, 2, 2], 0.0, GLB_APOTHEM);
		assert!(y4 > 0.04 && y4 < 0.22, "mudflat interior {y4}");
	}

	#[test]
	fn tree_placement_is_order_independent_across_streaming() {
		let mut a = ProceduralWorld::default();
		a.extend_radius(12);

		let mut b = ProceduralWorld::default();
		let sin_p = std::f32::consts::FRAC_1_SQRT_2;
		b.extend_for_view(800., 600., 64., sin_p, 0.35, [300., -200.]);
		b.extend_for_view(800., 600., 64., sin_p, 0.35, [0., 0.]);
		b.extend_radius(12);

		let trees_a: Vec<([i32; 2], usize, usize, [u32; 3])> = a.cells().iter().filter(|c| registry().is_feature(c.variant_index)).map(|c| ([c.q, c.r], c.variant_index, c.yaw_index, c.world_pos.map(f32::to_bits))).collect();
		let trees_b: Vec<([i32; 2], usize, usize, [u32; 3])> = b
			.cells()
			.iter()
			.filter(|c| registry().is_feature(c.variant_index) && c.q.abs().max(c.r.abs()).max((c.q + c.r).abs()) <= 12)
			.map(|c| ([c.q, c.r], c.variant_index, c.yaw_index, c.world_pos.map(f32::to_bits)))
			.collect();
		assert_eq!(trees_a.len(), trees_b.len());
		for t in &trees_a {
			assert!(trees_b.contains(t), "missing tree {t:?} after streamed generation");
		}
	}

	#[test]
	fn params_partial_json_and_density_override() {
		let params: ProceduralParams = serde_json::from_str(r#"{ "acacia_density": 0.0, "mangrove_density_min": 0.0, "mangrove_density_max": 0.0 }"#).unwrap();
		assert_eq!(params.seed, DEFAULT_SEED);
		let mut world = ProceduralWorld::with_params(params);
		world.extend_radius(8);
		assert!(world.cells().iter().all(|c| !registry().is_feature(c.variant_index)), "expected zero trees when densities are 0.0");
	}

	#[test]
	fn reference_world_builds_connected_delta() {
		// Hand-authored benchmark world (worlds/reference.json): designed
		// distributary graph installs, connectivity validates, and every
		// bab hex resolves exactly (no fallback placements).
		let params: ProceduralParams = serde_json::from_str(include_str!("../../../../worlds/reference.json")).expect("reference preset parses");
		assert_eq!(params.layout, WorldLayout::Reference);
		let mut world = ProceduralWorld::with_params(params);
		world.extend_radius(16);
		assert!(world.mouth_tiles.len() >= 3, "expected >=3 designed delta mouths, got {:?}", world.mouth_tiles);
		assert!(world.fallback_hexes.is_empty(), "reference world should have zero fallback placements: {:?}", world.fallback_hexes);
		if let Err(e) = crate::validate_connectivity(world.cells()) {
			panic!("reference world connectivity: {e}");
		}
	}

	#[test]
	fn mangroves_only_in_inlets_and_deltas() {
		// Mangroves cluster in inlets/deltas only — never along exposed
		// shorelines: every mangrove's host hex must classify as
		// estuary/mouth/river/mudzone, or sit on dualblob terrain
		// adjacent to an estuary/mouth hex (waterfront allowance).
		let mut world = ProceduralWorld::default();
		world.extend_radius(20);
		let mangrove_positions: Vec<(f32, f32)> = world
			.cells()
			.iter()
			.filter(|c| registry().in_feature_group(c.variant_index, "mangrove"))
			.map(|c| (c.world_pos[0], c.world_pos[2]))
			.collect();
		assert!(!mangrove_positions.is_empty(), "expected mangrove trees in procedural world");
		for (wx, wz) in &mangrove_positions {
			let (q, r) = world_to_nearest_hex(*wx as f32, *wz as f32);
			let own = world.classify_hex(q, r);
			let near_estuary = HEX_DIRS.iter().any(|&(dq, dr)| matches!(world.classify_hex(q + dq, r + dr), 2 | 3));
			assert!(matches!(own, 2 | 3 | 4 | 5) || near_estuary, "mangrove at ({q},{r}) class {own} outside inlet/delta");
		}
	}

	#[test]
	fn full_land_features_follow_terrain_undulation() {
		let mut world = ProceduralWorld::default();
		world.extend_radius(14);
		let flat_y = (0.28f32 + ALIGN_Y_OFFSET) * GLB_TO_WORLD_SCALE;
		let min_expected = (0.28f32 - 0.095 + ALIGN_Y_OFFSET) * GLB_TO_WORLD_SCALE;
		let max_expected = (0.28f32 + 0.095 + ALIGN_Y_OFFSET) * GLB_TO_WORLD_SCALE;

		let mut ground_cover_ys = Vec::new();
		for i in 0..world.cells().len() {
			let cell = world.cells()[i].clone();
			if (registry().feature_group("tussock").0..registry().feature_group("algae").0).contains(&cell.variant_index) {
				let local_wy = cell.world_pos[1] - (world.relief_level(cell.q, cell.r) as f32) * crate::SLOPE_STEP_H_WORLD;
				assert!(local_wy >= min_expected && local_wy <= max_expected, "ground-cover feature local Y {local_wy} outside full-land undulation bounds [{min_expected}, {max_expected}]");
				ground_cover_ys.push(local_wy);
			}
		}
		assert!(!ground_cover_ys.is_empty(), "expected ground-cover features in procedural world");
		let has_below_flat = ground_cover_ys.iter().any(|&y| y < flat_y - 0.002);
		let has_above_flat = ground_cover_ys.iter().any(|&y| y > flat_y + 0.002);
		assert!(has_below_flat && has_above_flat, "expected ground-cover Y values to follow terrain undulation around {flat_y}");
	}

	fn assert_river_networks_connect_to_ocean(layout: WorldLayout) {
		use crate::{EdgeKind, tile_connectivity, validate_connectivity};

		let mut params = ProceduralParams::default();
		params.layout = layout;
		let mut world = ProceduralWorld::with_params(params);
		world.extend_radius(30);

		// Extend any river edges that cross the radius-30 boundary so full networks are present.
		loop {
			let cells_snapshot: Vec<HexCell> = world.cells().iter().filter(|c| !registry().is_feature(c.variant_index)).cloned().collect();
			let by_coord: HashMap<(i32, i32), HexCell> = cells_snapshot.iter().map(|c| ((c.q, c.r), c.clone())).collect();
			let mut missing = Vec::new();
			for cell in &cells_snapshot {
				let conn = tile_connectivity(cell.variant_index, cell.yaw_index);
				for (dir, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
					if conn.edges[dir] == EdgeKind::River {
						let n = (cell.q + dq, cell.r + dr);
						if !by_coord.contains_key(&n) {
							missing.push(n);
						}
					}
				}
			}
			if missing.is_empty() {
				break;
			}
			for (q, r) in missing {
				if world.generated.insert((q, r)) {
					world.push_cell_and_overlays(q, r);
				}
			}
		}

		assert_eq!(validate_connectivity(world.cells()), Ok(()));

		let is_inland_river = |v: usize| registry().is_bab(v) && tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::River) && !tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::Water);
		let is_mouth = |v: usize| registry().is_bab(v) && tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::River) && tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::Water);

		let terrain: HashMap<(i32, i32), HexCell> = world.cells().iter().filter(|c| !registry().is_feature(c.variant_index)).map(|c| ((c.q, c.r), c.clone())).collect();

		let river_coords: Vec<(i32, i32)> = terrain.iter().filter(|(_, c)| is_inland_river(c.variant_index) || is_mouth(c.variant_index)).map(|(&coord, _)| coord).collect();

		assert!(!river_coords.is_empty(), "expected river tiles in {layout:?} world");
		assert!(river_coords.iter().any(|coord| is_mouth(terrain[coord].variant_index)), "expected at least one river mouth tile in {layout:?} world");

		let mut visited = HashSet::new();
		for &start in &river_coords {
			if !visited.insert(start) {
				continue;
			}
			let mut queue = VecDeque::new();
			queue.push_back(start);
			let mut mouth_count = 0usize;
			let mut node_count = 0usize;
			let mut directed_edge_count = 0usize;

			while let Some(coord) = queue.pop_front() {
				let cell = &terrain[&coord];
				node_count += 1;
				if is_mouth(cell.variant_index) {
					mouth_count += 1;
				}
				let conn = tile_connectivity(cell.variant_index, cell.yaw_index);
				for (dir, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
					if conn.edges[dir] == EdgeKind::River {
						directed_edge_count += 1;
						let n = (coord.0 + dq, coord.1 + dr);
						assert!(terrain.contains_key(&n), "river edge at {coord:?} dir {dir} leads to missing tile {n:?}");
						if visited.insert(n) {
							queue.push_back(n);
						}
					}
				}
			}

			assert!(mouth_count >= 1, "river network starting at {start:?} has {mouth_count} mouths (expected >= 1; delta fans add outlets)");
			assert_eq!(directed_edge_count, 2 * (node_count - 1), "river network starting at {start:?} is not a tree (nodes={node_count}, directed_edges={directed_edge_count})");
		}
	}

	#[test]
	fn all_river_networks_connect_to_ocean() {
		assert_eq!(ProceduralParams::default().layout, WorldLayout::Strait);
		assert_river_networks_connect_to_ocean(WorldLayout::Strait);
		assert_river_networks_connect_to_ocean(WorldLayout::Archipelago);
	}

	#[test]
	fn no_rivers_when_landmass_has_no_ocean() {
		let mut params = ProceduralParams::default();
		params.water_elev_threshold = -10.;
		params.channel1_width = -1.;
		params.channel2_width = -1.;
		let mut world = ProceduralWorld::with_params(params);
		world.extend_radius(15);

		let has_any_river = world.cells().iter().any(|c| !registry().is_feature(c.variant_index) && registry().is_bab(c.variant_index));
		assert!(!has_any_river, "expected no rivers when there is no ocean");
	}

	#[test]
	fn rivers_do_not_run_along_coast_for_long() {
		use crate::{EdgeKind, tile_connectivity};

		for layout in [WorldLayout::Strait, WorldLayout::Archipelago] {
			let mut params = ProceduralParams::default();
			params.layout = layout;
			let mut world = ProceduralWorld::with_params(params);
			world.extend_radius(30);

			let is_inland_river = |v: usize| registry().is_bab(v) && tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::River) && !tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::Water);
			let is_mouth = |v: usize| registry().is_bab(v) && tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::River) && tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::Water);
			let terrain: HashMap<(i32, i32), HexCell> = world.cells().iter().filter(|c| !registry().is_feature(c.variant_index)).map(|c| ((c.q, c.r), c.clone())).collect();

			for (&coord, cell) in &terrain {
				if !is_mouth(cell.variant_index) {
					continue;
				}
				let mut queue = VecDeque::new();
				let mut visited = HashSet::new();
				visited.insert(coord);
				queue.push_back((coord, 0usize));

				while let Some((cur, coast_run)) = queue.pop_front() {
					let c = &terrain[&cur];
					let conn = tile_connectivity(c.variant_index, c.yaw_index);
					for (dir, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
						if conn.edges[dir] != EdgeKind::River {
							continue;
						}
						let n = (cur.0 + dq, cur.1 + dr);
						if !visited.insert(n) {
							continue;
						}
						if let Some(nc) = terrain.get(&n) {
							if is_inland_river(nc.variant_index) {
								let next_run = if world.coastal_ring(n.0, n.1) <= 2 { coast_run + 1 } else { 0 };
								assert!(next_run <= 2, "river in {layout:?} ran along coast for {next_run} tiles at {n:?}");
								queue.push_back((n, next_run));
							}
						}
					}
				}
			}
		}
	}

	#[test]
	fn multi_tier_relief_reaches_higher_levels_and_connects() {
		use crate::validate_connectivity;

		let mut world = ProceduralWorld::default();
		world.extend_radius(30);
		assert_eq!(validate_connectivity(world.cells()), Ok(()));

		let max_lvl = (-30i32..=30)
			.flat_map(|q| (-30i32..=30).map(move |r| (q, r)))
			.filter(|&(q, r)| q.abs().max(r.abs()).max((q + r).abs()) <= 30)
			.map(|(q, r)| world.relief_level(q, r))
			.max()
			.unwrap_or(0);
		assert!(max_lvl >= 2, "expected multi-tier relief to reach level >= 2, got {max_lvl}");
	}

	#[test]
	fn new_grass_and_tree_species_distributed() {
		let mut world = ProceduralWorld::default();
		world.extend_radius(20);

		let has_tallgrass = world.cells().iter().any(|c| c.variant_index == registry().full_land_ids()[3]);
		let has_palm = world.cells().iter().any(|c| registry().in_feature_group(c.variant_index, "palm"));
		let has_fever = world.cells().iter().any(|c| registry().in_feature_group(c.variant_index, "fever_tree"));
		let has_baobab = world.cells().iter().any(|c| registry().in_feature_group(c.variant_index, "baobab"));

		assert!(has_tallgrass, "expected db_02c_full_land_tallgrass to be distributed");
		assert!(has_palm, "expected coastal_palm features to be distributed");
		assert!(has_fever, "expected fever_tree features to be distributed");
		assert!(has_baobab, "expected baobab features to be distributed");
	}
