use super::*;
use crate::catalogue::registry;

	#[test]
	fn all_dual_blob_specs_resolve_and_roundtrip() {
		for &(_, e_canon, v_canon) in crate::catalogue::DUAL_BLOB_VARIANTS.iter().skip(2) {
			for yaw in 0..6 {
				let e_rot = rot6_left(e_canon, yaw);
				let v_rot = rot6_left(v_canon, yaw);
				let (resolved_v, resolved_y) = resolve_dual_blob_variant(e_rot, v_rot, 0);
				assert_eq!(rot6_left(registry().dualblob_spec(registry().dualblob_pos(resolved_v).unwrap()).0, resolved_y), e_rot);
				assert_eq!(rot6_left(registry().dualblob_spec(registry().dualblob_pos(resolved_v).unwrap()).1, resolved_y), v_rot);
			}
		}
	}

	#[test]
	fn dual_blob_world_tiles_present_and_valid() {
		let cells = build_river_grid(20);
		assert!(cells.iter().all(|c| c.variant_index < registry().len() && c.yaw_index < 6));
		assert!(cells.iter().any(|c| registry().is_water(c.variant_index)));
		assert!(cells.iter().any(|c| registry().is_full_land(c.variant_index)));
		assert!(cells.iter().any(|c| registry().is_dualblob(c.variant_index) && c.variant_index >= registry().dualblob_range().start + 2));
		assert_valid_connectivity(&cells);

		let summary = summarize_used_tiles(&cells);
		let total_counted: usize = summary.iter().map(|s| s.count).sum();
		assert_eq!(total_counted, cells.len());
	}

	#[test]
	fn procedural_world_extends_on_pan_and_zoom_out_without_duplicates() {
		let mut world = ProceduralWorld::default();
		let sin_p = std::f32::consts::FRAC_1_SQRT_2;

		// Initial view
		assert!(world.extend_for_view(1280., 720., 64., sin_p, 0., [0., 0.]));
		let initial_count = world.cells().len();
		assert!(initial_count > 0);
		let snapshot: std::collections::HashMap<(i32, i32), (usize, usize)> = world.cells().iter().filter(|c| !registry().is_feature(c.variant_index)).map(|c| ((c.q, c.r), (c.variant_index, c.yaw_index))).collect();

		// Stationary camera should not generate new cells
		assert!(!world.extend_for_view(1280., 720., 64., sin_p, 0., [0., 0.]));
		assert_eq!(world.cells().len(), initial_count);

		// Panning far away should extend the world
		assert!(world.extend_for_view(1280., 720., 64., sin_p, 0.4, [1800., -900.]));
		let panned_count = world.cells().len();
		assert!(panned_count > initial_count);

		// Zooming out should extend the world further
		assert!(world.extend_for_view(1280., 720., 24., sin_p, 0.4, [1800., -900.]));
		assert!(world.cells().len() > panned_count);

		// No duplicate terrain coordinates, previously generated tiles remain identical, and feature overlays are present
		let mut seen = std::collections::HashSet::new();
		let mut feature_count = 0usize;
		for c in world.cells() {
			assert!(c.variant_index < registry().len());
			assert!(c.yaw_index < 6);
			if registry().is_feature(c.variant_index) {
				feature_count += 1;
				continue;
			}
			assert!(seen.insert((c.q, c.r)), "duplicate cell ({}, {})", c.q, c.r);
			if let Some(&(v, y)) = snapshot.get(&(c.q, c.r)) {
				assert_eq!((c.variant_index, c.yaw_index), (v, y));
			}
		}
		assert!(feature_count > 0, "expected feature overlays in procedural world");
		assert_valid_connectivity(world.cells());
	}

	#[test]
	fn connectivity_validator_rejects_invalid_edges() {
		let make_cell = |q: i32, r: i32, variant_index: usize, yaw_index: usize| HexCell { q, r, world_pos: [0., 0., 0.], variant_index, yaw_index, caster_height: 1., decal_slice: 0 };

		// Full land bordering full water (water/land mismatch)
		let land_next_to_water = vec![
			make_cell(0, 0, registry().full_land_ids()[0], 0), // db_02_full_land
			make_cell(1, 0, registry().water_id(), 0),   // db_01_full_water at E
		];
		assert!(validate_connectivity(&land_next_to_water).is_err());

		// Half-plane coast with water edge facing full land
		let coast_mismatch = vec![
			make_cell(0, 0, 4, 0),                     // db_03_half_plane (water E/SE/SW)
			make_cell(1, 0, registry().full_land_ids()[0], 0), // db_02_full_land at E
		];
		assert!(validate_connectivity(&coast_mismatch).is_err());
	}

	#[test]
	fn axial_cw_rotation_matches_hex_dirs_and_period_6() {
		for (i, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
			for steps in 0..6 {
				assert_eq!(rotate_axial_cw(dq, dr, steps), HEX_DIRS[(i + steps) % 6]);
			}
		}
		for q in -4..=4 {
			for r in -4..=4 {
				assert_eq!(rotate_axial_cw(q, r, 6), (q, r));
			}
		}
	}
