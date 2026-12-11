mod decal;
mod procedural;

use std::collections::HashMap;

pub use decal::{GroundDecal, build_terrain_decals, generate_mangrove_mud_decal_rgba, generate_seagrass_decal_rgba, generate_swale_decal_rgba, generate_turf_algae_decal_rgba};
pub use procedural::{DEFAULT_WORLD_PARAMS_PATH, ProceduralParams, ProceduralWorld, WorldLayout, world_to_nearest_hex};

use crate::renderer::{DEBUG_VARIANT_INDEX, FEATURE_VARIANT_START, FULL_LAND_VARIANTS, SHOULDER_VARIANT_COUNT, SHOULDER_VARIANT_START, SLOPE_VARIANT_COUNT, SLOPE_VARIANT_START, TILE_VARIANT_DIRS, WATER_VARIANT_INDEX};

pub const DEFAULT_WORLD_RADIUS: i32 = 7;
/// Vertical step height in GLB units (`STEP_H = 1.25` in `ulam/slope/common.ulam`).
pub const SLOPE_STEP_H_GLB: f32 = 1.25;
/// Vertical step height in world space (`SLOPE_STEP_H_GLB * sqrt(3) / 12`).
pub const SLOPE_STEP_H_WORLD: f32 = SLOPE_STEP_H_GLB * 0.144_337_57;

/// Axial neighbor offsets in clockwise screen order:
/// 0: E  (+1,  0)
/// 1: SE (+1, -1)
/// 2: SW ( 0, -1)
/// 3: W  (-1,  0)
/// 4: NW (-1, +1)
/// 5: NE ( 0, +1)
pub const HEX_DIRS: [(i32, i32); 6] = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)];

/// Canonical `(edge_mask, vert_mask)` pairs at yaw = 0, indexed to match `TILE_VARIANT_DIRS[0..71]`.
pub const CANONICAL_DUAL_BLOB_SPECS: [(u8, u8); 71] = [
	(63, 63), // 0:  db_01_full_water (WWWWWW)
	(0, 0),   // 1:  db_02_full_land (LLLLLL)
	(7, 3),   // 2:  db_03_half_plane (LLLWWW)
	(15, 7),  // 5:  db_04_convex_coast (LLWWWW)
	(3, 1),   // 6:  db_05_concave_bay (LLLLWW)
	(54, 18), // 7:  db_06_straight_channel (LWWLWW)
	(55, 51), // 8:  db_07_land_tongue (LWWWWW)
	(1, 0),   // 9:  db_08_water_pocket (LLLLLW)
	(0, 1),   // 10: db_09_land_corner_nick (LLLLLL, 1 vertex W)
	(15, 23), // 11: db_10_convex_bevel (LLWWWW, L-L vertex W)
	(7, 11),  // 12: db_11_half_plane_nick_left (LLLWWW, first L-L vertex W)
	(7, 19),  // 13: db_12_half_plane_nick_right (LLLWWW, second L-L vertex W)
	(3, 9),   // 14: db_13_concave_bay_nick (LLLLWW, middle L-L vertex W)
	(58, 24), // 15: db_14_dogleg_left (LWLWWW)
	(44, 4),  // 16: db_15_dogleg_right (LLWWLW)
	(8, 0),   // 17: db_16_angled_cove_left (LLLWLL)
	(4, 0),   // 18: db_17_angled_cove_right (LLWLLL)
	(52, 16), // 19: db_18_bifurcation_left (LLWLWW)
	(24, 8),  // 20: db_19_bifurcation_right (LLLWWL)
	(36, 0),  // 21: db_20_double_bends (LLWLLW)
	(42, 0),  // 22: db_21_birdsfoot_delta (LWLWLW)
	(5, 0),   // 22: db_22_bend120 (LLLWLW)
	(7, 27),  // 23: db_23_half_plane_nick_both (LLLWWW, both L-L vertices W)
	(7, 7),   // 24: db_24_half_plane_bevel_left (LLLWWW, left L-W vertex W)
	(7, 35),  // 25: db_25_half_plane_bevel_right (LLLWWW, right L-W vertex W)
	(7, 39),  // 26: db_26_half_plane_bevel_both (LLLWWW, both L-W vertices W)
	(3, 3),   // 27: db_27_concave_bay_bevel_left (LLLLWW, left L-W vertex W)
	(3, 33),  // 28: db_28_concave_bay_bevel_right (LLLLWW, right L-W vertex W)
	(3, 35),  // 29: db_29_concave_bay_bevel_both (LLLLWW, both L-W vertices W)
	(15, 15), // 30: db_30_convex_coast_bevel_left (LLWWWW, left L-W vertex W)
	(15, 39), // 31: db_31_convex_coast_bevel_right (LLWWWW, right L-W vertex W)
	(15, 47), // 32: db_32_convex_coast_bevel_both (LLWWWW, both L-W vertices W)
	(1, 1),   // 33: db_33_water_pocket_bevel_left (LLLLLW, left L-W vertex W)
	(1, 32),  // 34: db_34_water_pocket_bevel_right (LLLLLW, right L-W vertex W)
	(1, 33),  // 34: db_35_water_pocket_bevel_both (LLLLLW, both L-W vertices W)
	(5, 1),   // 35: db_36_bend120_bevel_v01
	(5, 2),   // 36: db_37_bend120_bevel_v02
	(5, 3),   // 37: db_38_bend120_bevel_v03
	(5, 4),   // 38: db_39_bend120_bevel_v04
	(5, 7),   // 39: db_40_bend120_bevel_v07
	(5, 33),  // 40: db_41_bend120_bevel_v33
	(5, 35),  // 41: db_42_bend120_bevel_v35
	(36, 48), // 42: db_43_double_bends_bevel_v48
	(44, 12), // 43: db_44_dogleg_right_bevel_v12
	(44, 28), // 44: db_45_dogleg_right_bevel_v28
	(44, 52), // 45: db_46_dogleg_right_bevel_v52
	(44, 6),  // 46: db_47_dogleg_right_bevel_v06
	(44, 14), // 47: db_48_dogleg_right_bevel_v14
	(44, 30), // 48: db_49_dogleg_right_bevel_v30
	(52, 24), // 49: db_50_bifurcation_left_bevel_v24
	(52, 28), // 50: db_51_bifurcation_left_bevel_v28
	(52, 48), // 51: db_52_bifurcation_left_bevel_v48
	(52, 56), // 52: db_53_bifurcation_left_bevel_v56
	(52, 18), // 53: db_54_bifurcation_left_bevel_v18
	(58, 56), // 54: db_55_dogleg_left_bevel_v56
	(58, 57), // 55: db_56_dogleg_left_bevel_v57
	(58, 28), // 56: db_57_dogleg_left_bevel_v28
	(54, 22), // 57: db_58_straight_channel_bevel_v22
	(54, 26), // 58: db_59_straight_channel_bevel_v26
	(54, 58), // 59: db_60_straight_channel_bevel_v58
	(54, 31), // 60: db_61_straight_channel_bevel_v31
	(55, 55), // 61: db_62_land_tongue_bevel_v55
	(55, 59), // 62: db_63_land_tongue_bevel_v59
	(55, 63), // 63: db_64_land_tongue_bevel_v63
	(54, 63), // 64: db_65_straight_channel_bevel_all
	(58, 63), // 65: db_66_dogleg_left_bevel_all
	(44, 62), // 66: db_67_dogleg_right_bevel_all
	(52, 62), // 67: db_68_bifurcation_left_bevel_all
	(36, 54), // 68: db_69_double_bends_bevel_all
	(42, 63), // 69: db_70_birdsfoot_delta_bevel_all
	(5, 39),  // 70: db_71_bend120_bevel_all
];

#[derive(Clone)]
pub struct HexCell {
	pub q: i32,
	pub r: i32,
	pub world_pos: [f32; 3],
	pub variant_index: usize,
	pub yaw_index: usize,
	pub caster_height: f32,
	pub decal_slice: u32,
}

/// Rotate a 6-bit mask left (clockwise in screen-space yaw) by `steps` (mod 6).
#[inline]
pub fn rot6_left(mask: u8, steps: usize) -> u8 {
	let s = (steps % 6) as u32;
	let m = mask & 0b11_1111;
	((m << s) | (m >> ((6 - s) % 6))) & 0b11_1111
}

/// Rotate axial coordinates `(q, r)` clockwise on screen by `steps * 60°`.
#[cfg(test)]
#[inline]
pub fn rotate_axial_cw(q: i32, r: i32, steps: usize) -> (i32, i32) {
	let mut vq = q;
	let mut vr = r;
	for _ in 0..(steps % 6) {
		(vq, vr) = (vq + vr, -vq);
	}
	(vq, vr)
}

/// Compute the `W-W` vertex mask (a vertex `v` is `W` if both adjacent edges `v` and `(v+1)%6` are `W`).
#[inline]
pub fn ww_vertex_mask(edge_mask: u8) -> u8 {
	let mut vm = 0u8;
	for v in 0..6 {
		let e0 = (edge_mask >> v) & 1 != 0;
		let e1 = (edge_mask >> ((v + 1) % 6)) & 1 != 0;
		if e0 && e1 {
			vm |= 1 << v;
		}
	}
	vm
}

/// Compute the vertex mask where any vertex touching at least one `W` edge (`W-W` or `L-W`) is `W`.
#[inline]
pub fn adjacent_water_vertex_mask(edge_mask: u8) -> u8 {
	let mut vm = 0u8;
	for v in 0..6 {
		let e0 = (edge_mask >> v) & 1 != 0;
		let e1 = (edge_mask >> ((v + 1) % 6)) & 1 != 0;
		if e0 || e1 {
			vm |= 1 << v;
		}
	}
	vm
}

/// Returns `true` if `(edge_mask, vert_mask)` matches an exact canonical tile in `CANONICAL_DUAL_BLOB_SPECS`.
pub fn has_exact_dual_blob_variant(edge_mask: u8, vert_mask: u8) -> bool {
	let e_target = edge_mask & 0b11_1111;
	let v_target = vert_mask & 0b11_1111;
	for &(e_canon, v_canon) in &CANONICAL_DUAL_BLOB_SPECS {
		for yaw_index in 0..6 {
			if rot6_left(e_canon, yaw_index) == e_target && rot6_left(v_canon, yaw_index) == v_target {
				return true;
			}
		}
	}
	false
}

/// Resolve a `(edge_mask, vert_mask)` pair to `(variant_index, yaw_index)` in the 23-tile Dual-Blob Set.
pub fn resolve_dual_blob_variant(edge_mask: u8, vert_mask: u8, full_land_pick: usize) -> (usize, usize) {
	let e_target = edge_mask & 0b11_1111;
	let v_target = vert_mask & 0b11_1111;

	if e_target == 63 && v_target == 63 {
		return (WATER_VARIANT_INDEX, full_land_pick % 6);
	}
	if e_target == 0 && v_target == 0 {
		return (FULL_LAND_VARIANTS[full_land_pick % FULL_LAND_VARIANTS.len()], full_land_pick % 6);
	}

	for (variant_index, &(e_canon, v_canon)) in CANONICAL_DUAL_BLOB_SPECS.iter().enumerate().skip(2) {
		for yaw_index in 0..6 {
			if rot6_left(e_canon, yaw_index) == e_target && rot6_left(v_canon, yaw_index) == v_target {
				return (variant_index, yaw_index);
			}
		}
	}

	// Fallback 1: drop extra L-L corner nicks while keeping L-W bevels
	let v_bevel = adjacent_water_vertex_mask(e_target);
	for (variant_index, &(e_canon, v_canon)) in CANONICAL_DUAL_BLOB_SPECS.iter().enumerate().skip(2) {
		for yaw_index in 0..6 {
			if rot6_left(e_canon, yaw_index) == e_target && rot6_left(v_canon, yaw_index) == v_bevel {
				return (variant_index, yaw_index);
			}
		}
	}

	// Fallback 2: drop extra L-L corner nicks to flush W-W vertices
	let v_flush = ww_vertex_mask(e_target);
	for (variant_index, &(e_canon, v_canon)) in CANONICAL_DUAL_BLOB_SPECS.iter().enumerate().skip(2) {
		for yaw_index in 0..6 {
			if rot6_left(e_canon, yaw_index) == e_target && rot6_left(v_canon, yaw_index) == v_flush {
				return (variant_index, yaw_index);
			}
		}
	}

	// Fallback for rare 1-hex-wide land bridge (WLLWLL, 2 opposite W edges): use double bends
	for yaw_index in 0..6 {
		if rot6_left(0b00_1001, yaw_index) == e_target {
			return (19, yaw_index);
		}
	}
	(FULL_LAND_VARIANTS[0], 0)
}

/// Canonical `(variant_index, river_edge_mask)` pairs at yaw = 0 for inland river tiles.
pub const CANONICAL_RIVER_SPECS: [(usize, u8); 5] = [
	(71, 9),  // river_01_straight (E, W)
	(72, 5),  // river_02_bend120 (E, SW)
	(73, 3),  // river_03_bend60 (E, SE)
	(74, 42), // river_04_confluence (SE, W, NE)
	(75, 1),  // river_05_headwater (E)
];

/// Canonical `(variant_index, river_edge_mask, water_edge_mask, vert_mask)` at yaw = 0 for river-mouth tiles.
pub const CANONICAL_MOUTH_SPECS: [(usize, u8, u8, u8); 4] = [
	(76, 8, 1, 33),  // river_mouth_01_straight
	(77, 8, 35, 51), // river_mouth_02_half_plane
	(78, 8, 3, 35),  // river_mouth_03_corner_cw
	(79, 8, 33, 49), // river_mouth_04_corner_ccw
];

/// Canonical `(variant_index, river_edge_mask)` pairs at yaw = 0 for estuary
/// approach tiles (wide mudflat channel placed on the last river tiles
/// upstream of a mouth; same canonical river-edge profile contract).
pub const CANONICAL_ESTUARY_SPECS: [(usize, u8); 3] = [
	(80, 9), // estuary_01_straight (E, W)
	(81, 5), // estuary_02_bend120 (E, SW)
	(82, 3), // estuary_03_bend60 (E, SE)
];

/// Resolve an estuary `river_edge_mask` to `(variant_index, yaw_index)`.
pub fn resolve_estuary_variant(river_edge_mask: u8) -> Option<(usize, usize)> {
	let r_target = river_edge_mask & 0b11_1111;
	for &(variant_index, r_canon) in &CANONICAL_ESTUARY_SPECS {
		for yaw_index in 0..6 {
			if rot6_left(r_canon, yaw_index) == r_target {
				return Some((variant_index, yaw_index));
			}
		}
	}
	None
}

/// Canonical `(variant_index, mud_edge_mask)` pairs at yaw = 0 for
/// mud-shoulder tiles (land hexes adjacent to estuary/mouth tiles;
/// mud edges share the codesigned mudflat rim profile).
pub const CANONICAL_SHOULDER_SPECS: [(usize, u8, u8); SHOULDER_VARIANT_COUNT] = [
	(SHOULDER_VARIANT_START, 1, 0),     // mud_shoulder_01_single (bit0, style 0)
	(SHOULDER_VARIANT_START + 1, 3, 0), // mud_shoulder_02_adjacent_pair (bits0,1, style 0)
	(SHOULDER_VARIANT_START + 2, 9, 0), // mud_shoulder_03_opposite_pair (bits0,3, style 0)
	(SHOULDER_VARIANT_START + 3, 7, 0), // mud_shoulder_04_triple (bits0,1,2, style 0)
	(SHOULDER_VARIANT_START + 4, 21, 0), // mud_shoulder_05_alternating_triple (bits0,2,4, style 0)
	(SHOULDER_VARIANT_START + 5, 1, 1), // mud_shoulder_06_single_b (bit0, style 1)
	(SHOULDER_VARIANT_START + 6, 1, 2), // mud_shoulder_07_single_c (bit0, style 2)
	(SHOULDER_VARIANT_START + 7, 3, 1), // mud_shoulder_08_adjacent_pair_b (bits0,1, style 1)
	(SHOULDER_VARIANT_START + 8, 9, 1), // mud_shoulder_09_opposite_pair_b (bits0,3, style 1)
	(SHOULDER_VARIANT_START + 9, 1, 3), // mud_shoulder_10_single_d (bit0, style 3, strong wobble)
];

/// Resolve a `mud_edge_mask` (edges facing estuary/mouth tiles) to
/// `(variant_index, yaw_index)`: exact dihedral match first, otherwise
/// the rotation maximizing covered mud edges (rim profile is canonical
/// for every edge, so a fallback never breaks seams).
pub fn resolve_shoulder_variant(mud_edge_mask: u8, style_roll: u8) -> Option<(usize, usize)> {
	let m_target = mud_edge_mask & 0b11_1111;
	if m_target == 0 {
		return None;
	}
	// Exact dihedral matches grouped by style; pick by roll so repeated
	// reaches mix swale styles instead of one identical tile.
	let want_style = if m_target.count_ones() == 1 {
		if style_roll >= 85 { 3 } else if style_roll >= 65 { 2 } else if style_roll >= 40 { 1 } else { 0 }
	} else if m_target.count_ones() == 2 {
		if style_roll >= 55 { 1 } else { 0 }
	} else {
		0
	};
	for pass in 0..3 {
		for &(variant_index, m_canon, style) in &CANONICAL_SHOULDER_SPECS {
			if pass == 0 && style != want_style {
				continue;
			}
			if pass == 1 && style != 0 {
				continue;
			}
			for yaw_index in 0..6 {
				if rot6_left(m_canon, yaw_index) == m_target {
					return Some((variant_index, yaw_index));
				}
			}
		}
	}
	// Fallback: style-0 rotation maximizing covered mud edges (rim
	// profile is canonical for every edge, so this never breaks seams).
	let mut best: Option<(usize, usize, u32)> = None;
	for &(variant_index, m_canon, style) in &CANONICAL_SHOULDER_SPECS {
		if style != 0 {
			continue;
		}
		for yaw_index in 0..6 {
			let covered = (rot6_left(m_canon, yaw_index) & m_target).count_ones();
			if best.is_none_or(|(_, _, bc)| covered > bc) {
				best = Some((variant_index, yaw_index, covered));
			}
		}
	}
	best.map(|(v, y, _)| (v, y))
}

/// Resolve an inland river `river_edge_mask` (with `water_mask == 0`) to `(variant_index, yaw_index)`.
pub fn resolve_river_variant(river_edge_mask: u8) -> Option<(usize, usize)> {
	let r_target = river_edge_mask & 0b11_1111;
	for &(variant_index, r_canon) in &CANONICAL_RIVER_SPECS {
		for yaw_index in 0..6 {
			if rot6_left(r_canon, yaw_index) == r_target {
				return Some((variant_index, yaw_index));
			}
		}
	}
	None
}

/// Resolve a river-mouth `(river_edge_mask, water_edge_mask)` pair to `(variant_index, yaw_index)`.
pub fn resolve_mouth_variant(river_edge_mask: u8, water_edge_mask: u8) -> Option<(usize, usize)> {
	let r_target = river_edge_mask & 0b11_1111;
	let w_target = water_edge_mask & 0b11_1111;
	for &(variant_index, r_canon, w_canon, _) in &CANONICAL_MOUTH_SPECS {
		for yaw_index in 0..6 {
			if rot6_left(r_canon, yaw_index) == r_target && rot6_left(w_canon, yaw_index) == w_target {
				return Some((variant_index, yaw_index));
			}
		}
	}
	None
}

/// Canonical `(low_edge_mask, low_vert_mask)` pairs at yaw = 0 for `slope_01..slope_12`.
pub const CANONICAL_SLOPE_SPECS: [(u8, u8); SLOPE_VARIANT_COUNT] = [
	(7, 39),  // 107: slope_01_half_plane
	(3, 35),  // 108: slope_02_concave_bay
	(15, 47), // 108: slope_03_convex_ridge
	(1, 33),  // 105: slope_04_low_pocket
	(5, 39),  // 106: slope_05_bend120
	(36, 54), // 107: slope_06_double_bends
	(52, 62), // 108: slope_07_bifurcation_left
	(44, 62), // 108: slope_08_dogleg_right
	(42, 63), // 105: slope_09_birdsfoot
	(54, 63), // 106: slope_10_straight_channel
	(58, 63), // 107: slope_11_dogleg_left
	(55, 63), // 108: slope_12_high_tongue
];

/// Resolve a slope `(low_edge_mask, low_vert_mask)` pair to `(variant_index, yaw_index)`.
pub fn resolve_slope_variant(low_edge_mask: u8, low_vert_mask: u8) -> Option<(usize, usize)> {
	let e_target = low_edge_mask & 0b11_1111;
	let v_target = low_vert_mask & 0b11_1111;
	for (idx, &(e_canon, v_canon)) in CANONICAL_SLOPE_SPECS.iter().enumerate() {
		for yaw_index in 0..6 {
			if rot6_left(e_canon, yaw_index) == e_target && rot6_left(v_canon, yaw_index) == v_target {
				return Some((SLOPE_VARIANT_START + idx, yaw_index));
			}
		}
	}
	None
}

/// Edge connectivity class for a single hex edge (`0..6`: E, SE, SW, W, NW, NE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeKind {
	Land,
	HighLand,
	Water,
	River,
}

/// Per-tile edge connectivity contract at a resolved `(variant_index, yaw_index)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileConnectivity {
	pub edges: [EdgeKind; 6],
}

/// Resolve the 6-edge connectivity specification for any tile variant and yaw step (`0..6`).
pub fn tile_connectivity(variant_index: usize, yaw_index: usize) -> TileConnectivity {
	let mut edges = [EdgeKind::Land; 6];
	if variant_index < CANONICAL_DUAL_BLOB_SPECS.len() {
		let mask = rot6_left(CANONICAL_DUAL_BLOB_SPECS[variant_index].0, yaw_index);
		for (bit, edge) in edges.iter_mut().enumerate() {
			if (mask >> bit) & 1 != 0 {
				*edge = EdgeKind::Water;
			}
		}
	} else if let Some(&(_, r_canon)) = CANONICAL_RIVER_SPECS.iter().find(|&&(v, _)| v == variant_index) {
		let mask = rot6_left(r_canon, yaw_index);
		for (bit, edge) in edges.iter_mut().enumerate() {
			if (mask >> bit) & 1 != 0 {
				*edge = EdgeKind::River;
			}
		}
	} else if let Some(&(_, r_canon)) = CANONICAL_ESTUARY_SPECS.iter().find(|&&(v, _)| v == variant_index) {
		let mask = rot6_left(r_canon, yaw_index);
		for (bit, edge) in edges.iter_mut().enumerate() {
			if (mask >> bit) & 1 != 0 {
				*edge = EdgeKind::River;
			}
		}
	} else if let Some(&(_, r_canon, w_canon, _)) = CANONICAL_MOUTH_SPECS.iter().find(|&&(v, _, _, _)| v == variant_index) {
		let r_mask = rot6_left(r_canon, yaw_index);
		let w_mask = rot6_left(w_canon, yaw_index);
		for (bit, edge) in edges.iter_mut().enumerate() {
			if (w_mask >> bit) & 1 != 0 {
				*edge = EdgeKind::Water;
			} else if (r_mask >> bit) & 1 != 0 {
				*edge = EdgeKind::River;
			}
		}
	} else if (SLOPE_VARIANT_START..SLOPE_VARIANT_START + SLOPE_VARIANT_COUNT).contains(&variant_index) {
		let mask = rot6_left(CANONICAL_SLOPE_SPECS[variant_index - SLOPE_VARIANT_START].0, yaw_index);
		for (bit, edge) in edges.iter_mut().enumerate() {
			if (mask >> bit) & 1 == 0 {
				*edge = EdgeKind::HighLand;
			}
		}
	}
	TileConnectivity { edges }
}

/// Resolve the 6-vertex water mask for any tile variant and yaw step (`0..6`).
pub fn tile_vert_mask(variant_index: usize, yaw_index: usize) -> u8 {
	if variant_index < CANONICAL_DUAL_BLOB_SPECS.len() {
		rot6_left(CANONICAL_DUAL_BLOB_SPECS[variant_index].1, yaw_index)
	} else if let Some(&(_, _, _, v_canon)) = CANONICAL_MOUTH_SPECS.iter().find(|&&(v, _, _, _)| v == variant_index) {
		rot6_left(v_canon, yaw_index)
	} else {
		0
	}
}

/// Validate that all adjacent hexes in `cells` satisfy edge-to-edge connectivity contracts.
pub fn validate_connectivity(cells: &[HexCell]) -> Result<(), String> {
	let mut by_coord = HashMap::with_capacity(cells.len());
	for cell in cells {
		if cell.variant_index >= TILE_VARIANT_DIRS.len() {
			return Err(format!("cell ({}, {}) has out-of-range variant_index {}", cell.q, cell.r, cell.variant_index));
		}
		if cell.yaw_index >= 6 {
			return Err(format!("cell ({}, {}) has out-of-range yaw_index {}", cell.q, cell.r, cell.yaw_index));
		}
		if cell.variant_index >= FEATURE_VARIANT_START {
			continue;
		}
		if by_coord.insert((cell.q, cell.r), cell).is_some() {
			return Err(format!("duplicate hex coordinate ({}, {})", cell.q, cell.r));
		}
	}

	for cell in cells {
		if cell.variant_index >= FEATURE_VARIANT_START {
			continue;
		}
		let is_slope_cell = |c: &HexCell| (SLOPE_VARIANT_START..SLOPE_VARIANT_START + SLOPE_VARIANT_COUNT).contains(&c.variant_index) || c.world_pos[1] > 0.01;
		let base_level = |c: &HexCell| (c.world_pos[1] / SLOPE_STEP_H_WORLD).round() as i32;
		let edge_level = |c: &HexCell, dir: usize| -> i32 {
			let base = base_level(c);
			if (SLOPE_VARIANT_START..SLOPE_VARIANT_START + SLOPE_VARIANT_COUNT).contains(&c.variant_index) {
				let low_e = rot6_left(CANONICAL_SLOPE_SPECS[c.variant_index - SLOPE_VARIANT_START].0, c.yaw_index);
				if (low_e >> dir) & 1 == 0 { base + 1 } else { base }
			} else {
				base
			}
		};
		let vert_level = |c: &HexCell, v: usize| -> i32 {
			let base = base_level(c);
			if (SLOPE_VARIANT_START..SLOPE_VARIANT_START + SLOPE_VARIANT_COUNT).contains(&c.variant_index) {
				let low_v = rot6_left(CANONICAL_SLOPE_SPECS[c.variant_index - SLOPE_VARIANT_START].1, c.yaw_index);
				if (low_v >> v) & 1 == 0 { base + 1 } else { base }
			} else {
				base
			}
		};
		let a = tile_connectivity(cell.variant_index, cell.yaw_index);
		let va_mask = tile_vert_mask(cell.variant_index, cell.yaw_index);
		for (dir, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
			let ncoord = (cell.q + dq, cell.r + dr);
			let Some(&neighbor) = by_coord.get(&ncoord) else {
				continue;
			};
			let opp = (dir + 3) % 6;
			let b = tile_connectivity(neighbor.variant_index, neighbor.yaw_index);
			let vb_mask = tile_vert_mask(neighbor.variant_index, neighbor.yaw_index);
			let ea = a.edges[dir];
			let eb = b.edges[opp];
			let is_land_like = |e: EdgeKind| matches!(e, EdgeKind::Land | EdgeKind::HighLand);

			if is_land_like(ea) && is_land_like(eb) {
				let la = edge_level(cell, dir);
				let lb = edge_level(neighbor, opp);
				if la != lb {
					return Err(format!(
						"elevation edge mismatch at ({}, {}) [{} yaw {}] dir {} (level {}) vs ({}, {}) [{} yaw {}] dir {} (level {})",
						cell.q, cell.r, TILE_VARIANT_DIRS[cell.variant_index], cell.yaw_index, dir, la, neighbor.q, neighbor.r, TILE_VARIANT_DIRS[neighbor.variant_index], neighbor.yaw_index, opp, lb,
					));
				}
			} else if ea != eb {
				return Err(format!(
					"edge mismatch at ({}, {}) [{} yaw {}] dir {} ({:?}) vs ({}, {}) [{} yaw {}] dir {} ({:?})",
					cell.q, cell.r, TILE_VARIANT_DIRS[cell.variant_index], cell.yaw_index, dir, ea, neighbor.q, neighbor.r, TILE_VARIANT_DIRS[neighbor.variant_index], neighbor.yaw_index, opp, eb,
				));
			}

			if is_slope_cell(cell) || is_slope_cell(neighbor) {
				let la = vert_level(cell, dir);
				let hb_v = (opp + 5) % 6;
				let lb = vert_level(neighbor, hb_v);
				if la != lb {
					return Err(format!(
						"elevation vertex mismatch at ({}, {}) [{} yaw {}] v{} (level {}) vs ({}, {}) [{} yaw {}] v{} (level {})",
						cell.q, cell.r, TILE_VARIANT_DIRS[cell.variant_index], cell.yaw_index, dir, la, neighbor.q, neighbor.r, TILE_VARIANT_DIRS[neighbor.variant_index], neighbor.yaw_index, hb_v, lb,
					));
				}
			} else if cell.variant_index != WATER_VARIANT_INDEX && neighbor.variant_index != WATER_VARIANT_INDEX {
				let va = (va_mask >> dir) & 1 != 0;
				let vb_v = (opp + 5) % 6;
				let vb = (vb_mask >> vb_v) & 1 != 0;
				if va != vb {
					return Err(format!(
						"vertex mismatch at ({}, {}) [{} yaw {}] v{} ({}) vs ({}, {}) [{} yaw {}] v{} ({})",
						cell.q, cell.r, TILE_VARIANT_DIRS[cell.variant_index], cell.yaw_index, dir, va, neighbor.q, neighbor.r, TILE_VARIANT_DIRS[neighbor.variant_index], neighbor.yaw_index, vb_v, vb,
					));
				}
			}
		}
	}

	Ok(())
}

/// Assert that all adjacent hexes in `cells` satisfy edge-to-edge connectivity contracts.
#[cfg(test)]
pub fn assert_valid_connectivity(cells: &[HexCell]) {
	if let Err(err) = validate_connectivity(cells) {
		panic!("invalid hex tile connectivity: {err}");
	}
}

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
			cells.push(HexCell { q, r, world_pos: [x, 0., z], variant_index: WATER_VARIANT_INDEX, yaw_index, caster_height: 1., decal_slice: 0 });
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
			let variant_index = FULL_LAND_VARIANTS[pick % FULL_LAND_VARIANTS.len()];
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
			cells.push(HexCell { q, r, world_pos: [x, 0., z], variant_index: DEBUG_VARIANT_INDEX, yaw_index, caster_height: 1., decal_slice: 0 });
		}
	}
	cells.sort_by_key(|c| (-c.r, c.q));
	cells
}

pub struct UsedTileSummary {
	pub variant_index: usize,
	pub name: &'static str,
	pub count: usize,
	pub yaw_counts: [usize; 6],
}

/// Summarize which tile variants (and yaw rotations) are used by a resolved hex grid.
pub fn summarize_used_tiles(cells: &[HexCell]) -> Vec<UsedTileSummary> {
	let mut counts = vec![0usize; TILE_VARIANT_DIRS.len()];
	let mut yaw_counts = vec![[0usize; 6]; TILE_VARIANT_DIRS.len()];

	for cell in cells {
		counts[cell.variant_index] += 1;
		yaw_counts[cell.variant_index][cell.yaw_index % 6] += 1;
	}

	TILE_VARIANT_DIRS
		.iter()
		.enumerate()
		.filter_map(|(variant_index, &name)| {
			let count = counts[variant_index];
			(count > 0).then(|| UsedTileSummary { variant_index, name, count, yaw_counts: yaw_counts[variant_index] })
		})
		.collect()
}

/// Print a summary of all tile variants used after resolving a hex grid.
pub fn print_used_tiles(cells: &[HexCell]) {
	let summary = summarize_used_tiles(cells);
	println!("Used tiles: {} variants (out of {}), {} total hexes", summary.len(), TILE_VARIANT_DIRS.len(), cells.len());
	for entry in &summary {
		let yaws: Vec<String> = entry.yaw_counts.iter().enumerate().filter(|&(_, &c)| c > 0).map(|(y, &c)| format!("{}°x{}", y * 60, c)).collect();
		println!("  [{:2}] {:<24} {:>3} ({})", entry.variant_index, entry.name, entry.count, yaws.join(", "));
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn all_dual_blob_specs_resolve_and_roundtrip() {
		for &(e_canon, v_canon) in CANONICAL_DUAL_BLOB_SPECS.iter().skip(2) {
			for yaw in 0..6 {
				let e_rot = rot6_left(e_canon, yaw);
				let v_rot = rot6_left(v_canon, yaw);
				let (resolved_v, resolved_y) = resolve_dual_blob_variant(e_rot, v_rot, 0);
				assert_eq!(rot6_left(CANONICAL_DUAL_BLOB_SPECS[resolved_v].0, resolved_y), e_rot);
				assert_eq!(rot6_left(CANONICAL_DUAL_BLOB_SPECS[resolved_v].1, resolved_y), v_rot);
			}
		}
	}

	#[test]
	fn dual_blob_world_tiles_present_and_valid() {
		let cells = build_river_grid(20);
		assert!(cells.iter().all(|c| c.variant_index < TILE_VARIANT_DIRS.len() && c.yaw_index < 6));
		assert!(cells.iter().any(|c| c.variant_index == WATER_VARIANT_INDEX));
		assert!(cells.iter().any(|c| FULL_LAND_VARIANTS.contains(&c.variant_index)));
		assert!(cells.iter().any(|c| c.variant_index >= 2 && c.variant_index < DEBUG_VARIANT_INDEX));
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
		let snapshot: std::collections::HashMap<(i32, i32), (usize, usize)> = world.cells().iter().filter(|c| c.variant_index < FEATURE_VARIANT_START).map(|c| ((c.q, c.r), (c.variant_index, c.yaw_index))).collect();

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
			assert!(c.variant_index < TILE_VARIANT_DIRS.len());
			assert!(c.yaw_index < 6);
			if c.variant_index >= FEATURE_VARIANT_START {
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
			make_cell(0, 0, FULL_LAND_VARIANTS[0], 0), // db_02_full_land
			make_cell(1, 0, WATER_VARIANT_INDEX, 0),   // db_01_full_water at E
		];
		assert!(validate_connectivity(&land_next_to_water).is_err());

		// Half-plane coast with water edge facing full land
		let coast_mismatch = vec![
			make_cell(0, 0, 4, 0),                     // db_03_half_plane (water E/SE/SW)
			make_cell(1, 0, FULL_LAND_VARIANTS[0], 0), // db_02_full_land at E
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
}
