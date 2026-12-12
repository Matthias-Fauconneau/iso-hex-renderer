#![feature(more_float_constants)]

pub mod catalogue;
mod decal;
mod procedural;

use std::collections::HashMap;

pub use decal::{generate_mangrove_mud_decal_rgba, generate_seagrass_decal_rgba, generate_swale_decal_rgba, generate_turf_algae_decal_rgba};
pub use procedural::{DEFAULT_WORLD_PARAMS_PATH, ProceduralParams, ProceduralWorld, WorldLayout, WorldMapCell, hash_2d, hex_to_world, world_to_nearest_hex};

use crate::catalogue::{BAB_VARIANT_COUNT, BAB_VARIANT_START, DEBUG_VARIANT_INDEX, FEATURE_VARIANT_START, FULL_LAND_VARIANTS, GLB_TO_WORLD_SCALE, SLOPE_VARIANT_COUNT, SLOPE_VARIANT_START, TILE_VARIANT_DIRS, WATER_VARIANT_INDEX};

pub const DEFAULT_WORLD_RADIUS: i32 = 7;
/// Vertical step height in GLB units (`STEP_H = 1.25` in `assets/slope/common.ulam`).
pub const SLOPE_STEP_H_GLB: f32 = 1.25;
/// Vertical step height in world space (`SLOPE_STEP_H_GLB * sqrt(3) / 12`).
pub const SLOPE_STEP_H_WORLD: f32 = SLOPE_STEP_H_GLB * GLB_TO_WORLD_SCALE;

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

/// Canonical `(variant_index, engine-order edge states)` for Bab-el-Mandeb
/// tiles at yaw = 0 (states: 0=L, 1=K, 2=M, 3=N, 4=W, 5=S in engine e0..e5 order).
pub const CANONICAL_BAB_SPECS: [(usize, [u8; 6], f32); BAB_VARIANT_COUNT] = [
	(71, [4, 2, 0, 3, 2, 2], 0.0), // bab_01 spec MWMLNM
	(72, [2, 2, 4, 3, 2, 0], 0.0), // bab_02 spec LMMWNM
	(73, [4, 2, 2, 3, 2, 2], 0.0), // bab_03 spec MWMMNM
	(74, [4, 2, 2, 3, 1, 1], 0.0), // bab_25 spec KWMMNK
	(75, [1, 3, 2, 2, 4, 1], 0.0), // bab_25m spec KKNMMW
	(76, [4, 4, 2, 3, 2, 2], 0.0), // bab_31 spec MWWMNM
	(77, [2, 2, 2, 2, 2, 2], 0.0), // bab_04 spec MMMMMM
	(78, [4, 2, 1, 3, 2, 2], 0.0), // bab_05 spec MWMKNM
	(79, [4, 4, 0, 3, 2, 2], 0.0), // bab_06 spec MWWLNM
	(80, [2, 2, 4, 3, 2, 1], 0.0), // bab_23 spec KMMWNM
	(81, [1, 1, 2, 2, 2, 1], 0.0), // bab_07 spec KKKMMM
	(82, [2, 2, 2, 1, 1, 1], 0.0), // bab_07m spec KMMMKK
	(83, [1, 1, 1, 2, 0, 2], 0.0), // bab_08 spec MKKKML
	(84, [0, 0, 2, 2, 2, 0], 0.0), // bab_09 spec LLLMMM
	(85, [0, 2, 2, 2, 2, 0], 0.0), // bab_10 spec LLMMMM
	(86, [2, 2, 2, 2, 0, 0], 0.0), // bab_10m spec LMMMML
	(87, [2, 2, 1, 2, 2, 1], 0.0), // bab_19 spec KMMKMM
	(88, [2, 2, 1, 2, 2, 1], 0.0), // bab_19m spec KMMKMM
	(89, [2, 0, 2, 2, 0, 0], 0.0), // bab_27 spec LMLMML
	(90, [2, 1, 1, 0, 0, 2], 0.0), // bab_30 spec MMKKLL
	(91, [0, 2, 2, 1, 0, 1], 0.0), // bab_32 spec KLMMKL
	(92, [4, 2, 0, 4, 2, 2], 0.0), // bab_11 spec MWMLWM
	(93, [2, 4, 0, 2, 4, 2], 0.0), // bab_11m spec MMWLMW
	(94, [2, 2, 4, 4, 2, 0], 0.0), // bab_12 spec LMMWWM
	(95, [2, 4, 4, 2, 2, 0], 0.0), // bab_12m spec LMWWMM
	(96, [2, 4, 4, 0, 2, 2], 0.0), // bab_13 spec MMWWLM
	(97, [4, 2, 2, 3, 2, 2], 0.0), // bab_14 spec MWMMNM
	(98, [4, 2, 4, 2, 4, 4], 0.0), // bab_15 spec WWMWMW
	(99, [4, 4, 4, 2, 4, 4], 0.0), // bab_20 spec WWWWMW
	(100, [4, 2, 4, 4, 4, 4], 0.0), // bab_20m spec WWMWWW
	(101, [0, 2, 5, 4, 2, 0], 0.0), // bab_22 spec LLMSWM
	(102, [2, 4, 5, 2, 0, 0], 0.0), // bab_22m spec LMWSML
	(103, [2, 4, 4, 2, 4, 4], 0.0), // bab_26 spec WMWWMW
	(104, [4, 2, 4, 4, 2, 4], 0.0), // bab_26m spec WWMWWM
	(105, [4, 5, 5, 2, 1, 2], 0.0), // bab_16 spec MWSSMK
	(106, [1, 2, 5, 5, 4, 2], 0.0), // bab_16m spec MKMSSW
	(107, [2, 5, 5, 2, 0, 2], 0.0), // bab_17 spec MMSSML
	(108, [2, 5, 5, 2, 2, 1], 0.0), // bab_18 spec KMSSMM
	(109, [2, 2, 5, 5, 2, 1], 0.0), // bab_18m spec KMMSSM
	(110, [5, 5, 0, 0, 2, 2], 0.0), // bab_21 spec MSSLLM
	(111, [2, 0, 0, 5, 5, 2], 0.0), // bab_21m spec MMLLSS
	(112, [4, 5, 5, 4, 2, 2], 0.0), // bab_24 spec MWSSWM
	(113, [2, 4, 5, 5, 4, 2], 0.0), // bab_24m spec MMWSSW
	(114, [5, 5, 2, 2, 0, 0], 0.0), // bab_28 spec LSSMML
	(115, [5, 5, 4, 2, 2, 1], 0.0), // bab_33 spec KSSWMM
	(116, [2, 2, 4, 5, 5, 1], 0.0), // bab_33m spec KMMWSS
	(117, [5, 2, 0, 5, 2, 0], 0.0), // bab_34 spec LSMLSM
	(118, [2, 5, 0, 2, 5, 0], 0.0), // bab_34m spec LMSLMS
	(119, [0, 2, 5, 2, 0, 4], 0.0), // bab_35 spec WLMSML
	(120, [2, 2, 2, 3, 2, 2], 0.0), // bab_36 single N (engine e3)
	(121, [2, 2, 2, 4, 2, 2], 0.0), // bab_37 single W (engine e3)
	(122, [3, 3, 3, 2, 2, 2], 0.0), // bab_38 triple N (engine e0,e1,e2)
	(123, [5, 5, 2, 4, 2, 2], 0.0), // bab_39 bay mouth pair-sea (engine e0,e1=S; e3=W)
	(124, [5, 5, 2, 4, 2, 5], 0.0), // bab_40 bay mouth triple-sea (engine e0,e1,e5=S; e3=W)
	(125, [4, 2, 4, 2, 2, 2], 0.0), // bab_41 120deg estuary bend (engine e0,e2=W)
	(126, [3, 2, 3, 2, 2, 2], 0.0), // bab_42 120deg wadi bend (engine e0,e2=N)
	(127, [2, 2, 5, 2, 2, 2], 0.0), // bab_43 single-sea mudflat coast (engine e2=S)
	(128, [1, 1, 5, 1, 1, 1], 0.0), // bab_44 single-sea sabkha coast (engine e2=S)
	(129, [3, 2, 3, 2, 3, 2], 0.0), // bab_45 alternating triple confluence (engine e0,e2,e4=N)
	(130, [2, 2, 5, 5, 5, 2], 0.0), // bab_46 triple-sea mudflat bay corner (engine e2,e3,e4=S)
	(131, [4, 2, 0, 3, 2, 2], 1.2), // bab_47 straight estuary pair, bowed +
	(132, [4, 2, 0, 3, 2, 2], -1.2), // bab_48 straight estuary pair, bowed -
	(133, [4, 2, 2, 3, 2, 2], 1.2), // bab_49 straight wadi pair, bowed +
	(134, [4, 2, 2, 3, 2, 2], -1.2), // bab_50 straight wadi pair, bowed -
	(135, [3, 2, 2, 3, 2, 2], 0.0), // bab_51 straight wadi pair, mudflat sides
	(136, [3, 2, 2, 3, 2, 2], 1.2), // bab_52 straight wadi pair, mudflat sides, bowed +
	(137, [3, 2, 2, 3, 2, 2], -1.2), // bab_53 straight wadi pair, mudflat sides, bowed -
	(138, [3, 0, 0, 3, 0, 0], 0.0), // bab_54 straight wadi pair, limestone sides
	(139, [3, 0, 0, 3, 0, 0], 1.2), // bab_55 straight wadi pair, limestone sides, bowed +
	(140, [3, 0, 0, 3, 0, 0], -1.2), // bab_56 straight wadi pair, limestone sides, bowed -
	(141, [4, 2, 2, 4, 2, 2], 0.0), // bab_57 straight estuary pair, mudflat sides
	(142, [4, 2, 2, 4, 2, 2], 1.05), // bab_58 straight estuary pair, mudflat sides, bowed +
	(143, [4, 2, 2, 4, 2, 2], -1.05), // bab_59 straight estuary pair, mudflat sides, bowed -
	(144, [4, 2, 3, 2, 2, 2], 0.0), // bab_60 bend120 estuary-wadi pair, mudflat sides
	(145, [4, 3, 2, 2, 2, 2], 0.0), // bab_61 bend60 estuary-wadi pair, mudflat sides
	(146, [3, 4, 2, 2, 2, 2], 0.0), // bab_62 bend60 wadi-estuary pair (mirror chirality), mudflat sides
	(147, [3, 2, 4, 2, 2, 2], 0.0), // bab_63 bend120 wadi-estuary pair (mirror chirality), mudflat sides
	(148, [3, 2, 4, 2, 3, 2], 0.0), // bab_64 alternating triple confluence, one estuary channel, mudflat sides
	(149, [4, 2, 4, 2, 3, 2], 0.0), // bab_65 alternating triple confluence, one wadi channel, mudflat sides
	(150, [5, 5, 5, 2, 2, 5], 0.0), // bab_66 quadruple-sea bay corner, mudflat sides
	(151, [1, 1, 1, 1, 1, 1], 0.0), // bab_67 all-sabkha salt crust
	(152, [0, 1, 1, 5, 5, 5], 0.0), // bab_68 derived-signature coverage
	(153, [0, 0, 0, 3, 1, 1], 0.0), // bab_69 derived-signature coverage
	(154, [0, 5, 5, 5, 1, 1], 0.0), // bab_70 derived-signature coverage
	(155, [0, 0, 0, 0, 1, 1], 0.0), // bab_71 derived-signature coverage
	(156, [0, 0, 0, 3, 1, 3], 0.0), // bab_72 derived-signature coverage
	(157, [0, 3, 1, 3, 1, 3], 0.0), // bab_73 derived-signature coverage
	(158, [0, 1, 1, 4, 1, 1], 0.0), // bab_74 derived-signature coverage
	(159, [0, 0, 0, 1, 1, 5], 0.0), // bab_75 derived-signature coverage
	(160, [0, 0, 0, 0, 0, 3], 0.0), // bab_76 derived-signature coverage
	(161, [0, 4, 1, 4, 1, 3], 0.0), // bab_77 derived-signature coverage
	(162, [0, 3, 1, 1, 1, 3], 0.0), // bab_78 derived-signature coverage
	(163, [0, 0, 0, 0, 1, 3], 0.0), // bab_79 derived-signature coverage
	(164, [0, 5, 1, 1, 1, 1], 0.0), // bab_80 derived-signature coverage
	(165, [0, 3, 1, 4, 1, 3], 0.0), // bab_81 derived-signature coverage
	(166, [0, 0, 5, 1, 1, 1], 0.0), // bab_82 derived-signature coverage
	(167, [0, 0, 0, 1, 1, 3], 0.0), // bab_83 derived-signature coverage
	(168, [0, 0, 0, 0, 3, 1], 0.0), // bab_84 derived-signature coverage
	(169, [0, 0, 0, 5, 1, 1], 0.0), // bab_85 derived-signature coverage
	(170, [0, 0, 0, 3, 0, 3], 0.0), // bab_86 derived-signature coverage
	(171, [0, 1, 1, 1, 0, 5], 0.0), // bab_87 derived-signature coverage
	(172, [0, 1, 1, 1, 1, 5], 0.0), // bab_88 derived-signature coverage
	(173, [0, 0, 1, 1, 1, 5], 0.0), // bab_89 derived-signature coverage
	(174, [0, 0, 0, 0, 0, 1], 0.0), // bab_90 derived-signature coverage
	(175, [0, 1, 1, 3, 1, 1], 0.0), // bab_91 derived-signature coverage
	(176, [0, 1, 0, 1, 1, 4], 0.0), // bab_92 derived-signature coverage
	(177, [0, 3, 0, 3, 1, 1], 0.0), // bab_93 derived-signature coverage
	(178, [0, 3, 0, 3, 1, 3], 0.0), // bab_94 derived-signature coverage
	(179, [0, 1, 1, 4, 1, 3], 0.0), // bab_95 derived-signature coverage
	(180, [0, 0, 1, 3, 1, 1], 0.0), // bab_96 derived-signature coverage
	(181, [0, 3, 0, 3, 0, 3], 0.0), // bab_97 derived-signature coverage
	(182, [0, 0, 1, 0, 0, 1], 0.0), // bab_98 derived-signature coverage
	(183, [0, 0, 1, 1, 3, 1], 0.0), // bab_99 derived-signature coverage
	(184, [0, 0, 0, 1, 0, 1], 0.0), // bab_100 derived-signature coverage
	(185, [0, 0, 1, 3, 1, 3], 0.0), // bab_101 derived-signature coverage
	(186, [0, 0, 0, 1, 1, 4], 0.0), // bab_102 derived-signature coverage
	(187, [0, 1, 1, 3, 1, 3], 0.0), // bab_103 derived-signature coverage
	(188, [0, 1, 1, 3, 0, 3], 0.0), // bab_104 derived-signature coverage
	(189, [0, 0, 1, 3, 0, 3], 0.0), // bab_105 derived-signature coverage
	(190, [0, 3, 1, 4, 1, 1], 0.0), // bab_106 derived-signature coverage
	(191, [0, 0, 1, 1, 1, 3], 0.0), // bab_107 derived-signature coverage
	(192, [0, 0, 5, 1, 1, 5], 0.0), // bab_108 derived-signature coverage
	(193, [0, 0, 3, 1, 3, 1], 0.0), // bab_109 derived-signature coverage
	(194, [0, 0, 0, 4, 2, 4], 0.0), // bab_110 derived-signature coverage
	(195, [0, 0, 2, 4, 2, 4], 0.0), // bab_111 derived-signature coverage
	(196, [0, 4, 2, 4, 2, 2], 0.0), // bab_112 derived-signature coverage
	(197, [0, 0, 4, 2, 4, 2], 0.0), // bab_113 derived-signature coverage
	(198, [0, 4, 2, 2, 2, 4], 0.0), // bab_114 derived-signature coverage
	(199, [0, 2, 2, 4, 2, 4], 0.0), // bab_115 derived-signature coverage
	(200, [0, 0, 1, 1, 1, 1], 0.0), // bab_116 derived-signature coverage
	(201, [1, 1, 2, 2, 2, 2], 0.0), // bab_117 derived-signature coverage
	(202, [0, 0, 0, 1, 1, 1], 0.0), // bab_118 derived-signature coverage
	(203, [1, 1, 1, 1, 2, 2], 0.0), // bab_119 derived-signature coverage
	(204, [1, 2, 2, 2, 2, 2], 0.0), // bab_120 derived-signature coverage
	(205, [1, 1, 2, 2, 2, 5], 0.0), // bab_121 derived-signature coverage
	(206, [2, 2, 4, 2, 2, 5], 0.0), // bab_122 derived-signature coverage
	(207, [0, 5, 5, 1, 1, 1], 0.0), // bab_123 derived-signature coverage
	(208, [1, 1, 1, 5, 5, 5], 0.0), // bab_124 derived-signature coverage
	(209, [0, 1, 1, 1, 1, 1], 0.0), // bab_125 derived-signature coverage
	(210, [1, 3, 1, 4, 1, 4], 0.0), // bab_126 derived-signature coverage
	(211, [1, 5, 5, 2, 2, 2], 0.0), // bab_127 derived-signature coverage
	(212, [1, 5, 2, 2, 2, 2], 0.0), // bab_128 derived-signature coverage
	(213, [0, 1, 1, 1, 5, 5], 0.0), // bab_129 derived-signature coverage
	(214, [0, 0, 5, 5, 1, 1], 0.0), // bab_130 derived-signature coverage
	(215, [1, 1, 1, 1, 5, 5], 0.0), // bab_131 derived-signature coverage
	(216, [1, 5, 5, 5, 2, 2], 0.0), // bab_132 derived-signature coverage
	(217, [1, 2, 2, 2, 5, 5], 0.0), // bab_133 derived-signature coverage
	(218, [2, 2, 2, 2, 5, 5], 0.0), // bab_134 derived-signature coverage
	(219, [1, 1, 1, 5, 2, 2], 0.0), // bab_135 derived-signature coverage
	(220, [1, 1, 2, 2, 5, 5], 0.0), // bab_136 derived-signature coverage
	(221, [1, 2, 2, 2, 2, 5], 0.0), // bab_137 derived-signature coverage
	(222, [0, 0, 1, 1, 5, 5], 0.0), // bab_138 derived-signature coverage
	(223, [1, 1, 5, 5, 2, 2], 0.0), // bab_139 derived-signature coverage
	(224, [1, 1, 5, 2, 2, 5], 0.0), // bab_140 derived-signature coverage
	(225, [0, 1, 1, 2, 2, 2], 0.0), // bab_141 derived-signature coverage
	(226, [1, 1, 5, 2, 2, 2], 0.0), // bab_142 derived-signature coverage
	(227, [1, 1, 5, 5, 5, 5], 0.0), // bab_143 derived-signature coverage
	(228, [0, 1, 3, 1, 0, 3], 0.0), // bab_144 derived-signature coverage
	(229, [0, 0, 3, 1, 1, 3], 0.0), // bab_145 derived-signature coverage
	(230, [1, 2, 2, 5, 5, 5], 0.0), // bab_146 derived-signature coverage
	(231, [1, 1, 3, 1, 1, 3], 0.0), // bab_147 derived-signature coverage
	(232, [0, 0, 1, 2, 2, 2], 0.0), // bab_148 derived-signature coverage
	(233, [1, 1, 3, 1, 1, 4], 0.0), // bab_149 derived-signature coverage
	(234, [0, 2, 2, 2, 1, 1], 0.0), // bab_150 derived-signature coverage
	(235, [0, 0, 0, 2, 2, 1], 0.0), // bab_151 derived-signature coverage
	(236, [0, 2, 2, 2, 2, 1], 0.0), // bab_152 derived-signature coverage
	(237, [1, 1, 1, 2, 2, 5], 0.0), // bab_153 derived-signature coverage
	(238, [1, 3, 1, 3, 1, 4], 0.0), // bab_154 derived-signature coverage
	(239, [1, 1, 1, 2, 5, 5], 0.0), // bab_155 derived-signature coverage
	(240, [1, 1, 2, 2, 1, 2], 0.0), // bab_156 derived-signature coverage
	(241, [1, 1, 2, 1, 2, 2], 0.0), // bab_157 derived-signature coverage
	(242, [0, 1, 2, 2, 2, 2], 0.0), // bab_158 derived-signature coverage
	(243, [1, 2, 2, 2, 1, 5], 0.0), // bab_159 derived-signature coverage
	(244, [0, 1, 0, 1, 1, 1], 0.0), // bab_160 derived-signature coverage
	(245, [0, 0, 2, 2, 2, 1], 0.0), // bab_161 derived-signature coverage
	(246, [0, 1, 0, 2, 1, 1], 0.0), // bab_162 derived-signature coverage
	(247, [0, 1, 1, 1, 2, 2], 0.0), // bab_163 derived-signature coverage
	(248, [1, 2, 2, 5, 2, 2], 0.0), // bab_164 derived-signature coverage
	(249, [0, 0, 0, 0, 3, 3], 0.0), // bab_165 derived-signature coverage
	(250, [0, 0, 3, 1, 0, 3], 0.0), // bab_166 derived-signature coverage
	(251, [2, 2, 2, 2, 4, 4], 0.0), // bab_167 derived-signature coverage
	(252, [1, 1, 3, 4, 1, 3], 0.0), // bab_168 derived-signature coverage
	(253, [1, 4, 2, 4, 2, 3], 0.0), // bab_169 derived-signature coverage
	(254, [2, 2, 4, 2, 5, 5], 0.0), // bab_170 derived-signature coverage
	(255, [1, 3, 3, 1, 4, 4], 0.0), // bab_171 derived-signature coverage
	(256, [0, 3, 3, 3, 1, 1], 0.0), // bab_172 derived-signature coverage
	(257, [0, 2, 1, 1, 3, 3], 0.0), // bab_173 derived-signature coverage
	(258, [0, 2, 0, 3, 0, 3], 0.0), // bab_174 derived-signature coverage
	(259, [0, 3, 0, 3, 2, 4], 0.0), // bab_175 derived-signature coverage
	(260, [0, 1, 0, 3, 0, 3], 0.0), // bab_176 derived-signature coverage
	(261, [0, 3, 0, 3, 3, 3], 0.0), // bab_177 derived-signature coverage
	(262, [1, 4, 2, 4, 3, 3], 0.0), // bab_178 derived-signature coverage
	(263, [2, 2, 4, 2, 4, 5], 0.0), // bab_179 derived-signature coverage
	(264, [2, 2, 2, 5, 5, 4], 0.0), // bab_180 derived-signature coverage
	(265, [2, 2, 4, 4, 5, 5], 0.0), // bab_181 derived-signature coverage
	(266, [2, 2, 5, 5, 5, 4], 0.0), // bab_182 derived-signature coverage
	(267, [0, 3, 2, 4, 3, 3], 0.0), // bab_183 derived-signature coverage
	(268, [0, 1, 1, 4, 2, 3], 0.0), // bab_184 derived-signature coverage
	(269, [0, 1, 3, 1, 1, 3], 1.1), // bab_185 derived-signature coverage (x2 geography)
	(270, [1, 1, 1, 4, 1, 3], -0.95), // bab_186 derived-signature coverage (x2 geography)
	(271, [2, 4, 2, 5, 2, 4], 0.85), // bab_187 derived-signature coverage (x2 geography)
	(272, [2, 5, 5, 4, 4, 2], -0.3), // bab_188 derived-signature coverage (x2 geography)
	(273, [3, 0, 3, 1, 0, 0], 0.85), // bab_189 derived-signature coverage (x2 geography)
	(274, [3, 0, 3, 3, 0, 3], 0.7), // bab_190 derived-signature coverage (x2 geography)
	(275, [3, 3, 3, 0, 0, 0], -0.65), // bab_191 derived-signature coverage (x2 geography)
	(276, [4, 4, 5, 2, 2, 2], -0.3), // bab_192 derived-signature coverage (x2 geography)
	(277, [4, 5, 5, 2, 2, 2], 0.85), // bab_193 derived-signature coverage (x2 geography)
	(278, [0, 0, 3, 3, 0, 3], 0.55), // bab_194 derived-signature coverage (generated streams)
	(279, [0, 3, 0, 3, 3, 0], -0.5), // bab_195 derived-signature coverage (generated streams)
	(280, [0, 3, 3, 3, 3, 0], 0.45), // bab_196 derived-signature coverage (generated streams)
	(281, [0, 4, 1, 1, 3, 0], -0.75), // bab_197 derived-signature coverage (generated streams)
	(282, [2, 5, 4, 2, 4, 2], 0.65), // bab_198 derived-signature coverage (generated streams)
	(283, [4, 1, 2, 0, 3, 1], -0.8), // bab_199 derived-signature coverage (generated streams)
	(284, [0, 0, 0, 2, 3, 3], 0.55), // bab_200 derived-signature coverage (graph v2)
	(285, [0, 0, 1, 0, 3, 3], -0.5), // bab_201 derived-signature coverage (graph v2)
	(286, [0, 1, 1, 3, 3, 0], 0.65), // bab_202 derived-signature coverage (graph v2)
	(287, [0, 3, 3, 0, 1, 0], -0.7), // bab_203 derived-signature coverage (graph v2)
	(288, [0, 3, 4, 2, 1, 1], 0.6), // bab_204 derived-signature coverage (graph v2)
	(289, [1, 2, 4, 3, 0, 1], -0.85), // bab_205 derived-signature coverage (graph v2)
	(290, [2, 4, 5, 2, 4, 2], 0.75), // bab_206 derived-signature coverage (graph v2)
	(291, [3, 0, 0, 3, 2, 0], -0.6), // bab_207 derived-signature coverage (graph v2)
	(292, [3, 0, 0, 3, 2, 2], 0.8), // bab_208 derived-signature coverage (graph v2)
	(293, [3, 0, 5, 5, 2, 2], 0.55), // bab_209 derived-signature coverage (graph v2)
	(294, [3, 1, 0, 0, 0, 3], -0.75), // bab_210 derived-signature coverage (graph v2)
	(295, [3, 1, 4, 1, 0, 0], 0.7), // bab_211 derived-signature coverage (graph v2)
	(296, [3, 2, 1, 1, 3, 0], -0.65), // bab_212 derived-signature coverage (graph v2)
	(297, [4, 2, 5, 2, 2, 2], -0.6), // bab_213 derived-signature coverage (graph v2)
	(298, [4, 5, 5, 5, 4, 2], 0.5), // bab_214 derived-signature coverage (graph v2)
	(299, [0, 3, 2, 3, 0, 0], 0.65), // bab_215 derived-signature coverage (graph v2)
	(300, [2, 5, 5, 4, 2, 4], -0.55), // bab_216 derived-signature coverage (graph v2)
	(301, [3, 2, 2, 2, 3, 0], 0.8), // bab_217 derived-signature coverage (graph v2)
	(302, [3, 3, 1, 1, 0, 0], -0.7), // bab_218 derived-signature coverage (graph v2)
	(303, [3, 5, 5, 2, 3, 0], 0.6), // bab_219 derived-signature coverage (graph v2)
	(304, [2, 1, 3, 0, 1, 1], 0.6), // bab_220 derived-signature coverage (graph v2 r32)
	(305, [5, 5, 5, 3, 0, 0], 0.7), // bab_221 derived-signature coverage (graph v2 r32)
	(306, [0, 0, 0, 3, 5, 3], 0.0), // bab_222 graph v7 coverage
	(307, [0, 0, 3, 0, 1, 3], 0.0), // bab_223 graph v7 coverage
	(308, [0, 0, 3, 1, 3, 3], 0.0), // bab_224 graph v7 coverage
	(309, [0, 0, 3, 4, 3, 3], 0.0), // bab_225 graph v7 coverage
	(310, [0, 3, 0, 3, 0, 5], 0.0), // bab_226 graph v7 coverage
	(311, [0, 3, 0, 3, 5, 5], 0.0), // bab_227 graph v7 coverage
	(312, [0, 3, 0, 5, 5, 3], 0.0), // bab_228 graph v7 coverage
	(313, [0, 3, 1, 1, 3, 1], 0.0), // bab_229 graph v7 coverage
	(314, [0, 3, 2, 1, 3, 1], 0.0), // bab_230 graph v7 coverage
	(315, [0, 3, 3, 1, 1, 3], 0.0), // bab_231 graph v7 coverage
	(316, [0, 3, 3, 1, 2, 3], 0.0), // bab_232 graph v7 coverage
	(317, [2, 2, 4, 2, 5, 4], 0.0), // bab_233 graph v7 coverage
	(318, [2, 2, 4, 5, 5, 5], 0.0), // bab_234 graph v7 coverage
];

/// Rotate canonical bab edge states by `yaw` steps (state at canonical edge e lands at e+yaw).
pub fn bab_rotate_states(canon: [u8; 6], yaw: usize) -> [u8; 6] {
	let mut r = [0u8; 6];
	for e in 0..6 {
		r[(e + yaw) % 6] = canon[e];
	}
	r
}

/// Exact dihedral match of derived edge states against the bab table.
pub fn resolve_bab_variant(states: [u8; 6], roll: u8) -> Option<(usize, usize)> {
	let mut matches: Vec<(usize, usize)> = Vec::new();
	for &(variant_index, canon, _) in &CANONICAL_BAB_SPECS {
		for yaw_index in 0..6 {
			if bab_rotate_states(canon, yaw_index) == states {
				matches.push((variant_index, yaw_index));
			}
		}
	}
	if matches.is_empty() {
		None
	} else {
		Some(matches[roll as usize % matches.len()])
	}
}

fn bab_state_cost(a: u8, b: u8) -> u32 {
	if a == b {
		0
	} else if a >= 3 || b >= 3 {
		100
	} else if a == 2 || b == 2 {
		10
	} else {
		1
	}
}

/// Nearest bab archetype by weighted Hamming distance (water/channel
/// mismatches dominate). Edges in `must_match` (toward neighbours that
/// will not resolve as bab, and channel edges) carry a prohibitive
/// flip cost: flipping one cracks the seam against that neighbour.
pub fn resolve_bab_fallback(states: [u8; 6], must_match: u8) -> (usize, usize) {
	let s_mask = |r: &[u8; 6]| -> u8 {
		let mut m = 0u8;
		for e in 0..6 {
			if r[e] == 5 {
				m |= 1 << e;
			}
		}
		m
	};
	let c_mask = |r: &[u8; 6]| -> u8 {
		let mut m = 0u8;
		for e in 0..6 {
			if r[e] == 3 || r[e] == 4 {
				m |= 1 << e;
			}
		}
		m
	};
	let (target_s, target_c) = (s_mask(&states), c_mask(&states));
	let mut best: Option<(usize, usize, u32)> = None;
	for tier in 0..3 {
		for &(variant_index, canon, _) in &CANONICAL_BAB_SPECS {
			for yaw_index in 0..6 {
				let r = bab_rotate_states(canon, yaw_index);
				let ok = (tier == 0 && s_mask(&r) == target_s && c_mask(&r) == target_c)
					|| (tier == 1 && c_mask(&r) == target_c)
					|| tier >= 2;
				if !ok {
					continue;
				}
				let cost: u32 = (0..6).map(|e| bab_state_cost(states[e], r[e]) + if (must_match >> e) & 1 != 0 && r[e] != states[e] { 10_000 } else { 0 }).sum();
				if best.is_none_or(|(_, _, bc)| cost < bc) {
					best = Some((variant_index, yaw_index, cost));
				}
			}
		}
		if best.is_some() {
			break;
		}
	}
	let (v, y, _) = best.expect("bab table non-empty");
	(v, y)
}

/// Tier-0 fallback: archetype matching sea+channel masks exactly (min weighted cost, must-match edges priced out).
pub fn resolve_bab_tier0(states: [u8; 6], must_match: u8) -> Option<(usize, usize)> {
	let s_mask = |r: &[u8; 6]| -> u8 {
		let mut m = 0u8;
		for e in 0..6 {
			if r[e] == 5 {
				m |= 1 << e;
			}
		}
		m
	};
	let c_mask = |r: &[u8; 6]| -> u8 {
		let mut m = 0u8;
		for e in 0..6 {
			if r[e] == 3 || r[e] == 4 {
				m |= 1 << e;
			}
		}
		m
	};
	let (target_s, target_c) = (s_mask(&states), c_mask(&states));
	let mut best: Option<(usize, usize, u32)> = None;
	for &(variant_index, canon, _) in &CANONICAL_BAB_SPECS {
		for yaw_index in 0..6 {
			let r = bab_rotate_states(canon, yaw_index);
			if s_mask(&r) == target_s && c_mask(&r) == target_c {
				let cost: u32 = (0..6).map(|e| bab_state_cost(states[e], r[e]) + if (must_match >> e) & 1 != 0 && r[e] != states[e] { 10_000 } else { 0 }).sum();
				if best.is_none_or(|(_, _, bc)| cost < bc) {
					best = Some((variant_index, yaw_index, cost));
				}
			}
		}
	}
	best.map(|(v, y, _)| (v, y))
}

/// Stricter mouth test for delta distributary outlets: some archetype
/// (any yaw) has sea mask == `water_mask`, a single W channel exactly at
/// `river_dir`, and no other channel edges — guaranteeing a tier-0
/// fallback resolution that preserves the sea mask (and hence vertex
/// masks) instead of falling through to lower tiers at busy delta fronts.
pub fn bab_delta_mouth_candidate(water_mask: u8, river_dir: usize) -> bool {
	for &(_, canon, _) in &CANONICAL_BAB_SPECS {
		for yaw_index in 0..6 {
			let r = bab_rotate_states(canon, yaw_index);
			if r[river_dir] != 4 {
				continue;
			}
			let mut sm = 0u8;
			let mut cm = 0u8;
			for e in 0..6 {
				if r[e] == 5 {
					sm |= 1 << e;
				} else if r[e] == 3 || r[e] == 4 {
					cm |= 1 << e;
				}
			}
			if sm == water_mask && cm == (1u8 << river_dir) {
				return true;
			}
		}
	}
	false
}

/// Whether some bab archetype (any yaw) has a W channel at `river_dir` and sea mask == `water_mask`
/// (mouth-candidate test for river growth).
pub fn bab_mouth_candidate(water_mask: u8, river_dir: usize) -> bool {
	for &(_, canon, _) in &CANONICAL_BAB_SPECS {
		for yaw_index in 0..6 {
			let r = bab_rotate_states(canon, yaw_index);
			if r[river_dir] == 4 {
				let mut sm = 0u8;
				for e in 0..6 {
					if r[e] == 5 {
						sm |= 1 << e;
					}
				}
				if sm == water_mask {
					return true;
				}
			}
		}
	}
	false
}

/// Canonical `(low_edge_mask, low_vert_mask)` pairs at yaw = 0 for `slope_01..slope_12`.
pub const CANONICAL_SLOPE_SPECS: [(u8, u8); SLOPE_VARIANT_COUNT] = [
	(7, 39),  // 310: slope_01_half_plane
	(3, 35),  // 311: slope_02_concave_bay
	(15, 47), // 312: slope_03_convex_ridge
	(1, 33),  // 313: slope_04_low_pocket
	(5, 39),  // 314: slope_05_bend120
	(36, 54), // 315: slope_06_double_bends
	(52, 62), // 316: slope_07_bifurcation_left
	(44, 62), // 317: slope_08_dogleg_right
	(42, 63), // 318: slope_09_birdsfoot
	(54, 63), // 319: slope_10_straight_channel
	(58, 63), // 320: slope_11_dogleg_left
	(55, 63), // 321: slope_12_high_tongue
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
	} else if (BAB_VARIANT_START..BAB_VARIANT_START + BAB_VARIANT_COUNT).contains(&variant_index) {
		let states = bab_rotate_states(CANONICAL_BAB_SPECS[variant_index - BAB_VARIANT_START].1, yaw_index);
		for (bit, edge) in edges.iter_mut().enumerate() {
			if states[bit] == 5 {
				*edge = EdgeKind::Water;
			} else if states[bit] == 3 || states[bit] == 4 {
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
	} else if (BAB_VARIANT_START..BAB_VARIANT_START + BAB_VARIANT_COUNT).contains(&variant_index) {
		let states = bab_rotate_states(CANONICAL_BAB_SPECS[variant_index - BAB_VARIANT_START].1, yaw_index);
		let mut m = 0u8;
		for v in 0..6 {
			if states[v] == 5 || states[(v + 1) % 6] == 5 {
				m |= 1 << v;
			}
		}
		m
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

			// Bab placed edge states must agree across a shared bab edge
			// (rim heights are canonical per state: L/K/M levels and
			// N/W channel beds differ), and a bab edge facing non-bab
			// terrain must be L, whose rim height matches dualblob and
			// slope low-edge rims. Fallback resolutions that flip an
			// edge state step/crack the seam here.
			let cell_bab = (BAB_VARIANT_START..BAB_VARIANT_START + BAB_VARIANT_COUNT).contains(&cell.variant_index);
			let neighbor_bab = (BAB_VARIANT_START..BAB_VARIANT_START + BAB_VARIANT_COUNT).contains(&neighbor.variant_index);
			if cell_bab && neighbor_bab {
				let sa = bab_rotate_states(CANONICAL_BAB_SPECS[cell.variant_index - BAB_VARIANT_START].1, cell.yaw_index);
				let sb = bab_rotate_states(CANONICAL_BAB_SPECS[neighbor.variant_index - BAB_VARIANT_START].1, neighbor.yaw_index);
				if (sa[dir] == 3 || sa[dir] == 4) && (sb[opp] == 3 || sb[opp] == 4) && sa[dir] != sb[opp] {
					return Err(format!(
						"channel subtype mismatch at ({}, {}) [{} yaw {}] dir {} (state {}) vs ({}, {}) [{} yaw {}] dir {} (state {})",
						cell.q, cell.r, TILE_VARIANT_DIRS[cell.variant_index], cell.yaw_index, dir, sa[dir], neighbor.q, neighbor.r, TILE_VARIANT_DIRS[neighbor.variant_index], neighbor.yaw_index, opp, sb[opp],
					));
				}
			} else if cell_bab != neighbor_bab && cell.variant_index != WATER_VARIANT_INDEX && neighbor.variant_index != WATER_VARIANT_INDEX {
				let (bv, byaw, bdir, nv, nq, nr) = if cell_bab {
					(cell.variant_index, cell.yaw_index, dir, neighbor.variant_index, neighbor.q, neighbor.r)
				} else {
					(neighbor.variant_index, neighbor.yaw_index, opp, cell.variant_index, cell.q, cell.r)
				};
				let sb = bab_rotate_states(CANONICAL_BAB_SPECS[bv - BAB_VARIANT_START].1, byaw);
				if sb[bdir] != 0 {
					return Err(format!(
						"bab edge toward non-bab terrain must be L at ({}, {}) [{} yaw {}] dir {} (state {}) vs ({}, {}) [{}]",
						if cell_bab { cell.q } else { neighbor.q },
						if cell_bab { cell.r } else { neighbor.r },
						TILE_VARIANT_DIRS[bv],
						byaw,
						bdir,
						sb[bdir],
						nq,
						nr,
						TILE_VARIANT_DIRS[nv],
					));
				}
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
/// (flat left/right edges, matching `hex_center_f64`).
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
