use super::hex::{adjacent_water_vertex_mask, rot6_left, ww_vertex_mask};
use crate::catalogue::registry;

/// Returns `true` if `(edge_mask, vert_mask)` matches an exact canonical tile in `CANONICAL_DUAL_BLOB_SPECS`.
pub fn has_exact_dual_blob_variant(edge_mask: u8, vert_mask: u8) -> bool {
	let e_target = edge_mask & 0b11_1111;
	let v_target = vert_mask & 0b11_1111;
	for &(_, e_canon, v_canon) in crate::catalogue::DUAL_BLOB_VARIANTS {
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
		return (registry().water_id(), full_land_pick % 6);
	}
	if e_target == 0 && v_target == 0 {
		return (registry().full_land_ids()[full_land_pick % registry().full_land_ids().len()], full_land_pick % 6);
	}

	for (variant_index, &(_, e_canon, v_canon)) in crate::catalogue::DUAL_BLOB_VARIANTS.iter().enumerate().skip(2) {
		for yaw_index in 0..6 {
			if rot6_left(e_canon, yaw_index) == e_target && rot6_left(v_canon, yaw_index) == v_target {
				return (registry().dualblob_id(variant_index), yaw_index);
			}
		}
	}

	// Fallback 1: drop extra L-L corner nicks while keeping L-W bevels
	let v_bevel = adjacent_water_vertex_mask(e_target);
	for (variant_index, &(_, e_canon, v_canon)) in crate::catalogue::DUAL_BLOB_VARIANTS.iter().enumerate().skip(2) {
		for yaw_index in 0..6 {
			if rot6_left(e_canon, yaw_index) == e_target && rot6_left(v_canon, yaw_index) == v_bevel {
				return (registry().dualblob_id(variant_index), yaw_index);
			}
		}
	}

	// Fallback 2: drop extra L-L corner nicks to flush W-W vertices
	let v_flush = ww_vertex_mask(e_target);
	for (variant_index, &(_, e_canon, v_canon)) in crate::catalogue::DUAL_BLOB_VARIANTS.iter().enumerate().skip(2) {
		for yaw_index in 0..6 {
			if rot6_left(e_canon, yaw_index) == e_target && rot6_left(v_canon, yaw_index) == v_flush {
				return (registry().dualblob_id(variant_index), yaw_index);
			}
		}
	}

	// Fallback for rare 1-hex-wide land bridge (WLLWLL, 2 opposite W edges): use double bends
	for yaw_index in 0..6 {
		if rot6_left(0b00_1001, yaw_index) == e_target {
			return (19, yaw_index);
		}
	}
	(registry().full_land_ids()[0], 0)
}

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
	for (pos, &(_, canon, _)) in crate::catalogue::BAB_VARIANTS.iter().enumerate() {
		for yaw_index in 0..6 {
			if bab_rotate_states(canon, yaw_index) == states {
				matches.push((registry().bab_id(pos), yaw_index));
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

/// Nearest bab archetype by weighted Hamming distance (water/channel mismatches dominate). Edges in `must_match` (toward neighbours that will not resolve as bab, and channel edges) carry a prohibitive flip cost: flipping one cracks the seam against that neighbour. Edges in `must_be_land` (toward neighbours predicted not to resolve as bab) are a hard filter when any candidate satisfies them: the placed tile must keep L there, since a K/M edge toward non-bab terrain fails connectivity validation.
pub fn resolve_bab_fallback(states: [u8; 6], must_match: u8, must_be_land: u8) -> (usize, usize) {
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
	let search = |respect_land: bool| -> Option<(usize, usize, u32)> {
		let mut best: Option<(usize, usize, u32)> = None;
		for tier in 0..3 {
			for (pos, &(_, canon, _)) in crate::catalogue::BAB_VARIANTS.iter().enumerate() {
				for yaw_index in 0..6 {
					let r = bab_rotate_states(canon, yaw_index);
					if respect_land && (0..6).any(|e| (must_be_land >> e) & 1 != 0 && r[e] != 0) {
						continue;
					}
					let ok = (tier == 0 && s_mask(&r) == target_s && c_mask(&r) == target_c)
						|| (tier == 1 && c_mask(&r) == target_c)
						|| tier >= 2;
					if !ok {
						continue;
					}
					let cost: u32 = (0..6).map(|e| bab_state_cost(states[e], r[e]) + if (must_match >> e) & 1 != 0 && r[e] != states[e] { 10_000 } else { 0 }).sum();
					if best.is_none_or(|(_, _, bc)| cost < bc) {
						best = Some((registry().bab_id(pos), yaw_index, cost));
					}
				}
			}
			if best.is_some() {
				break;
			}
		}
		best
	};
	// Prefer candidates keeping L toward non-bab neighbours; fall back to
	// the unconstrained optimum only when none exist.
	let (v, y, _) = search(true).or_else(|| search(false)).expect("bab table non-empty");
	(v, y)
}

/// Tier-0 fallback: archetype matching sea+channel masks exactly (min weighted cost, must-match edges priced out, must-be-land edges hard-filtered).
pub fn resolve_bab_tier0(states: [u8; 6], must_match: u8, must_be_land: u8) -> Option<(usize, usize)> {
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
	for (pos, &(_, canon, _)) in crate::catalogue::BAB_VARIANTS.iter().enumerate() {
		for yaw_index in 0..6 {
			let r = bab_rotate_states(canon, yaw_index);
			if (0..6).any(|e| (must_be_land >> e) & 1 != 0 && r[e] != 0) {
				continue;
			}
			if s_mask(&r) == target_s && c_mask(&r) == target_c {
				let cost: u32 = (0..6).map(|e| bab_state_cost(states[e], r[e]) + if (must_match >> e) & 1 != 0 && r[e] != states[e] { 10_000 } else { 0 }).sum();
				if best.is_none_or(|(_, _, bc)| cost < bc) {
					best = Some((registry().bab_id(pos), yaw_index, cost));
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
	for &(_, canon, _) in crate::catalogue::BAB_VARIANTS {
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
	for &(_, canon, _) in crate::catalogue::BAB_VARIANTS {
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

/// Resolve a slope `(low_edge_mask, low_vert_mask)` pair to `(variant_index, yaw_index)`.
pub fn resolve_slope_variant(low_edge_mask: u8, low_vert_mask: u8) -> Option<(usize, usize)> {
	let e_target = low_edge_mask & 0b11_1111;
	let v_target = low_vert_mask & 0b11_1111;
	for (idx, &(_, e_canon, v_canon)) in crate::catalogue::SLOPE_VARIANTS.iter().enumerate() {
		for yaw_index in 0..6 {
			if rot6_left(e_canon, yaw_index) == e_target && rot6_left(v_canon, yaw_index) == v_target {
				return Some((registry().slope_id(idx), yaw_index));
			}
		}
	}
	None
}
