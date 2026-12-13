#![feature(more_float_constants)]

pub mod catalogue;
mod decal;
mod params;
mod procedural;

use std::collections::HashMap;

pub use decal::{generate_mangrove_mud_decal_rgba, generate_seagrass_decal_rgba, generate_swale_decal_rgba, generate_turf_algae_decal_rgba};
pub use params::{ProceduralParams, WorldLayout};
pub use procedural::{DEFAULT_WORLD_PARAMS_PATH, ProceduralWorld, WorldMapCell, hash_2d, hex_to_world, world_to_nearest_hex};

use crate::catalogue::{GLB_TO_WORLD_SCALE, registry};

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
	let reg = registry();
	let mut edges = [EdgeKind::Land; 6];
	if reg.is_dualblob(variant_index) {
		let mask = rot6_left(reg.dualblob_spec(reg.dualblob_pos(variant_index).unwrap()).0, yaw_index);
		for (bit, edge) in edges.iter_mut().enumerate() {
			if (mask >> bit) & 1 != 0 {
				*edge = EdgeKind::Water;
			}
		}
	} else if reg.is_bab(variant_index) {
		let states = bab_rotate_states(reg.bab_spec_by_id(variant_index).1, yaw_index);
		for (bit, edge) in edges.iter_mut().enumerate() {
			if states[bit] == 5 {
				*edge = EdgeKind::Water;
			} else if states[bit] == 3 || states[bit] == 4 {
				*edge = EdgeKind::River;
			}
		}
	} else if reg.is_slope(variant_index) {
		let mask = rot6_left(crate::catalogue::SLOPE_VARIANTS[reg.slope_pos(variant_index).unwrap()].1, yaw_index);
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
	let reg = registry();
	if reg.is_dualblob(variant_index) {
		rot6_left(reg.dualblob_spec(reg.dualblob_pos(variant_index).unwrap()).1, yaw_index)
	} else if reg.is_bab(variant_index) {
		let states = bab_rotate_states(reg.bab_spec_by_id(variant_index).1, yaw_index);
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
		if cell.variant_index >= registry().len() {
			return Err(format!("cell ({}, {}) has out-of-range variant_index {}", cell.q, cell.r, cell.variant_index));
		}
		if cell.yaw_index >= 6 {
			return Err(format!("cell ({}, {}) has out-of-range yaw_index {}", cell.q, cell.r, cell.yaw_index));
		}
		if registry().is_feature(cell.variant_index) {
			continue;
		}
		if by_coord.insert((cell.q, cell.r), cell).is_some() {
			return Err(format!("duplicate hex coordinate ({}, {})", cell.q, cell.r));
		}
	}

	for cell in cells {
		if registry().is_feature(cell.variant_index) {
			continue;
		}
		let is_slope_cell = |c: &HexCell| registry().is_slope(c.variant_index) || c.world_pos[1] > 0.01;
		let base_level = |c: &HexCell| (c.world_pos[1] / SLOPE_STEP_H_WORLD).round() as i32;
		let edge_level = |c: &HexCell, dir: usize| -> i32 {
			let base = base_level(c);
			if registry().is_slope(c.variant_index) {
				let low_e = rot6_left(crate::catalogue::SLOPE_VARIANTS[registry().slope_pos(c.variant_index).unwrap()].1, c.yaw_index);
				if (low_e >> dir) & 1 == 0 { base + 1 } else { base }
			} else {
				base
			}
		};
		let vert_level = |c: &HexCell, v: usize| -> i32 {
			let base = base_level(c);
			if registry().is_slope(c.variant_index) {
				let low_v = rot6_left(crate::catalogue::SLOPE_VARIANTS[registry().slope_pos(c.variant_index).unwrap()].2, c.yaw_index);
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
						cell.q, cell.r, registry().name(cell.variant_index), cell.yaw_index, dir, la, neighbor.q, neighbor.r, registry().name(neighbor.variant_index), neighbor.yaw_index, opp, lb,
					));
				}
			} else if ea != eb {
				return Err(format!(
					"edge mismatch at ({}, {}) [{} yaw {}] dir {} ({:?}) vs ({}, {}) [{} yaw {}] dir {} ({:?})",
					cell.q, cell.r, registry().name(cell.variant_index), cell.yaw_index, dir, ea, neighbor.q, neighbor.r, registry().name(neighbor.variant_index), neighbor.yaw_index, opp, eb,
				));
			}

			// Bab placed edge states must agree across a shared bab edge
			// (rim heights are canonical per state: L/K/M levels and
			// N/W channel beds differ), and a bab edge facing non-bab
			// terrain must be L, whose rim height matches dualblob and
			// slope low-edge rims. Fallback resolutions that flip an
			// edge state step/crack the seam here.
			let cell_bab = registry().is_bab(cell.variant_index);
			let neighbor_bab = registry().is_bab(neighbor.variant_index);
			if cell_bab && neighbor_bab {
				let sa = bab_rotate_states(registry().bab_spec_by_id(cell.variant_index).1, cell.yaw_index);
				let sb = bab_rotate_states(registry().bab_spec_by_id(neighbor.variant_index).1, neighbor.yaw_index);
				if (sa[dir] == 3 || sa[dir] == 4) && (sb[opp] == 3 || sb[opp] == 4) && sa[dir] != sb[opp] {
					return Err(format!(
						"channel subtype mismatch at ({}, {}) [{} yaw {}] dir {} (state {}) vs ({}, {}) [{} yaw {}] dir {} (state {})",
						cell.q, cell.r, registry().name(cell.variant_index), cell.yaw_index, dir, sa[dir], neighbor.q, neighbor.r, registry().name(neighbor.variant_index), neighbor.yaw_index, opp, sb[opp],
					));
				}
			} else if cell_bab != neighbor_bab && !registry().is_water(cell.variant_index) && !registry().is_water(neighbor.variant_index) {
				let (bv, byaw, bdir, nv, nq, nr) = if cell_bab {
					(cell.variant_index, cell.yaw_index, dir, neighbor.variant_index, neighbor.q, neighbor.r)
				} else {
					(neighbor.variant_index, neighbor.yaw_index, opp, cell.variant_index, cell.q, cell.r)
				};
				let sb = bab_rotate_states(registry().bab_spec_by_id(bv).1, byaw);
				if sb[bdir] != 0 {
					return Err(format!(
						"bab edge toward non-bab terrain must be L at ({}, {}) [{} yaw {}] dir {} (state {}) vs ({}, {}) [{}]",
						if cell_bab { cell.q } else { neighbor.q },
						if cell_bab { cell.r } else { neighbor.r },
						registry().name(bv),
						byaw,
						bdir,
						sb[bdir],
						nq,
						nr,
						registry().name(nv),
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
						cell.q, cell.r, registry().name(cell.variant_index), cell.yaw_index, dir, la, neighbor.q, neighbor.r, registry().name(neighbor.variant_index), neighbor.yaw_index, hb_v, lb,
					));
				}
			} else if !registry().is_water(cell.variant_index) && !registry().is_water(neighbor.variant_index) {
				let va = (va_mask >> dir) & 1 != 0;
				let vb_v = (opp + 5) % 6;
				let vb = (vb_mask >> vb_v) & 1 != 0;
				if va != vb {
					return Err(format!(
						"vertex mismatch at ({}, {}) [{} yaw {}] v{} ({}) vs ({}, {}) [{} yaw {}] v{} ({})",
						cell.q, cell.r, registry().name(cell.variant_index), cell.yaw_index, dir, va, neighbor.q, neighbor.r, registry().name(neighbor.variant_index), neighbor.yaw_index, vb_v, vb,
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

#[cfg(test)]
mod tests {
	use super::*;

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
}
