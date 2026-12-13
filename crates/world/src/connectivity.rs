use std::collections::HashMap;

use super::hex::{HEX_DIRS, HexCell, SLOPE_STEP_H_WORLD, rot6_left};
use super::tiles::bab_rotate_states;
use crate::catalogue::registry;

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
