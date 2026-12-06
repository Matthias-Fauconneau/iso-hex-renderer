mod procedural;

pub use procedural::ProceduralWorld;

use crate::renderer::{
    COAST_VARIANT_OFFSET, DEBUG_VARIANT_INDEX, DENSE_VARIANT_OFFSET, MOUTH_VARIANT_OFFSET,
    TILE_VARIANT_DIRS, WATER_VARIANT_INDEX,
};
use std::collections::HashMap;

pub const DEFAULT_WORLD_RADIUS: i32 = 7;

/// Pointy-top axial neighbor offsets in clockwise screen order:
/// 0: E  (+1,  0)
/// 1: SE (+1, -1)
/// 2: SW ( 0, -1)
/// 3: W  (-1,  0)
/// 4: NW (-1, +1)
/// 5: NE ( 0, +1)
pub const HEX_DIRS: [(i32, i32); 6] = [
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
];

/// Canonical 6-bit river neighbor masks at yaw = 0, indexed to match `TILE_VARIANT_DIRS`.
pub const CANONICAL_MASKS: [u8; 14] = [
    0b00_0000, // 0: tile_00_none
    0b00_0001, // 1: tile_01_single   {E}
    0b00_0011, // 2: tile_02_bend60   {E, SE}
    0b00_0101, // 3: tile_03_bend120  {E, SW}
    0b00_1001, // 4: tile_04_straight {E, W}
    0b00_0111, // 5: tile_05_tri_adj  {E, SE, SW}
    0b00_1011, // 6: tile_06_tri_asym_a {E, SE, W}
    0b00_1101, // 7: tile_07_tri_asym_b {E, SW, W}
    0b01_0101, // 8: tile_08_tri_sym  {E, SW, NW}
    0b00_1111, // 9: tile_09_quad_adj {E, SE, SW, W}
    0b01_0111, // 10: tile_10_quad_skew {E, SE, SW, NW}
    0b01_1011, // 11: tile_11_quad_opp {E, SE, W, NW}
    0b01_1111, // 12: tile_12_five    {E, SE, SW, W, NW}
    0b11_1111, // 13: tile_13_six     {E, SE, SW, W, NW, NE}
];

/// Canonical `(river_mask, water_mask)` pairs at yaw = 0 for `mouth_*` tiles.
pub const CANONICAL_MOUTH_SPECS: [(u8, u8); 4] = [
    (0b00_1000, 0b00_0001), // 0: mouth_01_straight   (river W, water E)
    (0b00_1000, 0b10_0011), // 1: mouth_02_bay        (river W, water E/SE/NE)
    (0b00_1000, 0b00_0011), // 2: mouth_03_corner_cw  (river W, water E/SE)
    (0b00_1000, 0b10_0001), // 3: mouth_04_corner_ccw (river W, water E/NE)
];

#[derive(Clone)]
pub struct HexCell {
    pub q: i32,
    pub r: i32,
    pub world_pos: [f32; 3],
    pub variant_index: usize,
    pub yaw_index: usize,
    pub caster_height: f32,
}

/// Rotate a 6-bit mask left (clockwise in screen-space yaw) by `steps` (mod 6).
#[inline]
pub fn rot6_left(mask: u8, steps: usize) -> u8 {
    let s = (steps % 6) as u32;
    let m = mask & 0b11_1111;
    ((m << s) | (m >> ((6 - s) % 6))) & 0b11_1111
}

/// Rotate pointy-top axial coordinates `(q, r)` clockwise on screen by `steps * 60°`.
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

/// Resolve a 6-bit active river neighbor mask to `(variant_index, yaw_index)` where
/// `rot6_left(CANONICAL_MASKS[variant_index], yaw_index) == (mask & 0b11_1111)`.
pub fn resolve_river_variant(mask: u8) -> (usize, usize) {
    let target = mask & 0b11_1111;
    for (variant_index, &canonical) in CANONICAL_MASKS.iter().enumerate() {
        for yaw_index in 0..6 {
            if rot6_left(canonical, yaw_index) == target {
                return (variant_index, yaw_index);
            }
        }
    }
    unreachable!("all 6-bit masks belong to one of the 14 canonical orbits")
}

/// Resolve a `(river_mask, water_mask)` pair to `(variant_index, yaw_index)` for `mouth_*` tiles.
pub fn resolve_mouth_variant(river_mask: u8, water_mask: u8) -> Option<(usize, usize)> {
    let r_target = river_mask & 0b11_1111;
    let w_target = water_mask & 0b11_1111;
    for (orbit_index, &(r_canon, w_canon)) in CANONICAL_MOUTH_SPECS.iter().enumerate() {
        for yaw_index in 0..6 {
            if rot6_left(r_canon, yaw_index) == r_target
                && rot6_left(w_canon, yaw_index) == w_target
            {
                return Some((MOUTH_VARIANT_OFFSET + orbit_index, yaw_index));
            }
        }
    }
    None
}

/// Edge connectivity class for a single hex edge (`0..6`: E, SE, SW, W, NW, NE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeKind {
    LandSparse,
    LandDense,
    River,
    Water,
}

/// Per-tile edge connectivity contract at a resolved `(variant_index, yaw_index)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileConnectivity {
    pub edges: [EdgeKind; 6],
    pub is_dense_interior: bool,
    pub is_dense_transition: bool,
}

/// Resolve the 6-edge connectivity specification for any tile variant and yaw step (`0..6`).
pub fn tile_connectivity(variant_index: usize, yaw_index: usize) -> TileConnectivity {
    let mut edges = [EdgeKind::LandSparse; 6];
    let mut is_dense_interior = false;
    let mut is_dense_transition = false;

    if variant_index < DENSE_VARIANT_OFFSET {
        let mask = rot6_left(CANONICAL_MASKS[variant_index], yaw_index);
        for (bit, edge) in edges.iter_mut().enumerate() {
            if (mask >> bit) & 1 != 0 {
                *edge = EdgeKind::River;
            }
        }
    } else if variant_index == DENSE_VARIANT_OFFSET {
        edges = [EdgeKind::LandDense; 6];
        is_dense_interior = true;
    } else if variant_index < WATER_VARIANT_INDEX {
        let mask = rot6_left(
            CANONICAL_MASKS[variant_index - DENSE_VARIANT_OFFSET],
            yaw_index,
        );
        for (bit, edge) in edges.iter_mut().enumerate() {
            if (mask >> bit) & 1 != 0 {
                *edge = EdgeKind::LandDense;
            }
        }
        is_dense_transition = true;
    } else if variant_index == WATER_VARIANT_INDEX {
        edges = [EdgeKind::Water; 6];
    } else if variant_index < MOUTH_VARIANT_OFFSET {
        let mask = rot6_left(
            CANONICAL_MASKS[variant_index - COAST_VARIANT_OFFSET],
            yaw_index,
        );
        for (bit, edge) in edges.iter_mut().enumerate() {
            if (mask >> bit) & 1 != 0 {
                *edge = EdgeKind::Water;
            }
        }
    } else if variant_index < DEBUG_VARIANT_INDEX {
        let (r_canon, w_canon) = CANONICAL_MOUTH_SPECS[variant_index - MOUTH_VARIANT_OFFSET];
        let r_mask = rot6_left(r_canon, yaw_index);
        let w_mask = rot6_left(w_canon, yaw_index);
        for (bit, edge) in edges.iter_mut().enumerate() {
            if (r_mask >> bit) & 1 != 0 {
                *edge = EdgeKind::River;
            } else if (w_mask >> bit) & 1 != 0 {
                *edge = EdgeKind::Water;
            }
        }
    }

    TileConnectivity {
        edges,
        is_dense_interior,
        is_dense_transition,
    }
}

/// Validate that all adjacent hexes in `cells` satisfy edge-to-edge connectivity contracts.
pub fn validate_connectivity(cells: &[HexCell]) -> Result<(), String> {
    let mut by_coord = HashMap::with_capacity(cells.len());
    for cell in cells {
        if cell.variant_index >= TILE_VARIANT_DIRS.len() {
            return Err(format!(
                "cell ({}, {}) has out-of-range variant_index {}",
                cell.q, cell.r, cell.variant_index
            ));
        }
        if cell.yaw_index >= 6 {
            return Err(format!(
                "cell ({}, {}) has out-of-range yaw_index {}",
                cell.q, cell.r, cell.yaw_index
            ));
        }
        if by_coord.insert((cell.q, cell.r), cell).is_some() {
            return Err(format!("duplicate hex coordinate ({}, {})", cell.q, cell.r));
        }
    }

    for cell in cells {
        let a = tile_connectivity(cell.variant_index, cell.yaw_index);
        for (dir, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
            let ncoord = (cell.q + dq, cell.r + dr);
            let Some(&neighbor) = by_coord.get(&ncoord) else {
                continue;
            };
            let opp = (dir + 3) % 6;
            let b = tile_connectivity(neighbor.variant_index, neighbor.yaw_index);
            let ea = a.edges[dir];
            let eb = b.edges[opp];

            if (ea == EdgeKind::Water) != (eb == EdgeKind::Water) {
                return Err(format!(
                    "water mismatch at ({}, {}) [{} yaw {}] dir {} ({:?}) vs ({}, {}) [{} yaw {}] dir {} ({:?})",
                    cell.q,
                    cell.r,
                    TILE_VARIANT_DIRS[cell.variant_index],
                    cell.yaw_index,
                    dir,
                    ea,
                    neighbor.q,
                    neighbor.r,
                    TILE_VARIANT_DIRS[neighbor.variant_index],
                    neighbor.yaw_index,
                    opp,
                    eb,
                ));
            }
            if (ea == EdgeKind::River) != (eb == EdgeKind::River) {
                return Err(format!(
                    "river mismatch at ({}, {}) [{} yaw {}] dir {} ({:?}) vs ({}, {}) [{} yaw {}] dir {} ({:?})",
                    cell.q,
                    cell.r,
                    TILE_VARIANT_DIRS[cell.variant_index],
                    cell.yaw_index,
                    dir,
                    ea,
                    neighbor.q,
                    neighbor.r,
                    TILE_VARIANT_DIRS[neighbor.variant_index],
                    neighbor.yaw_index,
                    opp,
                    eb,
                ));
            }
            if a.is_dense_transition && ea == EdgeKind::LandDense && !b.is_dense_interior {
                return Err(format!(
                    "dense_trans edge without dense_00_none neighbor at ({}, {}) dir {} -> ({}, {}) [{}]",
                    cell.q, cell.r, dir, neighbor.q, neighbor.r, TILE_VARIANT_DIRS[neighbor.variant_index]
                ));
            }
            if a.is_dense_transition && ea == EdgeKind::LandSparse && b.is_dense_interior {
                return Err(format!(
                    "dense_trans sparse edge borders dense_00_none at ({}, {}) dir {} -> ({}, {})",
                    cell.q, cell.r, dir, neighbor.q, neighbor.r
                ));
            }
            if a.is_dense_interior && neighbor.variant_index == 0 {
                return Err(format!(
                    "dense_00_none borders plain tile_00_none without transition at ({}, {}) dir {} -> ({}, {})",
                    cell.q, cell.r, dir, neighbor.q, neighbor.r
                ));
            }
        }
    }

    Ok(())
}

/// Assert that all adjacent hexes in `cells` satisfy edge-to-edge connectivity contracts.
pub fn assert_valid_connectivity(cells: &[HexCell]) {
    if let Err(err) = validate_connectivity(cells) {
        panic!("invalid hex tile connectivity: {err}");
    }
}

/// Build a pointy-top axial hex grid of `radius` using the procedural mangrove world.
pub fn build_river_grid(radius: i32) -> Vec<HexCell> {
    let mut world = ProceduralWorld::default();
    world.extend_radius(radius);
    world.cells().to_vec()
}

/// Build a pointy-top axial hex grid of `radius` using the open water tile.
pub fn build_water_grid(radius: i32) -> Vec<HexCell> {
    let sqrt3 = 3.0f32.sqrt();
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
            cells.push(HexCell {
                q,
                r,
                world_pos: [x, 0.0, z],
                variant_index: WATER_VARIANT_INDEX,
                yaw_index,
                caster_height: 1.0,
            });
        }
    }
    cells.sort_by_key(|c| (-c.r, c.q));
    cells
}

/// Build a pointy-top axial hex grid of `radius` using the debug colored primitive tile.
pub fn build_debug_grid(radius: i32) -> Vec<HexCell> {
    let sqrt3 = 3.0f32.sqrt();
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
            cells.push(HexCell {
                q,
                r,
                world_pos: [x, 0.0, z],
                variant_index: DEBUG_VARIANT_INDEX,
                yaw_index,
                caster_height: 1.0,
            });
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
            (count > 0).then(|| UsedTileSummary {
                variant_index,
                name,
                count,
                yaw_counts: yaw_counts[variant_index],
            })
        })
        .collect()
}

/// Print a summary of all tile variants used after resolving a hex grid.
pub fn print_used_tiles(cells: &[HexCell]) {
    let summary = summarize_used_tiles(cells);
    println!(
        "Used tiles: {} variants (out of {}), {} total hexes",
        summary.len(),
        TILE_VARIANT_DIRS.len(),
        cells.len()
    );
    for entry in &summary {
        let yaws: Vec<String> = entry
            .yaw_counts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(y, &c)| format!("{}°x{}", y * 60, c))
            .collect();
        println!(
            "  [{:2}] {:<24} {:>3} ({})",
            entry.variant_index,
            entry.name,
            entry.count,
            yaws.join(", ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_64_masks_resolve_and_roundtrip() {
        for mask in 0u8..64 {
            let (variant, yaw) = resolve_river_variant(mask);
            assert!(variant < CANONICAL_MASKS.len());
            assert!(yaw < 6);
            assert_eq!(rot6_left(CANONICAL_MASKS[variant], yaw), mask);
        }
    }

    #[test]
    fn dense_and_transition_tiles_present_and_valid() {
        use crate::renderer::{COAST_VARIANT_OFFSET, DENSE_VARIANT_OFFSET};
        let cells = build_river_grid(20);
        assert!(cells
            .iter()
            .all(|c| c.variant_index < TILE_VARIANT_DIRS.len() && c.yaw_index < 6));
        assert!(cells.iter().any(|c| c.variant_index == 0));
        assert!(cells.iter().any(|c| c.variant_index > 0 && c.variant_index < DENSE_VARIANT_OFFSET));
        assert!(cells.iter().any(|c| c.variant_index == DENSE_VARIANT_OFFSET));
        assert!(cells
            .iter()
            .any(|c| c.variant_index > DENSE_VARIANT_OFFSET && c.variant_index < WATER_VARIANT_INDEX));
        assert!(cells.iter().any(|c| c.variant_index == WATER_VARIANT_INDEX));
        assert!(cells
            .iter()
            .any(|c| c.variant_index > COAST_VARIANT_OFFSET && c.variant_index < MOUTH_VARIANT_OFFSET));
        assert!(cells
            .iter()
            .any(|c| c.variant_index >= MOUTH_VARIANT_OFFSET && c.variant_index < DEBUG_VARIANT_INDEX));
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
        assert!(world.extend_for_view(1280.0, 720.0, 64.0, sin_p, 0.0, [0.0, 0.0]));
        let initial_count = world.cells().len();
        assert!(initial_count > 0);
        let snapshot: std::collections::HashMap<(i32, i32), (usize, usize)> = world
            .cells()
            .iter()
            .map(|c| ((c.q, c.r), (c.variant_index, c.yaw_index)))
            .collect();

        // Stationary camera should not generate new cells
        assert!(!world.extend_for_view(1280.0, 720.0, 64.0, sin_p, 0.0, [0.0, 0.0]));
        assert_eq!(world.cells().len(), initial_count);

        // Panning far away should extend the world
        assert!(world.extend_for_view(1280.0, 720.0, 64.0, sin_p, 0.4, [1800.0, -900.0]));
        let panned_count = world.cells().len();
        assert!(panned_count > initial_count);

        // Zooming out should extend the world further
        assert!(world.extend_for_view(1280.0, 720.0, 24.0, sin_p, 0.4, [1800.0, -900.0]));
        assert!(world.cells().len() > panned_count);

        // No duplicate coordinates and previously generated tiles remain identical
        let mut seen = std::collections::HashSet::new();
        for c in world.cells() {
            assert!(seen.insert((c.q, c.r)), "duplicate cell ({}, {})", c.q, c.r);
            assert!(c.variant_index < TILE_VARIANT_DIRS.len());
            assert!(c.yaw_index < 6);
            if let Some(&(v, y)) = snapshot.get(&(c.q, c.r)) {
                assert_eq!((c.variant_index, c.yaw_index), (v, y));
            }
        }
        assert_valid_connectivity(world.cells());
    }

    #[test]
    fn connectivity_validator_rejects_invalid_edges() {
        let make_cell = |q: i32, r: i32, variant_index: usize, yaw_index: usize| HexCell {
            q,
            r,
            world_pos: [0.0, 0.0, 0.0],
            variant_index,
            yaw_index,
            caster_height: 1.0,
        };

        // River tile running alongside open water (water mismatch)
        let river_along_coast = vec![
            make_cell(0, 0, 4, 0),                    // tile_04_straight (E/W river)
            make_cell(1, -1, WATER_VARIANT_INDEX, 0), // water_00_open at SE
        ];
        assert!(validate_connectivity(&river_along_coast).is_err());

        // Unmatched river edge into sparse land
        let dead_river_edge = vec![
            make_cell(0, 0, 4, 0), // tile_04_straight (E/W river)
            make_cell(1, 0, 0, 0), // tile_00_none at E
        ];
        assert!(validate_connectivity(&dead_river_edge).is_err());

        // Dense interior bordering plain sparse without dense_trans_*
        let missing_dense_trans = vec![
            make_cell(0, 0, DENSE_VARIANT_OFFSET, 0), // dense_00_none
            make_cell(1, 0, 0, 0),                    // tile_00_none at E
        ];
        assert!(validate_connectivity(&missing_dense_trans).is_err());
    }

    #[test]
    fn mouth_specs_resolve_and_roundtrip() {
        for (orbit, &(r_canon, w_canon)) in CANONICAL_MOUTH_SPECS.iter().enumerate() {
            for yaw in 0..6 {
                let r_rot = rot6_left(r_canon, yaw);
                let w_rot = rot6_left(w_canon, yaw);
                let resolved = resolve_mouth_variant(r_rot, w_rot);
                assert_eq!(resolved, Some((MOUTH_VARIANT_OFFSET + orbit, yaw)));
            }
        }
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
