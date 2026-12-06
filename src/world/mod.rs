use crate::renderer::{
    COAST_VARIANT_OFFSET, DEBUG_VARIANT_INDEX, DENSE_VARIANT_OFFSET, MOUTH_VARIANT_OFFSET,
    TILE_VARIANT_DIRS, WATER_VARIANT_INDEX,
};
use std::collections::HashSet;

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

/// Build a pointy-top axial hex grid of `radius` containing a meandering river with bends and a junction.
pub fn build_river_grid(radius: i32) -> Vec<HexCell> {
    // Winding main channel (NW -> E -> SE) + tributary junction at (0, 0) from SW
    let river_coords: HashSet<(i32, i32)> = [
        // Main channel (NW -> center -> NE coastal bay)
        (-8, 4), // Off-grid continuation at W map boundary
        (-7, 4),
        (-6, 4),
        (-5, 3),
        (-4, 3),
        (-3, 2),
        (-2, 2),
        (-1, 1),
        (0, 0), // 3-way symmetric junction {E, SW, NW}
        (1, 0),
        (1, 1),
        (2, 1),
        (3, 0),
        (4, -1),
        (5, -2),
        (6, -2),
        (6, -1), // River mouth emptying into the NE coastal bay
        // Tributary from SW
        (0, -1),
        (0, -2),
        (-1, -2),
        (-2, -2),
        (-2, -3),
        (-3, -3),
        (-3, -4),
        (-3, -5), // Off-grid continuation at SW map boundary
    ]
    .into_iter()
    .collect();

    // Open water coastal bay in the NE
    let water_coords: HashSet<(i32, i32)> = [
        (3, 3),
        (3, 4),
        (4, 1),
        (4, 2),
        (4, 3),
        (5, 0),
        (5, 1),
        (5, 2),
        (6, 0),
        (6, 1),
        (7, -1),
        (7, 0),
    ]
    .into_iter()
    .collect();

    // Dense mangrove groves (non-river, non-water tiles) with sparse-to-dense transitions around them
    let dense_coords: HashSet<(i32, i32)> = [
        // Upper-right dense grove
        (2, -1),
        (2, -2),
        (3, -1),
        (3, -2),
        (3, -3),
        (4, -2),
        (4, -3),
        (4, -4),
        (5, -3),
        (5, -4),
        // Upper-left dense pocket
        (-2, 1),
        (-3, 1),
        (-2, 0),
        (-3, 0),
        (-4, 1),
        (-5, 1),
        (-5, 2),
        // Lower dense island
        (1, 2),
        (2, 2),
        (0, 2),
        (1, 3),
        (2, 3),
        (0, 3),
        // Outer southern grove
        (-4, -2),
        (-5, -1),
        (-5, -2),
        // Isolated single dense grove
        (-1, -3),
    ]
    .into_iter()
    .filter(|coord| !river_coords.contains(coord) && !water_coords.contains(coord))
    .collect();

    let sqrt3 = 3.0f32.sqrt();
    let mut cells = Vec::new();

    for q in -radius..=radius {
        let r1 = (-radius).max(-q - radius);
        let r2 = radius.min(-q + radius);
        for r in r1..=r2 {
            let x = sqrt3 * (q as f32 + r as f32 * 0.5);
            let z = -1.5 * r as f32;

            let (variant_index, yaw_index) = if water_coords.contains(&(q, r)) {
                (WATER_VARIANT_INDEX, 0)
            } else if river_coords.contains(&(q, r)) {
                let mut mask = 0u8;
                let mut water_mask = 0u8;
                for (bit, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
                    let ncoord = (q + dq, r + dr);
                    if river_coords.contains(&ncoord) {
                        mask |= 1 << bit;
                    }
                    if water_coords.contains(&ncoord) {
                        water_mask |= 1 << bit;
                    }
                }
                if water_mask != 0 {
                    resolve_mouth_variant(mask, water_mask)
                        .unwrap_or_else(|| resolve_river_variant(mask))
                } else {
                    resolve_river_variant(mask)
                }
            } else {
                let mut water_mask = 0u8;
                for (bit, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
                    if water_coords.contains(&(q + dq, r + dr)) {
                        water_mask |= 1 << bit;
                    }
                }
                if water_mask != 0 {
                    let (orbit_index, yaw_index) = resolve_river_variant(water_mask);
                    (COAST_VARIANT_OFFSET + orbit_index, yaw_index)
                } else if dense_coords.contains(&(q, r)) {
                    // Pure dense mangrove tile with deterministic yaw variation
                    let yaw = ((q * 7 + r * 13).rem_euclid(6)) as usize;
                    (DENSE_VARIANT_OFFSET, yaw)
                } else {
                    // Sparse mangrove tile: transition along edges bordering dense mangrove neighbors
                    let mut dense_mask = 0u8;
                    for (bit, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
                        if dense_coords.contains(&(q + dq, r + dr)) {
                            dense_mask |= 1 << bit;
                        }
                    }
                    if dense_mask == 0 {
                        let yaw = ((q * 7 + r * 13).rem_euclid(6)) as usize;
                        (0, yaw)
                    } else {
                        let (orbit_index, yaw_index) = resolve_river_variant(dense_mask);
                        (DENSE_VARIANT_OFFSET + orbit_index, yaw_index)
                    }
                }
            };

            cells.push(HexCell {
                q,
                r,
                world_pos: [x, 0.0, z],
                variant_index,
                yaw_index,
                caster_height: 1.0,
            });
        }
    }

    // Painter's order: top-to-bottom on screen (+r is up on screen, so draw highest r first)
    cells.sort_by_key(|c| (-c.r, c.q));
    cells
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
        let cells = build_river_grid(4);
        assert!(cells.iter().all(|c| c.variant_index < TILE_VARIANT_DIRS.len()));
        assert!(cells.iter().any(|c| c.variant_index == 0));
        assert!(cells.iter().any(|c| c.variant_index == DENSE_VARIANT_OFFSET));
        assert!(cells
            .iter()
            .any(|c| c.variant_index > DENSE_VARIANT_OFFSET && c.variant_index < WATER_VARIANT_INDEX));

        let full_cells = build_river_grid(DEFAULT_WORLD_RADIUS);
        assert!(full_cells.iter().any(|c| c.variant_index == WATER_VARIANT_INDEX));
        assert!(full_cells
            .iter()
            .any(|c| c.variant_index > COAST_VARIANT_OFFSET && c.variant_index < MOUTH_VARIANT_OFFSET));
        assert!(full_cells
            .iter()
            .any(|c| c.variant_index >= MOUTH_VARIANT_OFFSET && c.variant_index < DEBUG_VARIANT_INDEX));
        assert!(full_cells.iter().all(|c| c.variant_index != 1));

        let summary = summarize_used_tiles(&cells);
        let total_counted: usize = summary.iter().map(|s| s.count).sum();
        assert_eq!(total_counted, cells.len());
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
