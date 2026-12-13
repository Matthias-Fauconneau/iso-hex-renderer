#![feature(more_float_constants)]

pub mod catalogue;
mod connectivity;
mod decal;
mod export;
mod grids;
mod hex;
mod params;
mod procedural;
#[cfg(test)]
mod tests;
mod tiles;

pub use connectivity::{EdgeKind, TileConnectivity, tile_connectivity, tile_vert_mask, validate_connectivity};
#[cfg(test)]
pub use connectivity::assert_valid_connectivity;
pub use decal::{generate_mangrove_mud_decal_rgba, generate_seagrass_decal_rgba, generate_swale_decal_rgba, generate_turf_algae_decal_rgba};
pub use export::{UsedTileSummary, export_world_map, print_used_tiles, summarize_used_tiles};
pub use grids::{build_debug_grid, build_river_grid, build_shrub_grid, build_water_grid};
pub use hex::{DEFAULT_WORLD_RADIUS, HEX_DIRS, HexCell, SLOPE_STEP_H_GLB, SLOPE_STEP_H_WORLD, adjacent_water_vertex_mask, rot6_left, ww_vertex_mask};
#[cfg(test)]
pub use hex::rotate_axial_cw;
pub use params::{ProceduralParams, WorldLayout};
pub use procedural::{DEFAULT_WORLD_PARAMS_PATH, ProceduralWorld, WorldMapCell, hash_2d, hex_to_world, world_to_nearest_hex};
pub use tiles::{bab_delta_mouth_candidate, bab_mouth_candidate, bab_rotate_states, has_exact_dual_blob_variant, resolve_bab_fallback, resolve_bab_tier0, resolve_bab_variant, resolve_dual_blob_variant, resolve_slope_variant};
