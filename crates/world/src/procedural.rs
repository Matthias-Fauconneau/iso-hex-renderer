use std::{collections::{HashMap, HashSet, VecDeque}, path::Path, sync::Mutex};

use rayon::prelude::*;

/// Lock a cache mutex, recovering from poison: caches hold pure memoized
/// field samples, so a panicked writer leaves them consistent enough to reuse.
fn lock_unpoisoned<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use super::{CANONICAL_BAB_SPECS, CANONICAL_DUAL_BLOB_SPECS, HEX_DIRS, HexCell, bab_delta_mouth_candidate, bab_mouth_candidate, bab_rotate_states, has_exact_dual_blob_variant, resolve_bab_fallback, resolve_bab_tier0, resolve_bab_variant, resolve_dual_blob_variant};
use crate::catalogue::{
	ACACIA_FEATURE_COUNT, ACACIA_FEATURE_START, ALGAE_FEATURE_COUNT, ALGAE_FEATURE_START, BAOBAB_FEATURE_COUNT, BAOBAB_FEATURE_START, DEADWOOD_FEATURE_COUNT, DEADWOOD_FEATURE_START, FEVER_TREE_FEATURE_COUNT, FEVER_TREE_FEATURE_START, FISH_SCHOOL_FEATURE_COUNT, FISH_SCHOOL_FEATURE_START, FULL_LAND_VARIANTS, MANGROVE_BUSH_FEATURE_COUNT, MANGROVE_BUSH_FEATURE_START,
	MANGROVE_FEATURE_COUNT, MANGROVE_FEATURE_START, MANGROVE_ISLET_FEATURE_COUNT, MANGROVE_ISLET_FEATURE_START, PALM_FEATURE_COUNT, PALM_FEATURE_START, SALICORNIA_MAT_FEATURE_COUNT, SALICORNIA_MAT_FEATURE_START, SCRUB_TREE_FEATURE_COUNT, SCRUB_TREE_FEATURE_START, SEA_TURTLE_FEATURE_COUNT, SEA_TURTLE_FEATURE_START, SLOPE_VARIANT_COUNT, SLOPE_VARIANT_START,
	TUSSOCK_FEATURE_COUNT, TUSSOCK_FEATURE_START, UNDERWATER_ROCK_FEATURE_COUNT, UNDERWATER_ROCK_FEATURE_START, WATER_VARIANT_INDEX, BAB_VARIANT_COUNT, BAB_VARIANT_START, GLB_TO_WORLD_SCALE, FEATURE_VARIANT_START,
};

pub const DEFAULT_WORLD_PARAMS_PATH: &str = "world.json";
const DEFAULT_SEED: u64 = 0x4D41_4E47_524F_5645; // "MANGROVE"
const ALIGN_Y_OFFSET: f32 = 0.52;
// World-space Poisson-disc grid angles for organic tree placement (decoupled from hex lattice).
const TREE_GRID_ANGLE: f64 = 0.618_033_988_749_894_9;
const MANGROVE_GRID_ANGLE: f64 = 1.139_720_764_000_000_1;
const GROUND_COVER_GRID_ANGLE: f64 = 0.897_597_901_025_655_2;
const UNDERWATER_GRID_ANGLE: f64 = 0.785_398_163_397_448_3;

const GLB_APOTHEM: f64 = 6.;
const GLB_GROUND_Y: f64 = 0.28;
const GLB_BED_Y: f64 = -0.36;
/// Canonical river crossing tilt (rad), mirroring `RIVER_CROSS_TILT` in `assets/river/common.ulam`.
const RIVER_CROSS_TILT: f64 = 0.18;

/// High-level procedural landmass layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum WorldLayout {
	#[default]
	Strait,
	Archipelago,
	Reference,
}

/// Hand-authored geography for the Reference benchmark world (see
/// `worlds/reference.json`). Runtime-loaded from the params file so the
/// geography can be tuned without recompiling. Tile derivation, biome
/// fields and spawning all derive from these fields/graphs — nothing
/// is hand-placed per tile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReferenceWorldDef {
	/// Strait centreline: `zc(x) = strait_center_z + strait_slope*x + strait_curve*sin(x*0.02)`.
	pub strait_center_z: f64,
	pub strait_slope: f64,
	pub strait_curve: f64,
	pub half_width: f64,
	/// Delta-front lobes on the north coast: gaussian bulges of the north
	/// shoreline toward the strait (+z), one per distributary mouth, so
	/// the front reads as scalloped lobes separated by embayments.
	pub coast_lobes: Vec<ReferenceCoastLobe>,
	/// Rocky islets/rocklets in the strait (elevation bumps with reef aprons).
	pub islets: Vec<ReferenceIslet>,
	/// Shallow offshore shelf: width (world units) the near-threshold
	/// seabed plateau extends seaward before dropping to deep water
	/// (0 = old sharp drop-off).
	pub shelf_width: f64,
	/// Shelf plateau elevation (must stay below
	/// `water_elev_threshold` so it still classifies as water).
	pub shelf_depth: f64,
	/// Reef shelf width around the islet: fades from `shelf_depth` at
	/// the islet edge to deep water (0 = none).
	pub islet_shelf_width: f64,
	/// Subaerial sand bars at distributary mouths (elevation bumps).
	pub bars: Vec<ReferenceBar>,
	/// Designed river polylines in world coords ([x, z]), authored
	/// inland -> offshore. Shared points form junctions/distributaries.
	/// When `stream_meander > 0`, intermediate points are replaced at
	/// load time by generated meandering walks between the authored
	/// endpoints (sources/mouths/apex preserved exactly).
	pub rivers: Vec<ReferenceRiver>,
	/// Meander amplitude for generated river paths (0 = authored points verbatim).
	pub stream_meander: f64,
	/// Benchmark camera (informational; CLI flags win): yaw 180 looks
	/// south from the north (Arabia) shore.
	pub camera_yaw_deg: f64,
	pub camera_pan: [f64; 2],
	pub camera_zoom: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReferenceCoastLobe {
	pub x: f64,
	pub width: f64,
	pub protrusion: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReferenceIslet {
	pub x: f64,
	pub z: f64,
	pub radius: f64,
	pub height: f64,
}

fn default_bar_aspect() -> f64 { 1.0 }

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReferenceBar {
	pub x: f64,
	pub z: f64,
	pub radius: f64,
	pub height: f64,
	/// Direction of the bar's major axis in world (x, z), degrees from +x.
	pub angle_deg: f64,
	/// Major/minor axis ratio (>= 1; 1 = round bump).
	#[serde(default = "default_bar_aspect")]
	pub aspect: f64,
}

impl Default for ReferenceBar {
	fn default() -> Self {
		Self { x: 0., z: 0., radius: 0., height: 0., angle_deg: 0., aspect: 1. }
	}
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReferenceRiver {
	pub name: String,
	pub points: Vec<[f64; 2]>,
}

impl Default for ReferenceWorldDef {
	fn default() -> Self {
		Self {
			strait_center_z: 0.0,
			strait_slope: 0.06,
			strait_curve: 1.2,
			half_width: 9.0,
			coast_lobes: vec![ReferenceCoastLobe { x: 0.0, width: 7.0, protrusion: 5.0 }],
			islets: Vec::new(),
			shelf_width: 0.0,
			shelf_depth: -0.225,
			islet_shelf_width: 0.0,
			bars: Vec::new(),
			rivers: Vec::new(),
			stream_meander: 0.0,
			camera_yaw_deg: 180.0,
			camera_pan: [0.0, 0.0],
			camera_zoom: 1.0,
		}
	}
}

/// User-editable parameters controlling procedural terrain, channels, and tree densities.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProceduralParams {
	pub layout: WorldLayout,
	pub seed: u64,
	pub water_warp_scale: f64,
	pub water_warp_amp: f64,
	pub water_elev_scale: f64,
	pub water_elev_threshold: f64,
	pub channel1_scale: f64,
	pub channel1_width: f64,
	pub channel2_scale: f64,
	pub channel2_width: f64,
	pub relief_amplitude: f64,
	pub acacia_min_dist: f64,
	pub acacia_density: f64,
	pub acacia_broad_scale: f64,
	pub acacia_clump_scale: f64,
	pub mangrove_min_dist: f64,
	pub mangrove_density_min: f64,
	pub mangrove_density_max: f64,
	pub mangrove_macro_scale: f64,
	pub mangrove_micro_scale: f64,
	pub mangrove_min_height: f64,
	pub mangrove_max_height: f64,
	/// Hand-authored geography when `layout == Reference` (see `ReferenceWorldDef`).
	pub reference: Option<ReferenceWorldDef>,
}

impl Default for ProceduralParams {
	fn default() -> Self {
		Self {
			layout: WorldLayout::default(),
			seed: DEFAULT_SEED,
			water_warp_scale: 0.065,
			water_warp_amp: 4.5,
			water_elev_scale: 0.045,
			water_elev_threshold: -0.21,
			channel1_scale: 0.042,
			channel1_width: 0.085,
			channel2_scale: 0.038,
			channel2_width: 0.075,
			relief_amplitude: 1.0,
			acacia_min_dist: 0.38,
			acacia_density: 0.72,
			acacia_broad_scale: 0.10,
			acacia_clump_scale: 0.34,
			mangrove_min_dist: 0.20,
			mangrove_density_min: 0.30,
			mangrove_density_max: 0.82,
			mangrove_macro_scale: 0.24,
			mangrove_micro_scale: 0.55,
			mangrove_min_height: -0.18,
			mangrove_max_height: 0.24,
			reference: None,
		}
	}
}

impl ProceduralParams {
	pub fn load(path: &Path) -> Result<Self, String> {
		let text = std::fs::read_to_string(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
		serde_json::from_str(&text).map_err(|e| format!("Failed to parse {}: {e}", path.display()))
	}

	pub fn load_or_default(path: &Path) -> Self {
		match Self::load(path) {
			Ok(p) => p,
			Err(err) => {
				if path.exists() {
					eprintln!("Warning: {err}; using default procedural parameters");
				}
				Self::default()
			},
		}
	}

	/// Fill `reference` for the Reference layout when it is missing.
	/// Loads `worlds/reference.json` when present (warning how to pick
	/// another file), else installs the built-in default geography.
	/// Idempotent: safe to call before the camera is resolved and again
	/// when the world is constructed.
	pub fn resolve_reference_definition(&mut self) {
		if self.layout != WorldLayout::Reference || self.reference.is_some() {
			return;
		}
		match std::fs::read_to_string("worlds/reference.json").ok().and_then(|text| serde_json::from_str::<ProceduralParams>(&text).ok()).and_then(|p| p.reference) {
			Some(def) => {
				eprintln!("reference layout: no definition in params; loaded worlds/reference.json (pass --world-params <PATH> to choose another)");
				self.reference = Some(def);
			},
			None => {
				eprintln!("reference layout: no definition in params and worlds/reference.json not found; using built-in default geography (pass --world-params worlds/reference.json for the authored delta)");
				self.reference = Some(ReferenceWorldDef::default());
			},
		}
	}

	fn acacia_cell_size(&self) -> f64 { self.acacia_min_dist.max(0.05) * std::f64::consts::FRAC_1_SQRT_2 }

	fn mangrove_cell_size(&self) -> f64 { self.mangrove_min_dist.max(0.05) * std::f64::consts::FRAC_1_SQRT_2 }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
	x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
	x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
	x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
	x ^ (x >> 31)
}

#[inline]
pub fn hash_2d(ix: i32, iz: i32, seed: u64) -> u64 {
	let x = (ix as i64 as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
	let z = (iz as i64 as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
	splitmix64(seed ^ x ^ z.rotate_left(17))
}

#[inline]
fn fade(t: f64) -> f64 { t * t * t * (t * (t * 6. - 15.) + 10.) }

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 { a + (b - a) * t }

#[inline]
fn grad2(hash: u64, dx: f64, dz: f64) -> f64 {
	let angle = (hash & 0xFFFF) as f64 * (std::f64::consts::TAU / 65536.);
	let (s, c) = angle.sin_cos();
	c * dx + s * dz
}

/// Smooth 2D gradient noise in roughly `[-1.0, 1.0]`.
fn noise2(x: f64, z: f64, seed: u64) -> f64 {
	let ix = x.floor() as i32;
	let iz = z.floor() as i32;
	let fx = x - ix as f64;
	let fz = z - iz as f64;
	let u = fade(fx);
	let v = fade(fz);

	let n00 = grad2(hash_2d(ix, iz, seed), fx, fz);
	let n10 = grad2(hash_2d(ix + 1, iz, seed), fx - 1., fz);
	let n01 = grad2(hash_2d(ix, iz + 1, seed), fx, fz - 1.);
	let n11 = grad2(hash_2d(ix + 1, iz + 1, seed), fx - 1., fz - 1.);

	lerp(lerp(n00, n10, u), lerp(n01, n11, u), v) * std::f64::consts::SQRT_2
}

pub(super) fn fbm2(x: f64, z: f64, seed: u64, octaves: u32) -> f64 {
	let mut sum = 0.;
	let mut amp = 0.5;
	let mut freq = 1.;
	let mut norm = 0.;
	for i in 0..octaves {
		let oct_seed = splitmix64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
		sum += amp * noise2(x * freq, z * freq, oct_seed);
		norm += amp;
		amp *= 0.5;
		freq *= 2.;
	}
	if norm > 0. { sum / norm } else { 0. }
}

/// Axial hex centre in engine world coordinates (`x`, `z`).
#[inline]
pub fn hex_to_world(q: i32, r: i32) -> (f64, f64) {
	let sqrt3 = 3f64.sqrt();
	let x = sqrt3 * (q as f64 + r as f64 * 0.5);
	let z = -1.5 * r as f64;
	(x, z)
}

#[inline]
pub fn world_to_nearest_hex(wx: f64, wz: f64) -> (i32, i32) {
	let sqrt3 = 3f64.sqrt();
	let rf = -wz / 1.5;
	let qf = wx / sqrt3 - 0.5 * rf;
	let xc = qf;
	let zc = rf;
	let yc = -xc - zc;
	let mut rx = xc.round();
	let ry = yc.round();
	let mut rz = zc.round();
	let dx = (rx - xc).abs();
	let dy = (ry - yc).abs();
	let dz = (rz - zc).abs();
	if dx > dy && dx > dz {
		rx = -ry - rz;
	} else if dy <= dz {
		rz = -rx - ry;
	}
	(rx as i32, rz as i32)
}

#[inline]
fn grid_to_world(u: f64, v: f64, cell_size: f64, angle: f64) -> (f64, f64) {
	let (sin_g, cos_g) = angle.sin_cos();
	let lx = u * cell_size;
	let lz = v * cell_size;
	(lx * cos_g - lz * sin_g, lx * sin_g + lz * cos_g)
}

#[inline]
fn world_to_grid(wx: f64, wz: f64, cell_size: f64, angle: f64) -> (f64, f64) {
	let (sin_g, cos_g) = angle.sin_cos();
	let lx = wx * cos_g + wz * sin_g;
	let lz = -wx * sin_g + wz * cos_g;
	(lx / cell_size, lz / cell_size)
}

#[inline]
fn ulam_hash_u64(seed: u64, x: i64, y: i64, z: i64) -> u64 {
	const P1: u64 = 0x9e3779b97f4a7c15;
	const P2: u64 = 0xbf58476d1ce4e5b9;
	const P3: u64 = 0x94d049bb133111eb;
	const P4: u64 = 0xbf58476d1ce4e5b9;

	let mut h = seed.wrapping_mul(P1);
	h ^= (x as u64).wrapping_mul(P2);
	h = (h ^ (h >> 30)).wrapping_mul(P3);
	h ^= (y as u64).wrapping_mul(P4);
	h = (h ^ (h >> 27)).wrapping_mul(P1);
	h ^= (z as u64).wrapping_mul(P2);
	h = (h ^ (h >> 31)).wrapping_mul(P3);
	h ^ (h >> 33)
}

#[inline]
fn ulam_hash_coords(seed: u64, x: i64, y: i64, z: i64) -> f64 { (ulam_hash_u64(seed, x, y, z) >> 11) as f64 / ((1u64 << 53) as f64) }

fn ulam_worley_2d(seed: u64, px: f32, py: f32) -> (f32, f32) {
	let ix = px.floor() as i64;
	let iy = py.floor() as i64;
	let mut d1_sq = f32::INFINITY;
	let mut best_hash = 0u64;

	for dx in -1..=1 {
		for dy in -1..=1 {
			let cx = ix + dx;
			let cy = iy + dy;
			let h_base = ulam_hash_u64(seed, cx, cy, 0);
			let jx = 0.08 + 0.84 * (ulam_hash_coords(h_base, 1, 0, 0) as f32);
			let jy = 0.08 + 0.84 * (ulam_hash_coords(h_base, 2, 0, 0) as f32);
			let ddx = px - (cx as f32 + jx);
			let ddy = py - (cy as f32 + jy);
			let dist_sq = ddx * ddx + ddy * ddy;
			if dist_sq < d1_sq {
				d1_sq = dist_sq;
				best_hash = h_base;
			}
		}
	}

	let d1 = d1_sq.sqrt();
	let hash = ((best_hash >> 11) as f64 / ((1u64 << 53) as f64)) as f32;
	(d1, hash)
}

#[inline]
fn smoothstep_f64(edge0: f64, edge1: f64, x: f64) -> f64 {
	let t = ((x - edge0) / (edge1 - edge0)).clamp(0., 1.);
	t * t * (3. - 2. * t)
}

#[inline]
fn smin_f64(a: f64, b: f64, k: f64) -> f64 {
	let h = (0.5 + 0.5 * (b - a) / k).clamp(0., 1.);
	lerp(b, a, h) - k * h * (1. - h)
}

#[inline]
fn hex_norm(x: f64, z: f64, apothem: f64) -> f64 { x.abs().max(x.abs() * 0.5 + z.abs() * 0.86602540378) / apothem }

#[inline]
fn dist_seg2(px: f64, pz: f64, ax: f64, az: f64, bx: f64, bz: f64) -> f64 {
	let abx = bx - ax;
	let abz = bz - az;
	let len2 = abx * abx + abz * abz;
	let t = if len2 > 0.000001 { (((px - ax) * abx + (pz - az) * abz) / len2).clamp(0., 1.) } else { 0. };
	let dx = px - (ax + abx * t);
	let dz = pz - (az + abz * t);
	(dx * dx + dz * dz).sqrt()
}

#[inline]
fn hex_vertex(v: usize, apothem: f64) -> (f64, f64) {
	let ang = (v as f64 + 0.5) * std::f64::consts::FRAC_PI_3;
	let rv = apothem * 1.15470053838;
	(ang.cos() * rv, ang.sin() * rv)
}

fn dual_edge_water_dist(x: f64, z: f64, edge_mask: u8, vert_mask: u8, e: usize, apothem: f64) -> f64 {
	if (edge_mask >> e) & 1 == 0 {
		999.
	} else {
		let ang = (e as f64) * std::f64::consts::FRAC_PI_3;
		let (ns, nc) = ang.sin_cos();
		let (tx, tz) = (-ns, nc);
		let half_len = apothem * 0.57735026919;
		let v_prev = (e + 5) % 6;
		let v_next = e;
		let inset_a = if (vert_mask >> v_prev) & 1 != 0 { 0. } else { 1.10 };
		let inset_b = if (vert_mask >> v_next) & 1 != 0 { 0. } else { 1.10 };
		let ax = nc * apothem - tx * (half_len - inset_a);
		let az = ns * apothem - tz * (half_len - inset_a);
		let bx = nc * apothem + tx * (half_len - inset_b);
		let bz = ns * apothem + tz * (half_len - inset_b);
		dist_seg2(x, z, ax, az, bx, bz)
	}
}

fn dual_vert_water_dist(x: f64, z: f64, vert_mask: u8, v: usize, apothem: f64) -> f64 {
	if (vert_mask >> v) & 1 == 0 {
		999.
	} else {
		let (px, pz) = hex_vertex(v, apothem);
		((x - px).powi(2) + (z - pz).powi(2)).sqrt()
	}
}

fn dual_edge_land_dist(x: f64, z: f64, edge_mask: u8, vert_mask: u8, e: usize, apothem: f64) -> f64 {
	if (edge_mask >> e) & 1 != 0 {
		let v_prev = (e + 5) % 6;
		let v_next = e;
		let d_a = if (vert_mask >> v_prev) & 1 != 0 {
			999.
		} else {
			let (px, pz) = hex_vertex(v_prev, apothem);
			((x - px).powi(2) + (z - pz).powi(2)).sqrt()
		};
		let d_b = if (vert_mask >> v_next) & 1 != 0 {
			999.
		} else {
			let (px, pz) = hex_vertex(v_next, apothem);
			((x - px).powi(2) + (z - pz).powi(2)).sqrt()
		};
		d_a.min(d_b)
	} else {
		let ang = (e as f64) * std::f64::consts::FRAC_PI_3;
		let (ns, nc) = ang.sin_cos();
		let (tx, tz) = (-ns, nc);
		let half_len = apothem * 0.57735026919;
		let v_prev = (e + 5) % 6;
		let v_next = e;
		let inset_a = if (vert_mask >> v_prev) & 1 != 0 { 2.55 } else { 0. };
		let inset_b = if (vert_mask >> v_next) & 1 != 0 { 2.55 } else { 0. };
		let ax = nc * apothem - tx * (half_len - inset_a);
		let az = ns * apothem - tz * (half_len - inset_a);
		let bx = nc * apothem + tx * (half_len - inset_b);
		let bz = ns * apothem + tz * (half_len - inset_b);
		dist_seg2(x, z, ax, az, bx, bz)
	}
}

fn dual_blob_height(seed: u64, x: f64, z: f64, edge_mask: u8, vert_mask: u8, apothem: f64) -> f64 {
	if edge_mask == 63 && vert_mask == 63 {
		GLB_BED_Y
	} else if edge_mask == 0 && vert_mask == 0 {
		let hn = hex_norm(x, z, apothem);
		let edge_blend = smoothstep_f64(0.70, 0.94, hn);
		let und = 0.09 * (x * 0.52 + 0.3).sin() * (z * 0.48 - 0.5).cos() * (1. - edge_blend);
		GLB_GROUND_Y + und
	} else {
		let hn = hex_norm(x, z, apothem);
		let edge_blend = smoothstep_f64(0.68, 0.92, hn);

		let de0 = dual_edge_water_dist(x, z, edge_mask, vert_mask, 0, apothem);
		let de1 = dual_edge_water_dist(x, z, edge_mask, vert_mask, 1, apothem);
		let de2 = dual_edge_water_dist(x, z, edge_mask, vert_mask, 2, apothem);
		let de3 = dual_edge_water_dist(x, z, edge_mask, vert_mask, 3, apothem);
		let de4 = dual_edge_water_dist(x, z, edge_mask, vert_mask, 4, apothem);
		let de5 = dual_edge_water_dist(x, z, edge_mask, vert_mask, 5, apothem);
		let de_min = smin_f64(smin_f64(de0, de1, 1.3), smin_f64(smin_f64(de2, de3, 1.3), smin_f64(de4, de5, 1.3), 1.3), 1.3);

		let mut dv_min = 999f64;
		for v in 0..6 {
			dv_min = dv_min.min(dual_vert_water_dist(x, z, vert_mask, v, apothem));
		}

		let d_water = 0f64.max(de_min.min(dv_min));

		let mut d_land = 999f64;
		for e in 0..6 {
			d_land = d_land.min(dual_edge_land_dist(x, z, edge_mask, vert_mask, e, apothem));
		}
		let land_lock = smoothstep_f64(0., 0.85, d_land);

		let (w1_d1, _) = ulam_worley_2d(seed + 17, (x * 0.24 + 2.7) as f32, (z * 0.24 - 1.3) as f32);
		let (_, w2_hash) = ulam_worley_2d(seed + 31, (x * 0.62 - 1.8) as f32, (z * 0.62 + 3.9) as f32);
		let trig = 0.65 * (x * 0.48 + z * 0.35).sin() + 0.38 * (x * 0.82 - z * 0.64).cos();
		let warp = (trig + 1.35 * (w1_d1 as f64 - 0.45) + 0.42 * (w2_hash as f64 - 0.5)) * smoothstep_f64(0.18, 1., d_water);

		let d_eff = 0f64.max(d_water + warp);
		let raw_bank = smoothstep_f64(0.45, 3.65, d_eff);
		let bank = lerp(1., raw_bank, land_lock);
		let und = 0.08 * (x * 0.55 + 0.4).sin() * (z * 0.50 - 0.3).cos() * land_lock * (1. - edge_blend);
		lerp(GLB_BED_Y, GLB_GROUND_Y, bank) + und * bank
	}
}

/// World point -> tile-local GLB coordinates (inverse yaw rotation about the hex center).
fn tile_local_glb(q: i32, r: i32, yaw_index: usize, wx: f64, wz: f64) -> (f64, f64) {
	let (cx, cz) = hex_to_world(q, r);
	let inv_scale = 1. / GLB_TO_WORLD_SCALE as f64;
	let theta = (yaw_index as f64) * std::f64::consts::FRAC_PI_3;
	let (sin_t, cos_t) = theta.sin_cos();
	let dx = (wx - cx) * inv_scale;
	let dz = (wz - cz) * inv_scale;
	(dx * cos_t + dz * sin_t, -dx * sin_t + dz * cos_t)
}

/// Mirror of the river tilted-crossing contract in `assets/river/common.ulam`
/// (keep in sync): constant-sign crossing tilt, cubic pair centerlines with
/// optional bow, curvature-windowed bank asymmetry, canonical bank profile.
fn river_edge_normal(e: usize) -> (f64, f64) {
	let ang = e as f64 * std::f64::consts::FRAC_PI_3;
	let (s, c) = ang.sin_cos();
	(c, s)
}

fn river_out_dir(e: usize) -> (f64, f64) {
	let (nx, nz) = river_edge_normal(e);
	let (tx, tz) = (-nz, nx);
	let ct = RIVER_CROSS_TILT.cos();
	let st = RIVER_CROSS_TILT.sin();
	(nx * ct + tx * st, nz * ct + tz * st)
}

fn river_seg_closest(px: f64, pz: f64, ax: f64, az: f64, bx: f64, bz: f64, ta: f64, tb: f64) -> (f64, f64) {
	let abx = bx - ax;
	let abz = bz - az;
	let len2 = abx * abx + abz * abz;
	let tt = if len2 > 0.000001 { (((px - ax) * abx + (pz - az) * abz) / len2).clamp(0., 1.) } else { 0. };
	let cx = ax + abx * tt;
	let cz = az + abz * tt;
	(((px - cx).powi(2) + (pz - cz).powi(2)).sqrt(), ta + (tb - ta) * tt)
}

/// Mirror of `river_spoke_hit` in `assets/river/common.ulam` (tilted spoke
/// from edge `e` toward the center; `along` measured inward from the edge).
fn river_bit_count(edge_mask: u8) -> usize {
	(0..6).filter(|e| (edge_mask >> e) & 1 != 0).count()
}

/// Mirror of `river_hit` for inland/estuary tiles: `(effective_distance, asym, along)`.
fn bob_level_mirror(st: u8) -> f64 {
	match st {
		1 => 0.20,
		2 => 0.10,
		_ => GLB_GROUND_Y,
	}
}

fn bob_s_mask_mirror(states: [u8; 6]) -> u8 {
	let mut m = 0u8;
	for e in 0..6 {
		if states[e] == 5 {
			m |= 1 << e;
		}
	}
	m
}

fn bob_v_mask_mirror(states: [u8; 6]) -> u8 {
	let mut m = 0u8;
	for v in 0..6 {
		if states[v] == 5 || states[(v + 1) % 6] == 5 {
			m |= 1 << v;
		}
	}
	m
}

fn bob_bank_y_mirror(d: f64, bed: f64, ws: f64) -> f64 {
	let bank = smoothstep_f64(0.25 * ws, 1.75 * ws, d) * 0.72 + smoothstep_f64(1.75 * ws, 2.4 * ws, d) * 0.28;
	lerp(bed, GLB_GROUND_Y, bank)
}

fn bob_ch_bed_mirror(st: u8) -> f64 {
	if st == 3 { -0.06 } else { -0.18 }
}

fn bob_ch_ws_mirror(st: u8) -> f64 {
	if st == 3 { 1.8 } else { 2.8 }
}

fn bob_channel_y_mirror(x: f64, z: f64, states: [u8; 6], apothem: f64, bow: f64) -> f64 {
	let ch: Vec<usize> = (0..6).filter(|&e| states[e] == 3 || states[e] == 4).collect();
	// Mouth: single channel pairs to nearest sea crossing (bed/ws via
	// states[eb]=5 fall into the W else-branches, matching ulam stb=4).
	let sea_eb = if ch.len() == 1 {
		(0..6)
			.filter(|&e| states[e] == 5)
			.min_by_key(|&e| {
				let d = (e as i32 - ch[0] as i32).abs();
				d.min(6 - d)
			})
	} else {
		None
	};
	if ch.len() == 2 || sea_eb.is_some() {
		let (ea, eb) = if ch.len() == 2 { (ch[0], ch[1]) } else { (ch[0], sea_eb.unwrap()) };
		let (nax, naz) = river_edge_normal(ea);
		let (nbx, nbz) = river_edge_normal(eb);
		let p0 = (nax * apothem, naz * apothem);
		let p3 = (nbx * apothem, nbz * apothem);
		let (uax, uaz) = river_out_dir(ea);
		let (ubx, ubz) = river_out_dir(eb);
		let tl = apothem * 0.72;
		let p1 = (p0.0 - uax * tl, p0.1 - uaz * tl);
		let p2 = (p3.0 - ubx * tl, p3.1 - ubz * tl);
		let (chx, chz) = (p3.0 - p0.0, p3.1 - p0.1);
		let clen = (chx * chx + chz * chz).sqrt();
		let (perpx, perpz) = (-chz / clen, chx / clen);
		let bez = |t: f64| {
			let mt = 1. - t;
			let off = bow * (std::f64::consts::PI * t).sin().powi(2);
			(
				mt * mt * mt * p0.0 + 3. * mt * mt * t * p1.0 + 3. * mt * t * t * p2.0 + t * t * t * p3.0 + perpx * off,
				mt * mt * mt * p0.1 + 3. * mt * mt * t * p1.1 + 3. * mt * t * t * p2.1 + t * t * t * p3.1 + perpz * off,
			)
		};
		let mut best = (f64::INFINITY, 0f64);
		for i in 0..25 {
			let ta = i as f64 * 0.04;
			let tb = ((i + 1) as f64 * 0.04).min(1.0);
			let qa = bez(ta);
			let qb = bez(tb);
			let hit = river_seg_closest(x, z, qa.0, qa.1, qb.0, qb.1, ta, tb);
			if hit.0 < best.0 {
				best = hit;
			}
		}
		let bed = lerp(bob_ch_bed_mirror(states[ea]), bob_ch_bed_mirror(states[eb]), best.1);
		let ws = lerp(bob_ch_ws_mirror(states[ea]), bob_ch_ws_mirror(states[eb]), best.1);
		bob_bank_y_mirror(best.0, bed, ws)
	} else {
		// Junction offset mirrors bob_channel_y in river/common.ulam.
		let (jx, jz) = if let Some(&ea) = ch.first() {
			let (ux, uz) = river_out_dir(ea);
			(ux * bow * apothem * 0.45, uz * bow * apothem * 0.45)
		} else {
			(0., 0.)
		};
		let sk = if bow == 0.0 { 0.0001 } else { 0.35 };
		let smin = |a: f64, b: f64| {
			let h = (0.5 + 0.5 * (b - a) / sk).clamp(0., 1.);
			lerp(b, a, h) - sk * h * (1. - h)
		};
		let mut y = 999f64;
		for &e in &ch {
			let (nx, nz) = river_edge_normal(e);
			let (d, _) = river_seg_closest(x, z, nx * apothem, nz * apothem, jx, jz, 0., 1.);
			y = smin(y, bob_bank_y_mirror(d, bob_ch_bed_mirror(states[e]), bob_ch_ws_mirror(states[e])));
		}
		y
	}
}

fn bob_rim_field_mirror(x: f64, z: f64, e: usize, states: [u8; 6], apothem: f64) -> f64 {
	let st = states[e];
	if st == 0 || st >= 3 {
		return 999.;
	}
	let (nx, nz) = river_edge_normal(e);
	let (tx, tz) = (-nz, nx);
	let d_in = apothem - (x * nx + z * nz);
	let u = x * tx + z * tz;
	let lev = bob_level_mirror(st);
	let lev_prev = bob_level_mirror(states[(e + 5) % 6]);
	let lev_next = bob_level_mirror(states[(e + 1) % 6]);
	let corner = if u < 0. { lev.max(lev_prev) } else { lev.max(lev_next) };
	let target = lerp(lev, corner, smoothstep_f64(2.2, 3.3, u.abs()));
	let blend = (1. - smoothstep_f64(1.2, 2.2, d_in)) * (1. - smoothstep_f64(3.35, 4.15, u.abs()));
	if blend <= 0. { 999. } else { lerp(GLB_GROUND_Y, target, blend) }
}

/// Mirror of `bob_carve_w` in `assets/river/common.ulam`.
fn bob_carve_w_mirror(x: f64, z: f64, states: [u8; 6], apothem: f64) -> f64 {
	let hn = hex_norm(x, z, apothem);
	let mut w = 1. - smoothstep_f64(0.78, 0.92, hn);
	for e in 0..6 {
		if states[e] == 3 || states[e] == 4 {
			let (nx, nz) = river_edge_normal(e);
			let (tx, tz) = (-nz, nx);
			let u = x * tx + z * tz;
			let d_in = apothem - (x * nx + z * nz);
			let cw = (1. - smoothstep_f64(2.2, 3.3, u.abs())) * (1. - smoothstep_f64(1.2, 2.2, d_in));
			w = w.max(cw);
		}
	}
	w
}

/// Mirror of `bob_height` in `assets/river/common.ulam`.
fn bob_height_mirror(seed: u64, x: f64, z: f64, states: [u8; 6], bow: f64, apothem: f64) -> f64 {
	let mut y = dual_blob_height(seed, x, z, bob_s_mask_mirror(states), bob_v_mask_mirror(states), apothem);
	let interior = (0..6).map(|e| bob_level_mirror(states[e])).fold(f64::INFINITY, f64::min);
	for e in 0..6 {
		y = y.min(bob_rim_field_mirror(x, z, e, states, apothem));
	}
	let mut y = y.min(lerp(GLB_GROUND_Y, bob_channel_y_mirror(x, z, states, apothem, bow), bob_carve_w_mirror(x, z, states, apothem)));
	// Mirror of common.ulam: interior cap anchored at rim-field height,
	// wide gentle fade (0.8-3.4 m) with no ridge crossing.
	let d_close = apothem - (0..6).map(|e| { let (nx, nz) = river_edge_normal(e); x * nx + z * nz }).fold(f64::NEG_INFINITY, f64::max);
	let iw = smoothstep_f64(0.8, 3.4, d_close);
	if interior < y {
		y = lerp(y, interior, iw);
	}
	for e in 0..6 {
		let st = states[e];
		if st == 1 || st == 2 {
			let (nx, nz) = river_edge_normal(e);
			let (tx, tz) = (-nz, nx);
			let u = x * tx + z * tz;
			let lev = bob_level_mirror(st);
			let lev_prev = bob_level_mirror(states[(e + 5) % 6]);
			let lev_next = bob_level_mirror(states[(e + 1) % 6]);
			let corner = if u < 0. { lev.max(lev_prev) } else { lev.max(lev_next) };
			let target = lerp(lev, corner, smoothstep_f64(2.2, 3.3, u.abs()));
			let ow = smoothstep_f64(0.55, 0.95, hex_norm(x, z, apothem)) * (1. - smoothstep_f64(2.2, 3.3, u.abs()));
			y = lerp(y, target, ow);
		}
	}
	y
}

/// One row of `--export-world-map` data: resolved tile, classification
/// (see `ProceduralWorld::classify_hex`), and biome factors at the centre.
#[derive(Debug, Clone)]
pub struct WorldMapCell {
	pub q: i32,
	pub r: i32,
	pub variant_index: usize,
	pub yaw_index: usize,
	pub classification: u8,
	pub world_x: f32,
	pub world_y: f32,
	pub world_z: f32,
	pub savanna: f32,
	pub shelf: f32,
	pub mud: f32,
	/// True when this hex's bab archetype came from fallback resolution
	/// (no exact catalogue match; placed states differ from derived).
	pub bab_fallback: bool,
}

/// Infinite, deterministic procedural mangrove world that generates hexes just-in-time
/// as the camera pans or zooms out.
pub struct ProceduralWorld {
	params: ProceduralParams,
	align_y_offset: f32,
	generated: HashSet<(i32, i32)>,
	resolved_tiles: HashMap<(i32, i32), (usize, usize)>,
	river_masks: HashMap<(i32, i32), u8>,
	/// Inland river tiles reclassified as estuary approach tiles (last
	/// degree-2 tiles upstream of each mouth), filled by
	/// `ensure_landmass_rivers` alongside `river_masks`.
	estuary_tiles: HashSet<(i32, i32)>,
	/// Accepted river-mouth tile coords (filled alongside `estuary_tiles`).
	mouth_tiles: HashSet<(i32, i32)>,
	/// Mouth hex -> inland direction (edge index toward the upstream river hex).
	mouth_dirs: HashMap<(i32, i32), usize>,
	/// Reference layout: hand-authored river graph installed at most once.
	reference_rivers_installed: bool,
	/// Derived bab edge states per attempted bab hex, recorded at resolution
	/// time so coverage tooling can report missing archetype signatures
	/// without re-deriving them (the placed archetype may differ when a
	/// fallback was used).
	bab_derived: HashMap<(i32, i32), [u8; 6]>,
	raw_relief_levels: HashMap<(i32, i32), u8>,
	relief_levels: HashMap<(i32, i32), u8>,
	cells: Vec<HexCell>,
	/// Memoized water predicates per hex (pure functions of `(q, r)` and params): raw field threshold, first smoothing pass, second smoothing pass.
	water_cache: Mutex<[HashMap<(i32, i32), bool>; 3]>,
	/// Biome-map texels `[savanna, shelf]` keyed by `(level_x, level_z)` then lattice index; see `build_biome_map_cached`.
	biome_cache: Mutex<HashMap<(u32, u32, u64), HashMap<(i32, i32), [u8; 4]>>>,
	/// World-space centerline segments (estuary/mouth reaches) driving
	/// the biome-map mud channel; rebuilt when rivers are ensured.
	mud_segments: Vec<(f64, f64, f64, f64)>,
	/// Hexes whose bab archetype was fallback-resolved (see BAB-FALLBACK warnings).
	fallback_hexes: HashSet<(i32, i32)>,
	mud_epoch: u64,
}

/// Replace river polyline interiors with seeded meandering walks between
/// the authored endpoints (sources, apex junctions and mouths preserved
/// exactly). Deterministic in `seed`; step ~3 world units (~1.7 hexes).
fn generate_meandering_rivers(rivers: &mut Vec<ReferenceRiver>, seed: u64, amp: f64) {
	for (ri, river) in rivers.iter_mut().enumerate() {
		let pts = &river.points;
		if pts.len() < 2 {
			continue;
		}
		let start = pts[0];
		let end = pts[pts.len() - 1];
		let phase = (hash_2d(ri as i32, 777, seed ^ 0x57A3) % 6283) as f64 / 1000.0;
		let mut out = vec![start];
		let mut pos = start;
		let mut s = 0.0f64;
		for _ in 0..512 {
			let dx = end[0] - pos[0];
			let dz = end[1] - pos[1];
			if (dx * dx + dz * dz).sqrt() <= 3.0 {
				break;
			}
			s += 3.0;
			let to_end = dz.atan2(dx);
			let meander = (s * 0.35 + phase).sin() * 0.55 + fbm2(pos[0] * 0.11 + ri as f64 * 7.3, pos[1] * 0.11 - 3.1, seed ^ 0x51E7, 2) * 0.9;
			let heading = to_end + meander * amp * 0.35;
			pos = [pos[0] + heading.cos() * 3.0, pos[1] + heading.sin() * 3.0];
			out.push(pos);
		}
		out.push(end);
		river.points = out;
	}
}

impl Default for ProceduralWorld {
	fn default() -> Self { Self::with_params(ProceduralParams::default()) }
}

impl ProceduralWorld {
	pub fn with_params(params: ProceduralParams) -> Self { Self::with_params_and_align(params, ALIGN_Y_OFFSET) }

	pub fn with_params_and_align(mut params: ProceduralParams, align_y_offset: f32) -> Self {
		params.resolve_reference_definition();
		if params.layout == WorldLayout::Reference {
			if let Some(def) = params.reference.as_mut() {
				if def.stream_meander > 0.0 {
					let seed = params.seed;
					let amp = def.stream_meander;
					generate_meandering_rivers(&mut def.rivers, seed, amp);
				}
			}
		}
		Self {
			params,
			align_y_offset,
			generated: HashSet::new(),
			resolved_tiles: HashMap::new(),
			river_masks: HashMap::new(),
			estuary_tiles: HashSet::new(),
			mouth_tiles: HashSet::new(),
			mouth_dirs: HashMap::new(),
			reference_rivers_installed: false,
			bab_derived: HashMap::new(),
			raw_relief_levels: HashMap::new(),
			relief_levels: HashMap::new(),
			cells: Vec::new(),
			water_cache: Mutex::new(Default::default()),
			biome_cache: Mutex::new(Default::default()),
			mud_segments: Vec::new(),
			fallback_hexes: HashSet::new(),
			mud_epoch: 0,
		}
	}

	pub fn params(&self) -> &ProceduralParams { &self.params }

	pub fn cells(&self) -> &[HexCell] { &self.cells }

	/// Derived bab edge states for every hex that went through bab
	/// resolution, keyed by hex. Exact-match hexes have a catalogue entry
	/// under some rotation; fallback hexes (also in `fallback_hexes` via
	/// `world_map_data`) do not — their signatures are the missing set.
	pub fn bab_derived_states(&self) -> &HashMap<(i32, i32), [u8; 6]> { &self.bab_derived }

	/// Accepted river mouths as `(hex, inland_dir)`, where `inland_dir` is
	/// the edge index toward the upstream river hex (the seaward edge is
	/// `(inland_dir + 3) % 6`), sorted by hex.
	pub fn bab_mouths(&self) -> Vec<((i32, i32), usize)> {
		let mut mouths: Vec<((i32, i32), usize)> = self.mouth_dirs.iter().map(|(&hex, &dir)| (hex, dir)).collect();
		mouths.sort();
		mouths
	}

	/// Per-hex classification code for the world-map export:
	/// 0 land, 1 water, 2 estuary, 3 mouth, 4 river channel, 5 mudzone, 6 sabkha.
	pub fn classify_hex(&mut self, q: i32, r: i32) -> u8 {
		if self.is_water(q, r) {
			1
		} else if self.estuary_tiles.contains(&(q, r)) {
			2
		} else if self.mouth_tiles.contains(&(q, r)) {
			3
		} else if self.resolved_river_mask(q, r) != 0 {
			4
		} else if self.is_mudzone_hex(q, r) {
			5
		} else if self.is_sabkha_hex(q, r) {
			6
		} else {
			0
		}
	}

	/// Snapshot of resolved cells with classification and biome factors at
	/// hex centres, for `--export-world-map` (scripts/trace_tile.py companion).
	pub fn world_map_data(&mut self) -> Vec<WorldMapCell> {
		// self.cells can contain duplicate (q, r) entries from streaming
		// generation (early placeholder pushes with world_y = 0, later
		// resolved pushes). The renderer draws in push order, so the last
		// occurrence per hex is the effective tile: keep last, sorted.
		
		let mut by_hex: std::collections::HashMap<(i32, i32), (i32, i32, usize, usize, f32, f32, f32)> = std::collections::HashMap::new();
		for c in self.cells.iter().filter(|c| c.variant_index < FEATURE_VARIANT_START) {
			by_hex.insert((c.q, c.r), (c.q, c.r, c.variant_index, c.yaw_index, c.world_pos[0], c.world_pos[1], c.world_pos[2]));
		}
		let mut cells: Vec<(i32, i32, usize, usize, f32, f32, f32)> = by_hex.into_values().collect();
		cells.sort_by_key(|c| (c.0, c.1));
		cells
			.into_iter()
			.map(|(q, r, variant_index, yaw_index, wx, wy, wz)| {
				let classification = self.classify_hex(q, r);
				let field = self.sample_water_field(wx as f64, wz as f64);
				WorldMapCell {
					q,
					r,
					variant_index,
					yaw_index,
					classification,
					world_x: wx,
					world_y: wy,
					world_z: wz,
					savanna: self.biome_savanna_factor_from_field(wx as f64, wz as f64, field),
					shelf: self.coastal_shelf_factor_from_field(wx as f64, wz as f64, field),
					mud: self.mud_factor_from_field(wx as f64, wz as f64, field),
					bab_fallback: self.fallback_hexes.contains(&(q, r)),
				}
			})
			.collect()
	}

	/// Shared terrain elevation and channel factor `(elev, chan_factor)` for both `Strait` and `Archipelago`.
	pub fn sample_water_field(&self, x: f64, z: f64) -> (f64, f64) { self.sample_water_field_inner(x, z, true, true) }

	/// Water field with sand bars optionally excluded (bar-contribution probes).
	fn sample_water_field_inner(&self, x: f64, z: f64, include_bars: bool, include_islet: bool) -> (f64, f64) {
		let p = &self.params;
		let wx = x + fbm2(x * p.water_warp_scale + 11.3, z * p.water_warp_scale - 7.1, p.seed ^ 0xA1, 2) * p.water_warp_amp;
		let wz = z + fbm2(x * p.water_warp_scale - 5.7, z * p.water_warp_scale + 19.4, p.seed ^ 0xB2, 2) * p.water_warp_amp;
		let base_elev = fbm2(wx * p.water_elev_scale + 3.1, wz * p.water_elev_scale - 2.4, p.seed ^ 0xC3, 3);

		match p.layout {
			WorldLayout::Reference => {
				// Hand-authored geography from the runtime definition:
				// analytic coasts + delta lobe + islet bump, small fbm
				// detail inland. Rivers contribute chan_factor only;
				// actual channel tiles come from the designed graph.
				// with_params_and_align guarantees a definition; this
				// fallback keeps the sampler panic-free regardless.
				let fallback_def;
				let def = match &p.reference {
					Some(def) => def,
					None => {
						fallback_def = ReferenceWorldDef::default();
						&fallback_def
					}
				};
				let zc = def.strait_center_z + def.strait_slope * x + def.strait_curve * (x * 0.02).sin();
				let delta_bulge: f64 = def.coast_lobes.iter().map(|lobe| lobe.protrusion * (-(((x - lobe.x) / lobe.width).powi(2))).exp()).sum();
				let coast_n = zc - def.half_width + delta_bulge;
				let coast_s = zc + def.half_width;
				let d = if z < coast_n {
					coast_n - z
				} else if z > coast_s {
					z - coast_s
				} else {
					-(z - coast_n).min(coast_s - z)
				};
				let detail = fbm2(wx * 0.05 + 3.1, wz * 0.05 - 2.4, p.seed ^ 0xC3, 3) * 0.10 * smoothstep_f64(-1.0, 2.5, d)
					+ fbm2(wx * 0.11 + 9.1, wz * 0.11 - 4.2, p.seed ^ 0xBEEF, 2) * 0.15 * smoothstep_f64(-0.5, 2.5, d);
				let mut elev = lerp(-0.55, 0.34, smoothstep_f64(-2.5, 6.5, d)) + detail;
				// Shallow shelf plateau: keep the nearshore seabed just
				// below the water threshold across `shelf_width`, then
				// drop to deep water. The water pass reads this as a wide
				// turquoise reef band instead of a sharp deep drop-off.
				if def.shelf_width > 0.0 {
					let shelf = lerp(-0.55, def.shelf_depth, smoothstep_f64(-(2.5 + def.shelf_width), -1.0, d));
					elev = elev.max(shelf);
				}
				if include_islet {
				for islet in &def.islets {
					// Irregular silhouette: warp the sample point (seeded fbm)
					// so the bump and its reef shelf follow an amoeba contour
					// instead of radial discs (plus-sign hexes, perfect
					// elliptical halo).
					let iwx = x + fbm2(x * 0.275 + 7.7, z * 0.275 - 3.1, p.seed ^ 0x1517, 3) * 1.2;
					let iwz = z + fbm2(x * 0.275 - 9.4, z * 0.275 + 5.9, p.seed ^ 0x1517, 3) * 1.2;
					let dist = ((iwx - islet.x).powi(2) + (iwz - islet.z).powi(2)).sqrt();
					elev += islet.height * (1. - smoothstep_f64(islet.radius * 0.55, islet.radius * 1.05, dist));
					if def.islet_shelf_width > 0.0 {
						let reef = lerp(def.shelf_depth, -0.55, smoothstep_f64(islet.radius, islet.radius + def.islet_shelf_width, dist));
						elev = elev.max(reef);
					}
				}
				}
				if include_bars {
					for bar in &def.bars {
						// Elliptical spit bar: major axis along `angle_deg`.
						let (sin_a, cos_a) = bar.angle_deg.to_radians().sin_cos();
						let dx = x - bar.x;
						let dz = z - bar.z;
						let u = dx * cos_a + dz * sin_a;
						let v = -dx * sin_a + dz * cos_a;
						let aspect = bar.aspect.max(1.0);
						let q = ((u / (bar.radius * aspect)).powi(2) + (v / bar.radius).powi(2)).sqrt();
						elev += bar.height * (1. - smoothstep_f64(0.55, 1.05, q));
					}
				}
				let mut d2min = f64::INFINITY;
				for river in &def.rivers {
					for w in river.points.windows(2) {
						let (ax, az) = (w[0][0], w[0][1]);
						let (bx, bz) = (w[1][0], w[1][1]);
						let abx = bx - ax;
						let abz = bz - az;
						let len2 = abx * abx + abz * abz;
						let tt = if len2 > 1e-9 { (((x - ax) * abx + (z - az) * abz) / len2).clamp(0., 1.) } else { 0. };
						let dx = x - (ax + abx * tt);
						let dz = z - (az + abz * tt);
						d2min = d2min.min(dx * dx + dz * dz);
					}
				}
				// Fade chan influence into deep water so shelf tint
				// along drowned channel extensions dissolves offshore
				// instead of ending in rectangles at polyline ends.
				// The factor is floored above 0: reference channels are
				// carved by bab tile geometry, never field-classified
				// water (`chan_factor <= 0` in `is_water_at` would punch
				// water holes where authored courses converge).
				let deep_fade = 1. - smoothstep_f64(p.water_elev_threshold - 0.45, p.water_elev_threshold - 0.15, elev);
				let chan_factor = ((d2min.sqrt() / 1.15).clamp(0., 1.)).max(deep_fade).max(1e-6);
				(elev, chan_factor)
			},
			WorldLayout::Archipelago => {
				let c1 = fbm2(wx * p.channel1_scale + 0.4, wz * p.channel1_scale - 0.8, p.seed ^ 0xD4, 2).abs();
				let c2 = fbm2(wx * p.channel2_scale - 17.2, wz * p.channel2_scale + 9.6, p.seed ^ 0xE5, 2).abs();
				let c_min = (c1 - p.channel1_width).min(c2 - p.channel2_width);
				let chan_factor = (c_min / 0.08).clamp(0., 1.);
				(base_elev, chan_factor)
			},
			WorldLayout::Strait => {
				// Gently tilted meandering strait with a few islands and solid mainlands on both sides.
				let (sin_a, cos_a) = 0.35_f64.sin_cos();
				let wu = wx * cos_a + wz * sin_a;
				let wv = -wx * sin_a + wz * cos_a;
				let center_0 = fbm2(4.7, 1.3, p.seed ^ 0x57A1, 2);
				let center = (fbm2(wu * 0.022 + 4.7, 1.3, p.seed ^ 0x57A1, 2) - center_0) * 14.0;
				let half_width = 9.0 + fbm2(wu * 0.032 - 3.1, 8.9, p.seed ^ 0x57B2, 2) * 3.5;
				let dist = (wv - center).abs();
				let shore_t = smoothstep_f64(half_width - 2.5, half_width + 4.5, dist);
				let mid_strait = 1. - smoothstep_f64(half_width * 0.35, half_width * 0.85, dist);

				let island_n = fbm2(wx * 0.095 - 4.2, wz * 0.095 + 8.9, p.seed ^ 0x151A, 3);
				let island_boost = ((island_n - 0.11) / 0.18).clamp(0., 1.) * 0.70 * mid_strait;
				let elev = lerp(-0.48, 0.28, shore_t) + base_elev * 0.36 + island_boost;
				(elev, 1.)
			},
		}
	}

	fn coast_elev_from_field(&self, (elev, chan_factor): (f64, f64)) -> (f64, f64) {
		let coast_elev = ((elev - self.params.water_elev_threshold) / 0.28).clamp(0., 1.);
		(coast_elev, coast_elev * chan_factor)
	}

	/// Low-frequency sinuous coastal/supratidal swale moisture mask in `[0, 1]`.
	pub fn sample_swale_factor(&self, x: f64, z: f64) -> f32 { self.swale_factor_from_field(x, z, self.sample_water_field(x, z)) }

	fn swale_factor_from_field(&self, x: f64, z: f64, field: (f64, f64)) -> f32 {
		let p = &self.params;
		let (_, coast_factor) = self.coast_elev_from_field(field);
		// Active in coastal / supratidal zone (fades out deep inland)
		let zone = (1. - ((coast_factor - 0.15) / 0.70).clamp(0., 1.)).clamp(0., 1.);
		let wx = x + fbm2(x * 0.09 + 2.3, z * 0.09 - 4.1, p.seed ^ 0x51A0, 2) * 2.5;
		let wz = z + fbm2(x * 0.09 - 3.9, z * 0.09 + 1.7, p.seed ^ 0x51B1, 2) * 2.5;
		let ridge = 1. - (fbm2(wx * 0.085 + 7.1, wz * 0.085 - 6.3, p.seed ^ 0x51C2, 3).abs() / 0.35).clamp(0., 1.);
		(zone * ridge).clamp(0., 1.) as f32
	}

	pub fn sample_biome_savanna_factor(&self, x: f64, z: f64) -> f32 { self.biome_savanna_factor_from_field(x, z, self.sample_water_field(x, z)) }

	fn biome_savanna_factor_from_field(&self, x: f64, z: f64, field: (f64, f64)) -> f32 {
		let p = &self.params;
		let (_, coast_factor) = self.coast_elev_from_field(field);
		let n = (fbm2(x * 0.055 + 3.7, z * 0.055 - 5.1, p.seed ^ 0xF7, 3) * 0.5 + 0.5).clamp(0., 1.);
		let base = (coast_factor * 0.45 + n * 0.55).clamp(0., 1.);
		let swale = self.swale_factor_from_field(x, z, field) as f64;
		(base * (1. - swale * 0.45)).clamp(0., 1.) as f32
	}

	pub fn build_biome_map(cells: &[HexCell], world: Option<&Self>, size: u32, short_wavelength: bool) -> (Vec<u8>, [f32; 4]) {
		let mut min_x = f32::INFINITY;
		let mut max_x = f32::NEG_INFINITY;
		let mut min_z = f32::INFINITY;
		let mut max_z = f32::NEG_INFINITY;
		for c in cells {
			min_x = min_x.min(c.world_pos[0]);
			max_x = max_x.max(c.world_pos[0]);
			min_z = min_z.min(c.world_pos[2]);
			max_z = max_z.max(c.world_pos[2]);
		}
		if !min_x.is_finite() {
			min_x = -2.;
			max_x = 2.;
			min_z = -2.;
			max_z = 2.;
		}
		let pad = 2f32;
		min_x -= pad;
		max_x += pad;
		min_z -= pad;
		max_z += pad;
		if let (Some(w), false) = (world, short_wavelength) {
			return w.build_biome_map_cached(min_x as f64, max_x as f64, min_z as f64, max_z as f64, size);
		}
		let span_x = (max_x - min_x).max(1.);
		let span_z = (max_z - min_z).max(1.);
		let world_to_biome_uv = [1. / span_x, 1. / span_z, -min_x / span_x, -min_z / span_z];
		let mut data = vec![0u8; (size * size * 4) as usize];
		let freq = if short_wavelength { 0.45 } else { 0.055 };
		// One water-field evaluation per pixel feeds savanna/shelf/mud.
		// Rows are independent pure sampling — parallelize across them.
		data.par_chunks_mut((size * 4) as usize)
			.enumerate()
			.for_each(|(py, row)| {
				let v = (py as f64 + 0.5) / size as f64;
				let z = min_z as f64 + v * span_z as f64;
				for (px, texel) in row.chunks_exact_mut(4).enumerate() {
					let u = (px as f64 + 0.5) / size as f64;
					let x = min_x as f64 + u * span_x as f64;
					let field = world.map(|w| w.sample_water_field(x, z));
					let t = match (world.zip(field), short_wavelength) {
						(Some((w, field)), false) => w.biome_savanna_factor_from_field(x, z, field),
						(_, true) => (fbm2(x * freq + 3.7, z * freq - 5.1, 42, 3) * 2.2 + 0.5).clamp(0., 1.) as f32,
						_ => (fbm2(x * freq + 3.7, z * freq - 5.1, 42, 3) * 0.5 + 0.5).clamp(0., 1.) as f32,
					};
					let shelf = world.zip(field).map_or(0., |(w, field)| w.coastal_shelf_factor_from_field(x, z, field));
					let mud = world.zip(field).map_or(0., |(w, field)| w.mud_factor_from_field(x, z, field));
					let sand = world.zip(field).map_or(0., |(w, field)| w.sand_factor_from_field(x, z, field));
					texel[0] = (t * 255. + 0.5).clamp(0., 255.) as u8;
					texel[1] = (shelf * 255. + 0.5).clamp(0., 255.) as u8;
					texel[2] = (mud * 255. + 0.5).clamp(0., 255.) as u8;
					texel[3] = (sand * 255. + 0.5).clamp(0., 255.) as u8;
				}
			});
		(data, world_to_biome_uv)
	}

	/// World-space biome map whose texels sit on a power-of-two lattice (per axis), so that extending
	/// the world between rebuilds reuses every previously computed texel and only evaluates new ones.
	/// The window covers `[min, max]` at the coarsest lattice step that fits in `size` texels.
	fn build_biome_map_cached(&self, min_x: f64, max_x: f64, min_z: f64, max_z: f64, size: u32) -> (Vec<u8>, [f32; 4]) {
		/// Finest texel step in world units (2^-5).
		const BASE_STEP: f64 = 1. / 32.;
		// Smallest level whose window of `size` texels covers the span plus one texel of alignment slack.
		let level_for = |span: f64| -> u32 {
			let mut level = 0;
			while (size as f64 - 1.) * BASE_STEP * f64::from(1u32 << level) < span {
				level += 1;
			}
			level
		};
		let (level_x, level_z) = (level_for(max_x - min_x), level_for(max_z - min_z));
		let (step_x, step_z) = (BASE_STEP * f64::from(1u32 << level_x), BASE_STEP * f64::from(1u32 << level_z));
		let (ix0, iz0) = ((min_x / step_x).floor() as i32, (min_z / step_z).floor() as i32);

		let mut caches = lock_unpoisoned(&self.biome_cache);
		// Bound memory when panning far: drop all levels once the cache is very large.
		if caches.values().map(HashMap::len).sum::<usize>() > 4_000_000 {
			caches.clear();
		}
		let cache = caches.entry((level_x, level_z, self.mud_epoch)).or_default();
		// Collect misses first (cheap lookups), evaluate them in parallel
		// (pure field sampling), then insert and assemble serially.
		let mut missing: Vec<(i32, i32)> = Vec::new();
		for py in 0..size {
			for px in 0..size {
				let key = (ix0 + px as i32, iz0 + py as i32);
				if !cache.contains_key(&key) {
					missing.push(key);
				}
			}
		}
		let computed: Vec<((i32, i32), [u8; 4])> = missing
			.par_iter()
			.map(|&(ix, iz)| {
				let x = (f64::from(ix) + 0.5) * step_x;
				let z = (f64::from(iz) + 0.5) * step_z;
				let field = self.sample_water_field(x, z);
				let t = self.biome_savanna_factor_from_field(x, z, field);
				let shelf = self.coastal_shelf_factor_from_field(x, z, field);
				let mud = self.mud_factor_from_field(x, z, field);
				let sand = self.sand_factor_from_field(x, z, field);
				((ix, iz), [(t * 255. + 0.5).clamp(0., 255.) as u8, (shelf * 255. + 0.5).clamp(0., 255.) as u8, (mud * 255. + 0.5).clamp(0., 255.) as u8, (sand * 255. + 0.5).clamp(0., 255.) as u8])
			})
			.collect();
		for (key, value) in computed {
			cache.insert(key, value);
		}
		let mut data = vec![0u8; (size * size * 4) as usize];
		for py in 0..size {
			for px in 0..size {
				let [t, shelf, mud, a] = cache[&(ix0 + px as i32, iz0 + py as i32)];
				let idx = ((py * size + px) * 4) as usize;
				data[idx] = t;
				data[idx + 1] = shelf;
				data[idx + 2] = mud;
				data[idx + 3] = a;
			}
		}
		let (span_x, span_z) = (f64::from(size) * step_x, f64::from(size) * step_z);
		let (x0, z0) = (f64::from(ix0) * step_x, f64::from(iz0) * step_z);
		(data, [(1. / span_x) as f32, (1. / span_z) as f32, (-x0 / span_x) as f32, (-z0 / span_z) as f32])
	}

	/// Organic shallow coastal shelf mask in `[0, 1]` (`1` = shallow nearshore shelf/channel, `0` = deep offshore water).
	pub fn sample_coastal_shelf_factor(&self, x: f64, z: f64) -> f32 { self.coastal_shelf_factor_from_field(x, z, self.sample_water_field(x, z)) }

	fn coastal_shelf_factor_from_field(&self, x: f64, z: f64, (elev, chan_factor): (f64, f64)) -> f32 {
		let depth_below = (self.params.water_elev_threshold - elev).max(0.);
		let warp = fbm2(x * 0.22 + 2.3, z * 0.22 - 4.7, self.params.seed ^ 0x54EF_0001, 3) * 0.16;
		let elev_shelf = 1. - smoothstep_f64(0.06, 0.30, depth_below + warp);
		let chan_shelf = 1. - smoothstep_f64(0.0, 0.85, chan_factor);
		elev_shelf.max(chan_shelf).clamp(0., 1.) as f32
	}

	/// World-space mud mask in `[0, 1]` derived from the same sources
	/// as tile placement: the river graph (centerline segments — beds
	/// and banks along every reach) and the water field (intertidal
	/// elevation band around the threshold, for delta mudflats).
	/// No per-hex centres: both terms are continuous fields, so mud
	/// contours follow terrain/network geometry, not tile boundaries.
	/// Salt/mud *geometry* still comes from the tiles; this channel
	/// only tints.
	/// Shoreline sand mask in `[0, 1]`: elevation band just above the water
	/// threshold (beaches, sand bars), patchily broken by noise so the
	/// apron does not read as a flat contour line. Stored in the biome
	/// map alpha channel (previously constant 255); terrain shaders mix
	/// toward pale sand where it is high, gated by biome_weight like mud.
	fn sand_factor_from_field(&self, x: f64, z: f64, field: (f64, f64)) -> f32 {
		let thr = self.params.water_elev_threshold;
		let elev = field.0;
		let band = smoothstep_f64(thr - 0.04, thr + 0.10, elev) * (1. - smoothstep_f64(thr + 0.22, thr + 0.65, elev));
		let n = (fbm2(x * 0.33 + 3.3, z * 0.33 - 8.8, self.params.seed ^ 0x5A1D, 2) * 0.5 + 0.5).clamp(0., 1.);
		(band * (0.55 + 0.45 * n)).clamp(0., 1.) as f32
	}

	fn mud_factor_from_field(&self, x: f64, z: f64, field: (f64, f64)) -> f32 {
		if self.mud_segments.is_empty() {
			return 0.;
		}
		let mut d2min = f64::INFINITY;
		for &(ax, az, bx, bz) in &self.mud_segments {
			let abx = bx - ax;
			let abz = bz - az;
			let len2 = abx * abx + abz * abz;
			let tt = if len2 > 1e-9 { (((x - ax) * abx + (z - az) * abz) / len2).clamp(0., 1.) } else { 0. };
			let dx = x - (ax + abx * tt);
			let dz = z - (az + abz * tt);
			d2min = d2min.min(dx * dx + dz * dz);
		}
		let d_seg = d2min.sqrt();
		let thr = self.params.water_elev_threshold;
		let elev = field.0;
		let tidal = smoothstep_f64(thr - 0.15, thr + 0.12, elev) * (1. - smoothstep_f64(thr + 0.45, thr + 1.05, elev));
		let n = (fbm2(x * 0.33 + 7.7, z * 0.33 - 3.9, self.params.seed ^ 0xB10E, 2) * 0.5 + 0.5).clamp(0., 1.);
		let bank = 1. - smoothstep_f64(0.5, 1.5, d_seg);
		let zone = tidal * (1. - smoothstep_f64(1.2, 2.4, d_seg));
		let mut mud = bank.max(zone).mul_add(0.55 + 0.45 * n, 0.);
		// Rocky islet tops: elevation supplied by the islet bump (but not
		// sand bars, which stay pale) reads as dark rock (mud tint).
		if elev > thr {
			let bump = elev - self.sample_water_field_inner(x, z, true, false).0;
			let rock = smoothstep_f64(0.25, 0.6, bump) * smoothstep_f64(thr, thr + 0.2, elev) * 0.85;
			mud = mud.max(rock);
		}
		mud.clamp(0., 1.) as f32
	}

	fn rebuild_mud_segments(&mut self) {
		self.mud_segments.clear();
		// Via rim midpoints: tint bands follow the actual Bezier endpoints
		// (tilted crossings) instead of centre-to-centre chords.
		let push_seg = |segs: &mut Vec<(f64, f64, f64, f64)>, a: (i32, i32), b: (i32, i32)| {
			let (ax, az) = hex_to_world(a.0, a.1);
			let (bx, bz) = hex_to_world(b.0, b.1);
			let (mx, mz) = ((ax + bx) * 0.5, (az + bz) * 0.5);
			segs.push((ax, az, mx, mz));
			segs.push((mx, mz, bx, bz));
		};
		// All river tiles (estuary subset included): bank mud tint and the
		// below-waterline bed factor follow the whole river network.
		for (&coord, &mask) in &self.river_masks {
			for dir in 0..6 {
				if (mask >> dir) & 1 != 0 {
					push_seg(&mut self.mud_segments, coord, (coord.0 + HEX_DIRS[dir].0, coord.1 + HEX_DIRS[dir].1));
				}
			}
		}
		for &coord in &self.mouth_tiles {
			if let Some(&mask) = self.river_masks.get(&coord) {
				for dir in 0..6 {
					if (mask >> dir) & 1 != 0 {
						push_seg(&mut self.mud_segments, coord, (coord.0 + HEX_DIRS[dir].0, coord.1 + HEX_DIRS[dir].1));
					}
				}
			}
			let wm = self.water_mask(coord.0, coord.1);
			for dir in 0..6 {
				if (wm >> dir) & 1 != 0 {
					let nb = (coord.0 + HEX_DIRS[dir].0, coord.1 + HEX_DIRS[dir].1);
					let (ax, az) = hex_to_world(coord.0, coord.1);
					let (bx, bz) = hex_to_world(nb.0, nb.1);
					self.mud_segments.push((ax, az, (ax + bx) * 0.5, (az + bz) * 0.5));
				}
			}
		}
		self.mud_epoch = self.mud_epoch.wrapping_add(1);
	}

	fn is_water_at(&self, x: f64, z: f64) -> bool {
		let (elev, chan_factor) = self.sample_water_field(x, z);
		elev < self.params.water_elev_threshold || chan_factor <= 0.
	}

	fn memo_water(&self, level: usize, q: i32, r: i32, compute: impl FnOnce() -> bool) -> bool {
		if let Some(&v) = lock_unpoisoned(&self.water_cache)[level].get(&(q, r)) {
			return v;
		}
		let v = compute();
		lock_unpoisoned(&self.water_cache)[level].insert((q, r), v);
		v
	}

	fn is_raw_water(&self, q: i32, r: i32) -> bool {
		self.memo_water(0, q, r, || {
			let (x, z) = hex_to_world(q, r);
			self.is_water_at(x, z)
		})
	}

	fn smooth_water_step(center_water: bool, neighbor_water_mask: u8) -> bool {
		let water_count = neighbor_water_mask.count_ones();
		if center_water {
			// Fill 1-hex water pockets (<=1 water neighbor) and 1-hex-wide water channels (2 non-adjacent water neighbors)
			if water_count <= 1 {
				return false;
			}
			if water_count == 2 && (neighbor_water_mask & super::rot6_left(neighbor_water_mask, 1)) == 0 {
				return false;
			}
			true
		} else {
			// Prune 1-hex islands/peninsula tips (>=5 water neighbors) and 1-hex-wide land bridges (4 water neighbors with non-adjacent land)
			let land_mask = (!neighbor_water_mask) & 0b11_1111;
			let land_count = land_mask.count_ones();
			if land_count <= 1 {
				return true;
			}
			if land_count == 2 && (land_mask & super::rot6_left(land_mask, 1)) == 0 {
				return true;
			}
			false
		}
	}

	fn is_water_pass1(&self, q: i32, r: i32) -> bool {
		self.memo_water(1, q, r, || {
			let center = self.is_raw_water(q, r);
			let mut mask = 0u8;
			for (bit, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
				if self.is_raw_water(q + dq, r + dr) {
					mask |= 1 << bit;
				}
			}
			Self::smooth_water_step(center, mask)
		})
	}

	fn is_water(&self, q: i32, r: i32) -> bool {
		self.memo_water(2, q, r, || {
			let center = self.is_water_pass1(q, r);
			let mut mask = 0u8;
			for (bit, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
				if self.is_water_pass1(q + dq, r + dr) {
					mask |= 1 << bit;
				}
			}
			Self::smooth_water_step(center, mask)
		})
	}

	fn water_mask(&self, q: i32, r: i32) -> u8 {
		let mut mask = 0u8;
		for (bit, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
			if self.is_water(q + dq, r + dr) {
				mask |= 1 << bit;
			}
		}
		mask
	}

	fn raw_vert_mask(&self, q: i32, r: i32, edge_mask: u8) -> u8 {
		let (cx, cz) = hex_to_world(q, r);
		let rv = 1.;
		let mut vm = super::adjacent_water_vertex_mask(edge_mask);
		for v in 0..6 {
			let e0 = (edge_mask >> v) & 1 != 0;
			let e1 = (edge_mask >> ((v + 1) % 6)) & 1 != 0;
			if !e0 && !e1 {
				let ang = (v as f64 + 0.5) * std::f64::consts::FRAC_PI_3;
				let vx = cx + ang.cos() * rv;
				let vz = cz + ang.sin() * rv;
				if self.is_water_at(vx, vz) {
					vm |= 1 << v;
				}
			}
		}
		vm
	}

	fn corner_nick_mask(&self, q: i32, r: i32, edge_mask: u8) -> u8 {
		let raw_vm = self.raw_vert_mask(q, r, edge_mask);
		if !has_exact_dual_blob_variant(edge_mask, raw_vm) {
			return 0;
		}
		let mut vm = 0u8;
		let base = super::adjacent_water_vertex_mask(edge_mask);
		for v in 0..6 {
			let bit = 1u8 << v;
			if (raw_vm & bit) == 0 || (base & bit) != 0 {
				continue;
			}
			// Only keep this L-L water corner nick if both neighbors sharing corner `v` also
			// resolve their full raw vertex mask without falling back to ww_vertex_mask.
			let (dq0, dr0) = HEX_DIRS[v];
			let (dq1, dr1) = HEX_DIRS[(v + 1) % 6];
			let em0 = self.water_mask(q + dq0, r + dr0);
			let em1 = self.water_mask(q + dq1, r + dr1);
			if has_exact_dual_blob_variant(em0, self.raw_vert_mask(q + dq0, r + dr0, em0)) && has_exact_dual_blob_variant(em1, self.raw_vert_mask(q + dq1, r + dr1, em1)) {
				vm |= bit;
			}
		}
		vm
	}

	/// 1 = adjacent to a water hex, 2 = 2 hexes from water, 3 = deep inland.
	fn coastal_ring(&self, q: i32, r: i32) -> u8 {
		for &(dq, dr) in &HEX_DIRS {
			if self.is_water(q + dq, r + dr) {
				return 1;
			}
		}
		for q2 in -2..=2 {
			let r_lo = (-2_i32).max(-q2 - 2);
			let r_hi = 2_i32.min(-q2 + 2);
			for r2 in r_lo..=r_hi {
				if q2.abs().max(r2.abs()).max((q2 + r2).abs()) == 2 && self.is_water(q + q2, r + r2) {
					return 2;
				}
			}
		}
		3
	}

	/// For a water hex: 1 = adjacent to a land hex, 2 = 2 hexes from land, 3 = deep offshore.
	pub fn water_shelf_ring(&self, q: i32, r: i32) -> u8 {
		for &(dq, dr) in &HEX_DIRS {
			if !self.is_water(q + dq, r + dr) {
				return 1;
			}
		}
		for q2 in -2..=2 {
			let r_lo = (-2_i32).max(-q2 - 2);
			let r_hi = 2_i32.min(-q2 + 2);
			for r2 in r_lo..=r_hi {
				if q2.abs().max(r2.abs()).max((q2 + r2).abs()) == 2 && !self.is_water(q + q2, r + r2) {
					return 2;
				}
			}
		}
		3
	}

	fn upland_elev(&self, q: i32, r: i32) -> f64 {
		if self.is_water(q, r) {
			return -100.;
		}
		let (x, z) = hex_to_world(q, r);
		fbm2(x * 0.045 + 13.7, z * 0.045 - 8.3, self.params.seed ^ 0x91, 3)
	}

	#[allow(clippy::too_many_arguments)]
	fn can_river_step(
		&mut self,
		cand: (i32, i32),
		parent: (i32, i32),
		coast_run: usize,
		landmass: &HashSet<(i32, i32)>,
		tree: &HashMap<(i32, i32), u8>,
		committed: &HashMap<(i32, i32), u8>,
	) -> bool {
		if !landmass.contains(&cand)
			|| self.water_mask(cand.0, cand.1) != 0
			|| self.corner_nick_mask(cand.0, cand.1, 0) != 0
			|| self.relief_level(cand.0, cand.1) > 0
			|| committed.contains_key(&cand)
			|| tree.contains_key(&cand)
		{
			return false;
		}
		if self.coastal_ring(cand.0, cand.1) <= 2 && coast_run >= 2 {
			return false;
		}
		for &(dq, dr) in &HEX_DIRS {
			let nb = (cand.0 + dq, cand.1 + dr);
			if nb != parent && (committed.contains_key(&nb) || tree.contains_key(&nb)) {
				return false;
			}
		}
		true
	}

	/// Install the hand-authored reference river graph (see
	/// `ensure_landmass_rivers`): polylines are authored inland ->
	/// offshore; shared points form junctions and distributary fans;
	/// mouths/estuary tiles derive from the paths. Land is tested per
	/// hex with `!is_water`, independent of any BFS disc.
	fn install_reference_rivers(&mut self) {
		let Some(def) = self.params.reference.clone() else { return };
		let mut committed: HashMap<(i32, i32), u8> = HashMap::new();
		let mut mouths: Vec<((i32, i32), usize)> = Vec::new();
		for river in &def.rivers {
			let mut path: Vec<(i32, i32)> = Vec::new();
			for w in river.points.windows(2) {
				let (ax, az) = (w[0][0], w[0][1]);
				let (bx, bz) = (w[1][0], w[1][1]);
				let len = ((bx - ax).powi(2) + (bz - az).powi(2)).sqrt();
				let steps = ((len / 0.3).ceil() as i32).max(1);
				for i in 0..=steps {
					let h = world_to_nearest_hex(ax + (bx - ax) * i as f64 / steps as f64, az + (bz - az) * i as f64 / steps as f64);
					if path.last() != Some(&h) {
						path.push(h);
					}
				}
			}
			for w in path.windows(2) {
				let (a, b) = (w[0], w[1]);
				if self.is_water(a.0, a.1) || self.is_water(b.0, b.1) {
					continue;
				}
				if let Some(d) = HEX_DIRS.iter().position(|&(dq, dr)| (a.0 + dq, a.1 + dr) == b) {
					*committed.entry(a).or_insert(0) |= 1u8 << d;
					*committed.entry(b).or_insert(0) |= 1u8 << ((d + 3) % 6);
				}
			}
			if let Some(mi) = path.iter().position(|h| self.is_water(h.0, h.1)) {
				if mi >= 2 {
					let mouth = path[mi - 1];
					let prev = path[mi - 2];
					if let Some(d) = HEX_DIRS.iter().position(|&(dq, dr)| (mouth.0 + dq, mouth.1 + dr) == prev)
						&& !mouths.iter().any(|&(m, _)| m == mouth)
					{
						mouths.push((mouth, d));
					}
				}
			}
		}
		for &(m, idir) in &mouths {
			self.mouth_tiles.insert(m);
			self.mouth_dirs.insert(m, idir);
			let mut cur = (m.0 + HEX_DIRS[idir].0, m.1 + HEX_DIRS[idir].1);
			let mut from = (idir + 3) % 6;
			for _ in 0..4 {
				let Some(&mask) = committed.get(&cur) else { break };
				if river_bit_count(mask) != 2 {
					break;
				}
				self.estuary_tiles.insert(cur);
				let Some(nd) = (0..6).find(|&d| d != from && (mask >> d) & 1 != 0) else { break };
				cur = (cur.0 + HEX_DIRS[nd].0, cur.1 + HEX_DIRS[nd].1);
				from = (nd + 3) % 6;
			}
		}
		for (&coord, &mask) in &committed {
			self.river_masks.insert(coord, mask);
		}
		self.rebuild_mud_segments();
	}

	fn ensure_landmass_rivers(&mut self, start_q: i32, start_r: i32) {
		if self.river_masks.contains_key(&(start_q, start_r)) || self.is_water(start_q, start_r) {
			return;
		}

		// Reference layout: install the hand-authored river graph once,
		// testing land by `!is_water` per hex. (Routing through the BFS
		// landmass below would cap coverage at a 4096-hex disc, making
		// long authored stem/tributary lines register false mouths where
		// they exit the disc.)
		if self.params.layout == WorldLayout::Reference {
			if self.reference_rivers_installed {
				return;
			}
			self.reference_rivers_installed = true;
			self.install_reference_rivers();
			return;
		}

		const MAX_LANDMASS_CELLS: usize = 4096;
		const MIN_INLAND_FOR_RIVER: usize = 12;
		const MIN_MOUTH_SPACING: i32 = 14;
		const MIN_RIVER_TILES: usize = 4;
		const MAX_RIVER_DEPTH: usize = 14;
		const MIN_HEADWATER_DEPTH: usize = 3;

		let mut landmass = HashSet::new();
		let mut queue = VecDeque::new();
		landmass.insert((start_q, start_r));
		queue.push_back((start_q, start_r));

		while let Some((q, r)) = queue.pop_front() {
			for &(dq, dr) in &HEX_DIRS {
				let n = (q + dq, r + dr);
				if !landmass.contains(&n) && !self.river_masks.contains_key(&n) && !self.is_water(n.0, n.1) {
					if landmass.len() >= MAX_LANDMASS_CELLS {
						break;
					}
					landmass.insert(n);
					queue.push_back(n);
				}
			}
		}

		let mut inland_count = 0usize;
		let mut mouth_candidates: Vec<((i32, i32), usize, u64)> = Vec::new();
		for &(q, r) in &landmass {
			let wm = self.water_mask(q, r);
			if wm == 0 {
				inland_count += 1;
			} else if self.corner_nick_mask(q, r, wm) == 0 {
				for dir in 0..6 {
					if bab_mouth_candidate(wm, dir) {
						let (dq, dr) = HEX_DIRS[dir];
						let n = (q + dq, r + dr);
						if landmass.contains(&n) && self.water_mask(n.0, n.1) == 0 {
							let prio = hash_2d(q, r, self.params.seed ^ 0x5249_5645);
							mouth_candidates.push(((q, r), dir, prio));
						}
						break;
					}
				}
			}
		}

		let mut committed_rivers: HashMap<(i32, i32), u8> = HashMap::new();
		if inland_count >= MIN_INLAND_FOR_RIVER && !mouth_candidates.is_empty() {
			mouth_candidates.sort_by_key(|&(coord, _, prio)| (prio, coord));
			let mut active_mouths: Vec<(i32, i32)> = Vec::new();

			let hex_dist = |q1: i32, r1: i32, q2: i32, r2: i32| -> i32 { (q1 - q2).abs().max((r1 - r2).abs()).max(((q1 + r1) - (q2 + r2)).abs()) };

			for &(mouth, inland_dir, prio) in &mouth_candidates {
				if ((prio >> 16) % 100) >= 60 {
					continue;
				}
				if active_mouths.iter().any(|&(aq, ar)| hex_dist(mouth.0, mouth.1, aq, ar) < MIN_MOUTH_SPACING) {
					continue;
				}

				let (dq, dr) = HEX_DIRS[inland_dir];
				let first = (mouth.0 + dq, mouth.1 + dr);
				let empty_tree = HashMap::new();
				if !self.can_river_step(first, mouth, 0, &landmass, &empty_tree, &committed_rivers) {
					continue;
				}

				let mut tree: HashMap<(i32, i32), u8> = HashMap::new();
				tree.insert(mouth, 1u8 << inland_dir);
				let first_down = (inland_dir + 3) % 6;
				tree.insert(first, 1u8 << first_down);
				let first_coast_run = if self.coastal_ring(first.0, first.1) <= 2 { 1 } else { 0 };

				let mut tips = VecDeque::new();
				tips.push_back((first, first_down, 1usize, first_coast_run));

				while let Some(((tq, tr), t_down, depth, coast_run)) = tips.pop_front() {
					if depth >= MAX_RIVER_DEPTH {
						continue;
					}
					let h = hash_2d(tq, tr, self.params.seed ^ (depth as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
					if depth >= MIN_HEADWATER_DEPTH && (h % 100) < 28 {
						continue;
					}

					if depth >= 2 && ((h >> 8) % 100) < 12 {
						let up1 = (t_down + 2) % 6;
						let up2 = (t_down + 4) % 6;
						let n1 = (tq + HEX_DIRS[up1].0, tr + HEX_DIRS[up1].1);
						let n2 = (tq + HEX_DIRS[up2].0, tr + HEX_DIRS[up2].1);
						if self.can_river_step(n1, (tq, tr), coast_run, &landmass, &tree, &committed_rivers)
							&& self.can_river_step(n2, (tq, tr), coast_run, &landmass, &tree, &committed_rivers)
						{
							*tree.get_mut(&(tq, tr)).unwrap() |= (1u8 << up1) | (1u8 << up2);
							let d1 = (up1 + 3) % 6;
							let d2 = (up2 + 3) % 6;
							tree.insert(n1, 1u8 << d1);
							tree.insert(n2, 1u8 << d2);
							let cr1 = if self.coastal_ring(n1.0, n1.1) <= 2 { coast_run + 1 } else { 0 };
							let cr2 = if self.coastal_ring(n2.0, n2.1) <= 2 { coast_run + 1 } else { 0 };
							tips.push_back((n1, d1, depth + 1, cr1));
							tips.push_back((n2, d2, depth + 1, cr2));
							continue;
						}
					}

					let straight_dir = (t_down + 3) % 6;
					let mut best: Option<(usize, (i32, i32), f64)> = None;
					for up_dir in 0..6 {
						if up_dir == t_down {
							continue;
						}
						let n = (tq + HEX_DIRS[up_dir].0, tr + HEX_DIRS[up_dir].1);
						if !self.can_river_step(n, (tq, tr), coast_run, &landmass, &tree, &committed_rivers) {
							continue;
						}
						let elev = self.upland_elev(n.0, n.1);
						let d_raw = (up_dir as i32 - straight_dir as i32).rem_euclid(6);
						let turn = d_raw.min(6 - d_raw);
						let turn_bonus = match turn {
							0 => 0.18,
							1 => 0.10,
							_ => 0.,
						};
						let inland_bonus = if self.coastal_ring(n.0, n.1) >= 3 { 0.50 } else { -0.50 };
						let jitter = ((hash_2d(n.0, n.1, self.params.seed ^ 0x4C) & 0xFFFF) as f64 / 65535.) * 0.12;
						let score = elev + turn_bonus + inland_bonus + jitter;
						if best.is_none_or(|(_, _, bs)| score > bs) {
							best = Some((up_dir, n, score));
						}
					}

					if let Some((best_dir, best_n, _)) = best {
						*tree.get_mut(&(tq, tr)).unwrap() |= 1u8 << best_dir;
						let d = (best_dir + 3) % 6;
						tree.insert(best_n, 1u8 << d);
						let next_cr = if self.coastal_ring(best_n.0, best_n.1) <= 2 { coast_run + 1 } else { 0 };
						tips.push_back((best_n, d, depth + 1, next_cr));
					}
				}

				// Wide delta fan: from the estuary reach just upstream of
				// the mouth, branch up to two short distributaries to
				// additional sea outlets, so the river mouths as a fan
				// across a mudflat delta instead of one long inlet
				// ending at a single outlet. The bab catalogue covers
				// the split tiles (degree-3 estuary triples) and the
				// per-outlet bay mouths; branches keep one-hex
				// separation from the existing network (can_river_step
				// adjacency rule) so mudflat bars stay between channels.
				let mut network_mouths: Vec<((i32, i32), usize)> = vec![(mouth, inland_dir)];
				{
					let mut reach: Vec<(i32, i32)> = Vec::new();
					{
						let mut cur = (mouth.0 + HEX_DIRS[inland_dir].0, mouth.1 + HEX_DIRS[inland_dir].1);
						let mut from_dir = (inland_dir + 3) % 6;
						for _ in 0..4 {
							let Some(&mask) = tree.get(&cur) else { break };
							if river_bit_count(mask) != 2 {
								break;
							}
							reach.push(cur);
							let Some(next_dir) = (0..6).find(|&d| d != from_dir && (mask >> d) & 1 != 0) else { break };
							cur = (cur.0 + HEX_DIRS[next_dir].0, cur.1 + HEX_DIRS[next_dir].1);
							from_dir = (next_dir + 3) % 6;
						}
					}
					let separated = |cand: (i32, i32), parent: (i32, i32), path: &[(i32, i32)], tree: &HashMap<(i32, i32), u8>, committed: &HashMap<(i32, i32), u8>| {
						HEX_DIRS.iter().all(|&(dq, dr)| {
							let nb = (cand.0 + dq, cand.1 + dr);
							nb == parent || (!tree.contains_key(&nb) && !committed.contains_key(&nb) && !path.contains(&nb))
						})
					};
					let mut made = 0usize;
					for &split in reach.iter().skip(1) {
						if made >= 2 {
							break;
						}
						if tree.get(&split).map_or(true, |&m| river_bit_count(m) != 2) {
							continue;
						}
						let mut path: Vec<(i32, i32)> = vec![split];
						let mut cur = split;
						let mut found: Option<((i32, i32), usize)> = None;
						for _step in 0..3 {
							let mut finishers: Vec<((i32, i32), usize, i32)> = Vec::new();
							let mut best_mid: Option<((i32, i32), u8, f64)> = None;
							for dir in 0..6 {
								let n = (cur.0 + HEX_DIRS[dir].0, cur.1 + HEX_DIRS[dir].1);
								if path.contains(&n) || !landmass.contains(&n) {
									continue;
								}
								let wm = self.water_mask(n.0, n.1);
								if wm != 0
									&& self.water_mask(cur.0, cur.1) == 0
									&& self.corner_nick_mask(n.0, n.1, wm) == 0
									&& self.relief_level(n.0, n.1) == 0
									&& !tree.contains_key(&n)
									&& !committed_rivers.contains_key(&n)
									&& bab_delta_mouth_candidate(wm, (dir + 3) % 6)
									&& separated(n, cur, &path, &tree, &committed_rivers)
								{
									let spread = network_mouths.iter().map(|&(mc, _)| hex_dist(n.0, n.1, mc.0, mc.1)).min().unwrap_or(99);
									if spread >= 2 {
										finishers.push((n, (dir + 3) % 6, spread));
									}
									continue;
								}
								if self.can_river_step(n, cur, 0, &landmass, &tree, &committed_rivers) && separated(n, cur, &path, &tree, &committed_rivers) {
									let cand = (n, self.coastal_ring(n.0, n.1), self.upland_elev(n.0, n.1));
									if best_mid.map_or(true, |(_, br, be)| (cand.1, cand.2) < (br, be)) {
										best_mid = Some(cand);
									}
								}
							}
							if let Some((mtile, inland_back)) = finishers.iter().max_by_key(|f| f.2).map(|f| (f.0, f.1)) {
								path.push(mtile);
								found = Some((mtile, inland_back));
								break;
							}
							match best_mid {
								Some((n, _, _)) => {
									path.push(n);
									cur = n;
								}
								None => break,
							}
						}
						if let Some((mtile, inland_back)) = found {
							for w in path.windows(2) {
								let (a, b) = (w[0], w[1]);
								let d_ab = (0..6).find(|&d| (a.0 + HEX_DIRS[d].0, a.1 + HEX_DIRS[d].1) == b).unwrap();
								*tree.entry(a).or_insert(0) |= 1u8 << d_ab;
								*tree.entry(b).or_insert(0) |= 1u8 << ((d_ab + 3) % 6);
							}
							network_mouths.push((mtile, inland_back));
							made += 1;
						}
					}
				}

				if tree.len() >= MIN_RIVER_TILES {
					// Mark up to four degree-2 tiles upstream of each
					// mouth as estuary approach tiles (wide mudflat
					// channel); the walk stops at delta split tiles.
					for &(mcoord, mdir) in &network_mouths {
						let mut cur = (mcoord.0 + HEX_DIRS[mdir].0, mcoord.1 + HEX_DIRS[mdir].1);
						let mut from_dir = (mdir + 3) % 6;
						for _ in 0..4 {
							let Some(&mask) = tree.get(&cur) else { break };
							if river_bit_count(mask) != 2 {
								break;
							}
							self.estuary_tiles.insert(cur);
							let Some(next_dir) = (0..6).find(|&d| d != from_dir && (mask >> d) & 1 != 0) else { break };
							cur = (cur.0 + HEX_DIRS[next_dir].0, cur.1 + HEX_DIRS[next_dir].1);
							from_dir = (next_dir + 3) % 6;
						}
					}
					active_mouths.push(mouth);
					for &(mcoord, mdir) in &network_mouths {
						self.mouth_tiles.insert(mcoord);
						self.mouth_dirs.insert(mcoord, mdir);
					}
					committed_rivers.extend(tree);
				}
			}
		}

		for coord in landmass {
			let mask = committed_rivers.get(&coord).copied().unwrap_or(0);
			self.river_masks.insert(coord, mask);
		}
		self.rebuild_mud_segments();
	}

	fn resolved_river_mask(&mut self, q: i32, r: i32) -> u8 {
		if self.is_water(q, r) {
			return 0;
		}
		self.ensure_landmass_rivers(q, r);
		self.river_masks.get(&(q, r)).copied().unwrap_or(0)
	}

	fn is_inland_flat(&self, q: i32, r: i32) -> bool {
		!self.is_water(q, r) && self.water_mask(q, r) == 0 && self.corner_nick_mask(q, r, 0) == 0
	}

	fn raw_relief_level(&mut self, q: i32, r: i32) -> u8 {
		if let Some(&lvl) = self.raw_relief_levels.get(&(q, r)) {
			return lvl;
		}
		// Reference delta plain is flat; fbm relief
		// patches would step against coastal tiles at the shoreline.
		if self.params.layout == WorldLayout::Reference {
			self.raw_relief_levels.insert((q, r), 0);
			return 0;
		}
		let lvl = if !self.is_inland_flat(q, r) || HEX_DIRS.iter().any(|&(dq, dr)| !self.is_inland_flat(q + dq, r + dr)) {
			0
		} else {
			let (wx, wz) = hex_to_world(q, r);
			let h = fbm2(wx * 0.042 + 17.3, wz * 0.042 - 11.7, self.params.seed ^ 0x4849_4748, 3);
			let elev = (h - 0.01) * 3.0 * self.params.relief_amplitude.max(0.);
			if elev <= 0. {
				0
			} else if elev <= 0.42 {
				1
			} else if elev <= 0.84 {
				2
			} else {
				3
			}
		};
		self.raw_relief_levels.insert((q, r), lvl);
		lvl
	}

	fn lipschitz_relief_level(&mut self, q: i32, r: i32) -> u8 {
		const MAX_RELIEF_LEVEL: i32 = 3;
		let mut best = MAX_RELIEF_LEVEL as u8;
		for dq in -MAX_RELIEF_LEVEL..=MAX_RELIEF_LEVEL {
			let r_lo = (-MAX_RELIEF_LEVEL).max(-dq - MAX_RELIEF_LEVEL);
			let r_hi = MAX_RELIEF_LEVEL.min(-dq + MAX_RELIEF_LEVEL);
			for dr in r_lo..=r_hi {
				let dist = dq.abs().max(dr.abs()).max((dq + dr).abs()) as u8;
				let raw = self.raw_relief_level(q + dq, r + dr);
				best = best.min(raw.saturating_add(dist));
			}
		}
		best
	}

	fn relief_level(&mut self, q: i32, r: i32) -> u8 {
		if let Some(&lvl) = self.relief_levels.get(&(q, r)) {
			return lvl;
		}
		let lip = self.lipschitz_relief_level(q, r);
		let lvl = if lip == 0 {
			0
		} else if HEX_DIRS.iter().any(|&(dq, dr)| self.lipschitz_relief_level(q + dq, r + dr) >= lip) {
			lip
		} else {
			lip - 1
		};
		self.relief_levels.insert((q, r), lvl);
		lvl
	}

	fn is_mudzone_hex(&mut self, q: i32, r: i32) -> bool {
		if self.is_water(q, r) || self.resolved_river_mask(q, r) != 0 {
			return false;
		}
		HEX_DIRS.iter().any(|&(dq, dr)| self.estuary_tiles.contains(&(q + dq, r + dr)) || self.mouth_tiles.contains(&(q + dq, r + dr)))
	}

	fn is_sabkha_hex(&mut self, q: i32, r: i32) -> bool {
		if self.is_water(q, r) || self.resolved_river_mask(q, r) != 0 || self.is_mudzone_hex(q, r) {
			return false;
		}
		HEX_DIRS.iter().any(|&(dq, dr)| self.is_mudzone_hex(q + dq, r + dr))
	}

	fn bab_zone_flags(&mut self, q: i32, r: i32, river_mask: u8) -> (bool, bool, bool, bool, bool) {
		let is_est = self.estuary_tiles.contains(&(q, r));
		let is_mouth = self.mouth_tiles.contains(&(q, r));
		let is_river = river_mask != 0;
		let mudzone = !is_est && !is_mouth && !is_river && self.is_mudzone_hex(q, r);
		let sabkha = !is_est && !is_mouth && !is_river && !mudzone && self.is_sabkha_hex(q, r);
		(is_est, is_mouth, is_river, mudzone, sabkha)
	}

	/// Whether hex `n` will actually resolve as a bab tile: hard zones
	/// (estuary/mouth/river/mudzone) always do via fallback; sabkha-only
	/// hexes only when a tier-0 archetype exists for their derived
	/// signature. Used to predict neighbour rim heights during derivation.
	fn neighbour_will_be_bab(&mut self, n: (i32, i32), depth: u32) -> bool {
		if self.relief_level(n.0, n.1) > 0 {
			return false;
		}
		let n_river_mask = self.resolved_river_mask(n.0, n.1);
		let (is_est, is_mouth, is_river, mudzone, sabkha) = self.bab_zone_flags(n.0, n.1, n_river_mask);
		if is_est || is_mouth || is_river || mudzone {
			return true;
		}
		if !sabkha {
			return false;
		}
		let n_edge_mask = self.water_mask(n.0, n.1);
		let (derived, _) = self.derive_bab_states(n.0, n.1, n_edge_mask, n_river_mask, is_est, is_mouth, mudzone, sabkha, depth);
		resolve_bab_variant(derived, 0).is_some() || resolve_bab_tier0(derived, 0).is_some()
	}

	/// Derive edge states for one hex. At depth > 0, edges toward
	/// neighbours that will not resolve as bab derive L (their datum
	/// rims) and are marked must-match for fallback; depth 0 is the
	/// plain zone rule (used for neighbour prediction).
	#[allow(clippy::too_many_arguments)]
	fn derive_bab_states(
		&mut self,
		q: i32,
		r: i32,
		edge_mask: u8,
		river_mask: u8,
		is_est: bool,
		is_mouth: bool,
		mudzone: bool,
		sabkha: bool,
		depth: u32,
	) -> ([u8; 6], u8) {
		let mut states = [0u8; 6];
		let mut must_match: u8 = 0;
		for (e, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
			let n = (q + dq, r + dr);
			states[e] = if (edge_mask >> e) & 1 != 0 {
				5
			} else if (river_mask >> e) & 1 != 0 {
				must_match |= 1 << e;
				if is_est || is_mouth || self.estuary_tiles.contains(&n) || self.mouth_tiles.contains(&n) { 4 } else { 3 }
			} else {
				let n_mud = self.is_mudzone_hex(n.0, n.1);
				let n_sab = !n_mud && self.is_sabkha_hex(n.0, n.1);
				let n_bab = depth == 0 || self.neighbour_will_be_bab(n, depth - 1);
				if depth > 0 && !n_bab {
					must_match |= 1 << e;
				}
				let est_ctx = is_est || is_mouth || self.estuary_tiles.contains(&n) || self.mouth_tiles.contains(&n);
				if est_ctx && n_bab { 2 } else if mudzone && n_mud && n_bab { 2 } else if n_bab && (mudzone || n_mud || sabkha || n_sab) { 1 } else { 0 }
			};
		}
		(states, must_match)
	}

	/// Derive Bab-el-Mandeb edge states symmetrically from classifications
	/// (shared edges always agree from both sides) and resolve an archetype.
	fn resolve_bab_hex(&mut self, q: i32, r: i32, edge_mask: u8, river_mask: u8, lvl: u8) -> Option<(usize, usize)> {
		let (is_est, is_mouth, is_river, mudzone, sabkha) = self.bab_zone_flags(q, r, river_mask);
		if !(is_est || is_mouth || is_river || mudzone || sabkha) {
			return None;
		}
		// Bab tiles are flat-datum (y=0): relief tiers belong to slope
		// variants, so bab resolution requires level 0 for every zone.
		if lvl > 0 {
			return None;
		}
		let (states, must_match) = self.derive_bab_states(q, r, edge_mask, river_mask, is_est, is_mouth, mudzone, sabkha, 2);
		self.bab_derived.insert((q, r), states);
		let roll = (hash_2d(q, r, self.params.seed ^ 0xBAB5) % 100) as u8;
		if let Some(res) = resolve_bab_variant(states, roll) {
			return Some(res);
		}
		// Hard zones (channel/estuary/mouth/mudzone) always resolve (tiered
		// fallback preserves sea+channel masks); sabkha-only hexes fall
		// through to dualblob/slope instead of breaking coastal connectivity.
		// Fallback placement is never silent: warn with the flipped
		// edges and record the hex for world-map export/tools.
		let resolved = if is_est || is_mouth || is_river || mudzone {
			Some(resolve_bab_fallback(states, must_match))
		} else {
			resolve_bab_tier0(states, must_match)
		};
		if let Some((variant_index, yaw_index)) = resolved {
			let canon = CANONICAL_BAB_SPECS[variant_index - BAB_VARIANT_START].1;
			let placed = bab_rotate_states(canon, yaw_index);
			let flips: Vec<usize> = (0..6).filter(|&e| placed[e] != states[e]).collect();
			eprintln!("BAB-FALLBACK ({q},{r}) derived={states:?} -> var {variant_index} yaw {yaw_index} flips={flips:?}");
			self.fallback_hexes.insert((q, r));
		}
		resolved
	}

	fn resolve_tile(&mut self, q: i32, r: i32) -> (usize, usize) {
		if let Some(&resolved) = self.resolved_tiles.get(&(q, r)) {
			return resolved;
		}
		let h = hash_2d(q, r, self.params.seed);
		let pick = h as usize;
		let resolved = if self.is_water(q, r) {
			resolve_dual_blob_variant(63, 63, pick)
		} else {
			let edge_mask = self.water_mask(q, r);
			let river_mask = self.resolved_river_mask(q, r);
			let vert_mask = super::adjacent_water_vertex_mask(edge_mask) | self.corner_nick_mask(q, r, edge_mask);
			let lvl_bab = self.relief_level(q, r);
			{
				if let Some(res) = self.resolve_bab_hex(q, r, edge_mask, river_mask, lvl_bab) {
					self.resolved_tiles.insert((q, r), res);
					return res;
				}
			}
			if edge_mask == 0 && vert_mask == 0 {
				let lvl = lvl_bab;
				if lvl > 0 {
					let mut low_edge_mask = 0u8;
					for (dir, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
						if self.relief_level(q + dq, r + dr) < lvl {
							low_edge_mask |= 1 << dir;
						}
					}
					if low_edge_mask != 0 {
						let low_vert_mask = super::adjacent_water_vertex_mask(low_edge_mask);
						if let Some(res) = super::resolve_slope_variant(low_edge_mask, low_vert_mask) {
							self.resolved_tiles.insert((q, r), res);
							return res;
						}
					}
				}
				// Distance-to-coast zonation across FULL_LAND_VARIANTS:
				// [0]=db_02_full_land, [1]=grove, [2]=meadow, [3]=tallgrass
				let roll = ((h >> 32) % 100) as u8;
				let ring = self.coastal_ring(q, r);
				let land_idx = match ring {
					1 => {
						if roll < 42 {
							1 // grove
						} else if roll < 66 {
							0 // full_land
						} else if roll < 86 {
							2 // meadow
						} else {
							3 // tallgrass
						}
					},
					2 => {
						if roll < 28 {
							1 // grove
						} else if roll < 56 {
							2 // meadow
						} else if roll < 82 {
							3 // tallgrass
						} else {
							0 // full_land
						}
					},
					_ => {
						if roll < 28 {
							0 // full_land
						} else if roll < 58 {
							3 // tallgrass
						} else if roll < 86 {
							2 // meadow
						} else {
							1 // grove
						}
					},
				};
				let yaw = (pick % 6) * FULL_LAND_VARIANTS.len();
				resolve_dual_blob_variant(0, 0, yaw + land_idx)
			} else {
				resolve_dual_blob_variant(edge_mask, vert_mask, pick)
			}
		};
		self.resolved_tiles.insert((q, r), resolved);
		resolved
	}

	fn resolve_cell(&mut self, q: i32, r: i32) -> HexCell {
		let sqrt3 = 3f32.sqrt();
		let x = sqrt3 * (q as f32 + r as f32 * 0.5);
		let z = -1.5 * r as f32;
		let (variant_index, yaw_index) = self.resolve_tile(q, r);
		let lvl = self.relief_level(q, r);
		let y = if (SLOPE_VARIANT_START..SLOPE_VARIANT_START + SLOPE_VARIANT_COUNT).contains(&variant_index) {
			(lvl.saturating_sub(1) as f32) * super::SLOPE_STEP_H_WORLD
		} else if FULL_LAND_VARIANTS.contains(&variant_index) {
			(lvl as f32) * super::SLOPE_STEP_H_WORLD
		} else {
			0.
		};

		HexCell { q, r, world_pos: [x, y, z], variant_index, yaw_index, caster_height: 1., decal_slice: 0 }
	}

	fn tree_candidate(&self, gx: i32, gz: i32) -> Option<(f64, f64, u64)> {
		let p = &self.params;
		let h = hash_2d(gx, gz, p.seed ^ 0x5452_4545);
		let jx = ((h & 0xFFFF_FFFF) as f64) / 4_294_967_296.;
		let jz = (((h >> 32) & 0xFFFF_FFFF) as f64) / 4_294_967_296.;
		let (wx, wz) = grid_to_world(gx as f64 + jx, gz as f64 + jz, p.acacia_cell_size(), TREE_GRID_ANGLE);

		// Smooth multi-scale forest density: broad groves/clearings + local clumps.
		let broad = fbm2(wx * p.acacia_broad_scale + 31.7, wz * p.acacia_broad_scale - 19.3, p.seed ^ 0xF1, 2);
		let clump = fbm2(wx * p.acacia_clump_scale - 13.1, wz * p.acacia_clump_scale + 27.4, p.seed ^ 0xF2, 2);
		let combined = broad * 0.72 + clump * 0.28;
		let t = ((combined + 0.16) / 0.55).clamp(0., 1.);
		let survival_prob = t * t * p.acacia_density.clamp(0., 1.);

		let h2 = splitmix64(h ^ 0xD6E8_FEB8_6659_FD93);
		let u_thin = ((h2 & 0xFFFF_FFFF) as f64) / 4_294_967_296.;
		if u_thin >= survival_prob {
			return None;
		}
		let prio = splitmix64(h2);
		Some((wx, wz, prio))
	}

	/// Raw mangrove grid candidate (position, priority, thinning roll,
	/// clump survival probability) before density thinning. Shared by the
	/// standard coastal pass and the boosted river/mouth mud-bank pass so
	/// both use one global candidate grid (spacing stays consistent).
	fn mangrove_candidate_raw(&self, gx: i32, gz: i32) -> (f64, f64, u64, f64, f64, f64) {
		let p = &self.params;
		let h = hash_2d(gx, gz, p.seed ^ 0x4D4E_4752);
		let jx = ((h & 0xFFFF_FFFF) as f64) / 4_294_967_296.;
		let jz = (((h >> 32) & 0xFFFF_FFFF) as f64) / 4_294_967_296.;
		let (wx, wz) = grid_to_world(gx as f64 + jx, gz as f64 + jz, p.mangrove_cell_size(), MANGROVE_GRID_ANGLE);

		let macro_clump = fbm2(wx * p.mangrove_macro_scale + 1.4, wz * p.mangrove_macro_scale - 0.9, p.seed ^ 0xA9, 2);
		let micro_clump = fbm2(wx * p.mangrove_micro_scale - 2.1, wz * p.mangrove_micro_scale + 1.7, p.seed ^ 0xB7, 2);
		let combined = macro_clump * 0.65 + micro_clump * 0.35;
		let t = ((combined + 0.25) / 0.70).clamp(0., 1.);
		let d_min = p.mangrove_density_min.clamp(0., 1.);
		let d_max = p.mangrove_density_max.clamp(d_min, 1.);
		let survival_prob = lerp(d_min, d_max, t);

		let h2 = splitmix64(h ^ 0x9E37_79B9_7F4A_7C15);
		let u_thin = ((h2 & 0xFFFF_FFFF) as f64) / 4_294_967_296.;
		let prio = splitmix64(h2);
		(wx, wz, prio, u_thin, survival_prob, t)
	}

	fn valid_ground_cover_candidate(&mut self, gx: i32, gz: i32) -> Option<(f64, f64, u64, ())> {
		let h = hash_2d(gx, gz, self.params.seed ^ 0x4743_4F56);
		let jx = ((h & 0xFFFF_FFFF) as f64) / 4_294_967_296.;
		let jz = (((h >> 32) & 0xFFFF_FFFF) as f64) / 4_294_967_296.;
		let (wx, wz) = grid_to_world(gx as f64 + jx, gz as f64 + jz, 1.65, GROUND_COVER_GRID_ANGLE);
		let (nq, nr) = world_to_nearest_hex(wx, wz);
		let (variant_index, _) = self.resolve_tile(nq, nr);
		if !FULL_LAND_VARIANTS.contains(&variant_index) {
			return None;
		}
		Some((wx, wz, splitmix64(h ^ 0xD6E8_FEB8_6659_FD93), ()))
	}

	fn valid_acacia_candidate(&mut self, gx: i32, gz: i32) -> Option<(f64, f64, u64, ())> {
		let (wx, wz, prio) = self.tree_candidate(gx, gz)?;
		let (nq, nr) = world_to_nearest_hex(wx, wz);
		let (variant_index, _) = self.resolve_tile(nq, nr);
		if !FULL_LAND_VARIANTS.contains(&variant_index) {
			return None;
		}
		Some((wx, wz, prio, ()))
	}

	fn coastal_surface_glb_y(&self, q: i32, r: i32, variant_index: usize, yaw_index: usize, wx: f64, wz: f64) -> f64 {
		let (edge_mask, vert_mask) = CANONICAL_DUAL_BLOB_SPECS[variant_index];
		let tile_seed = 1 + edge_mask as u64 * 137 + vert_mask as u64 * 251;
		let (lx, lz) = tile_local_glb(q, r, yaw_index, wx, wz);
		dual_blob_height(tile_seed, lx, lz, edge_mask, vert_mask, GLB_APOTHEM)
	}

	fn bab_surface_glb_y(&self, q: i32, r: i32, variant_index: usize, yaw_index: usize, wx: f64, wz: f64) -> f64 {
		let (_, canon, bow) = CANONICAL_BAB_SPECS[variant_index - BAB_VARIANT_START];
		// 47 is ulam's default `seed`; bab tile_seed = seed + s0*31 + s1*37 + s2*41 + s3*43 + s4*47 + s5*53 + 1103.
		let tile_seed = 47
			+ canon[0] as u64 * 31
			+ canon[1] as u64 * 37
			+ canon[2] as u64 * 41
			+ canon[3] as u64 * 43
			+ canon[4] as u64 * 47
			+ canon[5] as u64 * 53
			+ 1103;
		let (lx, lz) = tile_local_glb(q, r, yaw_index, wx, wz);
		bob_height_mirror(tile_seed, lx, lz, canon, bow as f64, GLB_APOTHEM)
	}

	fn valid_mangrove_candidate(&mut self, gx: i32, gz: i32) -> Option<(f64, f64, u64, f64)> {
		let (wx, wz, prio, u_thin, survival, clump_t) = self.mangrove_candidate_raw(gx, gz);
		let (nq, nr) = world_to_nearest_hex(wx, wz);
		let (variant_index, yaw_index) = self.resolve_tile(nq, nr);
		// Mangroves grow only in inlets/deltas — never along exposed
		// shorelines: candidates must be on estuary/mouth waterfront
		// (dualblob or bab), an inland river hex, or a mudzone hex
		// (mudzone hexes are waterfront by definition). River inlets
		// get boosted survival on their mud-bank height windows.
		let waterfront = self.estuary_tiles.contains(&(nq, nr))
			|| self.mouth_tiles.contains(&(nq, nr))
			|| HEX_DIRS.iter().any(|&(dq, dr)| self.estuary_tiles.contains(&(nq + dq, nr + dr)) || self.mouth_tiles.contains(&(nq + dq, nr + dr)));
		let (py_glb, min_h, max_h, boost) = if (2..CANONICAL_DUAL_BLOB_SPECS.len()).contains(&variant_index) {
			if !waterfront {
				return None;
			}
			(
				self.coastal_surface_glb_y(nq, nr, variant_index, yaw_index, wx, wz),
				self.params.mangrove_min_height,
				self.params.mangrove_max_height,
				1.0,
			)
		} else if (BAB_VARIANT_START..BAB_VARIANT_START + BAB_VARIANT_COUNT).contains(&variant_index) {
			let py_glb = self.bab_surface_glb_y(nq, nr, variant_index, yaw_index, wx, wz);
			if waterfront {
				(py_glb, 0.04, 0.20, 2.6)
			} else if self.river_masks.get(&(nq, nr)).copied().unwrap_or(0) != 0 {
				(py_glb, 0.08, 0.22, 1.7)
			} else {
				return None;
			}
		} else {
			return None;
		};
		if py_glb < min_h || py_glb > max_h {
			return None;
		}
		// Mangroves stand where the ground is muddy: gate by the same
		// world-space mud field that tints the terrain (channel beds/
		// banks + mudzone mudflats), so trees track the muddy corridor
		// instead of appearing on dry sand at bank heights. Coastal
		// dual-blob shores away from muddy inlets get no mangroves.
		let field = self.sample_water_field(wx, wz);
		let mud = self.mud_factor_from_field(wx, wz, field);
		let mud_gate = smoothstep_f64(0.08, 0.45, mud as f64);
		if mud_gate <= 0.01 {
			return None;
		}
		// Sand spits stay bare: where a reference sand bar supplies most of
		// the elevation above the base field, skip mangroves so the spit
		// reads as open sand with the grove set back behind it.
		if field.0 - self.sample_water_field_inner(wx, wz, false, true).0 > 0.18 {
			return None;
		}
		// Dry sand stays open: strong sand factor (beach face/bar tops)
		// gets no mangrove trees — groves sit on mud behind the apron.
		if self.sand_factor_from_field(wx, wz, field) > 0.55 {
			return None;
		}
		// Concentrated stands (reference): river-inlet mangroves cluster
		// in macro-clump patches instead of lining every bank; coastal
		// stands get a milder gate. Avoids boost saturation washing out
		// the clump field.
		let clustered = if (2..CANONICAL_DUAL_BLOB_SPECS.len()).contains(&variant_index) {
			0.45 + 0.55 * smoothstep_f64(0.40, 0.70, clump_t)
		} else {
			0.45 + 0.55 * smoothstep_f64(0.45, 0.75, clump_t)
		};
		if u_thin >= (survival * boost * clustered).min(1.0) {
			return None;
		}
		Some((wx, wz, prio, py_glb))
	}

	fn valid_underwater_candidate(&mut self, gx: i32, gz: i32) -> Option<(f64, f64, u64, f64)> {
		let h = hash_2d(gx, gz, self.params.seed ^ 0x5EA0_BEEF);
		let jx = ((h & 0xFFFF_FFFF) as f64) / 4_294_967_296.;
		let jz = (((h >> 32) & 0xFFFF_FFFF) as f64) / 4_294_967_296.;
		let (wx, wz) = grid_to_world(gx as f64 + jx, gz as f64 + jz, 1.05, UNDERWATER_GRID_ANGLE);
		let shelf_t = self.sample_coastal_shelf_factor(wx, wz);
		if shelf_t <= 0.22 {
			return None;
		}
		let (nq, nr) = world_to_nearest_hex(wx, wz);
		let (variant_index, yaw_index) = self.resolve_tile(nq, nr);
		let base_py = if variant_index == WATER_VARIANT_INDEX {
			GLB_BED_Y
		} else if (2..CANONICAL_DUAL_BLOB_SPECS.len()).contains(&variant_index) {
			let y = self.coastal_surface_glb_y(nq, nr, variant_index, yaw_index, wx, wz);
			if y > -0.26 {
				return None;
			}
			y
		} else {
			return None;
		};
		let submerged_t = ((-0.05 - base_py) / (-0.05 - GLB_BED_Y)).clamp(0., 1.);
		let py_glb = base_py + lerp(-0.42, 0.14, shelf_t as f64) * submerged_t;
		Some((wx, wz, splitmix64(h ^ 0xA5A5_1234_5678_9ABC), py_glb))
	}

	/// Multi-round deterministic local Poisson-disc selection over `[gx_min..=gx_max, gz_min..=gz_max]`.
	/// Each round adds candidates not blocked by any already-accepted or higher-priority undecided neighbor
	/// within `min_dist`, avoiding single-pass dead-neighbor blocking while staying order-independent.
	fn select_poisson_patch<T, F>(&mut self, gx_min: i32, gx_max: i32, gz_min: i32, gz_max: i32, min_dist: f64, mut eval_candidate: F) -> Vec<(f64, f64, u64, T)>
	where
		F: FnMut(&mut Self, i32, i32) -> Option<(f64, f64, u64, T)>,
	{
		const ROUNDS: i32 = 3;
		const UNDECIDED: u8 = 0;
		const ACCEPTED: u8 = 1;
		const REJECTED: u8 = 2;

		let pad = 2 * ROUNDS;
		let x0 = gx_min - pad;
		let z0 = gz_min - pad;
		let w = (gx_max - gx_min + 1 + 2 * pad) as usize;
		let h = (gz_max - gz_min + 1 + 2 * pad) as usize;
		let min_d2 = min_dist * min_dist;

		let mut candidates: Vec<Option<(f64, f64, u64, T)>> = Vec::with_capacity(w * h);
		let mut state: Vec<u8> = Vec::with_capacity(w * h);
		for iz in 0..h {
			for ix in 0..w {
				let c = eval_candidate(self, x0 + ix as i32, z0 + iz as i32);
				state.push(if c.is_some() { UNDECIDED } else { REJECTED });
				candidates.push(c);
			}
		}

		let mut newly_accepted = Vec::new();
		for round in 0..ROUNDS {
			let margin = 2 * (ROUNDS - 1 - round);
			let ix_start = (pad - margin) as usize;
			let ix_end = w - (pad - margin) as usize;
			let iz_start = (pad - margin) as usize;
			let iz_end = h - (pad - margin) as usize;

			newly_accepted.clear();
			for iz in iz_start..iz_end {
				for ix in ix_start..ix_end {
					let idx = iz * w + ix;
					if state[idx] != UNDECIDED {
						continue;
					}
					let (wx, wz, prio, _) = candidates[idx].as_ref().unwrap();
					let gx = x0 + ix as i32;
					let gz = z0 + iz as i32;
					let mut blocked = false;
					'nbr: for dz in -2..=2isize {
						for dx in -2..=2isize {
							if dx == 0 && dz == 0 {
								continue;
							}
							let nidx = ((iz as isize + dz) as usize) * w + (ix as isize + dx) as usize;
							if state[nidx] != UNDECIDED {
								continue;
							}
							let (nx, nz, n_prio, _) = candidates[nidx].as_ref().unwrap();
							let ddx = wx - nx;
							let ddz = wz - nz;
							if ddx * ddx + ddz * ddz < min_d2 && (*n_prio > *prio || (*n_prio == *prio && (gx + dx as i32, gz + dz as i32) > (gx, gz))) {
								blocked = true;
								break 'nbr;
							}
						}
					}
					if !blocked {
						newly_accepted.push(idx);
					}
				}
			}

			for &idx in &newly_accepted {
				state[idx] = ACCEPTED;
				let ix = idx % w;
				let iz = idx / w;
				let (wx, wz, _, _) = candidates[idx].as_ref().unwrap();
				let (wx, wz) = (*wx, *wz);
				for dz in -2..=2isize {
					for dx in -2..=2isize {
						if dx == 0 && dz == 0 {
							continue;
						}
						let nix = ix as isize + dx;
						let niz = iz as isize + dz;
						if nix < 0 || niz < 0 || nix >= w as isize || niz >= h as isize {
							continue;
						}
						let nidx = (niz as usize) * w + (nix as usize);
						if state[nidx] != UNDECIDED {
							continue;
						}
						let (nx, nz, _, _) = candidates[nidx].as_ref().unwrap();
						let ddx = wx - nx;
						let ddz = wz - nz;
						if ddx * ddx + ddz * ddz < min_d2 {
							state[nidx] = REJECTED;
						}
					}
				}
			}
		}

		let mut out = Vec::new();
		for gz in gz_min..=gz_max {
			let iz = (gz - z0) as usize;
			for gx in gx_min..=gx_max {
				let ix = (gx - x0) as usize;
				let idx = iz * w + ix;
				if state[idx] == ACCEPTED {
					if let Some(c) = candidates[idx].take() {
						out.push(c);
					}
				}
			}
		}
		out
	}

	fn full_land_surface_world_y(&self, q: i32, r: i32, tile_yaw: usize, wx: f64, wz: f64) -> f32 {
		let (cx, cz) = hex_to_world(q, r);
		let inv_scale = 1. / GLB_TO_WORLD_SCALE as f64;
		let theta = (tile_yaw as f64) * std::f64::consts::FRAC_PI_3;
		let (sin_t, cos_t) = theta.sin_cos();
		let dx = (wx - cx) * inv_scale;
		let dz = (wz - cz) * inv_scale;
		let lx = dx * cos_t + dz * sin_t;
		let lz = -dx * sin_t + dz * cos_t;
		let py_glb = dual_blob_height(0, lx, lz, 0, 0, GLB_APOTHEM);
		(py_glb as f32 + self.align_y_offset) * GLB_TO_WORLD_SCALE
	}

	fn push_cell_and_overlays(&mut self, q: i32, r: i32) {
		let cell = self.resolve_cell(q, r);
		let variant_index = cell.variant_index;
		let tile_yaw = cell.yaw_index;
		let cell_base_y = cell.world_pos[1];
		self.cells.push(cell);

		let (cx, cz) = hex_to_world(q, r);
		if FULL_LAND_VARIANTS.contains(&variant_index) {
			let cell_size = self.params.acacia_cell_size();
			let min_dist = self.params.acacia_min_dist.max(0.05);
			let (uc, vc) = world_to_grid(cx, cz, cell_size, TREE_GRID_ANGLE);
			let span = (2. / 3f64.sqrt()) / cell_size;
			let gx_min = (uc - span).floor() as i32;
			let gx_max = (uc + span).floor() as i32;
			let gz_min = (vc - span).floor() as i32;
			let gz_max = (vc + span).floor() as i32;

			let accepted = self.select_poisson_patch(gx_min, gx_max, gz_min, gz_max, min_dist, Self::valid_acacia_candidate);
			for (wx, wz, prio, ()) in accepted {
				if world_to_nearest_hex(wx, wz) != (q, r) {
					continue;
				}
				let hv = splitmix64(prio ^ 0xA24B_AED4_963E_E407);
				let kind_roll = ((hv >> 16) % 100) as u8;
				let idx = (hv >> 32) as usize;
				// Coastal transition variants favor scrub trees + coastal palms; inland favors acacias, fever trees, and baobabs
				let is_coastal_transition = variant_index == FULL_LAND_VARIANTS[1];
				let variant = if is_coastal_transition {
					if kind_roll < 32 {
						SCRUB_TREE_FEATURE_START + (idx % SCRUB_TREE_FEATURE_COUNT)
					} else if kind_roll < 62 {
						PALM_FEATURE_START + (idx % PALM_FEATURE_COUNT)
					} else if kind_roll < 82 {
						ACACIA_FEATURE_START + (idx % ACACIA_FEATURE_COUNT)
					} else if kind_roll < 90 {
						FEVER_TREE_FEATURE_START + (idx % FEVER_TREE_FEATURE_COUNT)
					} else {
						DEADWOOD_FEATURE_START + (idx % DEADWOOD_FEATURE_COUNT)
					}
				} else if kind_roll < 38 {
					ACACIA_FEATURE_START + (idx % ACACIA_FEATURE_COUNT)
				} else if kind_roll < 58 {
					FEVER_TREE_FEATURE_START + (idx % FEVER_TREE_FEATURE_COUNT)
				} else if kind_roll < 74 {
					BAOBAB_FEATURE_START + (idx % BAOBAB_FEATURE_COUNT)
				} else if kind_roll < 84 {
					PALM_FEATURE_START + (idx % PALM_FEATURE_COUNT)
				} else if kind_roll < 92 {
					SCRUB_TREE_FEATURE_START + (idx % SCRUB_TREE_FEATURE_COUNT)
				} else {
					DEADWOOD_FEATURE_START + (idx % DEADWOOD_FEATURE_COUNT)
				};
				let yaw = ((hv >> 40) as usize) % 6;
				let wy = self.full_land_surface_world_y(q, r, tile_yaw, wx, wz) + cell_base_y;
				self.cells.push(HexCell { q, r, world_pos: [wx as f32, wy, wz as f32], variant_index: variant, yaw_index: yaw, caster_height: 1., decal_slice: 0 });
			}

			// World-space ground-cover overlays (salicornia mats in swales,
			// dry tussocks inland)
			if self.params.acacia_density > 0. {
				let gc_cell_size = 1.65;
				let gc_min_dist = 1.15;
				let (guc, gvc) = world_to_grid(cx, cz, gc_cell_size, GROUND_COVER_GRID_ANGLE);
				let gc_span = (2. / 3f64.sqrt()) / gc_cell_size;
				let gc_accepted =
					self.select_poisson_patch((guc - gc_span).floor() as i32, (guc + gc_span).floor() as i32, (gvc - gc_span).floor() as i32, (gvc + gc_span).floor() as i32, gc_min_dist, Self::valid_ground_cover_candidate);
				for (wx, wz, prio, ()) in gc_accepted {
					if world_to_nearest_hex(wx, wz) != (q, r) {
						continue;
					}
					let swale = self.sample_swale_factor(wx, wz);
					let savanna = self.sample_biome_savanna_factor(wx, wz);
					let hv = splitmix64(prio ^ 0x9E37_79B9_7F4A_7C15);
					let roll = ((hv >> 16) % 100) as u8;
					let idx = (hv >> 32) as usize;
					let variant = if swale > 0.50 && roll < 68 {
						Some(SALICORNIA_MAT_FEATURE_START + (idx % SALICORNIA_MAT_FEATURE_COUNT))
					} else if swale < 0.35 && savanna > 0.52 && roll < 50 {
						Some(TUSSOCK_FEATURE_START + (idx % TUSSOCK_FEATURE_COUNT))
					} else {
						None
					};
					if let Some(variant_index) = variant {
						let yaw = ((hv >> 40) as usize) % 6;
						let wy = self.full_land_surface_world_y(q, r, tile_yaw, wx, wz) + cell_base_y;
						self.cells.push(HexCell { q, r, world_pos: [wx as f32, wy, wz as f32], variant_index, yaw_index: yaw, caster_height: 1., decal_slice: 0 });
					}
				}
			}
		} else if (2..BAB_VARIANT_START + BAB_VARIANT_COUNT).contains(&variant_index) {
			let cell_size = self.params.mangrove_cell_size();
			let min_dist = self.params.mangrove_min_dist.max(0.05);
			let (uc, vc) = world_to_grid(cx, cz, cell_size, MANGROVE_GRID_ANGLE);
			let span = (2. / 3f64.sqrt()) / cell_size;
			let gx_min = (uc - span).floor() as i32;
			let gx_max = (uc + span).floor() as i32;
			let gz_min = (vc - span).floor() as i32;
			let gz_max = (vc + span).floor() as i32;

			let accepted = self.select_poisson_patch(gx_min, gx_max, gz_min, gz_max, min_dist, Self::valid_mangrove_candidate);
			for (wx, wz, prio, py_glb) in accepted {
				if world_to_nearest_hex(wx, wz) != (q, r) {
					continue;
				}
				let wy = (py_glb as f32 + self.align_y_offset) * GLB_TO_WORLD_SCALE;
				let hv = splitmix64(prio ^ 0x5B2E_1C3A_8F0D_9417);
				let kind_roll = ((hv >> 16) % 100) as u8;
				let idx = (hv >> 32) as usize;
				let variant = if py_glb < -0.04 && kind_roll < 42 {
					MANGROVE_ISLET_FEATURE_START + (idx % MANGROVE_ISLET_FEATURE_COUNT)
				} else if kind_roll < 60 {
					MANGROVE_FEATURE_START + (idx % MANGROVE_FEATURE_COUNT)
				} else {
					MANGROVE_BUSH_FEATURE_START + (idx % MANGROVE_BUSH_FEATURE_COUNT)
				};
				let yaw = ((hv >> 40) as usize) % 6;
				self.cells.push(HexCell { q, r, world_pos: [wx as f32, wy, wz as f32], variant_index: variant, yaw_index: yaw, caster_height: 1., decal_slice: 0 });
			}
		}

		// Coastal shelf & underwater features (rocks, algae, fish schools, turtles)
		if (self.params.acacia_density > 0. || self.params.mangrove_density_max > 0.)
			&& (variant_index == WATER_VARIANT_INDEX || (2..CANONICAL_DUAL_BLOB_SPECS.len()).contains(&variant_index))
		{
			let uw_cell_size = 1.05;
			let uw_min_dist = 0.72;
			let (uuc, uvc) = world_to_grid(cx, cz, uw_cell_size, UNDERWATER_GRID_ANGLE);
			let uw_span = (2. / 3f64.sqrt()) / uw_cell_size;
			let uw_accepted = self.select_poisson_patch(
				(uuc - uw_span).floor() as i32,
				(uuc + uw_span).floor() as i32,
				(uvc - uw_span).floor() as i32,
				(uvc + uw_span).floor() as i32,
				uw_min_dist,
				Self::valid_underwater_candidate,
			);
			for (wx, wz, prio, py_glb) in uw_accepted {
				if world_to_nearest_hex(wx, wz) != (q, r) {
					continue;
				}
				let shelf = self.sample_coastal_shelf_factor(wx, wz);
				let is_near_coast = variant_index != WATER_VARIANT_INDEX || self.water_shelf_ring(q, r) == 1;
				let hv = splitmix64(prio ^ 0x3C6E_F372_FE94_F82A);
				let roll = ((hv >> 16) % 100) as u8;
				let idx = (hv >> 32) as usize;
				let variant = if is_near_coast && shelf > 0.52 && roll >= 16 && roll < 22 {
					Some(UNDERWATER_ROCK_FEATURE_START + (idx % UNDERWATER_ROCK_FEATURE_COUNT))
				} else if is_near_coast && shelf > 0.44 && roll >= 32 && roll < 46 {
					// Sargassum & Turbinaria olive-brown macroalgae clumps in sheltered shallow shelves
					Some(ALGAE_FEATURE_START + (idx % 4))
				} else if is_near_coast && shelf > 0.30 && shelf < 0.88 && roll >= 46 && roll < 58 {
					// Dwarf seagrass (Halodule / Halophila) tufts in 1-4m muddy-sand pockets
					let seagrass_count = (ALGAE_FEATURE_COUNT - 4).max(1);
					Some(ALGAE_FEATURE_START + 4 + (idx % seagrass_count))
				} else if roll >= 58 && roll < 68 {
					Some(FISH_SCHOOL_FEATURE_START + (idx % FISH_SCHOOL_FEATURE_COUNT))
				} else if shelf > 0.30 && shelf < 0.88 && roll >= 68 && roll < 78 {
					// Green sea turtles preferentially grazing over seagrass meadow shelves
					Some(SEA_TURTLE_FEATURE_START + (idx % SEA_TURTLE_FEATURE_COUNT))
				} else {
					None
				};
				if let Some( uw_variant ) = variant {
					let wy = (py_glb as f32 + self.align_y_offset) * GLB_TO_WORLD_SCALE;
					let yaw = ((hv >> 40) as usize) % 6;
					self.cells.push(HexCell { q, r, world_pos: [wx as f32, wy, wz as f32], variant_index: uw_variant, yaw_index: yaw, caster_height: 1., decal_slice: 0 });
				}
			}
		}
	}

	/// Ensure all hexes within `radius` around `(0, 0)` are generated.
	/// Returns `true` if any new cells were added.
	pub fn extend_radius(&mut self, radius: i32) -> bool {
		let mut added = false;
		for q in -radius..=radius {
			let r1 = (-radius).max(-q - radius);
			let r2 = radius.min(-q + radius);
			for r in r1..=r2 {
				if self.generated.insert((q, r)) {
					self.push_cell_and_overlays(q, r);
					added = true;
				}
			}
		}
		if added {
			self.cells.sort_by_key(|c| (-c.r, c.q));
			debug_assert_eq!(super::validate_connectivity(&self.cells), Ok(()));
		}
		added
	}

	/// Ensure all hexes visible in the current camera viewport (plus a world-space margin
	/// for tall canopies and sun shadows) are generated.
	/// Returns `true` if any new cells were added.
	pub fn extend_for_view(&mut self, width: f32, height: f32, px_per_world: f32, sin_pitch: f32, view_angle: f32, cam_off_px: [f32; 2]) -> bool {
		let px_per_world = px_per_world.max(1e-3);
		let sin_pitch = sin_pitch.max(1e-4);
		let margin_w = 5f32;

		let half_w = 0.5 * width / px_per_world;
		let half_h = 0.5 * height / (px_per_world * sin_pitch);
		let cam_wx = cam_off_px[0] / px_per_world;
		let cam_wz = cam_off_px[1] / (px_per_world * sin_pitch);

		let wx_min = cam_wx - half_w - margin_w;
		let wx_max = cam_wx + half_w + margin_w;
		let wz_min = cam_wz - half_h - margin_w;
		let wz_max = cam_wz + half_h + margin_w;

		let sqrt3 = 3f32.sqrt();
		let (sin_v, cos_v) = view_angle.sin_cos();

		let mut q_min = i32::MAX;
		let mut q_max = i32::MIN;
		let mut r_min = i32::MAX;
		let mut r_max = i32::MIN;

		for wx in [wx_min, wx_max] {
			for wz in [wz_min, wz_max] {
				let wx0 = wx * cos_v + wz * sin_v;
				let wz0 = -wx * sin_v + wz * cos_v;
				let rf = -wz0 / 1.5;
				let qf = wx0 / sqrt3 - 0.5 * rf;
				q_min = q_min.min(qf.floor() as i32 - 1);
				q_max = q_max.max(qf.ceil() as i32 + 1);
				r_min = r_min.min(rf.floor() as i32 - 1);
				r_max = r_max.max(rf.ceil() as i32 + 1);
			}
		}

		let mut added = false;
		for q in q_min..=q_max {
			for r in r_min..=r_max {
				let wx0 = sqrt3 * (q as f32 + r as f32 * 0.5);
				let wz0 = -1.5 * r as f32;
				let wx = wx0 * cos_v - wz0 * sin_v;
				let wz = wx0 * sin_v + wz0 * cos_v;
				if wx >= wx_min && wx <= wx_max && wz >= wz_min && wz <= wz_max && self.generated.insert((q, r)) {
					self.push_cell_and_overlays(q, r);
					added = true;
				}
			}
		}

		if added {
			self.cells.sort_by_key(|c| (-c.r, c.q));
			debug_assert_eq!(super::validate_connectivity(&self.cells), Ok(()));
		}
		added
	}
}

#[cfg(test)]
mod tests {
	use std::collections::HashMap;

	use super::*;
	

	#[test]
	fn tree_placement_respects_min_spacing_and_hex_ownership() {
		let mut world = ProceduralWorld::default();
		world.extend_radius(15);

		let terrain: HashMap<(i32, i32), usize> = world.cells().iter().filter(|c| c.variant_index < FEATURE_VARIANT_START).map(|c| ((c.q, c.r), c.variant_index)).collect();

		let acacias: Vec<&HexCell> = world.cells().iter().filter(|c| (ACACIA_FEATURE_START..ACACIA_FEATURE_START + ACACIA_FEATURE_COUNT).contains(&c.variant_index)).collect();
		assert!(!acacias.is_empty(), "expected acacia trees in procedural world");

		let min_acacia_d2 = (world.params().acacia_min_dist as f32 - 1e-4).powi(2);
		for (i, a) in acacias.iter().enumerate() {
			let v = terrain[&(a.q, a.r)];
			assert!(FULL_LAND_VARIANTS.contains(&v), "acacia on non-full-land hex ({}, {}) variant {}", a.q, a.r, v);
			assert_eq!(world_to_nearest_hex(a.world_pos[0] as f64, a.world_pos[2] as f64), (a.q, a.r), "acacia world_pos does not map to owning hex ({}, {})", a.q, a.r);
			for b in &acacias[i + 1..] {
				let dx = a.world_pos[0] - b.world_pos[0];
				let dz = a.world_pos[2] - b.world_pos[2];
				assert!(dx * dx + dz * dz >= min_acacia_d2, "acacias too close: ({:?}) vs ({:?})", a.world_pos, b.world_pos);
			}
		}

		let mangroves: Vec<&HexCell> = world.cells().iter().filter(|c| (MANGROVE_FEATURE_START..MANGROVE_FEATURE_START + MANGROVE_FEATURE_COUNT).contains(&c.variant_index)).collect();
		assert!(!mangroves.is_empty(), "expected mangrove trees in procedural world");
		let bab_has = |v: usize, st: u8| (BAB_VARIANT_START..BAB_VARIANT_START + BAB_VARIANT_COUNT).contains(&v) && CANONICAL_BAB_SPECS[v - 71].1.iter().any(|&x| x == st);
		let mouth_mangroves = mangroves.iter().filter(|c| bab_has(terrain[&(c.q, c.r)], 4) && bab_has(terrain[&(c.q, c.r)], 5)).count();
		assert!(mouth_mangroves > 0, "expected mangrove features on river-mouth mud banks (mouth={mouth_mangroves}, total={})", mangroves.len());
		let river_mangroves = mangroves.iter().filter(|c| bab_has(terrain[&(c.q, c.r)], 4) && !bab_has(terrain[&(c.q, c.r)], 5)).count();
		assert!(river_mangroves > 0, "expected mangrove features on inland river mud banks (river={river_mangroves}, mouth={mouth_mangroves}, total={})", mangroves.len());
		let estuary_mangroves = mangroves.iter().filter(|c| bab_has(terrain[&(c.q, c.r)], 4)).count();
		assert!(estuary_mangroves > 0, "expected mangrove features on estuary mud banks (estuary={estuary_mangroves}, river={river_mangroves}, mouth={mouth_mangroves}, total={})", mangroves.len());

		let min_mangrove_d2 = (world.params().mangrove_min_dist as f32 - 1e-4).powi(2);
		for (i, a) in mangroves.iter().enumerate() {
			let v = terrain[&(a.q, a.r)];
			assert!((2..=70).contains(&v) || (BAB_VARIANT_START..BAB_VARIANT_START + BAB_VARIANT_COUNT).contains(&v), "mangrove on non-shoreline hex ({}, {}) variant {}", a.q, a.r, v);
			assert_eq!(world_to_nearest_hex(a.world_pos[0] as f64, a.world_pos[2] as f64), (a.q, a.r), "mangrove world_pos does not map to owning hex ({}, {})", a.q, a.r);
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
		let y = bob_height_mirror(seed20, 0.0, 0.0, states20, 0.0, GLB_APOTHEM);
		assert!((y - (-0.18)).abs() < 0.03, "open water bed {y} != -0.18");
		// bab_04 all-M interior sits at mudflat level.
		let seed4 = 47 + 2 * (31 + 37 + 41 + 43 + 47 + 53) + 1103;
		let y4 = bob_height_mirror(seed4, 0.0, 0.0, [2, 2, 2, 2, 2, 2], 0.0, GLB_APOTHEM);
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

		let trees_a: Vec<([i32; 2], usize, usize, [u32; 3])> = a.cells().iter().filter(|c| c.variant_index >= FEATURE_VARIANT_START).map(|c| ([c.q, c.r], c.variant_index, c.yaw_index, c.world_pos.map(f32::to_bits))).collect();
		let trees_b: Vec<([i32; 2], usize, usize, [u32; 3])> = b
			.cells()
			.iter()
			.filter(|c| c.variant_index >= FEATURE_VARIANT_START && c.q.abs().max(c.r.abs()).max((c.q + c.r).abs()) <= 12)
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
		assert!(world.cells().iter().all(|c| c.variant_index < FEATURE_VARIANT_START), "expected zero trees when densities are 0.0");
	}

	#[test]
	fn reference_world_builds_connected_delta() {
		// Hand-authored benchmark world (worlds/reference.json): designed
		// distributary graph installs, connectivity validates, and every
		// bab hex resolves exactly (no fallback placements).
		let params: ProceduralParams = serde_json::from_str(include_str!("../../../worlds/reference.json")).expect("reference preset parses");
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
			.filter(|c| (MANGROVE_FEATURE_START..MANGROVE_FEATURE_START + MANGROVE_FEATURE_COUNT).contains(&c.variant_index))
			.map(|c| (c.world_pos[0], c.world_pos[2]))
			.collect();
		assert!(!mangrove_positions.is_empty(), "expected mangrove trees in procedural world");
		for (wx, wz) in &mangrove_positions {
			let (q, r) = world_to_nearest_hex(*wx as f64, *wz as f64);
			let own = world.classify_hex(q, r);
			let near_estuary = HEX_DIRS.iter().any(|&(dq, dr)| matches!(world.classify_hex(q + dq, r + dr), 2 | 3));
			assert!(matches!(own, 2 | 3 | 4 | 5) || near_estuary, "mangrove at ({q},{r}) class {own} outside inlet/delta");
		}
	}

	#[test]
	fn full_land_features_follow_terrain_undulation() {
		let mut world = ProceduralWorld::default();
		world.extend_radius(14);
		let flat_y = (GLB_GROUND_Y as f32 + ALIGN_Y_OFFSET) * GLB_TO_WORLD_SCALE;
		let min_expected = (GLB_GROUND_Y as f32 - 0.095 + ALIGN_Y_OFFSET) * GLB_TO_WORLD_SCALE;
		let max_expected = (GLB_GROUND_Y as f32 + 0.095 + ALIGN_Y_OFFSET) * GLB_TO_WORLD_SCALE;

		let mut ground_cover_ys = Vec::new();
		for i in 0..world.cells().len() {
			let cell = world.cells()[i].clone();
			if (TUSSOCK_FEATURE_START..ALGAE_FEATURE_START).contains(&cell.variant_index) {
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
			let cells_snapshot: Vec<HexCell> = world.cells().iter().filter(|c| c.variant_index < FEATURE_VARIANT_START).cloned().collect();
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

		let is_inland_river = |v: usize| (BAB_VARIANT_START..BAB_VARIANT_START + BAB_VARIANT_COUNT).contains(&v) && tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::River) && !tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::Water);
		let is_mouth = |v: usize| (BAB_VARIANT_START..BAB_VARIANT_START + BAB_VARIANT_COUNT).contains(&v) && tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::River) && tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::Water);

		let terrain: HashMap<(i32, i32), HexCell> = world.cells().iter().filter(|c| c.variant_index < FEATURE_VARIANT_START).map(|c| ((c.q, c.r), c.clone())).collect();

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

		let has_any_river = world.cells().iter().any(|c| c.variant_index < FEATURE_VARIANT_START && (BAB_VARIANT_START..BAB_VARIANT_START + BAB_VARIANT_COUNT).contains(&c.variant_index));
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

			let is_inland_river = |v: usize| (BAB_VARIANT_START..BAB_VARIANT_START + BAB_VARIANT_COUNT).contains(&v) && tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::River) && !tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::Water);
			let is_mouth = |v: usize| (BAB_VARIANT_START..BAB_VARIANT_START + BAB_VARIANT_COUNT).contains(&v) && tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::River) && tile_connectivity(v, 0).edges.iter().any(|e| *e == EdgeKind::Water);
			let terrain: HashMap<(i32, i32), HexCell> = world.cells().iter().filter(|c| c.variant_index < FEATURE_VARIANT_START).map(|c| ((c.q, c.r), c.clone())).collect();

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

		let has_tallgrass = world.cells().iter().any(|c| c.variant_index == FULL_LAND_VARIANTS[3]);
		let has_palm = world.cells().iter().any(|c| (PALM_FEATURE_START..PALM_FEATURE_START + PALM_FEATURE_COUNT).contains(&c.variant_index));
		let has_fever = world.cells().iter().any(|c| (FEVER_TREE_FEATURE_START..FEVER_TREE_FEATURE_START + FEVER_TREE_FEATURE_COUNT).contains(&c.variant_index));
		let has_baobab = world.cells().iter().any(|c| (BAOBAB_FEATURE_START..BAOBAB_FEATURE_START + BAOBAB_FEATURE_COUNT).contains(&c.variant_index));

		assert!(has_tallgrass, "expected db_02c_full_land_tallgrass to be distributed");
		assert!(has_palm, "expected coastal_palm features to be distributed");
		assert!(has_fever, "expected fever_tree features to be distributed");
		assert!(has_baobab, "expected baobab features to be distributed");
	}
}
