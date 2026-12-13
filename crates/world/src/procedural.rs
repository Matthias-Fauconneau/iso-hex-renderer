use std::{collections::{HashMap, HashSet, VecDeque}, sync::Mutex};

use rayon::prelude::*;

/// Lock a cache mutex, recovering from poison: caches hold pure memoized
/// field samples, so a panicked writer leaves them consistent enough to reuse.
fn lock_unpoisoned<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }

use super::params::*;
use super::{HEX_DIRS, HexCell, bab_delta_mouth_candidate, bab_mouth_candidate, bab_rotate_states, has_exact_dual_blob_variant, resolve_bab_fallback, resolve_bab_tier0, resolve_bab_variant, resolve_dual_blob_variant};
use crate::catalogue::{GLB_TO_WORLD_SCALE, registry};

mod bab;
mod features;
mod field;
mod rivers;
mod terrain;

pub const DEFAULT_WORLD_PARAMS_PATH: &str = "world.json";
const ALIGN_Y_OFFSET: f32 = 0.52;
// World-space Poisson-disc grid angles for organic tree placement (decoupled from hex lattice).
const TREE_GRID_ANGLE: f32 = 0.618_033_988_749_894_9;
const MANGROVE_GRID_ANGLE: f32 = 1.139_720_764_000_000_1;
const GROUND_COVER_GRID_ANGLE: f32 = 0.897_597_901_025_655_2;
const UNDERWATER_GRID_ANGLE: f32 = 0.785_398_163_397_448_3;

const GLB_APOTHEM: f32 = 6.;
const GLB_BED_Y: f32 = -0.36;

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
fn fade(t: f32) -> f32 { t * t * t * (t * (t * 6. - 15.) + 10.) }

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 { a + (b - a) * t }

#[inline]
fn grad2(hash: u64, dx: f32, dz: f32) -> f32 {
	let angle = (hash & 0xFFFF) as f32 * (std::f32::consts::TAU / 65536.);
	let (s, c) = angle.sin_cos();
	c * dx + s * dz
}

/// Smooth 2D gradient noise in roughly `[-1.0, 1.0]`.
fn noise2(x: f32, z: f32, seed: u64) -> f32 {
	let ix = x.floor() as i32;
	let iz = z.floor() as i32;
	let fx = x - ix as f32;
	let fz = z - iz as f32;
	let u = fade(fx);
	let v = fade(fz);

	let n00 = grad2(hash_2d(ix, iz, seed), fx, fz);
	let n10 = grad2(hash_2d(ix + 1, iz, seed), fx - 1., fz);
	let n01 = grad2(hash_2d(ix, iz + 1, seed), fx, fz - 1.);
	let n11 = grad2(hash_2d(ix + 1, iz + 1, seed), fx - 1., fz - 1.);

	lerp(lerp(n00, n10, u), lerp(n01, n11, u), v) * std::f32::consts::SQRT_2
}

pub(super) fn fbm2(x: f32, z: f32, seed: u64, octaves: u32) -> f32 {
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
pub fn hex_to_world(q: i32, r: i32) -> (f32, f32) {
	let sqrt3 = 3f32.sqrt();
	let x = sqrt3 * (q as f32 + r as f32 * 0.5);
	let z = -1.5 * r as f32;
	(x, z)
}

#[inline]
pub fn world_to_nearest_hex(wx: f32, wz: f32) -> (i32, i32) {
	let sqrt3 = 3f32.sqrt();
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
fn grid_to_world(u: f32, v: f32, cell_size: f32, angle: f32) -> (f32, f32) {
	let (sin_g, cos_g) = angle.sin_cos();
	let lx = u * cell_size;
	let lz = v * cell_size;
	(lx * cos_g - lz * sin_g, lx * sin_g + lz * cos_g)
}

#[inline]
fn world_to_grid(wx: f32, wz: f32, cell_size: f32, angle: f32) -> (f32, f32) {
	let (sin_g, cos_g) = angle.sin_cos();
	let lx = wx * cos_g + wz * sin_g;
	let lz = -wx * sin_g + wz * cos_g;
	(lx / cell_size, lz / cell_size)
}

fn dual_blob_height(seed: u64, x: f32, z: f32, edge_mask: u8, vert_mask: u8, apothem: f32) -> f32 {
	bob_call(
		"dual_blob_height",
		&[
			ulam::Scalar::Int(seed as i64),
			ulam::Scalar::Float(x),
			ulam::Scalar::Float(z),
			ulam::Scalar::Int(edge_mask as i64),
			ulam::Scalar::Int(vert_mask as i64),
			ulam::Scalar::Float(apothem),
		],
	)
	.as_f32()
}

/// World point -> tile-local GLB coordinates (inverse yaw rotation about the hex center).
fn tile_local_glb(q: i32, r: i32, yaw_index: usize, wx: f32, wz: f32) -> (f32, f32) {
	let (cx, cz) = hex_to_world(q, r);
	let inv_scale = 1. / GLB_TO_WORLD_SCALE as f32;
	let theta = (yaw_index as f32) * std::f32::consts::FRAC_PI_3;
	let (sin_t, cos_t) = theta.sin_cos();
	let dx = (wx - cx) * inv_scale;
	let dz = (wz - cz) * inv_scale;
	(dx * cos_t + dz * sin_t, -dx * sin_t + dz * cos_t)
}

/// Mirror of the river tilted-crossing contract in `assets/river/common.ulam`
/// (keep in sync): constant-sign crossing tilt, cubic pair centerlines with
/// optional bow, curvature-windowed bank asymmetry, canonical bank profile.

/// Mirror of `river_spoke_hit` in `assets/river/common.ulam` (tilted spoke
/// from edge `e` toward the center; `along` measured inward from the edge).
fn river_bit_count(edge_mask: u8) -> usize {
	(0..6).filter(|e| (edge_mask >> e) & 1 != 0).count()
}

thread_local! {
	static ULAM_PROGRAM: std::cell::RefCell<Option<ulam::Program>> = const { std::cell::RefCell::new(None) };
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
	let t = ((x - edge0) / (edge1 - edge0)).clamp(0., 1.);
	t * t * (3. - 2. * t)
}

/// Evaluates the `bob_*` functions from `assets/river/common.ulam` (with `assets/dualblob/common.ulam`) via the ulam crate instead of mirroring them in Rust: one shared implementation with the baked tiles, JIT-compiled by ulam on first use.
fn bob_call(name: &'static str, args: &[ulam::Scalar]) -> ulam::Scalar {
	ULAM_PROGRAM.with(|p| {
		let mut p = p.borrow_mut();
		let program = p.get_or_insert_with(|| {
			// Single entry point: ulam resolves the script's shebang
			// dependency declaration (dualblob common) itself.
			let entry = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/river/common.ulam");
			ulam::Program::load(&[entry]).expect("load assets river/common.ulam for bob_* evaluation")
		});
		program.call(name, args).expect("bob_* ulam call")
	})
}

fn bob_states(states: [u8; 6]) -> Vec<ulam::Scalar> {
	states.iter().map(|&s| ulam::Scalar::Int(s as i64)).collect()
}

fn bob_height(seed: u64, x: f32, z: f32, states: [u8; 6], bow: f32, apothem: f32) -> f32 {
	let mut args = vec![ulam::Scalar::Int(seed as i64), ulam::Scalar::Float(x), ulam::Scalar::Float(z)];
	args.extend(bob_states(states));
	args.push(ulam::Scalar::Float(apothem));
	args.push(ulam::Scalar::Float(bow));
	bob_call("bob_height", &args).as_f32()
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
	mud_segments: Vec<(f32, f32, f32, f32)>,
	/// Hexes whose bab archetype was fallback-resolved (see BAB-FALLBACK warnings).
	fallback_hexes: HashSet<(i32, i32)>,
	mud_epoch: u64,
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
					rivers::generate_meandering_rivers(&mut def.rivers, seed, amp);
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
		for c in self.cells.iter().filter(|c| !registry().is_feature(c.variant_index)) {
			by_hex.insert((c.q, c.r), (c.q, c.r, c.variant_index, c.yaw_index, c.world_pos[0], c.world_pos[1], c.world_pos[2]));
		}
		let mut cells: Vec<(i32, i32, usize, usize, f32, f32, f32)> = by_hex.into_values().collect();
		cells.sort_by_key(|c| (c.0, c.1));
		cells
			.into_iter()
			.map(|(q, r, variant_index, yaw_index, wx, wy, wz)| {
				let classification = self.classify_hex(q, r);
				let field = self.sample_water_field(wx as f32, wz as f32);
				WorldMapCell {
					q,
					r,
					variant_index,
					yaw_index,
					classification,
					world_x: wx,
					world_y: wy,
					world_z: wz,
					savanna: self.biome_savanna_factor_from_field(wx as f32, wz as f32, field),
					shelf: self.coastal_shelf_factor_from_field(wx as f32, wz as f32, field),
					mud: self.mud_factor_from_field(wx as f32, wz as f32, field),
					bab_fallback: self.fallback_hexes.contains(&(q, r)),
				}
			})
			.collect()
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
				// Distance-to-coast zonation across full-land variants:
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
				let yaw = (pick % 6) * registry().full_land_ids().len();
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
		let y = if registry().is_slope(variant_index) {
			(lvl.saturating_sub(1) as f32) * super::SLOPE_STEP_H_WORLD
		} else if registry().is_full_land(variant_index) {
			(lvl as f32) * super::SLOPE_STEP_H_WORLD
		} else {
			0.
		};

		HexCell { q, r, world_pos: [x, y, z], variant_index, yaw_index, caster_height: 1., decal_slice: 0 }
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
mod tests;