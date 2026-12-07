use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::{
    has_exact_dual_blob_variant, resolve_dual_blob_variant, resolve_mouth_variant,
    resolve_river_variant, HexCell, CANONICAL_DUAL_BLOB_SPECS, HEX_DIRS,
};
use crate::renderer::{
    mesh3d::GLB_TO_WORLD_SCALE,
    ACACIA_FEATURE_COUNT, ACACIA_FEATURE_START, CORAL_OUTCROP_FEATURE_COUNT,
    CORAL_OUTCROP_FEATURE_START, DEADWOOD_FEATURE_COUNT, DEADWOOD_FEATURE_START,
    FULL_LAND_VARIANTS, MANGROVE_BUSH_FEATURE_COUNT, MANGROVE_BUSH_FEATURE_START,
    MANGROVE_FEATURE_COUNT, MANGROVE_FEATURE_START, MANGROVE_ISLET_FEATURE_COUNT,
    MANGROVE_ISLET_FEATURE_START, SALICORNIA_MAT_FEATURE_COUNT, SALICORNIA_MAT_FEATURE_START,
    SCRUB_TREE_FEATURE_COUNT, SCRUB_TREE_FEATURE_START, TUSSOCK_FEATURE_COUNT,
    TUSSOCK_FEATURE_START,
};

pub const DEFAULT_WORLD_PARAMS_PATH: &str = "world.json";
const DEFAULT_SEED: u64 = 0x4D41_4E47_524F_5645; // "MANGROVE"
const ALIGN_Y_OFFSET: f32 = 0.52;
// World-space Poisson-disc grid angles for organic tree placement (decoupled from hex lattice).
const TREE_GRID_ANGLE: f64 = 0.618_033_988_749_894_9;
const MANGROVE_GRID_ANGLE: f64 = 1.139_720_764_000_000_1;
const GROUND_COVER_GRID_ANGLE: f64 = 0.897_597_901_025_655_2;

const GLB_APOTHEM: f64 = 6.0;
const GLB_GROUND_Y: f64 = 0.28;
const GLB_BED_Y: f64 = -0.36;

/// User-editable parameters controlling procedural terrain, channels, and tree densities.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProceduralParams {
    pub seed: u64,
    pub water_warp_scale: f64,
    pub water_warp_amp: f64,
    pub water_elev_scale: f64,
    pub water_elev_threshold: f64,
    pub channel1_scale: f64,
    pub channel1_width: f64,
    pub channel2_scale: f64,
    pub channel2_width: f64,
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
}

impl Default for ProceduralParams {
    fn default() -> Self {
        Self {
            seed: DEFAULT_SEED,
            water_warp_scale: 0.065,
            water_warp_amp: 4.5,
            water_elev_scale: 0.045,
            water_elev_threshold: -0.18,
            channel1_scale: 0.042,
            channel1_width: 0.085,
            channel2_scale: 0.038,
            channel2_width: 0.075,
            acacia_min_dist: 0.50,
            acacia_density: 0.48,
            acacia_broad_scale: 0.10,
            acacia_clump_scale: 0.34,
            mangrove_min_dist: 0.30,
            mangrove_density_min: 0.22,
            mangrove_density_max: 0.70,
            mangrove_macro_scale: 0.24,
            mangrove_micro_scale: 0.55,
            mangrove_min_height: -0.18,
            mangrove_max_height: 0.24,
        }
    }
}

impl ProceduralParams {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("Failed to parse {}: {e}", path.display()))
    }

    pub fn load_or_default(path: &Path) -> Self {
        match Self::load(path) {
            Ok(p) => p,
            Err(err) => {
                if path.exists() {
                    eprintln!("Warning: {err}; using default procedural parameters");
                }
                Self::default()
            }
        }
    }

    fn acacia_cell_size(&self) -> f64 {
        self.acacia_min_dist.max(0.05) * std::f64::consts::FRAC_1_SQRT_2
    }

    fn mangrove_cell_size(&self) -> f64 {
        self.mangrove_min_dist.max(0.05) * std::f64::consts::FRAC_1_SQRT_2
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
pub(super) fn hash_2d(ix: i32, iz: i32, seed: u64) -> u64 {
    let x = (ix as i64 as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    let z = (iz as i64 as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    splitmix64(seed ^ x ^ z.rotate_left(17))
}

#[inline]
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

#[inline]
fn grad2(hash: u64, dx: f64, dz: f64) -> f64 {
    let angle = (hash & 0xFFFF) as f64 * (std::f64::consts::TAU / 65536.0);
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
    let n10 = grad2(hash_2d(ix + 1, iz, seed), fx - 1.0, fz);
    let n01 = grad2(hash_2d(ix, iz + 1, seed), fx, fz - 1.0);
    let n11 = grad2(hash_2d(ix + 1, iz + 1, seed), fx - 1.0, fz - 1.0);

    lerp(lerp(n00, n10, u), lerp(n01, n11, u), v) * std::f64::consts::SQRT_2
}

pub(super) fn fbm2(x: f64, z: f64, seed: u64, octaves: u32) -> f64 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for i in 0..octaves {
        let oct_seed = splitmix64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        sum += amp * noise2(x * freq, z * freq, oct_seed);
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.0
    }
}

#[inline]
fn hex_center_f64(q: i32, r: i32) -> (f64, f64) {
    let sqrt3 = 3.0f64.sqrt();
    let x = sqrt3 * (q as f64 + r as f64 * 0.5);
    let z = -1.5 * r as f64;
    (x, z)
}

#[inline]
fn world_to_nearest_hex(wx: f64, wz: f64) -> (i32, i32) {
    let sqrt3 = 3.0f64.sqrt();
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
fn ulam_hash_coords(seed: u64, x: i64, y: i64, z: i64) -> f64 {
    (ulam_hash_u64(seed, x, y, z) >> 11) as f64 / ((1u64 << 53) as f64)
}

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
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smin_f64(a: f64, b: f64, k: f64) -> f64 {
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    lerp(b, a, h) - k * h * (1.0 - h)
}

#[inline]
fn hex_norm(x: f64, z: f64, apothem: f64) -> f64 {
    x.abs().max(x.abs() * 0.5 + z.abs() * 0.86602540378) / apothem
}

#[inline]
fn dist_seg2(px: f64, pz: f64, ax: f64, az: f64, bx: f64, bz: f64) -> f64 {
    let abx = bx - ax;
    let abz = bz - az;
    let len2 = abx * abx + abz * abz;
    let t = if len2 > 0.000001 {
        (((px - ax) * abx + (pz - az) * abz) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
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
        999.0
    } else {
        let ang = (e as f64) * std::f64::consts::FRAC_PI_3;
        let (ns, nc) = ang.sin_cos();
        let (tx, tz) = (-ns, nc);
        let half_len = apothem * 0.57735026919;
        let v_prev = (e + 5) % 6;
        let v_next = e;
        let inset_a = if (vert_mask >> v_prev) & 1 != 0 { 0.0 } else { 1.10 };
        let inset_b = if (vert_mask >> v_next) & 1 != 0 { 0.0 } else { 1.10 };
        let ax = nc * apothem - tx * (half_len - inset_a);
        let az = ns * apothem - tz * (half_len - inset_a);
        let bx = nc * apothem + tx * (half_len - inset_b);
        let bz = ns * apothem + tz * (half_len - inset_b);
        dist_seg2(x, z, ax, az, bx, bz)
    }
}

fn dual_vert_water_dist(x: f64, z: f64, vert_mask: u8, v: usize, apothem: f64) -> f64 {
    if (vert_mask >> v) & 1 == 0 {
        999.0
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
            999.0
        } else {
            let (px, pz) = hex_vertex(v_prev, apothem);
            ((x - px).powi(2) + (z - pz).powi(2)).sqrt()
        };
        let d_b = if (vert_mask >> v_next) & 1 != 0 {
            999.0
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
        let inset_a = if (vert_mask >> v_prev) & 1 != 0 { 1.15 } else { 0.0 };
        let inset_b = if (vert_mask >> v_next) & 1 != 0 { 1.15 } else { 0.0 };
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
        let und = 0.09 * (x * 0.52 + 0.3).sin() * (z * 0.48 - 0.5).cos() * (1.0 - edge_blend);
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
        let de_min = smin_f64(
            smin_f64(de0, de1, 1.3),
            smin_f64(smin_f64(de2, de3, 1.3), smin_f64(de4, de5, 1.3), 1.3),
            1.3,
        );

        let mut dv_min = 999.0f64;
        for v in 0..6 {
            dv_min = dv_min.min(dual_vert_water_dist(x, z, vert_mask, v, apothem));
        }

        let d_water = 0.0f64.max(de_min.min(dv_min + 0.15));

        let mut d_land = 999.0f64;
        for e in 0..6 {
            d_land = d_land.min(dual_edge_land_dist(x, z, edge_mask, vert_mask, e, apothem));
        }
        let land_lock = smoothstep_f64(0.0, 0.85, d_land);

        let (w1_d1, _) = ulam_worley_2d(seed + 17, (x * 0.24 + 2.7) as f32, (z * 0.24 - 1.3) as f32);
        let (_, w2_hash) = ulam_worley_2d(seed + 31, (x * 0.62 - 1.8) as f32, (z * 0.62 + 3.9) as f32);
        let trig = 0.65 * (x * 0.48 + z * 0.35).sin() + 0.38 * (x * 0.82 - z * 0.64).cos();
        let warp = (trig + 1.35 * (w1_d1 as f64 - 0.45) + 0.42 * (w2_hash as f64 - 0.5))
            * smoothstep_f64(0.18, 1.0, d_water);

        let d_eff = 0.0f64.max(d_water + warp);
        let raw_bank = smoothstep_f64(0.45, 3.65, d_eff);
        let bank = lerp(1.0, raw_bank, land_lock);
        let und = 0.08 * (x * 0.55 + 0.4).sin() * (z * 0.50 - 0.3).cos() * land_lock * (1.0 - edge_blend);
        lerp(GLB_BED_Y, GLB_GROUND_Y, bank) + und * bank
    }
}

/// Infinite, deterministic procedural mangrove world that generates hexes just-in-time
/// as the camera pans or zooms out.
pub struct ProceduralWorld {
    params: ProceduralParams,
    generated: HashSet<(i32, i32)>,
    resolved_tiles: HashMap<(i32, i32), (usize, usize)>,
    river_masks: HashMap<(i32, i32), u8>,
    cells: Vec<HexCell>,
}

impl Default for ProceduralWorld {
    fn default() -> Self {
        Self::with_params(ProceduralParams::default())
    }
}

impl ProceduralWorld {
    pub fn with_params(params: ProceduralParams) -> Self {
        Self {
            params,
            generated: HashSet::new(),
            resolved_tiles: HashMap::new(),
            river_masks: HashMap::new(),
            cells: Vec::new(),
        }
    }

    pub fn params(&self) -> &ProceduralParams {
        &self.params
    }

    pub fn cells(&self) -> &[HexCell] {
        &self.cells
    }

    fn sample_coast_elev(&self, x: f64, z: f64) -> (f64, f64) {
        let p = &self.params;
        let wx = x + fbm2(x * p.water_warp_scale + 11.3, z * p.water_warp_scale - 7.1, p.seed ^ 0xA1, 2) * p.water_warp_amp;
        let wz = z + fbm2(x * p.water_warp_scale - 5.7, z * p.water_warp_scale + 19.4, p.seed ^ 0xB2, 2) * p.water_warp_amp;
        let elev = fbm2(wx * p.water_elev_scale + 3.1, wz * p.water_elev_scale - 2.4, p.seed ^ 0xC3, 3);
        let c1 = fbm2(wx * p.channel1_scale + 0.4, wz * p.channel1_scale - 0.8, p.seed ^ 0xD4, 2).abs();
        let c2 = fbm2(wx * p.channel2_scale - 17.2, wz * p.channel2_scale + 9.6, p.seed ^ 0xE5, 2).abs();

        let coast_elev = ((elev - p.water_elev_threshold) / 0.28).clamp(0.0, 1.0);
        let c_min = (c1 - p.channel1_width).min(c2 - p.channel2_width);
        let chan_factor = (c_min / 0.08).clamp(0.0, 1.0);
        (coast_elev, coast_elev * chan_factor)
    }

    /// Low-frequency sinuous coastal/supratidal swale moisture mask in `[0, 1]`.
    pub fn sample_swale_factor(&self, x: f64, z: f64) -> f32 {
        let p = &self.params;
        let (_, coast_factor) = self.sample_coast_elev(x, z);
        // Active in coastal / supratidal zone (fades out deep inland)
        let zone = (1.0 - ((coast_factor - 0.15) / 0.70).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let wx = x + fbm2(x * 0.09 + 2.3, z * 0.09 - 4.1, p.seed ^ 0x51A0, 2) * 2.5;
        let wz = z + fbm2(x * 0.09 - 3.9, z * 0.09 + 1.7, p.seed ^ 0x51B1, 2) * 2.5;
        let ridge = 1.0 - (fbm2(wx * 0.085 + 7.1, wz * 0.085 - 6.3, p.seed ^ 0x51C2, 3).abs() / 0.35).clamp(0.0, 1.0);
        (zone * ridge).clamp(0.0, 1.0) as f32
    }

    /// Low-frequency multi-hex cluster mask for fossil coral / limestone outcrops.
    fn sample_coral_cluster(&self, x: f64, z: f64) -> f32 {
        let p = &self.params;
        let (_, coast_factor) = self.sample_coast_elev(x, z);
        let zone = (1.0 - ((coast_factor - 0.20) / 0.75).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let n = (fbm2(x * 0.12 - 9.4, z * 0.12 + 4.8, p.seed ^ 0xC04A, 3) * 0.5 + 0.5).clamp(0.0, 1.0);
        (zone * 0.35 + n * 0.65).clamp(0.0, 1.0) as f32
    }

    pub fn sample_biome_savanna_factor(&self, x: f64, z: f64) -> f32 {
        let p = &self.params;
        let (_, coast_factor) = self.sample_coast_elev(x, z);
        let n = (fbm2(x * 0.055 + 3.7, z * 0.055 - 5.1, p.seed ^ 0xF7, 3) * 0.5 + 0.5).clamp(0.0, 1.0);
        let base = (coast_factor * 0.45 + n * 0.55).clamp(0.0, 1.0);
        let swale = self.sample_swale_factor(x, z) as f64;
        (base * (1.0 - swale * 0.75)).clamp(0.0, 1.0) as f32
    }

    pub fn build_biome_map(
        cells: &[HexCell],
        world: Option<&Self>,
        size: u32,
        short_wavelength: bool,
    ) -> (Vec<u8>, [f32; 4]) {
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
            min_x = -2.0;
            max_x = 2.0;
            min_z = -2.0;
            max_z = 2.0;
        }
        let pad = 2.0f32;
        min_x -= pad;
        max_x += pad;
        min_z -= pad;
        max_z += pad;
        let span_x = (max_x - min_x).max(1.0);
        let span_z = (max_z - min_z).max(1.0);
        let world_to_biome_uv = [
            1.0 / span_x,
            1.0 / span_z,
            -min_x / span_x,
            -min_z / span_z,
        ];
        let mut data = vec![128u8; (size * size) as usize];
        let freq = if short_wavelength { 0.45 } else { 0.055 };
        for py in 0..size {
            let v = (py as f64 + 0.5) / size as f64;
            let z = min_z as f64 + v * span_z as f64;
            for px in 0..size {
                let u = (px as f64 + 0.5) / size as f64;
                let x = min_x as f64 + u * span_x as f64;
                let t = match (world, short_wavelength) {
                    (Some(w), false) => w.sample_biome_savanna_factor(x, z),
                    (_, true) => (fbm2(x * freq + 3.7, z * freq - 5.1, 42, 3) * 2.2 + 0.5).clamp(0.0, 1.0) as f32,
                    _ => (fbm2(x * freq + 3.7, z * freq - 5.1, 42, 3) * 0.5 + 0.5).clamp(0.0, 1.0) as f32,
                };
                data[(py * size + px) as usize] = (t * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
        (data, world_to_biome_uv)
    }

    fn is_water_at(&self, x: f64, z: f64) -> bool {
        let p = &self.params;
        let wx = x + fbm2(x * p.water_warp_scale + 11.3, z * p.water_warp_scale - 7.1, p.seed ^ 0xA1, 2) * p.water_warp_amp;
        let wz = z + fbm2(x * p.water_warp_scale - 5.7, z * p.water_warp_scale + 19.4, p.seed ^ 0xB2, 2) * p.water_warp_amp;
        let elev = fbm2(wx * p.water_elev_scale + 3.1, wz * p.water_elev_scale - 2.4, p.seed ^ 0xC3, 3);
        // Channel network carving estuaries through the land
        let c1 = fbm2(wx * p.channel1_scale + 0.4, wz * p.channel1_scale - 0.8, p.seed ^ 0xD4, 2).abs();
        let c2 = fbm2(wx * p.channel2_scale - 17.2, wz * p.channel2_scale + 9.6, p.seed ^ 0xE5, 2).abs();
        elev < p.water_elev_threshold || c1 < p.channel1_width || c2 < p.channel2_width
    }

    fn is_water(&self, q: i32, r: i32) -> bool {
        let (x, z) = hex_center_f64(q, r);
        self.is_water_at(x, z)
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
        let (cx, cz) = hex_center_f64(q, r);
        let rv = 1.0;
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
            if has_exact_dual_blob_variant(em0, self.raw_vert_mask(q + dq0, r + dr0, em0))
                && has_exact_dual_blob_variant(em1, self.raw_vert_mask(q + dq1, r + dr1, em1))
            {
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

    fn upland_elev(&self, q: i32, r: i32) -> f64 {
        if self.is_water(q, r) {
            return -100.0;
        }
        let (x, z) = hex_center_f64(q, r);
        fbm2(x * 0.045 + 13.7, z * 0.045 - 8.3, self.params.seed ^ 0x91, 3)
    }

    fn ensure_landmass_rivers(&mut self, start_q: i32, start_r: i32) {
        if self.river_masks.contains_key(&(start_q, start_r)) || self.is_water(start_q, start_r) {
            return;
        }

        const MAX_LANDMASS_CELLS: usize = 4096;
        const MIN_INLAND_FOR_RIVER: usize = 4;
        const MIN_MOUTH_SPACING: i32 = 5;
        const MIN_RIVER_TILES: usize = 3;
        const MAX_RIVER_DEPTH: usize = 16;
        const MIN_HEADWATER_DEPTH: usize = 3;

        let mut landmass = HashSet::new();
        let mut queue = VecDeque::new();
        landmass.insert((start_q, start_r));
        queue.push_back((start_q, start_r));

        while let Some((q, r)) = queue.pop_front() {
            for &(dq, dr) in &HEX_DIRS {
                let n = (q + dq, r + dr);
                if !landmass.contains(&n)
                    && !self.river_masks.contains_key(&n)
                    && !self.is_water(n.0, n.1)
                {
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
                    if resolve_mouth_variant(1u8 << dir, wm).is_some() {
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

            let hex_dist = |q1: i32, r1: i32, q2: i32, r2: i32| -> i32 {
                (q1 - q2).abs().max((r1 - r2).abs()).max(((q1 + r1) - (q2 + r2)).abs())
            };

            let can_step = |cand: (i32, i32),
                            parent: (i32, i32),
                            tree: &HashMap<(i32, i32), u8>,
                            committed: &HashMap<(i32, i32), u8>|
             -> bool {
                if !landmass.contains(&cand)
                    || self.water_mask(cand.0, cand.1) != 0
                    || committed.contains_key(&cand)
                    || tree.contains_key(&cand)
                {
                    return false;
                }
                for &(dq, dr) in &HEX_DIRS {
                    let nb = (cand.0 + dq, cand.1 + dr);
                    if nb != parent && (committed.contains_key(&nb) || tree.contains_key(&nb)) {
                        return false;
                    }
                }
                true
            };

            for &(mouth, inland_dir, _) in &mouth_candidates {
                if active_mouths
                    .iter()
                    .any(|&(aq, ar)| hex_dist(mouth.0, mouth.1, aq, ar) < MIN_MOUTH_SPACING)
                {
                    continue;
                }

                let (dq, dr) = HEX_DIRS[inland_dir];
                let first = (mouth.0 + dq, mouth.1 + dr);
                let empty_tree = HashMap::new();
                if !can_step(first, mouth, &empty_tree, &committed_rivers) {
                    continue;
                }

                let mut tree: HashMap<(i32, i32), u8> = HashMap::new();
                tree.insert(mouth, 1u8 << inland_dir);
                let first_down = (inland_dir + 3) % 6;
                tree.insert(first, 1u8 << first_down);

                let mut tips = VecDeque::new();
                tips.push_back((first, first_down, 1usize));

                while let Some(((tq, tr), t_down, depth)) = tips.pop_front() {
                    if depth >= MAX_RIVER_DEPTH {
                        continue;
                    }
                    let h = hash_2d(
                        tq,
                        tr,
                        self.params.seed ^ (depth as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    );
                    if depth >= MIN_HEADWATER_DEPTH && (h % 100) < 22 {
                        continue;
                    }

                    if depth >= 2 && ((h >> 8) % 100) < 24 {
                        let up1 = (t_down + 2) % 6;
                        let up2 = (t_down + 4) % 6;
                        let n1 = (tq + HEX_DIRS[up1].0, tr + HEX_DIRS[up1].1);
                        let n2 = (tq + HEX_DIRS[up2].0, tr + HEX_DIRS[up2].1);
                        if can_step(n1, (tq, tr), &tree, &committed_rivers)
                            && can_step(n2, (tq, tr), &tree, &committed_rivers)
                        {
                            *tree.get_mut(&(tq, tr)).unwrap() |= (1u8 << up1) | (1u8 << up2);
                            let d1 = (up1 + 3) % 6;
                            let d2 = (up2 + 3) % 6;
                            tree.insert(n1, 1u8 << d1);
                            tree.insert(n2, 1u8 << d2);
                            tips.push_back((n1, d1, depth + 1));
                            tips.push_back((n2, d2, depth + 1));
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
                        if !can_step(n, (tq, tr), &tree, &committed_rivers) {
                            continue;
                        }
                        let elev = self.upland_elev(n.0, n.1);
                        let d_raw = (up_dir as i32 - straight_dir as i32).rem_euclid(6);
                        let turn = d_raw.min(6 - d_raw);
                        let turn_bonus = match turn {
                            0 => 0.18,
                            1 => 0.10,
                            _ => 0.0,
                        };
                        let jitter =
                            ((hash_2d(n.0, n.1, self.params.seed ^ 0x4C) & 0xFFFF) as f64 / 65535.0)
                                * 0.12;
                        let score = elev + turn_bonus + jitter;
                        if best.is_none_or(|(_, _, bs)| score > bs) {
                            best = Some((up_dir, n, score));
                        }
                    }

                    if let Some((best_dir, best_n, _)) = best {
                        *tree.get_mut(&(tq, tr)).unwrap() |= 1u8 << best_dir;
                        let d = (best_dir + 3) % 6;
                        tree.insert(best_n, 1u8 << d);
                        tips.push_back((best_n, d, depth + 1));
                    }
                }

                if tree.len() >= MIN_RIVER_TILES {
                    active_mouths.push(mouth);
                    committed_rivers.extend(tree);
                }
            }
        }

        for coord in landmass {
            let mask = committed_rivers.get(&coord).copied().unwrap_or(0);
            self.river_masks.insert(coord, mask);
        }
    }

    fn resolved_river_mask(&mut self, q: i32, r: i32) -> u8 {
        if self.is_water(q, r) {
            return 0;
        }
        self.ensure_landmass_rivers(q, r);
        self.river_masks.get(&(q, r)).copied().unwrap_or(0)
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
            if river_mask != 0 {
                if edge_mask == 0 {
                    if let Some(res) = resolve_river_variant(river_mask) {
                        self.resolved_tiles.insert((q, r), res);
                        return res;
                    }
                } else if let Some(res) = resolve_mouth_variant(river_mask, edge_mask) {
                    self.resolved_tiles.insert((q, r), res);
                    return res;
                }
            }
            let vert_mask = super::adjacent_water_vertex_mask(edge_mask) | self.corner_nick_mask(q, r, edge_mask);
            if edge_mask == 0 && vert_mask == 0 {
                // Distance-to-coast zonation across FULL_LAND_VARIANTS:
                // [0]=db_02_full_land, [1]=grove, [2]=meadow
                let roll = ((h >> 32) % 100) as u8;
                let ring = self.coastal_ring(q, r);
                let land_idx = match ring {
                    1 => {
                        if roll < 50 {
                            1 // grove
                        } else if roll < 80 {
                            0 // full_land
                        } else {
                            2 // meadow
                        }
                    }
                    2 => {
                        if roll < 38 {
                            1 // grove
                        } else if roll < 72 {
                            2 // meadow
                        } else {
                            0 // full_land
                        }
                    }
                    _ => {
                        if roll < 45 {
                            0 // full_land
                        } else if roll < 80 {
                            2 // meadow
                        } else {
                            1 // grove
                        }
                    }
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
        let sqrt3 = 3.0f32.sqrt();
        let x = sqrt3 * (q as f32 + r as f32 * 0.5);
        let z = -1.5 * r as f32;
        let (variant_index, yaw_index) = self.resolve_tile(q, r);

        HexCell {
            q,
            r,
            world_pos: [x, 0.0, z],
            variant_index,
            yaw_index,
            caster_height: 1.0,
            decal_slice: 0,
        }
    }

    fn tree_candidate(&self, gx: i32, gz: i32) -> Option<(f64, f64, u64)> {
        let p = &self.params;
        let h = hash_2d(gx, gz, p.seed ^ 0x5452_4545);
        let jx = ((h & 0xFFFF_FFFF) as f64) / 4_294_967_296.0;
        let jz = (((h >> 32) & 0xFFFF_FFFF) as f64) / 4_294_967_296.0;
        let (wx, wz) = grid_to_world(gx as f64 + jx, gz as f64 + jz, p.acacia_cell_size(), TREE_GRID_ANGLE);

        // Smooth multi-scale forest density: broad groves/clearings + local clumps.
        let broad = fbm2(wx * p.acacia_broad_scale + 31.7, wz * p.acacia_broad_scale - 19.3, p.seed ^ 0xF1, 2);
        let clump = fbm2(wx * p.acacia_clump_scale - 13.1, wz * p.acacia_clump_scale + 27.4, p.seed ^ 0xF2, 2);
        let combined = broad * 0.72 + clump * 0.28;
        let t = ((combined + 0.10) / 0.55).clamp(0.0, 1.0);
        let survival_prob = t * t * p.acacia_density.clamp(0.0, 1.0);

        let h2 = splitmix64(h ^ 0xD6E8_FEB8_6659_FD93);
        let u_thin = ((h2 & 0xFFFF_FFFF) as f64) / 4_294_967_296.0;
        if u_thin >= survival_prob {
            return None;
        }
        let prio = splitmix64(h2);
        Some((wx, wz, prio))
    }

    fn mangrove_candidate(&self, gx: i32, gz: i32) -> Option<(f64, f64, u64)> {
        let p = &self.params;
        let h = hash_2d(gx, gz, p.seed ^ 0x4D4E_4752);
        let jx = ((h & 0xFFFF_FFFF) as f64) / 4_294_967_296.0;
        let jz = (((h >> 32) & 0xFFFF_FFFF) as f64) / 4_294_967_296.0;
        let (wx, wz) = grid_to_world(gx as f64 + jx, gz as f64 + jz, p.mangrove_cell_size(), MANGROVE_GRID_ANGLE);

        let macro_clump = fbm2(wx * p.mangrove_macro_scale + 1.4, wz * p.mangrove_macro_scale - 0.9, p.seed ^ 0xA9, 2);
        let micro_clump = fbm2(wx * p.mangrove_micro_scale - 2.1, wz * p.mangrove_micro_scale + 1.7, p.seed ^ 0xB7, 2);
        let combined = macro_clump * 0.65 + micro_clump * 0.35;
        let t = ((combined + 0.25) / 0.70).clamp(0.0, 1.0);
        let d_min = p.mangrove_density_min.clamp(0.0, 1.0);
        let d_max = p.mangrove_density_max.clamp(d_min, 1.0);
        let survival_prob = lerp(d_min, d_max, t);

        let h2 = splitmix64(h ^ 0x9E37_79B9_7F4A_7C15);
        let u_thin = ((h2 & 0xFFFF_FFFF) as f64) / 4_294_967_296.0;
        if u_thin >= survival_prob {
            return None;
        }
        let prio = splitmix64(h2);
        Some((wx, wz, prio))
    }

    fn valid_ground_cover_candidate(&mut self, gx: i32, gz: i32) -> Option<(f64, f64, u64, ())> {
        let h = hash_2d(gx, gz, self.params.seed ^ 0x4743_4F56);
        let jx = ((h & 0xFFFF_FFFF) as f64) / 4_294_967_296.0;
        let jz = (((h >> 32) & 0xFFFF_FFFF) as f64) / 4_294_967_296.0;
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

    fn valid_mangrove_candidate(&mut self, gx: i32, gz: i32) -> Option<(f64, f64, u64, f64)> {
        let (wx, wz, prio) = self.mangrove_candidate(gx, gz)?;
        let (nq, nr) = world_to_nearest_hex(wx, wz);
        let (variant_index, yaw_index) = self.resolve_tile(nq, nr);
        if !(2..CANONICAL_DUAL_BLOB_SPECS.len()).contains(&variant_index) {
            return None;
        }
        let (edge_mask, vert_mask) = CANONICAL_DUAL_BLOB_SPECS[variant_index];
        let tile_seed = 1 + edge_mask as u64 * 137 + vert_mask as u64 * 251;
        let (cx, cz) = hex_center_f64(nq, nr);
        let inv_scale = 1.0 / GLB_TO_WORLD_SCALE as f64;
        let theta = (yaw_index as f64) * std::f64::consts::FRAC_PI_3;
        let (sin_t, cos_t) = theta.sin_cos();
        let dx = (wx - cx) * inv_scale;
        let dz = (wz - cz) * inv_scale;
        let lx = dx * cos_t + dz * sin_t;
        let lz = -dx * sin_t + dz * cos_t;
        let py_glb = dual_blob_height(tile_seed, lx, lz, edge_mask, vert_mask, GLB_APOTHEM);
        if py_glb < self.params.mangrove_min_height || py_glb > self.params.mangrove_max_height {
            return None;
        }
        Some((wx, wz, prio, py_glb))
    }

    /// Multi-round deterministic local Poisson-disc selection over `[gx_min..=gx_max, gz_min..=gz_max]`.
    /// Each round adds candidates not blocked by any already-accepted or higher-priority undecided neighbor
    /// within `min_dist`, avoiding single-pass dead-neighbor blocking while staying order-independent.
    fn select_poisson_patch<T, F>(
        &mut self,
        gx_min: i32,
        gx_max: i32,
        gz_min: i32,
        gz_max: i32,
        min_dist: f64,
        mut eval_candidate: F,
    ) -> Vec<(f64, f64, u64, T)>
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
                            if ddx * ddx + ddz * ddz < min_d2
                                && (*n_prio > *prio
                                    || (*n_prio == *prio && (gx + dx as i32, gz + dz as i32) > (gx, gz)))
                            {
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
        let (cx, cz) = hex_center_f64(q, r);
        let inv_scale = 1.0 / GLB_TO_WORLD_SCALE as f64;
        let theta = (tile_yaw as f64) * std::f64::consts::FRAC_PI_3;
        let (sin_t, cos_t) = theta.sin_cos();
        let dx = (wx - cx) * inv_scale;
        let dz = (wz - cz) * inv_scale;
        let lx = dx * cos_t + dz * sin_t;
        let lz = -dx * sin_t + dz * cos_t;
        let py_glb = dual_blob_height(0, lx, lz, 0, 0, GLB_APOTHEM);
        (py_glb as f32 + ALIGN_Y_OFFSET) * GLB_TO_WORLD_SCALE
    }

    fn push_cell_and_overlays(&mut self, q: i32, r: i32) {
        let cell = self.resolve_cell(q, r);
        let variant_index = cell.variant_index;
        let tile_yaw = cell.yaw_index;
        self.cells.push(cell);

        let (cx, cz) = hex_center_f64(q, r);
        if FULL_LAND_VARIANTS.contains(&variant_index) {
            let cell_size = self.params.acacia_cell_size();
            let min_dist = self.params.acacia_min_dist.max(0.05);
            let (uc, vc) = world_to_grid(cx, cz, cell_size, TREE_GRID_ANGLE);
            let span = (2.0 / 3.0f64.sqrt()) / cell_size;
            let gx_min = (uc - span).floor() as i32;
            let gx_max = (uc + span).floor() as i32;
            let gz_min = (vc - span).floor() as i32;
            let gz_max = (vc + span).floor() as i32;

            let accepted = self.select_poisson_patch(
                gx_min,
                gx_max,
                gz_min,
                gz_max,
                min_dist,
                Self::valid_acacia_candidate,
            );
            for (wx, wz, prio, ()) in accepted {
                if world_to_nearest_hex(wx, wz) != (q, r) {
                    continue;
                }
                let hv = splitmix64(prio ^ 0xA24B_AED4_963E_E407);
                let kind_roll = ((hv >> 16) % 100) as u8;
                let idx = (hv >> 32) as usize;
                // Coastal transition variants favor scrub trees + deadwood; inland meadow/full_land favors acacias
                let is_coastal_transition = variant_index == FULL_LAND_VARIANTS[1];
                let variant = if is_coastal_transition {
                    if kind_roll < 52 {
                        SCRUB_TREE_FEATURE_START + (idx % SCRUB_TREE_FEATURE_COUNT)
                    } else if kind_roll < 84 {
                        ACACIA_FEATURE_START + (idx % ACACIA_FEATURE_COUNT)
                    } else {
                        DEADWOOD_FEATURE_START + (idx % DEADWOOD_FEATURE_COUNT)
                    }
                } else if kind_roll < 72 {
                    ACACIA_FEATURE_START + (idx % ACACIA_FEATURE_COUNT)
                } else if kind_roll < 86 {
                    SCRUB_TREE_FEATURE_START + (idx % SCRUB_TREE_FEATURE_COUNT)
                } else {
                    DEADWOOD_FEATURE_START + (idx % DEADWOOD_FEATURE_COUNT)
                };
                let yaw = ((hv >> 40) as usize) % 6;
                let wy = self.full_land_surface_world_y(q, r, tile_yaw, wx, wz);
                self.cells.push(HexCell {
                    q,
                    r,
                    world_pos: [wx as f32, wy, wz as f32],
                    variant_index: variant,
                    yaw_index: yaw,
                    caster_height: 1.0,
                    decal_slice: 0,
                });
            }

            // World-space ground-cover overlays (salicornia mats in swales,
            // coral/limestone outcrops in coastal clusters, dry tussocks inland)
            if self.params.acacia_density > 0.0 {
                let gc_cell_size = 1.65;
                let gc_min_dist = 1.15;
                let (guc, gvc) = world_to_grid(cx, cz, gc_cell_size, GROUND_COVER_GRID_ANGLE);
                let gc_span = (2.0 / 3.0f64.sqrt()) / gc_cell_size;
                let gc_accepted = self.select_poisson_patch(
                    (guc - gc_span).floor() as i32,
                    (guc + gc_span).floor() as i32,
                    (gvc - gc_span).floor() as i32,
                    (gvc + gc_span).floor() as i32,
                    gc_min_dist,
                    Self::valid_ground_cover_candidate,
                );
                for (wx, wz, prio, ()) in gc_accepted {
                    if world_to_nearest_hex(wx, wz) != (q, r) {
                        continue;
                    }
                    let swale = self.sample_swale_factor(wx, wz);
                    let coral = self.sample_coral_cluster(wx, wz);
                    let savanna = self.sample_biome_savanna_factor(wx, wz);
                    let hv = splitmix64(prio ^ 0x9E37_79B9_7F4A_7C15);
                    let roll = ((hv >> 16) % 100) as u8;
                    let idx = (hv >> 32) as usize;
                    let variant = if swale > 0.50 && roll < 68 {
                        Some(SALICORNIA_MAT_FEATURE_START + (idx % SALICORNIA_MAT_FEATURE_COUNT))
                    } else if swale <= 0.50 && coral > 0.58 && roll < 42 {
                        Some(CORAL_OUTCROP_FEATURE_START + (idx % CORAL_OUTCROP_FEATURE_COUNT))
                    } else if swale < 0.35 && savanna > 0.52 && roll < 50 {
                        Some(TUSSOCK_FEATURE_START + (idx % TUSSOCK_FEATURE_COUNT))
                    } else {
                        None
                    };
                    if let Some(variant_index) = variant {
                        let yaw = ((hv >> 40) as usize) % 6;
                        let wy = self.full_land_surface_world_y(q, r, tile_yaw, wx, wz);
                        self.cells.push(HexCell {
                            q,
                            r,
                            world_pos: [wx as f32, wy, wz as f32],
                            variant_index,
                            yaw_index: yaw,
                            caster_height: 1.0,
                            decal_slice: 0,
                        });
                    }
                }
            }
        } else if (2..CANONICAL_DUAL_BLOB_SPECS.len()).contains(&variant_index) {
            let cell_size = self.params.mangrove_cell_size();
            let min_dist = self.params.mangrove_min_dist.max(0.05);
            let (uc, vc) = world_to_grid(cx, cz, cell_size, MANGROVE_GRID_ANGLE);
            let span = (2.0 / 3.0f64.sqrt()) / cell_size;
            let gx_min = (uc - span).floor() as i32;
            let gx_max = (uc + span).floor() as i32;
            let gz_min = (vc - span).floor() as i32;
            let gz_max = (vc + span).floor() as i32;

            let accepted = self.select_poisson_patch(
                gx_min,
                gx_max,
                gz_min,
                gz_max,
                min_dist,
                Self::valid_mangrove_candidate,
            );
            for (wx, wz, prio, py_glb) in accepted {
                if world_to_nearest_hex(wx, wz) != (q, r) {
                    continue;
                }
                let wy = (py_glb as f32 + ALIGN_Y_OFFSET) * GLB_TO_WORLD_SCALE;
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
                self.cells.push(HexCell {
                    q,
                    r,
                    world_pos: [wx as f32, wy, wz as f32],
                    variant_index: variant,
                    yaw_index: yaw,
                    caster_height: 1.0,
                    decal_slice: 0,
                });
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
    pub fn extend_for_view(
        &mut self,
        width: f32,
        height: f32,
        px_per_world: f32,
        sin_pitch: f32,
        view_angle: f32,
        cam_off_px: [f32; 2],
    ) -> bool {
        let px_per_world = px_per_world.max(1e-3);
        let sin_pitch = sin_pitch.max(1e-4);
        let margin_w = 5.0f32;

        let half_w = 0.5 * width / px_per_world;
        let half_h = 0.5 * height / (px_per_world * sin_pitch);
        let cam_wx = cam_off_px[0] / px_per_world;
        let cam_wz = cam_off_px[1] / (px_per_world * sin_pitch);

        let wx_min = cam_wx - half_w - margin_w;
        let wx_max = cam_wx + half_w + margin_w;
        let wz_min = cam_wz - half_h - margin_w;
        let wz_max = cam_wz + half_h + margin_w;

        let sqrt3 = 3.0f32.sqrt();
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
                if wx >= wx_min
                    && wx <= wx_max
                    && wz >= wz_min
                    && wz <= wz_max
                    && self.generated.insert((q, r))
                {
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
    use super::*;
    use crate::renderer::FEATURE_VARIANT_START;
    use std::collections::HashMap;

    #[test]
    fn tree_placement_respects_min_spacing_and_hex_ownership() {
        let mut world = ProceduralWorld::default();
        world.extend_radius(15);

        let terrain: HashMap<(i32, i32), usize> = world
            .cells()
            .iter()
            .filter(|c| c.variant_index < FEATURE_VARIANT_START)
            .map(|c| ((c.q, c.r), c.variant_index))
            .collect();

        let acacias: Vec<&HexCell> = world
            .cells()
            .iter()
            .filter(|c| (ACACIA_FEATURE_START..ACACIA_FEATURE_START + ACACIA_FEATURE_COUNT).contains(&c.variant_index))
            .collect();
        assert!(!acacias.is_empty(), "expected acacia trees in procedural world");

        let min_acacia_d2 = (world.params().acacia_min_dist as f32 - 1e-4).powi(2);
        for (i, a) in acacias.iter().enumerate() {
            let v = terrain[&(a.q, a.r)];
            assert!(
                FULL_LAND_VARIANTS.contains(&v),
                "acacia on non-full-land hex ({}, {}) variant {}",
                a.q, a.r, v
            );
            assert_eq!(
                world_to_nearest_hex(a.world_pos[0] as f64, a.world_pos[2] as f64),
                (a.q, a.r),
                "acacia world_pos does not map to owning hex ({}, {})",
                a.q, a.r
            );
            for b in &acacias[i + 1..] {
                let dx = a.world_pos[0] - b.world_pos[0];
                let dz = a.world_pos[2] - b.world_pos[2];
                assert!(
                    dx * dx + dz * dz >= min_acacia_d2,
                    "acacias too close: ({:?}) vs ({:?})",
                    a.world_pos, b.world_pos
                );
            }
        }

        let mangroves: Vec<&HexCell> = world
            .cells()
            .iter()
            .filter(|c| (MANGROVE_FEATURE_START..MANGROVE_FEATURE_START + MANGROVE_FEATURE_COUNT).contains(&c.variant_index))
            .collect();
        assert!(!mangroves.is_empty(), "expected mangrove trees in procedural world");

        let min_mangrove_d2 = (world.params().mangrove_min_dist as f32 - 1e-4).powi(2);
        for (i, a) in mangroves.iter().enumerate() {
            let v = terrain[&(a.q, a.r)];
            assert!(
                (2..CANONICAL_DUAL_BLOB_SPECS.len()).contains(&v),
                "mangrove on non-shoreline hex ({}, {}) variant {}",
                a.q, a.r, v
            );
            assert_eq!(
                world_to_nearest_hex(a.world_pos[0] as f64, a.world_pos[2] as f64),
                (a.q, a.r),
                "mangrove world_pos does not map to owning hex ({}, {})",
                a.q, a.r
            );
            for b in &mangroves[i + 1..] {
                let dx = a.world_pos[0] - b.world_pos[0];
                let dz = a.world_pos[2] - b.world_pos[2];
                assert!(
                    dx * dx + dz * dz >= min_mangrove_d2,
                    "mangroves too close: ({:?}) vs ({:?})",
                    a.world_pos, b.world_pos
                );
            }
        }
    }

    #[test]
    fn tree_placement_is_order_independent_across_streaming() {
        let mut a = ProceduralWorld::default();
        a.extend_radius(12);

        let mut b = ProceduralWorld::default();
        let sin_p = std::f32::consts::FRAC_1_SQRT_2;
        b.extend_for_view(800.0, 600.0, 64.0, sin_p, 0.35, [300.0, -200.0]);
        b.extend_for_view(800.0, 600.0, 64.0, sin_p, 0.35, [0.0, 0.0]);
        b.extend_radius(12);

        let trees_a: Vec<([i32; 2], usize, usize, [u32; 3])> = a
            .cells()
            .iter()
            .filter(|c| c.variant_index >= FEATURE_VARIANT_START)
            .map(|c| {
                (
                    [c.q, c.r],
                    c.variant_index,
                    c.yaw_index,
                    c.world_pos.map(f32::to_bits),
                )
            })
            .collect();
        let trees_b: Vec<([i32; 2], usize, usize, [u32; 3])> = b
            .cells()
            .iter()
            .filter(|c| c.variant_index >= FEATURE_VARIANT_START)
            .map(|c| {
                (
                    [c.q, c.r],
                    c.variant_index,
                    c.yaw_index,
                    c.world_pos.map(f32::to_bits),
                )
            })
            .collect();
        assert_eq!(trees_a.len(), trees_b.len());
        for t in &trees_a {
            assert!(trees_b.contains(t), "missing tree {t:?} after streamed generation");
        }
    }

    #[test]
    fn params_partial_json_and_density_override() {
        let params: ProceduralParams = serde_json::from_str(
            r#"{ "acacia_density": 0.0, "mangrove_density_min": 0.0, "mangrove_density_max": 0.0 }"#,
        )
        .unwrap();
        assert_eq!(params.seed, DEFAULT_SEED);
        let mut world = ProceduralWorld::with_params(params);
        world.extend_radius(8);
        assert!(
            world.cells().iter().all(|c| c.variant_index < FEATURE_VARIANT_START),
            "expected zero trees when densities are 0.0"
        );
    }

    #[test]
    fn high_mangrove_density_increases_shoreline_trees() {
        let mut default_world = ProceduralWorld::default();
        default_world.extend_radius(10);
        let default_mangroves = default_world
            .cells()
            .iter()
            .filter(|c| (MANGROVE_FEATURE_START..MANGROVE_FEATURE_START + MANGROVE_FEATURE_COUNT).contains(&c.variant_index))
            .count();

        let mut dense_params = ProceduralParams::default();
        dense_params.mangrove_density_min = 1.0;
        dense_params.mangrove_density_max = 1.0;
        let mut dense_world = ProceduralWorld::with_params(dense_params);
        dense_world.extend_radius(10);
        let dense_mangroves = dense_world
            .cells()
            .iter()
            .filter(|c| (MANGROVE_FEATURE_START..MANGROVE_FEATURE_START + MANGROVE_FEATURE_COUNT).contains(&c.variant_index))
            .count();

        assert!(
            dense_mangroves > default_mangroves * 3 / 2,
            "expected dense mangroves ({dense_mangroves}) to be >1.5x default ({default_mangroves})"
        );
    }

    #[test]
    fn full_land_features_follow_terrain_undulation() {
        let mut world = ProceduralWorld::default();
        world.extend_radius(14);
        let flat_y = (GLB_GROUND_Y as f32 + ALIGN_Y_OFFSET) * GLB_TO_WORLD_SCALE;
        let min_expected = (GLB_GROUND_Y as f32 - 0.095 + ALIGN_Y_OFFSET) * GLB_TO_WORLD_SCALE;
        let max_expected = (GLB_GROUND_Y as f32 + 0.095 + ALIGN_Y_OFFSET) * GLB_TO_WORLD_SCALE;

        let mut ground_cover_ys = Vec::new();
        for cell in world.cells() {
            if cell.variant_index >= TUSSOCK_FEATURE_START {
                let wy = cell.world_pos[1];
                assert!(
                    wy >= min_expected && wy <= max_expected,
                    "ground-cover feature Y {wy} outside full-land undulation bounds [{min_expected}, {max_expected}]"
                );
                ground_cover_ys.push(wy);
            }
        }
        assert!(
            !ground_cover_ys.is_empty(),
            "expected ground-cover features in procedural world"
        );
        let has_below_flat = ground_cover_ys.iter().any(|&y| y < flat_y - 0.002);
        let has_above_flat = ground_cover_ys.iter().any(|&y| y > flat_y + 0.002);
        assert!(
            has_below_flat && has_above_flat,
            "expected ground-cover Y values to follow terrain undulation around {flat_y}"
        );
    }

    #[test]
    fn all_river_networks_connect_to_ocean() {
        use crate::world::{
            tile_connectivity, validate_connectivity, EdgeKind, CANONICAL_MOUTH_SPECS,
            CANONICAL_RIVER_SPECS,
        };

        let mut world = ProceduralWorld::default();
        world.extend_radius(30);

        // Extend any river edges that cross the radius-30 boundary so full networks are present.
        loop {
            let cells_snapshot: Vec<HexCell> = world
                .cells()
                .iter()
                .filter(|c| c.variant_index < FEATURE_VARIANT_START)
                .cloned()
                .collect();
            let by_coord: HashMap<(i32, i32), HexCell> =
                cells_snapshot.iter().map(|c| ((c.q, c.r), c.clone())).collect();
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

        let is_inland_river = |v: usize| CANONICAL_RIVER_SPECS.iter().any(|&(rv, _)| rv == v);
        let is_mouth = |v: usize| CANONICAL_MOUTH_SPECS.iter().any(|&(mv, _, _, _)| mv == v);

        let terrain: HashMap<(i32, i32), HexCell> = world
            .cells()
            .iter()
            .filter(|c| c.variant_index < FEATURE_VARIANT_START)
            .map(|c| ((c.q, c.r), c.clone()))
            .collect();

        let river_coords: Vec<(i32, i32)> = terrain
            .iter()
            .filter(|(_, c)| is_inland_river(c.variant_index) || is_mouth(c.variant_index))
            .map(|(&coord, _)| coord)
            .collect();

        assert!(!river_coords.is_empty(), "expected river tiles in world");
        assert!(
            river_coords
                .iter()
                .any(|coord| is_mouth(terrain[coord].variant_index)),
            "expected at least one river mouth tile"
        );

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
                        assert!(
                            terrain.contains_key(&n),
                            "river edge at {coord:?} dir {dir} leads to missing tile {n:?}"
                        );
                        if visited.insert(n) {
                            queue.push_back(n);
                        }
                    }
                }
            }

            assert_eq!(
                mouth_count, 1,
                "river network starting at {start:?} has {mouth_count} mouths (expected 1)"
            );
            assert_eq!(
                directed_edge_count,
                2 * (node_count - 1),
                "river network starting at {start:?} is not a tree (nodes={node_count}, directed_edges={directed_edge_count})"
            );
        }
    }

    #[test]
    fn no_rivers_when_landmass_has_no_ocean() {
        let mut params = ProceduralParams::default();
        params.water_elev_threshold = -10.0;
        params.channel1_width = -1.0;
        params.channel2_width = -1.0;
        let mut world = ProceduralWorld::with_params(params);
        world.extend_radius(15);

        let has_any_river = world.cells().iter().any(|c| {
            c.variant_index < FEATURE_VARIANT_START
                && (71..=79).contains(&c.variant_index)
        });
        assert!(!has_any_river, "expected no rivers when there is no ocean");
    }
}
