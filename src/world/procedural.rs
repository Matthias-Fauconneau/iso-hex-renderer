use std::collections::HashSet;

use super::{resolve_dual_blob_variant, ww_vertex_mask, HexCell, HEX_DIRS};
use crate::renderer::{
    mesh3d::GLB_TO_WORLD_SCALE,
    FEATURE_VARIANT_COUNT, FEATURE_VARIANT_START, FULL_LAND_VARIANTS,
};

const DEFAULT_SEED: u64 = 0x4D41_4E47_524F_5645; // "MANGROVE"
// Dual-blob full-land surface height (GROUND_Y = 0.28 + align_y_offset = 0.6376444) in world units.
const LAND_SURFACE_WORLD_Y: f32 = (0.28 + 0.6376444) * GLB_TO_WORLD_SCALE;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash_2d(ix: i32, iz: i32, seed: u64) -> u64 {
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

fn fbm2(x: f64, z: f64, seed: u64, octaves: u32) -> f64 {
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

/// Infinite, deterministic procedural mangrove world that generates hexes just-in-time
/// as the camera pans or zooms out.
pub struct ProceduralWorld {
    seed: u64,
    generated: HashSet<(i32, i32)>,
    cells: Vec<HexCell>,
}

impl Default for ProceduralWorld {
    fn default() -> Self {
        Self::new(DEFAULT_SEED)
    }
}

impl ProceduralWorld {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            generated: HashSet::new(),
            cells: Vec::new(),
        }
    }

    pub fn cells(&self) -> &[HexCell] {
        &self.cells
    }

    fn is_water_at(&self, x: f64, z: f64) -> bool {
        let warp_scale = 0.065;
        let warp_amp = 4.5;
        let wx = x + fbm2(x * warp_scale + 11.3, z * warp_scale - 7.1, self.seed ^ 0xA1, 2) * warp_amp;
        let wz = z + fbm2(x * warp_scale - 5.7, z * warp_scale + 19.4, self.seed ^ 0xB2, 2) * warp_amp;
        let elev = fbm2(wx * 0.045 + 3.1, wz * 0.045 - 2.4, self.seed ^ 0xC3, 3);
        // Channel network carving estuaries through the land
        let c1 = fbm2(wx * 0.042 + 0.4, wz * 0.042 - 0.8, self.seed ^ 0xD4, 2).abs();
        let c2 = fbm2(wx * 0.038 - 17.2, wz * 0.038 + 9.6, self.seed ^ 0xE5, 2).abs();
        elev < -0.18 || c1 < 0.085 || c2 < 0.075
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

    fn corner_nick_mask(&self, q: i32, r: i32, edge_mask: u8) -> u8 {
        let (cx, cz) = hex_center_f64(q, r);
        let rv = 2.0 / 3.0f64.sqrt();
        let mut vm = 0u8;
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

    fn resolve_cell(&self, q: i32, r: i32) -> HexCell {
        let sqrt3 = 3.0f32.sqrt();
        let x = sqrt3 * (q as f32 + r as f32 * 0.5);
        let z = -1.5 * r as f32;
        let pick = hash_2d(q, r, self.seed) as usize;

        let (variant_index, yaw_index) = if self.is_water(q, r) {
            resolve_dual_blob_variant(63, 63, pick)
        } else {
            let edge_mask = self.water_mask(q, r);
            let vert_mask = ww_vertex_mask(edge_mask) | self.corner_nick_mask(q, r, edge_mask);
            resolve_dual_blob_variant(edge_mask, vert_mask, pick)
        };

        HexCell {
            q,
            r,
            world_pos: [x, 0.0, z],
            variant_index,
            yaw_index,
            caster_height: 1.0,
        }
    }

    fn push_cell_and_overlays(&mut self, q: i32, r: i32) {
        let cell = self.resolve_cell(q, r);
        let variant_index = cell.variant_index;
        let cx = cell.world_pos[0];
        let cz = cell.world_pos[2];
        self.cells.push(cell);

        if !FULL_LAND_VARIANTS.contains(&variant_index) {
            return;
        }

        // Smooth forest-density noise drives 0..=3 extra Vachellia tortilis overlays per full-land hex.
        let density = fbm2(
            cx as f64 * 0.12 + 31.7,
            cz as f64 * 0.12 - 19.3,
            self.seed ^ 0xF1,
            2,
        );
        let tree_count = if density < -0.15 {
            0
        } else if density < 0.15 {
            1
        } else if density < 0.40 {
            2
        } else {
            3
        };

        let base_h = hash_2d(q, r, self.seed ^ 0x5452_4545);
        for i in 0..tree_count {
            let h = splitmix64(base_h ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let ang = ((h & 0xFFFF) as f32 / 65536.0) * std::f32::consts::TAU;
            let rad = 0.15 + (((h >> 16) & 0xFFFF) as f32 / 65536.0) * 0.48;
            let (s, c) = ang.sin_cos();
            let variant = FEATURE_VARIANT_START + (((h >> 32) as usize) % FEATURE_VARIANT_COUNT);
            let yaw = ((h >> 40) as usize) % 6;
            self.cells.push(HexCell {
                q,
                r,
                world_pos: [cx + c * rad, LAND_SURFACE_WORLD_Y, cz + s * rad],
                variant_index: variant,
                yaw_index: yaw,
                caster_height: 1.0,
            });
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
