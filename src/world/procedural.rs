use std::collections::HashSet;

use crate::renderer::{
    COAST_VARIANT_OFFSET, DENSE_VARIANT_OFFSET, WATER_VARIANT_INDEX,
};

use super::{resolve_mouth_variant, resolve_river_variant, HexCell, HEX_DIRS};

const DEFAULT_SEED: u64 = 0x4D41_4E47_524F_5645; // "MANGROVE"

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

#[inline]
fn deterministic_yaw(q: i32, r: i32, seed: u64) -> usize {
    (hash_2d(q, r, seed) % 6) as usize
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

    fn warped_pos(&self, q: i32, r: i32) -> (f64, f64) {
        let (x, z) = hex_center_f64(q, r);
        let warp_scale = 0.065;
        let warp_amp = 4.5;
        let wx = fbm2(x * warp_scale + 11.3, z * warp_scale - 7.1, self.seed ^ 0xA1, 2);
        let wz = fbm2(x * warp_scale - 5.7, z * warp_scale + 19.4, self.seed ^ 0xB2, 2);
        (x + wx * warp_amp, z + wz * warp_amp)
    }

    fn is_water(&self, q: i32, r: i32) -> bool {
        let (wx, wz) = self.warped_pos(q, r);
        let elev = fbm2(wx * 0.045 + 3.1, wz * 0.045 - 2.4, self.seed ^ 0xC3, 3);
        elev < -0.22
    }

    fn river_fields(&self, q: i32, r: i32) -> (f64, f64) {
        let (wx, wz) = self.warped_pos(q, r);
        let f1 = fbm2(wx * 0.042 + 0.4, wz * 0.042 - 0.8, self.seed ^ 0xD4, 2);
        let f2 = fbm2(wx * 0.038 - 17.2, wz * 0.038 + 9.6, self.seed ^ 0xE5, 2);
        (f1, f2)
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

    fn is_raw_inland_river(&self, q: i32, r: i32) -> bool {
        if self.is_water(q, r) || self.water_mask(q, r) != 0 {
            return false;
        }
        let (f1, f2) = self.river_fields(q, r);
        let mut cross1 = false;
        let mut cross2 = false;
        for &(dq, dr) in &HEX_DIRS {
            let (nf1, nf2) = self.river_fields(q + dq, r + dr);
            if f1 >= 0.0 && nf1 < 0.0 {
                cross1 = true;
            }
            if f2 >= 0.0 && nf2 < 0.0 {
                cross2 = true;
            }
        }
        cross1 || cross2
    }

    fn is_inland_river(&self, q: i32, r: i32) -> bool {
        if !self.is_raw_inland_river(q, r) {
            return false;
        }
        HEX_DIRS
            .iter()
            .any(|&(dq, dr)| self.is_raw_inland_river(q + dq, r + dr))
    }

    fn mouth_variant(&self, q: i32, r: i32) -> Option<(usize, usize)> {
        if self.is_water(q, r) {
            return None;
        }
        let w_mask = self.water_mask(q, r);
        if w_mask == 0 {
            return None;
        }
        let mut inland_river_mask = 0u8;
        for (bit, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
            if self.is_inland_river(q + dq, r + dr) {
                inland_river_mask |= 1 << bit;
            }
        }
        resolve_mouth_variant(inland_river_mask, w_mask)
    }

    fn is_dense(&self, q: i32, r: i32) -> bool {
        if self.is_water(q, r) || self.water_mask(q, r) != 0 || self.is_inland_river(q, r) {
            return false;
        }
        let (x, z) = hex_center_f64(q, r);
        let grove = fbm2(x * 0.11 + 4.7, z * 0.11 - 3.3, self.seed ^ 0xF6, 2);
        grove > 0.12
    }

    fn resolve_cell(&self, q: i32, r: i32) -> HexCell {
        let sqrt3 = 3.0f32.sqrt();
        let x = sqrt3 * (q as f32 + r as f32 * 0.5);
        let z = -1.5 * r as f32;

        let (variant_index, yaw_index) = if self.is_water(q, r) {
            (WATER_VARIANT_INDEX, deterministic_yaw(q, r, self.seed))
        } else if let Some((v, y)) = self.mouth_variant(q, r) {
            (v, y)
        } else {
            let water_mask = self.water_mask(q, r);
            if water_mask != 0 {
                let (orbit_index, yaw_index) = resolve_river_variant(water_mask);
                (COAST_VARIANT_OFFSET + orbit_index, yaw_index)
            } else if self.is_inland_river(q, r) {
                let mut river_mask = 0u8;
                for (bit, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
                    let nq = q + dq;
                    let nr = r + dr;
                    if self.is_inland_river(nq, nr) || self.mouth_variant(nq, nr).is_some() {
                        river_mask |= 1 << bit;
                    }
                }
                resolve_river_variant(river_mask)
            } else if self.is_dense(q, r) {
                (DENSE_VARIANT_OFFSET, deterministic_yaw(q, r, self.seed))
            } else {
                let mut dense_mask = 0u8;
                for (bit, &(dq, dr)) in HEX_DIRS.iter().enumerate() {
                    if self.is_dense(q + dq, r + dr) {
                        dense_mask |= 1 << bit;
                    }
                }
                if dense_mask == 0 {
                    (0, deterministic_yaw(q, r, self.seed))
                } else {
                    let (orbit_index, yaw_index) = resolve_river_variant(dense_mask);
                    (DENSE_VARIANT_OFFSET + orbit_index, yaw_index)
                }
            }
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

    /// Ensure all hexes within `radius` around `(0, 0)` are generated.
    /// Returns `true` if any new cells were added.
    pub fn extend_radius(&mut self, radius: i32) -> bool {
        let mut added = false;
        for q in -radius..=radius {
            let r1 = (-radius).max(-q - radius);
            let r2 = radius.min(-q + radius);
            for r in r1..=r2 {
                if self.generated.insert((q, r)) {
                    self.cells.push(self.resolve_cell(q, r));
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
                    self.cells.push(self.resolve_cell(q, r));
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
