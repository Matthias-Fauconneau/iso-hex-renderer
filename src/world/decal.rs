use super::procedural::{fbm2, hash_2d};
use super::HexCell;
use crate::renderer::FULL_LAND_VARIANTS;
use vulkano::buffer::BufferContents;

/// Conservative world-space outer radius of a unit hex tile (circumradius = 1.0).
const HEX_CULL_RADIUS: f32 = 1.05;
/// Maximum decals referenced by a single hex cell (packed in 8 bits of `decal_slice`).
const MAX_DECALS_PER_CELL: usize = 16;
const SALTPAN_VARIANT_INDEX: usize = FULL_LAND_VARIANTS[2];

/// GPU-side oriented ground decal evaluated in unrotated world-space XZ.
#[repr(C)]
#[derive(Clone, Copy, BufferContents)]
pub struct GroundDecal {
    pub center_xz: [f32; 2],
    pub inv_half_extents: [f32; 2],
    pub rot_sin_cos: [f32; 2],
    pub tex_id: u32,
    pub opacity: f32,
}

#[inline]
pub fn pack_decal_slice(offset: u32, count: u32) -> u32 {
    (offset & 0x00FF_FFFF) | ((count.min(255)) << 24)
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Minimal 2D cellular distance (F2 - F1) for polygonal salt-crust cracks.
fn cellular_edge(x: f64, y: f64, seed: u64) -> f64 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - x.floor();
    let fy = y - y.floor();

    let mut d1 = f64::INFINITY;
    let mut d2 = f64::INFINITY;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let h = hash_2d(ix + dx, iy + dy, seed);
            let ox = (h & 0xFFFF) as f64 / 65535.0;
            let oy = ((h >> 16) & 0xFFFF) as f64 / 65535.0;
            let px = dx as f64 + ox - fx;
            let py = dy as f64 + oy - fy;
            let d = (px * px + py * py).sqrt();
            if d < d1 {
                d2 = d1;
                d1 = d;
            } else if d < d2 {
                d2 = d;
            }
        }
    }
    (d2 - d1).max(0.0)
}

/// Generate a procedural `width x height` RGBA8 sRGB salt-pan crust decal texture.
pub fn generate_saltpan_decal_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; (width * height * 4) as usize];
    for py in 0..height {
        let v = (py as f64 + 0.5) / height as f64 * 2.0 - 1.0;
        for px in 0..width {
            let u = (px as f64 + 0.5) / width as f64 * 2.0 - 1.0;

            let warp_x = fbm2(u * 2.6 + 4.1, v * 2.6 - 1.9, seed ^ 0x11, 3) * 0.24;
            let warp_y = fbm2(u * 2.6 - 3.7, v * 2.6 + 5.3, seed ^ 0x22, 3) * 0.24;
            let r = ((u + warp_x).powi(2) + (v + warp_y).powi(2)).sqrt();

            // Outer damp mud/brine rim + inner crystalline crust
            let detail = fbm2(u * 6.5 + 1.3, v * 6.5 - 2.7, seed ^ 0x33, 3) * 0.12;
            let edge = r + detail;
            let rim_alpha = 1.0 - smoothstep(0.68, 0.94, edge);
            let crust_t = 1.0 - smoothstep(0.50, 0.72, edge);

            // Polygonal salt-crust cracks in interior
            let crack_dist = cellular_edge(u * 5.2 + warp_x * 2.0, v * 5.2 + warp_y * 2.0, seed ^ 0x44);
            let crack_ridge = 1.0 - smoothstep(0.02, 0.11, crack_dist);
            let micro = fbm2(u * 14.0, v * 14.0, seed ^ 0x55, 2) * 0.04;

            // Damp dark brine rim -> bright pale salt crust
            let rim_rgb = [0.24, 0.21, 0.17];
            let crust_base = [
                (0.91 + micro - crack_ridge * 0.11).clamp(0.0, 1.0),
                (0.89 + micro - crack_ridge * 0.13).clamp(0.0, 1.0),
                (0.84 + micro - crack_ridge * 0.16).clamp(0.0, 1.0),
            ];

            let linear_to_srgb = |c: f64| -> u8 {
                let s = if c <= 0.0031308 {
                    c * 12.92
                } else {
                    1.055 * c.powf(1.0 / 2.4) - 0.055
                };
                (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
            };

            let idx = ((py * width + px) * 4) as usize;
            out[idx] = linear_to_srgb(rim_rgb[0] + (crust_base[0] - rim_rgb[0]) * crust_t);
            out[idx + 1] = linear_to_srgb(rim_rgb[1] + (crust_base[1] - rim_rgb[1]) * crust_t);
            out[idx + 2] = linear_to_srgb(rim_rgb[2] + (crust_base[2] - rim_rgb[2]) * crust_t);
            out[idx + 3] = (rim_alpha * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Place salt-pan ground decals across salt-pan cells and cull them per hex cell.
pub fn build_saltpan_decals(
    cells: &[HexCell],
    tex_ids: &[u32],
    seed: u64,
) -> (Vec<GroundDecal>, Vec<u32>, Vec<u32>) {
    if tex_ids.is_empty() || cells.is_empty() {
        return (Vec::new(), Vec::new(), vec![0u32; cells.len()]);
    }

    let mut decals = Vec::new();
    let mut radii = Vec::new();

    for cell in cells {
        if cell.variant_index != SALTPAN_VARIANT_INDEX {
            continue;
        }
        let h = hash_2d(cell.q, cell.r, seed ^ 0x5A17_0001);
        let u0 = (h & 0xFFFF) as f32 / 65535.0;
        let u1 = ((h >> 16) & 0xFFFF) as f32 / 65535.0;
        let u2 = ((h >> 32) & 0xFFFF) as f32 / 65535.0;
        let u3 = ((h >> 48) & 0xFFFF) as f32 / 65535.0;

        let angle = u0 * std::f32::consts::TAU;
        let half_x = 1.05 + u1 * 0.70;
        let half_z = 0.90 + u2 * 0.65;
        let ox = (u2 - 0.5) * 0.45;
        let oz = (u3 - 0.5) * 0.45;
        let tex_id = tex_ids[(h as usize) % tex_ids.len()];

        decals.push(GroundDecal {
            center_xz: [cell.world_pos[0] + ox, cell.world_pos[2] + oz],
            inv_half_extents: [1.0 / half_x, 1.0 / half_z],
            rot_sin_cos: [angle.sin(), angle.cos()],
            tex_id,
            opacity: 0.88,
        });
        radii.push((half_x * half_x + half_z * half_z).sqrt());
    }

    let mut decal_indices = Vec::new();
    let mut per_cell_slices = Vec::with_capacity(cells.len());

    for cell in cells {
        let offset = decal_indices.len() as u32;
        let mut count = 0u32;
        let cx = cell.world_pos[0];
        let cz = cell.world_pos[2];

        for (i, d) in decals.iter().enumerate() {
            let max_dist = radii[i] + HEX_CULL_RADIUS;
            let dx = cx - d.center_xz[0];
            let dz = cz - d.center_xz[1];
            if dx * dx + dz * dz <= max_dist * max_dist {
                decal_indices.push(i as u32);
                count += 1;
                if count as usize >= MAX_DECALS_PER_CELL {
                    break;
                }
            }
        }
        per_cell_slices.push(pack_decal_slice(offset, count));
    }

    (decals, decal_indices, per_cell_slices)
}
