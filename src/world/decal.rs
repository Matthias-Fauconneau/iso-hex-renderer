use super::procedural::{fbm2, hash_2d, ProceduralWorld};
use super::HexCell;
use crate::renderer::{
    CORAL_OUTCROP_FEATURE_COUNT, CORAL_OUTCROP_FEATURE_START, FULL_LAND_VARIANTS,
};
use vulkano::buffer::BufferContents;

/// Conservative world-space outer radius of a unit hex tile (circumradius = 1.0).
const HEX_CULL_RADIUS: f32 = 1.05;
/// Maximum decals referenced by a single hex cell (packed in 8 bits of `decal_slice`).
const MAX_DECALS_PER_CELL: usize = 16;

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

#[inline]
fn linear_to_srgb_u8(c: f64) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Minimal 2D cellular distance (F2 - F1) for pitted limestone / desiccation cracks.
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

/// Generate a procedural `width x height` RGBA8 sRGB weathered fossil-coral / limestone apron decal.
pub fn generate_limestone_decal_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; (width * height * 4) as usize];
    for py in 0..height {
        let v = (py as f64 + 0.5) / height as f64 * 2.0 - 1.0;
        for px in 0..width {
            let u = (px as f64 + 0.5) / width as f64 * 2.0 - 1.0;

            let warp_x = fbm2(u * 2.4 + 3.1, v * 2.4 - 2.3, seed ^ 0x11, 3) * 0.22;
            let warp_y = fbm2(u * 2.4 - 4.7, v * 2.4 + 1.9, seed ^ 0x22, 3) * 0.22;
            let r = ((u + warp_x).powi(2) + (v + warp_y).powi(2)).sqrt();
            let detail = fbm2(u * 7.5 + 1.7, v * 7.5 - 3.1, seed ^ 0x33, 3) * 0.14;
            let alpha = 1.0 - smoothstep(0.55, 0.92, r + detail);

            let crack = cellular_edge(u * 4.8 + warp_x * 2.0, v * 4.8 + warp_y * 2.0, seed ^ 0x44);
            let pit = 1.0 - smoothstep(0.02, 0.12, crack);
            let grain = fbm2(u * 16.0, v * 16.0, seed ^ 0x55, 2) * 0.06;

            let base_r = 0.62 + grain - pit * 0.14;
            let base_g = 0.55 + grain - pit * 0.13;
            let base_b = 0.43 + grain - pit * 0.11;

            let idx = ((py * width + px) * 4) as usize;
            out[idx] = linear_to_srgb_u8(base_r);
            out[idx + 1] = linear_to_srgb_u8(base_g);
            out[idx + 2] = linear_to_srgb_u8(base_b);
            out[idx + 3] = (alpha * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Generate a procedural `width x height` RGBA8 sRGB damp halophyte swale silt decal.
pub fn generate_swale_decal_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; (width * height * 4) as usize];
    for py in 0..height {
        let v = (py as f64 + 0.5) / height as f64 * 2.0 - 1.0;
        for px in 0..width {
            let u = (px as f64 + 0.5) / width as f64 * 2.0 - 1.0;

            let warp_x = fbm2(u * 2.2 - 1.5, v * 2.2 + 4.3, seed ^ 0xA1, 3) * 0.28;
            let warp_y = fbm2(u * 2.2 + 5.1, v * 2.2 - 2.9, seed ^ 0xB2, 3) * 0.28;
            let r = ((u + warp_x).powi(2) + (v + warp_y).powi(2)).sqrt();
            let detail = fbm2(u * 5.8 + 2.1, v * 5.8 - 1.4, seed ^ 0xC3, 3) * 0.12;
            let edge = r + detail;

            let alpha = 1.0 - smoothstep(0.58, 0.95, edge);
            let core_t = 1.0 - smoothstep(0.35, 0.68, edge);
            let mottle = fbm2(u * 12.0, v * 12.0, seed ^ 0xD4, 2) * 0.03;

            // Damp olive-brown rim -> dark wet organic silt core
            let rim_rgb = [0.19 + mottle, 0.16 + mottle, 0.11 + mottle];
            let core_rgb = [0.085 + mottle, 0.075 + mottle, 0.058 + mottle];

            let idx = ((py * width + px) * 4) as usize;
            out[idx] = linear_to_srgb_u8(rim_rgb[0] + (core_rgb[0] - rim_rgb[0]) * core_t);
            out[idx + 1] = linear_to_srgb_u8(rim_rgb[1] + (core_rgb[1] - rim_rgb[1]) * core_t);
            out[idx + 2] = linear_to_srgb_u8(rim_rgb[2] + (core_rgb[2] - rim_rgb[2]) * core_t);
            out[idx + 3] = (alpha * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Place ground decals for coral/limestone outcrops and damp halophyte swales,
/// and cull them per hex cell.
pub fn build_terrain_decals(
    cells: &[HexCell],
    world: &ProceduralWorld,
    limestone_tex_ids: &[u32],
    swale_tex_ids: &[u32],
    seed: u64,
) -> (Vec<GroundDecal>, Vec<u32>, Vec<u32>) {
    if cells.is_empty() || (limestone_tex_ids.is_empty() && swale_tex_ids.is_empty()) {
        return (Vec::new(), Vec::new(), vec![0u32; cells.len()]);
    }

    let mut decals = Vec::new();
    let mut radii = Vec::new();
    let coral_end = CORAL_OUTCROP_FEATURE_START + CORAL_OUTCROP_FEATURE_COUNT;

    for cell in cells {
        if !limestone_tex_ids.is_empty()
            && (CORAL_OUTCROP_FEATURE_START..coral_end).contains(&cell.variant_index)
        {
            let h = hash_2d(
                (cell.world_pos[0] * 100.0).round() as i32,
                (cell.world_pos[2] * 100.0).round() as i32,
                seed ^ 0xC04A_0001,
            );
            let u0 = (h & 0xFFFF) as f32 / 65535.0;
            let u1 = ((h >> 16) & 0xFFFF) as f32 / 65535.0;
            let u2 = ((h >> 32) & 0xFFFF) as f32 / 65535.0;

            let angle = u0 * std::f32::consts::TAU;
            let half_x = 0.65 + u1 * 0.30;
            let half_z = 0.55 + u2 * 0.30;
            let tex_id = limestone_tex_ids[(h as usize) % limestone_tex_ids.len()];

            decals.push(GroundDecal {
                center_xz: [cell.world_pos[0], cell.world_pos[2]],
                inv_half_extents: [1.0 / half_x, 1.0 / half_z],
                rot_sin_cos: [angle.sin(), angle.cos()],
                tex_id,
                opacity: 0.78,
            });
            radii.push((half_x * half_x + half_z * half_z).sqrt());
        } else if !swale_tex_ids.is_empty() && FULL_LAND_VARIANTS.contains(&cell.variant_index) {
            let swale = world.sample_swale_factor(cell.world_pos[0] as f64, cell.world_pos[2] as f64);
            if swale > 0.45 {
                let h = hash_2d(cell.q, cell.r, seed ^ 0x5A1E_0001);
                let u0 = (h & 0xFFFF) as f32 / 65535.0;
                let u1 = ((h >> 16) & 0xFFFF) as f32 / 65535.0;
                let u2 = ((h >> 32) & 0xFFFF) as f32 / 65535.0;
                let u3 = ((h >> 48) & 0xFFFF) as f32 / 65535.0;

                let angle = u0 * std::f32::consts::TAU;
                // Larger than a single hex radius so swale patches blend seamlessly across hex edges
                let half_x = 0.95 + u1 * 0.55;
                let half_z = 0.80 + u2 * 0.50;
                let ox = (u2 - 0.5) * 0.45;
                let oz = (u3 - 0.5) * 0.45;
                let tex_id = swale_tex_ids[(h as usize) % swale_tex_ids.len()];
                let strength = ((swale - 0.45) / 0.55).clamp(0.0, 1.0);

                decals.push(GroundDecal {
                    center_xz: [cell.world_pos[0] + ox, cell.world_pos[2] + oz],
                    inv_half_extents: [1.0 / half_x, 1.0 / half_z],
                    rot_sin_cos: [angle.sin(), angle.cos()],
                    tex_id,
                    opacity: 0.45 + 0.35 * strength,
                });
                radii.push((half_x * half_x + half_z * half_z).sqrt());
            }
        }
    }

    let mut decal_indices = Vec::new();
    let mut per_cell_slices = Vec::with_capacity(cells.len());
    for cell in cells {
        let cx = cell.world_pos[0];
        let cz = cell.world_pos[2];
        let offset = decal_indices.len() as u32;
        let mut count = 0u32;
        for (i, d) in decals.iter().enumerate() {
            let max_r = HEX_CULL_RADIUS + radii[i];
            let dx = d.center_xz[0] - cx;
            let dz = d.center_xz[1] - cz;
            if dx * dx + dz * dz <= max_r * max_r {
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
