use clap::Args;
use std::f64::consts::FRAC_PI_3;
use std::path::{Path, PathBuf};

use crate::glb::GlbDoc;

const APOTHEM: f64 = 6.0;
const EDGE_MARGIN: f64 = 0.02;
const SAMPLE_COUNT: usize = 65;

const CANONICAL_MASKS: [u8; 14] = [
    0b000000, // 00_none
    0b000001, // 01_single
    0b000011, // 02_bend60
    0b000101, // 03_bend120
    0b001001, // 04_straight
    0b000111, // 05_tri_adj
    0b001011, // 06_tri_asym_a
    0b001101, // 07_tri_asym_b
    0b010101, // 08_tri_sym
    0b001111, // 09_quad_adj
    0b010111, // 10_quad_skew
    0b011011, // 11_quad_opp
    0b011111, // 12_five
    0b111111, // 13_six
];

const VARIANT_NAMES: [&str; 14] = [
    "00_none",
    "01_single",
    "02_bend60",
    "03_bend120",
    "04_straight",
    "05_tri_adj",
    "06_tri_asym_a",
    "07_tri_asym_b",
    "08_tri_sym",
    "09_quad_adj",
    "10_quad_skew",
    "11_quad_opp",
    "12_five",
    "13_six",
];

#[derive(Args, Debug, Clone)]
pub struct AssertSeamlessArgs {
    /// Asset directories to check (default: assets/source assets/3d assets/impostors)
    pub dirs: Vec<PathBuf>,

    /// Max allowed height difference on land edges
    #[arg(long, default_value_t = 0.005)]
    pub land_tol: f64,

    /// Max allowed height difference on river edges
    #[arg(long, default_value_t = 0.03)]
    pub river_tol: f64,

    /// Max allowed height difference on water surfaces
    #[arg(long, default_value_t = 0.005)]
    pub water_tol: f64,
}

#[derive(Clone, Copy)]
enum Family {
    Tile,
    Dense,
    Coast,
    Mouth,
    Water,
    DualBlob,
}

struct TileSpec {
    path: PathBuf,
    family: Family,
    mask: u8,
    water_mask: u8,
}

pub struct SeamReport {
    pub directory: PathBuf,
    pub tiles_checked: usize,
    pub land_edges: usize,
    pub river_edges: usize,
    pub coast_edges: usize,
    pub water_edges: usize,
    pub max_land_diff: f64,
    pub max_river_diff: f64,
    pub water_y_spread: f64,
}

type Tri = [[f64; 3]; 3];

fn half_len() -> f64 {
    APOTHEM / 3.0f64.sqrt()
}

fn edge_vector(e: usize) -> (f64, f64, f64, f64) {
    let a = (e as f64) * FRAC_PI_3;
    let (s, c) = a.sin_cos();
    (c, s, -s, c)
}

fn discover_tiles(directory: &Path) -> Vec<TileSpec> {
    let mut specs = Vec::new();
    for (i, vname) in VARIANT_NAMES.iter().enumerate() {
        let mask = CANONICAL_MASKS[i];
        let tile_path = directory.join(format!("tile_{vname}.glb"));
        if tile_path.is_file() {
            specs.push(TileSpec {
                path: tile_path,
                family: Family::Tile,
                mask,
                water_mask: 0,
            });
        }
        let dense_path = if i == 0 {
            directory.join("dense_00_none.glb")
        } else {
            directory.join(format!("dense_trans_{vname}.glb"))
        };
        if dense_path.is_file() {
            specs.push(TileSpec {
                path: dense_path,
                family: Family::Dense,
                mask: 0,
                water_mask: 0,
            });
        }
        if i > 0 {
            let coast_path = directory.join(format!("coast_{vname}.glb"));
            if coast_path.is_file() {
                specs.push(TileSpec {
                    path: coast_path,
                    family: Family::Coast,
                    mask,
                    water_mask: mask,
                });
            }
        }
    }
    for (mname, water_mask) in [
        ("mouth_01_straight", 0b00_0001u8),
        ("mouth_02_bay", 0b10_0011u8),
        ("mouth_03_corner_cw", 0b00_0011u8),
        ("mouth_04_corner_ccw", 0b10_0001u8),
        ("river_mouth_01_straight", 0b00_0001u8),
        ("river_mouth_02_half_plane", 0b10_0011u8),
        ("river_mouth_03_corner_cw", 0b00_0011u8),
        ("river_mouth_04_corner_ccw", 0b10_0001u8),
    ] {
        let mouth_path = directory.join(format!("{mname}.glb"));
        if mouth_path.is_file() {
            specs.push(TileSpec {
                path: mouth_path,
                family: Family::Mouth,
                mask: 0b00_1000,
                water_mask,
            });
        }
    }
    for (rname, rmask) in [
        ("river_01_straight", 9u8),
        ("river_02_bend120", 5u8),
        ("river_03_bend60", 3u8),
        ("river_04_confluence", 42u8),
        ("river_05_headwater", 1u8),
    ] {
        let r_path = directory.join(format!("{rname}.glb"));
        if r_path.is_file() {
            specs.push(TileSpec {
                path: r_path,
                family: Family::Tile,
                mask: rmask,
                water_mask: 0,
            });
        }
    }
    let water_path = directory.join("water_00_open.glb");
    if water_path.is_file() {
        specs.push(TileSpec {
            path: water_path,
            family: Family::Water,
            mask: 0b111111,
            water_mask: 0b111111,
        });
    }
    for (dname, edge_mask, vert_mask) in [
        ("db_01_full_water", 63u8, 63u8),
        ("db_02_full_land", 0, 0),
        ("db_02b_full_land_grove", 0, 0),
        ("db_02d_full_land_meadow", 0, 0),
        ("db_03_half_plane", 7, 3),
        ("db_04_convex_coast", 15, 7),
        ("db_05_concave_bay", 3, 1),
        ("db_06_straight_channel", 54, 18),
        ("db_07_land_tongue", 55, 51),
        ("db_08_water_pocket", 1, 0),
        ("db_09_land_corner_nick", 0, 1),
        ("db_10_convex_bevel", 15, 23),
        ("db_11_half_plane_nick_left", 7, 11),
        ("db_12_half_plane_nick_right", 7, 19),
        ("db_13_concave_bay_nick", 3, 9),
        ("db_14_dogleg_left", 58, 24),
        ("db_15_dogleg_right", 44, 4),
        ("db_16_angled_cove_left", 8, 0),
        ("db_17_angled_cove_right", 4, 0),
        ("db_18_bifurcation_left", 52, 16),
        ("db_19_bifurcation_right", 24, 8),
        ("db_20_double_bends", 36, 0),
        ("db_21_birdsfoot_delta", 42, 0),
        ("db_22_bend120", 5, 0),
        ("db_23_half_plane_nick_both", 7, 27),
        ("db_24_half_plane_bevel_left", 7, 7),
        ("db_25_half_plane_bevel_right", 7, 35),
        ("db_26_half_plane_bevel_both", 7, 39),
        ("db_27_concave_bay_bevel_left", 3, 3),
        ("db_28_concave_bay_bevel_right", 3, 33),
        ("db_29_concave_bay_bevel_both", 3, 35),
        ("db_30_convex_coast_bevel_left", 15, 15),
        ("db_31_convex_coast_bevel_right", 15, 39),
        ("db_32_convex_coast_bevel_both", 15, 47),
        ("db_33_water_pocket_bevel_left", 1, 1),
        ("db_34_water_pocket_bevel_right", 1, 32),
        ("db_35_water_pocket_bevel_both", 1, 33),
        ("db_36_bend120_bevel_v01", 5, 1),
        ("db_37_bend120_bevel_v02", 5, 2),
        ("db_38_bend120_bevel_v03", 5, 3),
        ("db_39_bend120_bevel_v04", 5, 4),
        ("db_40_bend120_bevel_v07", 5, 7),
        ("db_41_bend120_bevel_v33", 5, 33),
        ("db_42_bend120_bevel_v35", 5, 35),
        ("db_43_double_bends_bevel_v48", 36, 48),
        ("db_44_dogleg_right_bevel_v12", 44, 12),
        ("db_45_dogleg_right_bevel_v28", 44, 28),
        ("db_46_dogleg_right_bevel_v52", 44, 52),
        ("db_47_dogleg_right_bevel_v06", 44, 6),
        ("db_48_dogleg_right_bevel_v14", 44, 14),
        ("db_49_dogleg_right_bevel_v30", 44, 30),
        ("db_50_bifurcation_left_bevel_v24", 52, 24),
        ("db_51_bifurcation_left_bevel_v28", 52, 28),
        ("db_52_bifurcation_left_bevel_v48", 52, 48),
        ("db_53_bifurcation_left_bevel_v56", 52, 56),
        ("db_54_bifurcation_left_bevel_v18", 52, 18),
        ("db_55_dogleg_left_bevel_v56", 58, 56),
        ("db_56_dogleg_left_bevel_v57", 58, 57),
        ("db_57_dogleg_left_bevel_v28", 58, 28),
        ("db_58_straight_channel_bevel_v22", 54, 22),
        ("db_59_straight_channel_bevel_v26", 54, 26),
        ("db_60_straight_channel_bevel_v58", 54, 58),
        ("db_61_straight_channel_bevel_v31", 54, 31),
        ("db_62_land_tongue_bevel_v55", 55, 55),
        ("db_63_land_tongue_bevel_v59", 55, 59),
        ("db_64_land_tongue_bevel_v63", 55, 63),
        ("db_65_straight_channel_bevel_all", 54, 63),
        ("db_66_dogleg_left_bevel_all", 58, 63),
        ("db_67_dogleg_right_bevel_all", 44, 62),
        ("db_68_bifurcation_left_bevel_all", 52, 62),
        ("db_69_double_bends_bevel_all", 36, 54),
        ("db_70_birdsfoot_delta_bevel_all", 42, 63),
        ("db_71_bend120_bevel_all", 5, 39),
    ] {
        let db_path = directory.join(format!("{dname}.glb"));
        if db_path.is_file() {
            specs.push(TileSpec {
                path: db_path,
                family: if edge_mask == 63 && vert_mask == 63 {
                    Family::Water
                } else {
                    Family::DualBlob
                },
                mask: edge_mask,
                water_mask: vert_mask,
            });
        }
    }
    specs
}

struct ReceiverMesh {
    ground: Vec<Tri>,
    water: Vec<Tri>,
    ground_verts: Vec<([f64; 3], [f32; 3])>,
    water_verts: Vec<([f64; 3], [f32; 3])>,
    skirt_verts: Vec<[f64; 3]>,
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn read_prim_srgb_colors(
    doc: &GlbDoc,
    prim: &serde_json::Value,
    verts_len: usize,
) -> Result<Option<Vec<[f32; 3]>>, String> {
    let attrs = prim.get("attributes");
    if let Some(mat_idx) = prim.get("material").and_then(|v| v.as_u64()) {
        if let Some(img) = doc.read_material_base_color_png(mat_idx as usize)? {
            if let Some(uv_acc) = attrs.and_then(|a| a.get("TEXCOORD_0")).and_then(|v| v.as_u64())
            {
                let uvs = doc.read_vec2_f32(uv_acc as usize)?;
                let (w, h) = img.dimensions();
                let mut out = Vec::with_capacity(verts_len);
                for [u, v] in uvs {
                    let px = (u.clamp(0.0, 1.0) * (w - 1) as f32).round() as u32;
                    let py = (v.clamp(0.0, 1.0) * (h - 1) as f32).round() as u32;
                    let p = img.get_pixel(px, py).0;
                    out.push([
                        p[0] as f32 / 255.0,
                        p[1] as f32 / 255.0,
                        p[2] as f32 / 255.0,
                    ]);
                }
                return Ok(Some(out));
            }
        }
    }
    if let Some(col_acc) = attrs.and_then(|a| a.get("COLOR_0")).and_then(|v| v.as_u64()) {
        let cols = doc.read_color0_rgb(col_acc as usize)?;
        return Ok(Some(
            cols.into_iter()
                .map(|c| [linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2])])
                .collect(),
        ));
    }
    Ok(None)
}

fn load_receiver_mesh(path: &Path) -> Result<ReceiverMesh, String> {
    let doc = GlbDoc::read(path)?;
    let empty = Vec::new();
    let mats = doc
        .json
        .get("materials")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);
    let meshes = doc
        .json
        .get("meshes")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);

    let mut ground = Vec::new();
    let mut water = Vec::new();
    let mut ground_verts = Vec::new();
    let mut water_verts = Vec::new();
    let mut skirt_verts = Vec::new();

    for mesh in meshes {
        let Some(prims) = mesh.get("primitives").and_then(|v| v.as_array()) else {
            continue;
        };
        for prim in prims {
            let mat_name = prim
                .get("material")
                .and_then(|v| v.as_u64())
                .and_then(|i| mats.get(i as usize))
                .and_then(|m| m.get("name"))
                .and_then(|n| n.as_str());
            let kind = match mat_name {
                Some("receiver_ground") => 0,
                Some("receiver_water") => 1,
                Some("receiver_skirt") => 2,
                _ => continue,
            };
            let attrs = prim.get("attributes");
            let pos_acc = attrs
                .and_then(|a| a.get("POSITION"))
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("{}: primitive missing POSITION", path.display()))?
                as usize;
            let verts = doc.read_vec3_f32(pos_acc)?;
            if kind == 2 {
                for v in &verts {
                    skirt_verts.push([v[0] as f64, v[1] as f64, v[2] as f64]);
                }
                continue;
            }
            if kind == 0 || kind == 1 {
                if let Some(cols) = read_prim_srgb_colors(&doc, prim, verts.len())? {
                    let dst = if kind == 0 {
                        &mut ground_verts
                    } else {
                        &mut water_verts
                    };
                    for (v, c) in verts.iter().zip(cols.iter()) {
                        dst.push(([v[0] as f64, v[1] as f64, v[2] as f64], *c));
                    }
                }
            }
            let target = if kind == 0 { &mut ground } else { &mut water };
            let idxs = if let Some(idx_acc) = prim.get("indices").and_then(|v| v.as_u64()) {
                doc.read_indices(idx_acc as usize)?
            } else {
                (0..verts.len() as u32).collect()
            };
            for tri in idxs.chunks_exact(3) {
                let a = verts[tri[0] as usize];
                let b = verts[tri[1] as usize];
                let c = verts[tri[2] as usize];
                target.push([
                    [a[0] as f64, a[1] as f64, a[2] as f64],
                    [b[0] as f64, b[1] as f64, b[2] as f64],
                    [c[0] as f64, c[1] as f64, c[2] as f64],
                ]);
            }
        }
    }
    Ok(ReceiverMesh {
        ground,
        water,
        ground_verts,
        water_verts,
        skirt_verts,
    })
}

fn extract_edge_segments(
    tris: &[Tri],
    edge_idx: usize,
    boundary_eps: f64,
) -> Vec<(f64, f64, f64, f64)> {
    let (nx, nz, tx, tz) = edge_vector(edge_idx);
    let hl = half_len();
    let mut segs = Vec::new();
    for tri in tris {
        for i in 0..3 {
            let a = tri[i];
            let b = tri[(i + 1) % 3];
            let ua = a[0] * nx + a[2] * nz;
            let ub = b[0] * nx + b[2] * nz;
            if (ua - APOTHEM).abs() <= boundary_eps && (ub - APOTHEM).abs() <= boundary_eps {
                let mut ta = a[0] * tx + a[2] * tz;
                let mut tb = b[0] * tx + b[2] * tz;
                if (ta - tb).abs() <= 1e-6 {
                    continue;
                }
                let (ya, yb) = if ta > tb {
                    std::mem::swap(&mut ta, &mut tb);
                    (b[1], a[1])
                } else {
                    (a[1], b[1])
                };
                if tb >= -hl - boundary_eps && ta <= hl + boundary_eps {
                    segs.push((ta, ya, tb, yb));
                }
            }
        }
    }
    segs
}

fn sample_profile(segs: &[(f64, f64, f64, f64)], h_inner: f64) -> Option<Vec<f64>> {
    let mut ys = Vec::with_capacity(SAMPLE_COUNT);
    for k in 0..SAMPLE_COUNT {
        let t = -h_inner + (2.0 * h_inner) * (k as f64) / ((SAMPLE_COUNT - 1) as f64);
        let mut best: Option<f64> = None;
        for &(ta, ya, tb, yb) in segs {
            if ta - 1e-4 <= t && t <= tb + 1e-4 {
                let u = ((t - ta) / (tb - ta)).clamp(0.0, 1.0);
                let y = ya + (yb - ya) * u;
                best = Some(best.map_or(y, |b| b.max(y)));
            }
        }
        ys.push(best?);
    }
    Some(ys)
}

fn sample_edge_color(
    verts: &[([f64; 3], [f32; 3])],
    e: usize,
    max_t: f64,
) -> Option<[f32; 3]> {
    if verts.is_empty() {
        return None;
    }
    let (nx, nz, tx, tz) = edge_vector(e);
    let (mut sr, mut sg, mut sb, mut cnt) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for &(pos, col) in verts {
        let d = (pos[0] * nx + pos[2] * nz - APOTHEM).abs();
        let t = (pos[0] * tx + pos[2] * tz).abs();
        if d <= 0.03 && t <= max_t {
            sr += col[0] as f64;
            sg += col[1] as f64;
            sb += col[2] as f64;
            cnt += 1;
        }
    }
    if cnt == 0 {
        None
    } else {
        let inv = 1.0 / cnt as f64;
        Some([(sr * inv) as f32, (sg * inv) as f32, (sb * inv) as f32])
    }
}

fn check_edge_colors(
    colors: &[(String, usize, [f32; 3])],
    label: &str,
    tol: f32,
    errors: &mut Vec<String>,
) {
    let Some((ref_name, ref_e, ref_col)) = colors.first() else {
        return;
    };
    for (name, e, col) in colors {
        let diff = (col[0] - ref_col[0])
            .abs()
            .max((col[1] - ref_col[1]).abs())
            .max((col[2] - ref_col[2]).abs());
        if diff > tol {
            errors.push(format!(
                "{name} edge {e}: {label} color mismatch vs {ref_name} edge {ref_e} (max_diff={diff:.4} > {tol})"
            ));
        }
    }
}

fn point_in_tri_xz(px: f64, pz: f64, tri: &Tri, eps: f64) -> bool {
    let (ax, az) = (tri[0][0], tri[0][2]);
    let (bx, bz) = (tri[1][0], tri[1][2]);
    let (cx, cz) = (tri[2][0], tri[2][2]);

    let d1 = (px - bx) * (az - bz) - (ax - bx) * (pz - bz);
    let d2 = (px - cx) * (bz - cz) - (bx - cx) * (pz - cz);
    let d3 = (px - ax) * (cz - az) - (cx - ax) * (pz - az);

    let area2 = ((bx - ax) * (cz - az) - (cx - ax) * (bz - az)).abs();
    if area2 <= 1e-10 {
        return false;
    }
    let scale = eps * area2.sqrt();
    let has_neg = d1 < -scale || d2 < -scale || d3 < -scale;
    let has_pos = d1 > scale || d2 > scale || d3 > scale;
    !(has_neg && has_pos)
}

fn check_interior_coverage(
    tris: &[Tri],
    mat_name: &str,
    tile_name: &str,
    margin: f64,
    errors: &mut Vec<String>,
) {
    if tris.is_empty() {
        return;
    }
    let max_a = APOTHEM - margin;
    let max_z = (APOTHEM - margin) * 2.0 / 3.0f64.sqrt();
    let sqrt3_2 = 3.0f64.sqrt() * 0.5;
    let boxes: Vec<(f64, f64, f64, f64, &Tri)> = tris
        .iter()
        .map(|t| {
            let min_x = t[0][0].min(t[1][0]).min(t[2][0]);
            let max_x = t[0][0].max(t[1][0]).max(t[2][0]);
            let min_z = t[0][2].min(t[1][2]).min(t[2][2]);
            let max_z = t[0][2].max(t[1][2]).max(t[2][2]);
            (min_x, max_x, min_z, max_z, t)
        })
        .collect();

    let grid = 33usize;
    let mut uncovered = 0usize;
    let mut first_hole: Option<(f64, f64)> = None;

    for iz in 0..grid {
        let pz = -max_z + (2.0 * max_z) * (iz as f64) / ((grid - 1) as f64);
        for ix in 0..grid {
            let px = -max_a + (2.0 * max_a) * (ix as f64) / ((grid - 1) as f64);
            let hex_d = px.abs().max(px.abs() * 0.5 + pz.abs() * sqrt3_2);
            if hex_d > max_a {
                continue;
            }
            let covered = boxes.iter().any(|&(min_x, max_x, min_z, max_z, tri)| {
                px >= min_x - 1e-4
                    && px <= max_x + 1e-4
                    && pz >= min_z - 1e-4
                    && pz <= max_z + 1e-4
                    && point_in_tri_xz(px, pz, tri, 1e-4)
            });
            if !covered {
                uncovered += 1;
                if first_hole.is_none() {
                    first_hole = Some((px, pz));
                }
            }
        }
    }

    if let Some((hx, hz)) = first_hole {
        errors.push(format!(
            "{tile_name} ({mat_name}): {uncovered} interior hole sample(s) (first at x={hx:.3}, z={hz:.3})"
        ));
    }
}

fn check_overhang(
    tris: &[Tri],
    mat_name: &str,
    tile_name: &str,
    boundary_eps: f64,
    errors: &mut Vec<String>,
) {
    let max_u = APOTHEM + boundary_eps;
    for tri in tris {
        for v in tri {
            for e in 0..6 {
                let (nx, nz, _, _) = edge_vector(e);
                let u = v[0] * nx + v[2] * nz;
                if u > max_u {
                    errors.push(format!(
                        "{tile_name} ({mat_name}): vertex protrudes past edge {e} (u={u:.5} > {max_u:.5})"
                    ));
                    return;
                }
            }
        }
    }
}

pub fn assert_directory_seamless(
    directory: &Path,
    land_tol: f64,
    river_tol: f64,
    water_tol: f64,
) -> Result<SeamReport, String> {
    let boundary_eps = 0.01;
    let span_tol = 0.20;
    let specs = discover_tiles(directory);
    if specs.is_empty() {
        return Ok(SeamReport {
            directory: directory.to_path_buf(),
            tiles_checked: 0,
            land_edges: 0,
            river_edges: 0,
            coast_edges: 0,
            water_edges: 0,
            max_land_diff: 0.0,
            max_river_diff: 0.0,
            water_y_spread: 0.0,
        });
    }

    let hl = half_len();
    let h_inner = hl - EDGE_MARGIN;

    let mut errors: Vec<String> = Vec::new();
    let mut land_profiles: Vec<(String, usize, Vec<f64>)> = Vec::new();
    let mut river_profiles: Vec<(String, usize, Vec<f64>)> = Vec::new();
    let mut coast_checks: Vec<(String, usize, u8, Vec<f64>)> = Vec::new();
    let mut river_water_spans: Vec<(String, usize, f64, f64)> = Vec::new();
    let mut water_ys: Vec<f64> = Vec::new();
    let mut river_water_ys: Vec<f64> = Vec::new();
    let mut water_edges = 0usize;
    let mut skirt_checks: Vec<(String, Vec<[f64; 3]>)> = Vec::new();
    let mut land_edge_colors: Vec<(String, usize, [f32; 3])> = Vec::new();
    let mut river_water_colors: Vec<(String, usize, [f32; 3])> = Vec::new();
    let mut coast_water_colors: Vec<(String, usize, [f32; 3])> = Vec::new();

    for spec in &specs {
        let name = spec
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let mesh = load_receiver_mesh(&spec.path)?;
        let g_tris = mesh.ground;
        let w_tris = mesh.water;
        if !mesh.skirt_verts.is_empty() {
            skirt_checks.push((name.clone(), mesh.skirt_verts));
        }

        check_overhang(&g_tris, "receiver_ground", &name, boundary_eps, &mut errors);
        check_overhang(&w_tris, "receiver_water", &name, boundary_eps, &mut errors);

        if matches!(spec.family, Family::Water) {
            if w_tris.is_empty() {
                errors.push(format!("{name}: missing receiver_water geometry"));
                continue;
            }
            for e in 0..6 {
                let w_segs = extract_edge_segments(&w_tris, e, boundary_eps);
                let Some(w_prof) = sample_profile(&w_segs, h_inner) else {
                    errors.push(format!(
                        "{name} edge {e}: gap in receiver_water boundary coverage"
                    ));
                    continue;
                };
                water_edges += 1;
                water_ys.extend(w_prof);
                if let Some(col) = sample_edge_color(&mesh.water_verts, e, 0.6) {
                    coast_water_colors.push((name.clone(), e, col));
                }
            }
            check_interior_coverage(&w_tris, "receiver_water", &name, EDGE_MARGIN, &mut errors);
            continue;
        }

        if g_tris.is_empty() {
            errors.push(format!("{name}: missing receiver_ground geometry"));
            continue;
        }
        check_interior_coverage(&g_tris, "receiver_ground", &name, EDGE_MARGIN, &mut errors);

        for e in 0..6 {
            let g_segs = extract_edge_segments(&g_tris, e, boundary_eps);
            let Some(g_vals) = sample_profile(&g_segs, h_inner) else {
                errors.push(format!(
                    "{name} edge {e}: gap in receiver_ground boundary coverage"
                ));
                continue;
            };
            let w_segs = extract_edge_segments(&w_tris, e, boundary_eps);
            let is_river = ((spec.mask >> e) & 1) != 0
                && matches!(spec.family, Family::Tile | Family::Mouth);
            let is_dual_water = matches!(spec.family, Family::DualBlob) && ((spec.mask >> e) & 1) != 0;
            let is_coast_water = is_dual_water
                || (((spec.water_mask >> e) & 1) != 0
                    && matches!(spec.family, Family::Coast | Family::Mouth));
            let is_dual_nick_land = (matches!(spec.family, Family::DualBlob)
                && !is_dual_water
                && ((((spec.water_mask >> ((e + 5) % 6)) & 1) != 0)
                    || (((spec.water_mask >> e) & 1) != 0)))
                || (matches!(spec.family, Family::Mouth)
                    && !is_river
                    && !is_coast_water
                    && ((((spec.water_mask >> ((e + 5) % 6)) & 1) != 0)
                        || (((spec.water_mask >> ((e + 1) % 6)) & 1) != 0)));

            if is_dual_nick_land {
                // Land edge with a water corner nick: midpoint stays at land height
                let mid = g_vals[g_vals.len() / 2];
                if let Some((ref_name, _, ref_land)) = land_profiles.first() {
                    let ref_mid = ref_land[ref_land.len() / 2];
                    let diff = (mid - ref_mid).abs();
                    if diff > land_tol {
                        errors.push(format!(
                            "{name} edge {e}: nicked land edge midpoint mismatch vs {ref_name} (diff={diff:.5} > {land_tol})"
                        ));
                    }
                }
            } else if !is_river && !is_coast_water {
                land_profiles.push((name.clone(), e, g_vals));
                if let Some(col) = sample_edge_color(&mesh.ground_verts, e, h_inner) {
                    land_edge_colors.push((name.clone(), e, col));
                }
                if !w_segs.is_empty() {
                    errors.push(format!(
                        "{name} edge {e}: unexpected receiver_water on land edge"
                    ));
                }
            } else if is_river {
                river_profiles.push((name.clone(), e, g_vals));
                if w_segs.is_empty() {
                    errors.push(format!(
                        "{name} edge {e}: missing receiver_water on river edge"
                    ));
                } else {
                    let tmin = w_segs.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
                    let tmax = w_segs.iter().map(|s| s.2).fold(f64::NEG_INFINITY, f64::max);
                    river_water_spans.push((name.clone(), e, tmin, tmax));
                    for (_, ya, _, yb) in w_segs {
                        river_water_ys.push(ya);
                        river_water_ys.push(yb);
                    }
                    if let Some(col) = sample_edge_color(&mesh.water_verts, e, 0.6) {
                        river_water_colors.push((name.clone(), e, col));
                    }
                }
            } else if is_coast_water {
                let corner_mask = if matches!(spec.family, Family::DualBlob) {
                    // Encode corner water bits into the same edge-corner convention used below
                    let prev_w = ((spec.water_mask >> ((e + 5) % 6)) & 1) != 0;
                    let next_w = ((spec.water_mask >> e) & 1) != 0;
                    let mut m = 1u8 << e;
                    if prev_w {
                        m |= 1u8 << ((e + 5) % 6);
                    }
                    if next_w {
                        m |= 1u8 << ((e + 1) % 6);
                    }
                    m
                } else if name.starts_with("river_mouth_") {
                    0b11_1111u8
                } else {
                    spec.water_mask
                };
                coast_checks.push((name.clone(), e, corner_mask, g_vals));
                if w_segs.is_empty() {
                    errors.push(format!(
                        "{name} edge {e}: missing receiver_water on coast_water edge"
                    ));
                } else {
                    for (_, ya, _, yb) in w_segs {
                        water_ys.push(ya);
                        water_ys.push(yb);
                    }
                    if let Some(col) = sample_edge_color(&mesh.water_verts, e, 0.6) {
                        coast_water_colors.push((name.clone(), e, col));
                    }
                }
            }
        }
    }

    let mut max_land_diff = 0.0f64;
    if let Some((ref_name, ref_e, ref_land)) = land_profiles.first() {
        for (name, e, vals) in &land_profiles {
            let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let flat_span = max_v - min_v;
            if flat_span > land_tol {
                errors.push(format!(
                    "{name} edge {e}: land edge not flat (span={flat_span:.5} > {land_tol})"
                ));
            }
            let diff = vals
                .iter()
                .zip(ref_land.iter().rev())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            max_land_diff = max_land_diff.max(diff);
            if diff > land_tol {
                errors.push(format!(
                    "{name} edge {e}: land height mismatch vs {ref_name} edge {ref_e} (max_diff={diff:.5} > {land_tol})"
                ));
            }
        }
    }

    let mut water_y_spread = 0.0f64;
    let mut mean_water_y: Option<f64> = None;
    if !water_ys.is_empty() {
        let min_w = water_ys.iter().copied().fold(f64::INFINITY, f64::min);
        let max_w = water_ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        water_y_spread = max_w - min_w;
        mean_water_y = Some(0.5 * (max_w + min_w));
        if water_y_spread > water_tol {
            errors.push(format!(
                "receiver_water height inconsistent across tiles (spread={water_y_spread:.5} > {water_tol})"
            ));
        }
    }

    let mut mean_river_water_y: Option<f64> = None;
    if !river_water_ys.is_empty() {
        let min_rw = river_water_ys.iter().copied().fold(f64::INFINITY, f64::min);
        let max_rw = river_water_ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let rw_spread = max_rw - min_rw;
        mean_river_water_y = Some(0.5 * (max_rw + min_rw));
        if rw_spread > water_tol {
            errors.push(format!(
                "river receiver_water height inconsistent across tiles (spread={rw_spread:.5} > {water_tol})"
            ));
        }
    }

    let land_y = land_profiles.first().map(|p| p.2[0]);

    if let Some(ly) = land_y {
        for (name, verts) in &skirt_checks {
            let max_rim_y = verts
                .iter()
                .filter(|v| {
                    let max_proj = (0..6)
                        .map(|e| {
                            let (nx, nz, _, _) = edge_vector(e);
                            v[0] * nx + v[2] * nz
                        })
                        .fold(f64::NEG_INFINITY, f64::max);
                    max_proj >= APOTHEM - 0.02
                })
                .map(|v| v[1])
                .fold(f64::NEG_INFINITY, f64::max);
            if max_rim_y > ly - 0.001 {
                errors.push(format!(
                    "{name}: receiver_skirt rim vertex (y={max_rim_y:.4}) z-fights receiver_ground (land_y={ly:.4})"
                ));
            }
        }
    }

    check_edge_colors(&land_edge_colors, "land rim", 0.03, &mut errors);
    check_edge_colors(&river_water_colors, "river water", 0.035, &mut errors);
    check_edge_colors(&coast_water_colors, "coast water", 0.035, &mut errors);

    let mut max_river_diff = 0.0f64;
    if let Some((ref_name, ref_e, ref_river)) = river_profiles.first() {
        for (name, e, vals) in &river_profiles {
            let diff = vals
                .iter()
                .zip(ref_river.iter().rev())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            max_river_diff = max_river_diff.max(diff);
            if diff > river_tol {
                errors.push(format!(
                    "{name} edge {e}: river profile mismatch vs {ref_name} edge {ref_e} (max_diff={diff:.5} > {river_tol})"
                ));
            }
            let mid_y = vals[vals.len() / 2];
            if let Some(wy) = mean_river_water_y {
                if mid_y >= wy - 0.05 {
                    errors.push(format!(
                        "{name} edge {e}: river midpoint not submerged (y={mid_y:.4}, water_y={wy:.4})"
                    ));
                }
            }
            if let Some(ly) = land_y {
                for (label, end_y) in [("start", vals[0]), ("end", *vals.last().unwrap())] {
                    if (end_y - ly).abs() > river_tol {
                        errors.push(format!(
                            "{name} edge {e}: river {label} does not meet land_y ({end_y:.4} vs {ly:.4})"
                        ));
                    }
                }
            }
        }
    }

    if let Some((ref_name, ref_e, ref_tmin, ref_tmax)) = river_water_spans.first() {
        for (name, e, tmin, tmax) in &river_water_spans {
            let d_min = (tmin - (-ref_tmax)).abs();
            let d_max = (tmax - (-ref_tmin)).abs();
            if d_min > span_tol || d_max > span_tol {
                errors.push(format!(
                    "{name} edge {e}: river water span [{tmin:.3}, {tmax:.3}] mismatches {ref_name} edge {ref_e} [{:.3}, {:.3}]",
                    -ref_tmax, -ref_tmin
                ));
            }
        }
    }

    for (name, e, mask, vals) in &coast_checks {
        let mid_y = vals[vals.len() / 2];
        if let Some(wy) = mean_water_y {
            if mid_y >= wy - 0.05 {
                errors.push(format!(
                    "{name} edge {e}: coast_water midpoint not submerged (y={mid_y:.4}, water_y={wy:.4})"
                ));
            }
            let prev_water = ((mask >> ((e + 5) % 6)) & 1) != 0;
            let next_water = ((mask >> ((e + 1) % 6)) & 1) != 0;
            if prev_water && vals[0] >= wy - 0.05 {
                errors.push(format!(
                    "{name} edge {e}: shared water corner not submerged (y={:.4})",
                    vals[0]
                ));
            }
            if !prev_water && vals[0] <= wy + 0.10 {
                errors.push(format!(
                    "{name} edge {e}: land-adjacent corner too low (y={:.4})",
                    vals[0]
                ));
            }
            let last = *vals.last().unwrap();
            if next_water && last >= wy - 0.05 {
                errors.push(format!(
                    "{name} edge {e}: shared water corner not submerged (y={last:.4})"
                ));
            }
            if !next_water && last <= wy + 0.10 {
                errors.push(format!(
                    "{name} edge {e}: land-adjacent corner too low (y={last:.4})"
                ));
            }
        }
    }

    if !errors.is_empty() {
        let shown: Vec<&str> = errors.iter().take(25).map(String::as_str).collect();
        let extra = if errors.len() > 25 {
            format!("\n  ... and {} more", errors.len() - 25)
        } else {
            String::new()
        };
        return Err(format!(
            "Seam check failed for {}:\n  - {}{extra}",
            directory.display(),
            shown.join("\n  - ")
        ));
    }

    Ok(SeamReport {
        directory: directory.to_path_buf(),
        tiles_checked: specs.len(),
        land_edges: land_profiles.len(),
        river_edges: river_profiles.len(),
        coast_edges: coast_checks.len(),
        water_edges,
        max_land_diff,
        max_river_diff,
        water_y_spread,
    })
}

pub fn run(args: AssertSeamlessArgs, repo_root: &Path) -> Result<(), String> {
    let dirs = if args.dirs.is_empty() {
        vec![
            repo_root.join("assets/source"),
            repo_root.join("assets/3d"),
            repo_root.join("assets/impostors"),
        ]
    } else {
        args.dirs
    };

    let mut failed = false;
    for d in dirs {
        if !d.is_dir() {
            eprintln!("Skipping missing directory: {}", d.display());
            continue;
        }
        match assert_directory_seamless(&d, args.land_tol, args.river_tol, args.water_tol) {
            Ok(rep) => println!(
                "OK {}: {} tiles ({} land, {} river, {} coast, {} open_water edges; max_land_diff={:.5}, max_river_diff={:.5}, water_spread={:.5})",
                rep.directory.display(),
                rep.tiles_checked,
                rep.land_edges,
                rep.river_edges,
                rep.coast_edges,
                rep.water_edges,
                rep.max_land_diff,
                rep.max_river_diff,
                rep.water_y_spread,
            ),
            Err(e) => {
                eprintln!("FAIL {e}");
                failed = true;
            }
        }
    }

    if failed {
        Err("Seam check failed".to_string())
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_hex_fan(scale: f64, skip_tri: Option<usize>) -> Vec<Tri> {
        let r = 2.0 * half_len() * scale;
        let mut tris = Vec::new();
        for i in 0..6 {
            if skip_tri == Some(i) {
                continue;
            }
            let a0 = (i as f64) * FRAC_PI_3 + FRAC_PI_3 * 0.5;
            let a1 = ((i + 1) as f64) * FRAC_PI_3 + FRAC_PI_3 * 0.5;
            tris.push([
                [0.0, 0.0, 0.0],
                [r * a0.cos(), 0.0, r * a0.sin()],
                [r * a1.cos(), 0.0, r * a1.sin()],
            ]);
        }
        tris
    }

    #[test]
    fn complete_hex_passes_edge_and_interior_checks() {
        let tris = make_hex_fan(1.0, None);
        let h_inner = half_len() - EDGE_MARGIN;
        for e in 0..6 {
            let segs = extract_edge_segments(&tris, e, 0.01);
            assert!(
                sample_profile(&segs, h_inner).is_some(),
                "edge {e} should have full coverage"
            );
        }
        let mut errors = Vec::new();
        check_interior_coverage(&tris, "receiver_water", "test", EDGE_MARGIN, &mut errors);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    }

    #[test]
    fn truncated_corner_fails_edge_coverage() {
        // Simulate square-to-hex corner truncation where edge segment stops short of hl - EDGE_MARGIN
        let hl = half_len();
        let h_inner = hl - EDGE_MARGIN;
        let segs = vec![(-(hl - 0.5), 0.0, hl - 0.5, 0.0)];
        assert!(sample_profile(&segs, h_inner).is_none());
    }

    #[test]
    fn missing_triangle_fails_interior_coverage() {
        let tris = make_hex_fan(1.0, Some(0));
        let mut errors = Vec::new();
        check_interior_coverage(&tris, "receiver_water", "test", EDGE_MARGIN, &mut errors);
        assert!(!errors.is_empty(), "expected interior hole to be detected");
    }
}
