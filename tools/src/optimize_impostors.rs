use clap::Args;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use crate::assert_seamless::assert_directory_seamless;
use crate::glb::{
    GlbDoc, accessor_elem_size, collect_glb_files, count_glb_triangles, format_bytes,
    prune_empty_primitives, remap_accessors_and_repack_bin, resolve_glb_opt, run_glb_opt,
};

#[derive(Args, Debug, Clone)]
pub struct OptimizeImpostorsArgs {
    /// Input .glb files (default: all *.glb in assets/3d/)
    pub inputs: Vec<PathBuf>,

    /// Output directory for impostor .glb files (default: assets/impostors)
    #[arg(short = 'o', long)]
    pub output_dir: Option<PathBuf>,

    /// Drop triangles with area below this threshold in GLB units^2
    #[arg(short = 'a', long, default_value_t = 0.01)]
    pub min_area: f64,

    /// Hex tile center-to-side distance for border preservation
    #[arg(long, default_value_t = 6.0)]
    pub hex_apothem: f64,

    /// Distance band around hex borders where all triangles are preserved; 0 disables
    #[arg(long, default_value_t = 0.1)]
    pub border_eps: f64,

    /// Optional glb-opt triangle ratio in (0, 1] after trimming (default: 1.0, compact only)
    #[arg(short = 'r', long, default_value_t = 1.0)]
    pub ratio: f64,

    /// Maximum normalized geometric error for glb-opt when --ratio < 1.0
    #[arg(short = 'e', long, default_value_t = 0.01)]
    pub error: f64,

    /// Forward --preserve-colors to glb-opt
    #[arg(long)]
    pub preserve_colors: bool,

    /// Omit primitives whose material name matches NAME (repeatable or comma-separated)
    #[arg(long = "omit-material", value_name = "NAME")]
    pub omit_materials: Vec<String>,

    /// Path to glb-opt binary (default: auto-detect)
    #[arg(long)]
    pub glb_opt: Option<String>,

    /// Parallel worker threads (default: min(8, cpu_count))
    #[arg(short = 'j', long)]
    pub jobs: Option<usize>,

    /// Rebuild impostors even if output is newer than input
    #[arg(short = 'f', long)]
    pub force: bool,

    /// Print planned operations without writing files
    #[arg(short = 'n', long)]
    pub dry_run: bool,
}

struct OptimizeResult {
    name: String,
    src_tris: usize,
    dst_tris: usize,
    src_bytes: u64,
    dst_bytes: u64,
    skipped: bool,
}

fn hex_dist(v: [f32; 3]) -> f64 {
    let x = v[0] as f64;
    let z = v[2] as f64;
    let cos60 = 0.5;
    let sin60 = 3.0f64.sqrt() * 0.5;
    x.abs()
        .max((x * cos60 + z * sin60).abs())
        .max((x * cos60 - z * sin60).abs())
}

fn is_on_hex_border(v: [f32; 3], apothem: f64, eps: f64) -> bool {
    (hex_dist(v) - apothem).abs() <= eps
}

fn find_root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn connected_border_mask(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    large_tri: &[bool],
    border_tri: &[bool],
    hex_apothem: f64,
    border_eps: f64,
) -> Vec<bool> {
    let n_tris = tris.len();
    let mut parent: Vec<usize> = (0..n_tris).collect();
    let mut pos_map: HashMap<(i64, i64, i64), usize> = HashMap::new();

    for (t, &[i0, i1, i2]) in tris.iter().enumerate() {
        let rt = find_root(&mut parent, t);
        for idx in [i0, i1, i2] {
            let v = verts[idx as usize];
            let key = (
                (v[0] as f64 * 10000.0).round() as i64,
                (v[1] as f64 * 10000.0).round() as i64,
                (v[2] as f64 * 10000.0).round() as i64,
            );
            if let Some(&other) = pos_map.get(&key) {
                let ro = find_root(&mut parent, other);
                if ro != rt {
                    parent[ro] = rt;
                }
            } else {
                pos_map.insert(key, rt);
            }
        }
    }

    let core_limit = hex_apothem - border_eps;
    let mut interior_large_comps: HashSet<usize> = HashSet::new();
    for (t, &[i0, i1, i2]) in tris.iter().enumerate() {
        if large_tri[t]
            && (hex_dist(verts[i0 as usize]) < core_limit
                || hex_dist(verts[i1 as usize]) < core_limit
                || hex_dist(verts[i2 as usize]) < core_limit)
        {
            interior_large_comps.insert(find_root(&mut parent, t));
        }
    }

    (0..n_tris)
        .map(|t| border_tri[t] && interior_large_comps.contains(&find_root(&mut parent, t)))
        .collect()
}

fn trim_small_triangles(
    src: &Path,
    dst: &Path,
    min_area: f64,
    hex_apothem: f64,
    border_eps: f64,
    omit_materials: &[String],
) -> Result<usize, String> {
    let mut doc = GlbDoc::read(src)?;
    let mats = doc
        .json
        .get("materials")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut src_tris = 0usize;

    let mesh_count = doc
        .json
        .get("meshes")
        .and_then(|v| v.as_array())
        .map(|m| m.len())
        .unwrap_or(0);

    for m_idx in 0..mesh_count {
        let prims = doc.json["meshes"][m_idx]
            .get("primitives")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let mut kept_prims: Vec<Value> = Vec::new();

        for prim in prims {
            let mat_name = prim
                .get("material")
                .and_then(|v| v.as_u64())
                .and_then(|i| mats.get(i as usize))
                .and_then(|m| m.get("name"))
                .and_then(|n| n.as_str())
                .unwrap_or("");
            if omit_materials.iter().any(|pat| mat_name.contains(pat)) {
                if prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4) == 4 {
                    if let Some(idx_acc) = prim.get("indices").and_then(|v| v.as_u64()) {
                        let c = doc.json["accessors"][idx_acc as usize]["count"]
                            .as_u64()
                            .unwrap_or(0) as usize;
                        src_tris += c / 3;
                    }
                }
                continue;
            }
            if prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4) != 4 {
                kept_prims.push(prim);
                continue;
            }
            let Some(pos_idx) = prim
                .get("attributes")
                .and_then(|a| a.get("POSITION"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
            else {
                kept_prims.push(prim);
                continue;
            };
            let Some(idx_acc_idx) = prim.get("indices").and_then(|v| v.as_u64()).map(|v| v as usize)
            else {
                kept_prims.push(prim);
                continue;
            };

            let idx_ct = doc.json["accessors"][idx_acc_idx]["componentType"]
                .as_u64()
                .unwrap_or(0);
            if idx_ct != 5123 && idx_ct != 5125 {
                kept_prims.push(prim);
                continue;
            }
            let idx_count = doc.json["accessors"][idx_acc_idx]["count"]
                .as_u64()
                .unwrap_or(0) as usize;
            src_tris += idx_count / 3;

            if min_area <= 0.0 || mat_name.starts_with("receiver_") {
                kept_prims.push(prim);
                continue;
            }

            let verts = doc.read_vec3_f32(pos_idx)?;
            let idxs = doc.read_indices(idx_acc_idx)?;
            let n_tris = idxs.len() / 3;
            let mut tris = Vec::with_capacity(n_tris);
            let mut large_tri = vec![false; n_tris];
            let mut border_tri = vec![false; n_tris];
            let on_border: Option<Vec<bool>> = if border_eps > 0.0 {
                Some(
                    verts
                        .iter()
                        .map(|&v| is_on_hex_border(v, hex_apothem, border_eps))
                        .collect(),
                )
            } else {
                None
            };

            let mut any_large = false;
            let mut any_small_border = false;
            for (t, chunk) in idxs.chunks_exact(3).enumerate() {
                let (i0, i1, i2) = (chunk[0], chunk[1], chunk[2]);
                tris.push([i0, i1, i2]);
                let v0 = verts[i0 as usize];
                let v1 = verts[i1 as usize];
                let v2 = verts[i2 as usize];
                let ax = (v1[0] - v0[0]) as f64;
                let ay = (v1[1] - v0[1]) as f64;
                let az = (v1[2] - v0[2]) as f64;
                let bx = (v2[0] - v0[0]) as f64;
                let by = (v2[1] - v0[1]) as f64;
                let bz = (v2[2] - v0[2]) as f64;
                let cx = ay * bz - az * by;
                let cy = az * bx - ax * bz;
                let cz = ax * by - ay * bx;
                if 0.5 * (cx * cx + cy * cy + cz * cz).sqrt() >= min_area {
                    large_tri[t] = true;
                    any_large = true;
                } else if let Some(ref ob) = on_border {
                    if ob[i0 as usize] || ob[i1 as usize] || ob[i2 as usize] {
                        border_tri[t] = true;
                        any_small_border = true;
                    }
                }
            }

            let keep_border = if any_large && any_small_border {
                Some(connected_border_mask(
                    &verts,
                    &tris,
                    &large_tri,
                    &border_tri,
                    hex_apothem,
                    border_eps,
                ))
            } else {
                None
            };

            let mut kept_inds: Vec<u32> = Vec::new();
            for (t, &[i0, i1, i2]) in tris.iter().enumerate() {
                if large_tri[t] || keep_border.as_ref().is_some_and(|kb| kb[t]) {
                    kept_inds.push(i0);
                    kept_inds.push(i1);
                    kept_inds.push(i2);
                }
            }

            if kept_inds.is_empty() {
                doc.json["accessors"][idx_acc_idx]["count"] = json!(0);
                continue;
            }

            if kept_inds.len() < idx_count {
                let mut used_verts: Vec<u32> = Vec::new();
                let mut v_remap: HashMap<u32, u32> = HashMap::new();
                for &old_v in &kept_inds {
                    if !v_remap.contains_key(&old_v) {
                        let new_v = used_verts.len() as u32;
                        v_remap.insert(old_v, new_v);
                        used_verts.push(old_v);
                    }
                }
                for v in &mut kept_inds {
                    *v = v_remap[v];
                }

                let attr_pairs: Vec<(String, usize)> = prim
                    .get("attributes")
                    .and_then(|v| v.as_object())
                    .map(|obj| {
                        obj.iter()
                            .filter_map(|(k, v)| v.as_u64().map(|i| (k.clone(), i as usize)))
                            .collect()
                    })
                    .unwrap_or_default();

                for (attr_name, attr_acc_idx) in attr_pairs {
                    let elem_size = accessor_elem_size(&doc.json["accessors"][attr_acc_idx])?;
                    let attr_bv_idx = doc.json["accessors"][attr_acc_idx]["bufferView"]
                        .as_u64()
                        .ok_or("attribute missing bufferView")?
                        as usize;
                    let attr_stride = doc.json["bufferViews"][attr_bv_idx]
                        .get("byteStride")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(elem_size as u64) as usize;
                    let attr_off = doc.json["bufferViews"][attr_bv_idx]
                        .get("byteOffset")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0) as usize
                        + doc.json["accessors"][attr_acc_idx]
                            .get("byteOffset")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0) as usize;

                    let mut packed = Vec::with_capacity(used_verts.len() * elem_size);
                    for &old_i in &used_verts {
                        let s = attr_off + (old_i as usize) * attr_stride;
                        packed.extend_from_slice(&doc.bin[s..s + elem_size]);
                    }
                    doc.bin[attr_off..attr_off + packed.len()].copy_from_slice(&packed);
                    doc.json["accessors"][attr_acc_idx]["count"] = json!(used_verts.len());
                    doc.json["bufferViews"][attr_bv_idx]["byteLength"] = json!(packed.len());
                    if let Some(bv_obj) = doc.json["bufferViews"][attr_bv_idx].as_object_mut() {
                        bv_obj.remove("byteStride");
                    }
                    if attr_name == "POSITION" {
                        let mut mins = [f32::INFINITY; 3];
                        let mut maxs = [f32::NEG_INFINITY; 3];
                        for &old_i in &used_verts {
                            let p = verts[old_i as usize];
                            for c in 0..3 {
                                mins[c] = mins[c].min(p[c]);
                                maxs[c] = maxs[c].max(p[c]);
                            }
                        }
                        doc.json["accessors"][attr_acc_idx]["min"] = json!(mins);
                        doc.json["accessors"][attr_acc_idx]["max"] = json!(maxs);
                    }
                }
            }

            let idx_bv_idx = doc.json["accessors"][idx_acc_idx]["bufferView"]
                .as_u64()
                .ok_or("index accessor missing bufferView")? as usize;
            let idx_off = doc.json["bufferViews"][idx_bv_idx]
                .get("byteOffset")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize
                + doc.json["accessors"][idx_acc_idx]
                    .get("byteOffset")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;

            let step = if idx_ct == 5123 { 2 } else { 4 };
            for (k, &val) in kept_inds.iter().enumerate() {
                let p = idx_off + k * step;
                if idx_ct == 5123 {
                    doc.bin[p..p + 2].copy_from_slice(&(val as u16).to_le_bytes());
                } else {
                    doc.bin[p..p + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
            doc.json["accessors"][idx_acc_idx]["count"] = json!(kept_inds.len());
            doc.json["bufferViews"][idx_bv_idx]["byteLength"] = json!(kept_inds.len() * step);
            kept_prims.push(prim);
        }

        doc.json["meshes"][m_idx]["primitives"] = Value::Array(kept_prims);
    }

    remap_accessors_and_repack_bin(&mut doc.json, &mut doc.bin)?;
    doc.write(dst)?;
    Ok(src_tris)
}

#[allow(clippy::too_many_arguments)]
fn optimize_one(
    src: &Path,
    dst: &Path,
    glb_opt: &str,
    min_area: f64,
    hex_apothem: f64,
    border_eps: f64,
    ratio: f64,
    error: f64,
    preserve_colors: bool,
    force: bool,
    dry_run: bool,
    omit_materials: &[String],
) -> Result<OptimizeResult, String> {
    let name = src
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let src_bytes = std::fs::metadata(src)
        .map_err(|e| format!("Failed to stat {}: {e}", src.display()))?
        .len();

    if !force && dst.exists() {
        let sm = std::fs::metadata(src).and_then(|m| m.modified()).ok();
        let dm = std::fs::metadata(dst).and_then(|m| m.modified()).ok();
        if let (Some(sm), Some(dm)) = (sm, dm) {
            if dm >= sm {
                return Ok(OptimizeResult {
                    name,
                    src_tris: count_glb_triangles(src)?,
                    dst_tris: count_glb_triangles(dst)?,
                    src_bytes,
                    dst_bytes: std::fs::metadata(dst).map(|m| m.len()).unwrap_or(0),
                    skipped: true,
                });
            }
        }
    }

    let src_tris = count_glb_triangles(src)?;
    if dry_run {
        println!(
            "DRY-RUN: trim(min_area={min_area}) + {glb_opt} --ratio {ratio:.4} --error {error} {} {}",
            src.display(),
            dst.display()
        );
        return Ok(OptimizeResult {
            name,
            src_tris,
            dst_tris: src_tris,
            src_bytes,
            dst_bytes: 0,
            skipped: false,
        });
    }

    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
    }
    let tmp_trimmed = dst.with_extension("trimmed.glb.tmp");
    let tmp_opt = dst.with_extension("opt.glb.tmp");

    let work = (|| -> Result<usize, String> {
        let st = trim_small_triangles(
            src,
            &tmp_trimmed,
            min_area,
            hex_apothem,
            border_eps,
            omit_materials,
        )?;
        run_glb_opt(glb_opt, &tmp_trimmed, &tmp_opt, ratio, error, preserve_colors)?;
        prune_empty_primitives(&tmp_opt)?;
        std::fs::rename(&tmp_opt, dst)
            .map_err(|e| format!("Failed to move {} -> {}: {e}", tmp_opt.display(), dst.display()))?;
        Ok(st)
    })();

    let _ = std::fs::remove_file(&tmp_trimmed);
    if work.is_err() {
        let _ = std::fs::remove_file(&tmp_opt);
    }
    let src_tris = work?;

    Ok(OptimizeResult {
        name,
        src_tris,
        dst_tris: count_glb_triangles(dst)?,
        src_bytes,
        dst_bytes: std::fs::metadata(dst).map(|m| m.len()).unwrap_or(0),
        skipped: false,
    })
}

pub fn run(args: OptimizeImpostorsArgs, repo_root: &Path) -> Result<(), String> {
    if args.min_area < 0.0 {
        return Err("--min-area must be >= 0".to_string());
    }
    if !(0.0 < args.ratio && args.ratio <= 1.0) {
        return Err("--ratio must be in (0, 1]".to_string());
    }
    if args.error < 0.0 {
        return Err("--error must be >= 0".to_string());
    }

    let output_dir = args
        .output_dir
        .unwrap_or_else(|| repo_root.join("assets/impostors"));
    let glb_opt = if args.dry_run && args.glb_opt.is_none() {
        "glb-opt".to_string()
    } else {
        resolve_glb_opt(args.glb_opt.as_deref(), repo_root)?
    };

    let inputs = if args.inputs.is_empty() {
        collect_glb_files(&repo_root.join("assets/3d"))?
    } else {
        for p in &args.inputs {
            if !p.is_file() {
                return Err(format!("Input file not found: {}", p.display()));
            }
        }
        args.inputs
    };
    if inputs.is_empty() {
        return Err("No .glb files found to optimize.".to_string());
    }

    let omit_materials: Vec<String> = args
        .omit_materials
        .iter()
        .flat_map(|s| s.split(','))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let jobs = args
        .jobs
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(1)
        })
        .max(1);

    let t0 = Instant::now();
    let queue = Mutex::new(inputs.iter().enumerate());
    let results = Mutex::new(Vec::with_capacity(inputs.len()));
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                loop {
                    let next = {
                        let mut q = queue.lock().unwrap();
                        q.next()
                    };
                    let Some((_, src)) = next else { break };
                    if first_err.lock().unwrap().is_some() {
                        break;
                    }
                    let name = src.file_name().and_then(|x| x.to_str()).unwrap_or("");
                    let dst = output_dir.join(name);
                    match optimize_one(
                        src,
                        &dst,
                        &glb_opt,
                        args.min_area,
                        args.hex_apothem,
                        args.border_eps,
                        args.ratio,
                        args.error,
                        args.preserve_colors,
                        args.force,
                        args.dry_run,
                        &omit_materials,
                    ) {
                        Ok(r) => results.lock().unwrap().push(r),
                        Err(e) => {
                            let mut err = first_err.lock().unwrap();
                            if err.is_none() {
                                *err = Some(e);
                            }
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(e) = first_err.into_inner().unwrap() {
        return Err(e);
    }

    let mut results = results.into_inner().unwrap();
    results.sort_by(|a, b| a.name.cmp(&b.name));
    for res in &results {
        let tag = if res.skipped { " (cached)" } else { "" };
        println!(
            "  {:<28} {:>9} -> {:>6} tris  ({} -> {}){tag}",
            res.name,
            res.src_tris,
            res.dst_tris,
            format_bytes(res.src_bytes),
            format_bytes(res.dst_bytes),
        );
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let total_src_tris: usize = results.iter().map(|r| r.src_tris).sum();
    let total_dst_tris: usize = results.iter().map(|r| r.dst_tris).sum();
    let total_src_bytes: u64 = results.iter().map(|r| r.src_bytes).sum();
    let total_dst_bytes: u64 = results.iter().map(|r| r.dst_bytes).sum();
    let built = results.iter().filter(|r| !r.skipped).count();
    println!(
        "\nOptimized {built}/{} GLBs in {elapsed:.2}s -> {}\nTotal: {total_src_tris} -> {total_dst_tris} tris ({} -> {})",
        results.len(),
        output_dir.display(),
        format_bytes(total_src_bytes),
        format_bytes(total_dst_bytes)
    );

    if !args.dry_run {
        let rep = assert_directory_seamless(&output_dir, 0.005, 0.03, 0.005)?;
        if rep.tiles_checked > 0 {
            println!(
                "Seamless check OK ({}): {} tiles (max_land_diff={:.5}, max_river_diff={:.5})",
                rep.directory.display(),
                rep.tiles_checked,
                rep.max_land_diff,
                rep.max_river_diff
            );
        }
    }
    Ok(())
}
