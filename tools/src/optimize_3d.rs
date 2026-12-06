use clap::Args;
use std::path::{Path, PathBuf};

use crate::assert_seamless::assert_directory_seamless;
use crate::glb::{
    collect_glb_files, count_glb_triangles, format_bytes, prune_empty_primitives, resolve_glb_opt,
    run_glb_opt,
};

#[derive(Args, Debug, Clone)]
pub struct Optimize3dArgs {
    /// Input .glb files (default: all *.glb in assets/source/)
    pub inputs: Vec<PathBuf>,

    /// Output directory (default: assets/3d)
    #[arg(short = 'o', long)]
    pub output_dir: Option<PathBuf>,

    /// Lower triangle ratio floor for glb-opt so --error governs simplification
    #[arg(long, default_value_t = 0.1)]
    pub ratio: f64,

    /// Maximum normalized geometric error for glb-opt
    #[arg(long, default_value_t = 0.001)]
    pub error: f64,

    /// Do not pass --preserve-colors to glb-opt
    #[arg(long)]
    pub no_preserve_colors: bool,

    /// Path to glb-opt binary (default: auto-detect)
    #[arg(long)]
    pub glb_opt: Option<String>,

    /// Rebuild even when output is newer than input
    #[arg(short = 'f', long)]
    pub force: bool,

    /// Print planned actions without writing files
    #[arg(short = 'n', long)]
    pub dry_run: bool,
}

fn optimize_one(
    src: &Path,
    dst: &Path,
    glb_opt: &str,
    ratio: f64,
    error: f64,
    preserve_colors: bool,
    force: bool,
    dry_run: bool,
) -> Result<(usize, usize, u64, u64, bool), String> {
    let src_bytes = std::fs::metadata(src)
        .map_err(|e| format!("Failed to stat {}: {e}", src.display()))?
        .len();

    if !force && dst.exists() {
        let src_mtime = std::fs::metadata(src).and_then(|m| m.modified()).ok();
        let dst_mtime = std::fs::metadata(dst).and_then(|m| m.modified()).ok();
        if let (Some(sm), Some(dm)) = (src_mtime, dst_mtime) {
            if dm >= sm {
                return Ok((
                    count_glb_triangles(src)?,
                    count_glb_triangles(dst)?,
                    src_bytes,
                    std::fs::metadata(dst).map(|m| m.len()).unwrap_or(0),
                    true,
                ));
            }
        }
    }

    let src_tris = count_glb_triangles(src)?;
    if dry_run {
        println!(
            "DRY-RUN: {glb_opt} --ratio {ratio:.4} --error {error}{} {} {}",
            if preserve_colors {
                " --preserve-colors"
            } else {
                ""
            },
            src.display(),
            dst.display()
        );
        return Ok((src_tris, src_tris, src_bytes, 0, false));
    }

    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
    }
    let tmp_opt = dst.with_extension("opt.glb.tmp");

    let work = (|| -> Result<(), String> {
        run_glb_opt(glb_opt, src, &tmp_opt, ratio, error, preserve_colors)?;
        prune_empty_primitives(&tmp_opt)?;
        std::fs::rename(&tmp_opt, dst)
            .map_err(|e| format!("Failed to move {} -> {}: {e}", tmp_opt.display(), dst.display()))
    })();

    if work.is_err() {
        let _ = std::fs::remove_file(&tmp_opt);
    }
    work?;

    let dst_tris = count_glb_triangles(dst)?;
    let dst_bytes = std::fs::metadata(dst).map(|m| m.len()).unwrap_or(0);
    Ok((src_tris, dst_tris, src_bytes, dst_bytes, false))
}

pub fn run(args: Optimize3dArgs, repo_root: &Path) -> Result<(), String> {
    if !(0.0 < args.ratio && args.ratio <= 1.0) {
        return Err(format!("--ratio must be in (0, 1], got {}", args.ratio));
    }

    let output_dir = args
        .output_dir
        .unwrap_or_else(|| repo_root.join("assets/3d"));
    let inputs = if args.inputs.is_empty() {
        collect_glb_files(&repo_root.join("assets/source"))?
    } else {
        args.inputs
    };
    if inputs.is_empty() {
        return Err("No input .glb files found.".to_string());
    }

    let glb_opt = if args.dry_run && args.glb_opt.is_none() {
        "glb-opt".to_string()
    } else {
        resolve_glb_opt(args.glb_opt.as_deref(), repo_root)?
    };
    let preserve_colors = !args.no_preserve_colors;

    let mut total_src_tris = 0usize;
    let mut total_dst_tris = 0usize;
    let mut total_src_bytes = 0u64;
    let mut total_dst_bytes = 0u64;

    for src in &inputs {
        if !src.is_file() {
            eprintln!("Skipping missing file: {}", src.display());
            continue;
        }
        let name = src
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("Invalid file name: {}", src.display()))?;
        let dst = output_dir.join(name);
        let (src_tris, dst_tris, src_bytes, dst_bytes, skipped) = optimize_one(
            src,
            &dst,
            &glb_opt,
            args.ratio,
            args.error,
            preserve_colors,
            args.force,
            args.dry_run,
        )?;
        total_src_tris += src_tris;
        total_dst_tris += dst_tris;
        total_src_bytes += src_bytes;
        total_dst_bytes += dst_bytes;

        let tag = if skipped {
            "skipped (up-to-date)"
        } else if args.dry_run {
            "dry-run"
        } else {
            "optimized"
        };
        let pct = if src_tris > 0 {
            100.0 * (dst_tris as f64) / (src_tris as f64)
        } else {
            0.0
        };
        println!(
            "{name:<28} {src_tris:>7} -> {dst_tris:>7} tris ({pct:5.1}%)  {:>8} -> {:>8}  [{tag}]",
            format_bytes(src_bytes),
            format_bytes(dst_bytes)
        );
    }

    if total_src_tris > 0 {
        let pct = 100.0 * (total_dst_tris as f64) / (total_src_tris as f64);
        println!(
            "{:<28} {total_src_tris:>7} -> {total_dst_tris:>7} tris ({pct:5.1}%)  {:>8} -> {:>8}",
            "TOTAL",
            format_bytes(total_src_bytes),
            format_bytes(total_dst_bytes)
        );
    }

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
