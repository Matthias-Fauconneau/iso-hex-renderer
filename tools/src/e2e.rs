use clap::Args;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::compare::{
    compute_stats, ensure_release_binary, foreground_centroid, load_rgb, run_render, save_preview,
    split_args,
};

#[derive(Args, Debug, Clone)]
pub struct E2eArgs {
    /// Skip `cargo test`
    #[arg(long)]
    pub skip_cargo_test: bool,

    /// Skip baked asset & metadata checks
    #[arg(long)]
    pub skip_assets: bool,

    /// Skip headless GPU parity checks
    #[arg(long)]
    pub skip_gpu: bool,

    /// Skip `cargo build --release` and use existing target/release/iso-hex-renderer
    #[arg(long)]
    pub no_build: bool,

    /// Filter GPU test cases by substring
    #[arg(long)]
    pub filter: Option<String>,

    /// Headless render resolution WxH
    #[arg(long, default_value = "1280x720")]
    pub resolution: String,

    /// Directory for failure previews (and artifacts when --keep-artifacts is set)
    #[arg(long, default_value = "/tmp/iso-hex-e2e")]
    pub out_dir: PathBuf,

    /// Keep rendered PNGs and previews even when checks pass
    #[arg(long)]
    pub keep_artifacts: bool,
}

struct ParityCase {
    name: &'static str,
    a_args: &'static str,
    b_args: &'static str,
    common_args: &'static str,
    max_pct_differ: f64,
    max_mae: f64,
}

const PARITY_CASES: &[ParityCase] = &[
    ParityCase {
        name: "debug_sprite_vs_3d_origin",
        a_args: "--renderer sprite",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--debug-world --pan 0,0",
        max_pct_differ: 6.0,
        max_mae: 1.5,
    },
    ParityCase {
        name: "debug_sprite_vs_3d_pan_y",
        a_args: "--renderer sprite",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--debug-world --pan 0,120",
        max_pct_differ: 6.0,
        max_mae: 1.5,
    },
    ParityCase {
        name: "debug_sprite_vs_3d_yaw15_pan",
        a_args: "--renderer sprite",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--debug-world --yaw 15 --pan 40,-80",
        max_pct_differ: 10.0,
        max_mae: 2.5,
    },
    ParityCase {
        name: "debug_sprite_vs_3d_albedo",
        a_args: "--renderer sprite",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--debug-world --lighting albedo --pan 0,120",
        max_pct_differ: 6.0,
        max_mae: 1.5,
    },
    ParityCase {
        name: "debug_impostor_vs_3d_pan_y",
        a_args: "--renderer impostor",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--debug-world --pan 0,120",
        max_pct_differ: 8.0,
        max_mae: 2.0,
    },
    ParityCase {
        name: "debug_impostor_vs_3d_albedo",
        a_args: "--renderer impostor",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--debug-world --lighting albedo --pan 0,0",
        max_pct_differ: 8.5,
        max_mae: 2.2,
    },
    ParityCase {
        name: "debug_scatter_vs_3d_pan_y",
        a_args: "--renderer scatter",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--debug-world --pan 0,120",
        max_pct_differ: 10.0,
        max_mae: 2.5,
    },
    ParityCase {
        name: "debug_scatter_vs_3d_albedo",
        a_args: "--renderer scatter",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--debug-world --lighting albedo --pan 0,0",
        max_pct_differ: 6.0,
        max_mae: 1.5,
    },
    ParityCase {
        name: "debug_scatter_vs_3d_yaw15_pan",
        a_args: "--renderer scatter",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--debug-world --yaw 15 --pan 40,-80",
        max_pct_differ: 12.0,
        max_mae: 3.0,
    },
    ParityCase {
        name: "mangrove_sprite_vs_3d_origin",
        a_args: "--renderer sprite",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--pan 0,0",
        max_pct_differ: 75.0,
        max_mae: 16.0,
    },
    ParityCase {
        name: "mangrove_sprite_vs_3d_pan_y",
        a_args: "--renderer sprite",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--pan 0,120",
        max_pct_differ: 75.0,
        max_mae: 16.0,
    },
    ParityCase {
        name: "mangrove_scatter_vs_3d_pan_y",
        a_args: "--renderer scatter",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--pan 0,120",
        max_pct_differ: 75.0,
        max_mae: 16.0,
    },
    ParityCase {
        name: "mangrove_impostor_vs_3d_pan_y",
        a_args: "--renderer impostor",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--pan 0,120",
        max_pct_differ: 75.0,
        max_mae: 16.0,
    },
    ParityCase {
        name: "shrub_scatter_mesh_vs_sprite",
        a_args: "--renderer scatter --impostor-shading mesh",
        b_args: "--renderer sprite",
        common_args: "--shrub-world --zoom 2.0",
        max_pct_differ: 15.0,
        max_mae: 3.0,
    },
    ParityCase {
        name: "acacia_scatter_mesh_vs_sprite",
        a_args: "--renderer scatter --impostor-shading mesh",
        b_args: "--renderer sprite",
        common_args: "--pan 0,-700 --zoom 2.0",
        max_pct_differ: 33.0,
        max_mae: 5.5,
    },
    ParityCase {
        name: "acacia_scatter_mesh_vs_sprite_odd_pan_diffuse",
        a_args: "--renderer scatter --impostor-shading mesh",
        b_args: "--renderer sprite",
        common_args: "--pan 0,-701 --zoom 2.0 --lighting diffuse",
        max_pct_differ: 30.0,
        max_mae: 5.0,
    },
    ParityCase {
        name: "shrub_sprite_vs_3d_zoom_out",
        a_args: "--renderer sprite",
        b_args: "--renderer 3d --3d-shadow map",
        common_args: "--shrub-world --zoom 0.25",
        max_pct_differ: 3.0,
        max_mae: 1.0,
    },
    ParityCase {
        name: "acacia_scatter_mesh_vs_sprite_zoom_out",
        a_args: "--renderer scatter --impostor-shading mesh",
        b_args: "--renderer sprite",
        common_args: "--pan 0,-700 --zoom 0.25",
        max_pct_differ: 22.0,
        max_mae: 4.5,
    },
];

fn check_baked_assets(repo_root: &Path) -> Result<usize, String> {
    let baked_root = repo_root.join("assets/baked");
    if !baked_root.is_dir() {
        return Err(format!("Missing baked directory: {}", baked_root.display()));
    }

    let mut tile_dirs: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(&baked_root)
        .map_err(|e| format!("Failed to read {}: {e}", baked_root.display()))?
    {
        let path = entry
            .map_err(|e| format!("Failed to read entry in {}: {e}", baked_root.display()))?
            .path();
        if !path.is_dir() {
            continue;
        }
        if path.file_name().and_then(|n| n.to_str()) == Some("features") {
            for sub in std::fs::read_dir(&path)
                .map_err(|e| format!("Failed to read {}: {e}", path.display()))?
            {
                let sub_path = sub
                    .map_err(|e| format!("Failed to read entry in {}: {e}", path.display()))?
                    .path();
                if sub_path.is_dir() {
                    tile_dirs.push(sub_path);
                }
            }
        } else {
            tile_dirs.push(path);
        }
    }
    tile_dirs.sort();

    if tile_dirs.is_empty() {
        return Err(format!("No tile directories in {}", baked_root.display()));
    }

    let mut checked_files = 0usize;
    for dir in &tile_dirs {
        for meta_name in ["pitch", "sun_elev", "height_scale"] {
            let p = dir.join(meta_name);
            let txt = std::fs::read_to_string(&p)
                .map_err(|e| format!("Missing/unreadable {}: {e}", p.display()))?;
            txt.trim()
                .parse::<f32>()
                .map_err(|e| format!("Invalid float in {}: {e}", p.display()))?;
        }

        for yaw in (0..=300).step_by(60) {
            let mut ktx2_files = vec![
                format!("{yaw}_albedo.ktx2"),
                format!("{yaw}_normal.ktx2"),
                format!("{yaw}_height.ktx2"),
            ];
            for sun_rel in 0..6 {
                ktx2_files.push(format!("{yaw}_shadow_{sun_rel}.ktx2"));
            }

            for name in ktx2_files {
                let p = dir.join(&name);
                let bytes = std::fs::read(&p)
                    .map_err(|e| format!("Missing/unreadable {}: {e}", p.display()))?;
                let reader = ktx2::Reader::new(bytes.as_slice())
                    .map_err(|e| format!("Invalid KTX2 {}: {e:?}", p.display()))?;
                let w = reader.header().pixel_width.max(1);
                let h = reader.header().pixel_height.max(1);
                let expected_levels = (w.max(h).ilog2() + 1).min(7);
                let levels = reader.header().level_count;
                if levels != expected_levels {
                    return Err(format!(
                        "{}: expected {expected_levels} mip levels ({w}x{h}), found {levels}",
                        p.display()
                    ));
                }
                checked_files += 1;
            }

            let fol_path = dir.join(format!("{yaw}_foliage.bin"));
            if fol_path.exists() {
                let bytes = std::fs::read(&fol_path)
                    .map_err(|e| format!("Failed to read {}: {e}", fol_path.display()))?;
                if bytes.len() < 8 || &bytes[0..4] != b"FOL1" {
                    return Err(format!("{}: invalid FOL1 header", fol_path.display()));
                }
                let mip_count = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
                if mip_count == 0 || mip_count > 7 {
                    return Err(format!(
                        "{}: expected 1..=7 mip levels, found {mip_count}",
                        fol_path.display()
                    ));
                }
                checked_files += 1;
            }
        }
    }

    Ok(checked_files)
}

/// Always disable close-zoom auto-switching to 3D in E2E renders so each mode is tested directly.
fn run_e2e_render(
    bin_path: &Path,
    extra_args: &[String],
    common_args: &[String],
    resolution: &str,
    out_path: &Path,
    quiet: bool,
) -> Result<(), String> {
    let mut with_flag = Vec::with_capacity(common_args.len() + 2);
    with_flag.push("--3d-tile-px".to_string());
    with_flag.push("0".to_string());
    with_flag.extend_from_slice(common_args);
    run_render(bin_path, extra_args, &with_flag, resolution, out_path, quiet)
}

fn check_pan_direction_mode(
    bin_path: &Path,
    args: &E2eArgs,
    mode_name: &str,
    mode_flags: &str,
) -> Result<(), String> {
    let case_dir = args.out_dir.join(format!("pan_direction_{mode_name}"));
    std::fs::create_dir_all(&case_dir)
        .map_err(|e| format!("Failed to create {}: {e}", case_dir.display()))?;
    let a_path = case_dir.join("a.png");
    let b_path = case_dir.join("b.png");

    let common = split_args(&format!("{mode_flags} --debug-world"));
    run_e2e_render(
        bin_path,
        &split_args("--pan 0,0"),
        &common,
        &args.resolution,
        &a_path,
        true,
    )?;
    run_e2e_render(
        bin_path,
        &split_args("--pan 0,120"),
        &common,
        &args.resolution,
        &b_path,
        true,
    )?;

    let img_a = load_rgb(&a_path)?;
    let img_b = load_rgb(&b_path)?;
    let height = img_a.height() as f64;
    let expected_shift = 120.0 * (height / 2400.0);
    let (_, cy_a, count_a) = foreground_centroid(&img_a)
        .ok_or_else(|| format!("pan_direction_{mode_name}: no foreground pixels in pan 0,0"))?;
    let (_, cy_b, count_b) = foreground_centroid(&img_b)
        .ok_or_else(|| format!("pan_direction_{mode_name}: no foreground pixels in pan 0,120"))?;
    let dy = cy_b - cy_a;

    if (dy + expected_shift).abs() > 2.5 {
        let preview = case_dir.join("preview.png");
        let _ = save_preview(&img_a, &img_b, 480, &preview);
        return Err(format!(
            "pan_direction_{mode_name} failed: expected upward shift dy≈-{expected_shift:.2}px, got dy={dy:.2}px \
             (cy_a={cy_a:.2} [{count_a}px], cy_b={cy_b:.2} [{count_b}px]); preview: {}",
            preview.display()
        ));
    }

    if !args.keep_artifacts {
        let _ = std::fs::remove_dir_all(&case_dir);
    }
    println!("[PASS] pan_direction_{mode_name} (dy = {dy:+.2}px, shifted upward)");
    Ok(())
}

fn check_upright_and_culling(bin_path: &Path, args: &E2eArgs) -> Result<(), String> {
    let case_dir = args.out_dir.join("upright_and_culling");
    std::fs::create_dir_all(&case_dir)
        .map_err(|e| format!("Failed to create {}: {e}", case_dir.display()))?;
    let out_path = case_dir.join("3d_albedo.png");

    run_e2e_render(
        bin_path,
        &split_args("--renderer 3d --3d-shadow map --lighting albedo --debug-world --pan 0,0"),
        &[],
        &args.resolution,
        &out_path,
        true,
    )?;

    let img = load_rgb(&out_path)?;
    let (w, h) = img.dimensions();
    // Sample around the center tile's East pillar (cx=3.6, cz=0.0 in GLB):
    // at 1280x720, base is around (686, 360) and orange tip is around (686, 319).
    let sx = w as f64 / 1280.0;
    let sy = h as f64 / 720.0;
    let x0 = ((678.0 * sx).round() as u32).min(w.saturating_sub(1));
    let x1 = ((694.0 * sx).round() as u32).min(w);
    let y0 = ((310.0 * sy).round() as u32).min(h.saturating_sub(1));
    let y1 = ((370.0 * sy).round() as u32).min(h);

    let mut blue_front = 0usize;
    let mut yellow_back = 0usize;
    let mut orange_sum_y = 0.0f64;
    let mut orange_cnt = 0usize;
    let mut blue_sum_y = 0.0f64;

    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get_pixel(x, y);
            let (r, g, b) = (p[0], p[1], p[2]);
            // Front-facing South wall (wall_pz: 0.25, 0.45, 0.95)
            if b > 150 && b > r.saturating_add(60) {
                blue_front += 1;
                blue_sum_y += y as f64;
            }
            // Back-facing North wall (wall_nz: 0.95, 0.90, 0.20)
            if r > 180 && g > 170 && b < 90 {
                yellow_back += 1;
            }
            // Top cap (linear 1.0, 0.55, 0.15 -> sRGB ~255, 194, 107)
            if r > 200 && g > 140 && g < 225 && b < 135 {
                orange_sum_y += y as f64;
                orange_cnt += 1;
            }
        }
    }

    if blue_front < 10 || yellow_back > 5 {
        return Err(format!(
            "upright_and_culling (culling) failed: expected front-facing blue wall_pz without back-facing yellow wall_nz; \
             got blue_front={blue_front}, yellow_back={yellow_back} (image: {})",
            out_path.display()
        ));
    }
    if orange_cnt == 0 {
        return Err(format!(
            "upright_and_culling (upright) failed: no orange pillar tip found in {} (image: {})",
            "east_pillar ROI",
            out_path.display()
        ));
    }
    let orange_mean_y = orange_sum_y / orange_cnt as f64;
    let blue_mean_y = blue_sum_y / blue_front as f64;
    if orange_mean_y >= blue_mean_y {
        return Err(format!(
            "upright_and_culling (upright) failed: orange tip (y={orange_mean_y:.1}) should be above blue base/wall (y={blue_mean_y:.1}) (image: {})",
            out_path.display()
        ));
    }

    if !args.keep_artifacts {
        let _ = std::fs::remove_dir_all(&case_dir);
    }
    println!(
        "[PASS] upright_and_culling (blue_front={blue_front}, yellow_back={yellow_back}, tip_y={orange_mean_y:.1} < wall_y={blue_mean_y:.1})"
    );
    Ok(())
}

fn check_no_holes_3d(
    bin_path: &Path,
    args: &E2eArgs,
    name: &str,
    cli_flags: &str,
    roi: (f64, f64, f64, f64),
) -> Result<(), String> {
    let case_dir = args.out_dir.join(name);
    std::fs::create_dir_all(&case_dir)
        .map_err(|e| format!("Failed to create {}: {e}", case_dir.display()))?;
    let out_path = case_dir.join(format!("{name}.png"));

    run_e2e_render(
        bin_path,
        &split_args(cli_flags),
        &[],
        &args.resolution,
        &out_path,
        true,
    )?;

    let img = load_rgb(&out_path)?;
    let (w, h) = img.dimensions();
    let x0 = ((w as f64) * roi.0).round() as u32;
    let x1 = ((w as f64) * roi.1).round() as u32;
    let y0 = ((h as f64) * roi.2).round() as u32;
    let y1 = ((h as f64) * roi.3).round() as u32;

    let mut hole_pixels = 0usize;
    let mut first_hole: Option<(u32, u32, [u8; 3])> = None;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get_pixel(x, y);
            let (r, g, b) = (p[0], p[1], p[2]);
            // Background clear color is linear [0.04, 0.06, 0.08] (~[56, 69, 80] sRGB).
            if (r as i32 - 56).abs() <= 6
                && (g as i32 - 69).abs() <= 6
                && (b as i32 - 80).abs() <= 6
            {
                hole_pixels += 1;
                if first_hole.is_none() {
                    first_hole = Some((x, y, [r, g, b]));
                }
            }
        }
    }

    if hole_pixels > 0 {
        let (hx, hy, rgb) = first_hole.unwrap();
        return Err(format!(
            "{name} failed: detected {hole_pixels} background/hole pixels in ROI \
             (first at ({hx},{hy}) rgb={rgb:?}; image: {})",
            out_path.display()
        ));
    }

    if !args.keep_artifacts {
        let _ = std::fs::remove_dir_all(&case_dir);
    }
    println!("[PASS] {name} (0 hole pixels)");
    Ok(())
}

pub fn run(args: E2eArgs, repo_root: &Path) -> Result<(), String> {
    let mut failures: Vec<String> = Vec::new();

    if !args.skip_cargo_test {
        println!("== Tier 1: cargo test ==");
        let status = Command::new("cargo")
            .args(["test", "-p", "iso-hex-renderer"])
            .current_dir(repo_root)
            .status()
            .map_err(|e| format!("Failed to invoke cargo test: {e}"))?;
        if !status.success() {
            failures.push(format!("cargo test failed with {status}"));
        }
    }

    if !args.skip_assets {
        println!("== Tier 2: asset & baked invariants ==");
        for rel in ["assets/source", "assets/3d", "assets/impostors"] {
            let dir = repo_root.join(rel);
            if dir.is_dir() {
                match crate::assert_seamless::assert_directory_seamless(&dir, 0.005, 0.03, 0.005)
                {
                    Ok(rep) if rep.tiles_checked > 0 => {
                        println!("[PASS] seamless {rel} ({} tiles)", rep.tiles_checked);
                    }
                    Ok(_) => {}
                    Err(e) => {
                        eprintln!("[FAIL] seamless {rel}: {e}");
                        failures.push(e);
                    }
                }
            }
        }
        match check_baked_assets(repo_root) {
            Ok(n) => println!("[PASS] baked assets ({n} KTX2/FOL1 files verified at 7 mips)"),
            Err(e) => {
                eprintln!("[FAIL] baked assets: {e}");
                failures.push(e);
            }
        }
    }

    if !args.skip_gpu {
        println!("== Tier 3: headless GPU parity ==");
        let bin_path = ensure_release_binary(repo_root, args.no_build)?;
        let filter = args.filter.as_deref();

        for (mode_name, mode_flags) in [
            ("sprite", "--renderer sprite"),
            ("3d", "--renderer 3d --3d-shadow map"),
            ("impostor", "--renderer impostor"),
            ("scatter", "--renderer scatter"),
        ] {
            let check_name = format!("pan_direction_{mode_name}");
            if filter.is_none_or(|f| check_name.contains(f)) {
                if let Err(e) = check_pan_direction_mode(&bin_path, &args, mode_name, mode_flags) {
                    eprintln!("[FAIL] {e}");
                    failures.push(e);
                }
            }
        }

        if filter.is_none_or(|f| "upright_and_culling".contains(f)) {
            if let Err(e) = check_upright_and_culling(&bin_path, &args) {
                eprintln!("[FAIL] {e}");
                failures.push(e);
            }
        }

        // At zoom=6, the radius=1 waterworld covers the frame and its 4 inner tile
        // triple-junctions lie well inside the central ROI.
        for &(name, cli, roi) in &[
            (
                "waterworld_closeup_3d",
                "--renderer 3d --3d-shadow map --water-world --zoom 6",
                (0.10, 0.90, 0.15, 0.85),
            ),
            (
                "land_closeup_3d",
                "--renderer 3d --zoom 16 --pan 400,-200",
                (0.0, 1.0, 0.0, 1.0),
            ),
        ] {
            if filter.is_none_or(|f| name.contains(f)) {
                if let Err(e) = check_no_holes_3d(&bin_path, &args, name, cli, roi) {
                    eprintln!("[FAIL] {e}");
                    failures.push(e);
                }
            }
        }

        for case in PARITY_CASES {
            if let Some(f) = filter {
                if !case.name.contains(f) {
                    continue;
                }
            }
            let case_dir = args.out_dir.join(case.name);
            if let Err(e) = std::fs::create_dir_all(&case_dir) {
                failures.push(format!("{}: mkdir failed: {e}", case.name));
                continue;
            }
            let a_path = case_dir.join("a.png");
            let b_path = case_dir.join("b.png");
            let common = split_args(case.common_args);

            let res_a = run_e2e_render(
                &bin_path,
                &split_args(case.a_args),
                &common,
                &args.resolution,
                &a_path,
                true,
            );
            let res_b = run_e2e_render(
                &bin_path,
                &split_args(case.b_args),
                &common,
                &args.resolution,
                &b_path,
                true,
            );

            match (res_a, res_b) {
                (Ok(()), Ok(())) => {
                    let img_a = load_rgb(&a_path)?;
                    let img_b = load_rgb(&b_path)?;
                    let stats = compute_stats(&img_a, &img_b)?;
                    if stats.pct_differ > case.max_pct_differ || stats.mae > case.max_mae {
                        let preview = case_dir.join("preview.png");
                        let _ = save_preview(&img_a, &img_b, 480, &preview);
                        let msg = format!(
                            "{}: diff={:.2}% (limit {:.2}%), mae={:.2} (limit {:.2}); preview: {}",
                            case.name,
                            stats.pct_differ,
                            case.max_pct_differ,
                            stats.mae,
                            case.max_mae,
                            preview.display()
                        );
                        eprintln!("[FAIL] {msg}");
                        failures.push(msg);
                    } else {
                        println!(
                            "[PASS] {} (diff={:.2}%, mae={:.2})",
                            case.name, stats.pct_differ, stats.mae
                        );
                        if args.keep_artifacts {
                            let _ = save_preview(&img_a, &img_b, 480, &case_dir.join("preview.png"));
                        } else {
                            let _ = std::fs::remove_dir_all(&case_dir);
                        }
                    }
                }
                (Err(e), _) | (_, Err(e)) => {
                    let msg = format!("{}: {e}", case.name);
                    eprintln!("[FAIL] {msg}");
                    failures.push(msg);
                }
            }
        }
    }

    if failures.is_empty() {
        println!("All E2E checks passed.");
        Ok(())
    } else {
        Err(format!("{} E2E check(s) failed", failures.len()))
    }
}
