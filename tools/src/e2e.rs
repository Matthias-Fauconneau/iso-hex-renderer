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
];

fn check_baked_assets(repo_root: &Path) -> Result<usize, String> {
    let baked_root = repo_root.join("assets/baked");
    if !baked_root.is_dir() {
        return Err(format!("Missing baked directory: {}", baked_root.display()));
    }

    let mut tile_dirs: Vec<PathBuf> = std::fs::read_dir(&baked_root)
        .map_err(|e| format!("Failed to read {}: {e}", baked_root.display()))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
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
                let levels = reader.header().level_count;
                if levels != 7 {
                    return Err(format!(
                        "{}: expected 7 mip levels, found {levels}",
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
                if mip_count != 7 {
                    return Err(format!(
                        "{}: expected 7 mip levels, found {mip_count}",
                        fol_path.display()
                    ));
                }
                checked_files += 1;
            }
        }
    }

    Ok(checked_files)
}

fn check_pan_direction(bin_path: &Path, args: &E2eArgs) -> Result<(), String> {
    let case_dir = args.out_dir.join("pan_direction");
    std::fs::create_dir_all(&case_dir)
        .map_err(|e| format!("Failed to create {}: {e}", case_dir.display()))?;
    let a_path = case_dir.join("a.png");
    let b_path = case_dir.join("b.png");

    let common = split_args("--renderer sprite --debug-world");
    run_render(
        bin_path,
        &split_args("--pan 0,0"),
        &common,
        &args.resolution,
        &a_path,
        true,
    )?;
    run_render(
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
        .ok_or_else(|| "pan_direction: no foreground pixels in pan 0,0 render".to_string())?;
    let (_, cy_b, count_b) = foreground_centroid(&img_b)
        .ok_or_else(|| "pan_direction: no foreground pixels in pan 0,120 render".to_string())?;
    let dy = cy_b - cy_a;

    if (dy + expected_shift).abs() > 2.0 {
        let preview = case_dir.join("preview.png");
        let _ = save_preview(&img_a, &img_b, 480, &preview);
        return Err(format!(
            "pan_direction failed: expected upward shift dy≈-{expected_shift:.2}px, got dy={dy:.2}px \
             (cy_a={cy_a:.2} [{count_a}px], cy_b={cy_b:.2} [{count_b}px]); preview: {}",
            preview.display()
        ));
    }

    if !args.keep_artifacts {
        let _ = std::fs::remove_dir_all(&case_dir);
    }
    println!("[PASS] pan_direction (dy = {dy:+.2}px, shifted upward)");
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

        if filter.is_none_or(|f| "pan_direction".contains(f)) {
            if let Err(e) = check_pan_direction(&bin_path, &args) {
                eprintln!("[FAIL] {e}");
                failures.push(e);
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

            let res_a = run_render(
                &bin_path,
                &split_args(case.a_args),
                &common,
                &args.resolution,
                &a_path,
                true,
            );
            let res_b = run_render(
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
