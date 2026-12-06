use clap::Args;
use image::{ImageBuffer, Rgb, RgbImage, imageops::FilterType};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Args, Debug, Clone)]
pub struct CompareArgs {
    /// CLI flags for render A
    #[arg(long, default_value = "--renderer scatter")]
    pub a: String,

    /// CLI flags for render B
    #[arg(long, default_value = "--renderer 3d --3d-shadow map")]
    pub b: String,

    /// Extra CLI flags passed to both renders (e.g. '--debug-world --yaw 15')
    #[arg(long, default_value = "")]
    pub common: String,

    /// Headless render resolution WxH
    #[arg(long, default_value = "1280x720")]
    pub resolution: String,

    /// Width of each panel in preview.png
    #[arg(long, default_value_t = 480)]
    pub preview_width: u32,

    /// Directory for a.png, b.png, and preview.png
    #[arg(long, default_value = "/tmp/iso-hex-compare")]
    pub out_dir: PathBuf,

    /// Skip 'cargo build --release' and use existing target/release/iso-hex-renderer
    #[arg(long)]
    pub no_build: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct CompareStats {
    pub bright_a: f64,
    pub bright_b: f64,
    pub pct_differ: f64,
    pub mae: f64,
}

/// Split whitespace-separated CLI flag strings (supports simple single/double quotes).
pub fn split_args(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in s.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => cur.push(ch),
            None if ch == '\'' || ch == '"' => quote = Some(ch),
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

pub fn ensure_release_binary(repo_root: &Path, no_build: bool) -> Result<PathBuf, String> {
    let bin_path = repo_root.join("target/release/iso-hex-renderer");
    if !no_build {
        let status = Command::new("cargo")
            .args(["build", "--release"])
            .current_dir(repo_root)
            .status()
            .map_err(|e| format!("Failed to invoke cargo build --release: {e}"))?;
        if !status.success() {
            return Err(format!("cargo build --release failed with {status}"));
        }
    } else if !bin_path.exists() {
        return Err(format!("Missing binary: {}", bin_path.display()));
    }
    Ok(bin_path)
}

pub fn run_render(
    bin_path: &Path,
    extra_args: &[String],
    common_args: &[String],
    resolution: &str,
    out_path: &Path,
    quiet: bool,
) -> Result<(), String> {
    let mut cmd = Command::new(bin_path);
    cmd.args(["--resolution", resolution])
        .args(common_args)
        .args(extra_args)
        .arg("-o")
        .arg(out_path);
    if quiet {
        let output = cmd
            .output()
            .map_err(|e| format!("Failed to run {}: {e}", bin_path.display()))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "Render failed ({}): {}",
                output.status,
                stderr.trim()
            ));
        }
    } else {
        let status = cmd
            .status()
            .map_err(|e| format!("Failed to run {}: {e}", bin_path.display()))?;
        if !status.success() {
            return Err(format!("Render failed ({status})"));
        }
    }
    Ok(())
}

pub fn compute_stats(img_a: &RgbImage, img_b: &RgbImage) -> Result<CompareStats, String> {
    if img_a.dimensions() != img_b.dimensions() {
        return Err(format!(
            "Dimension mismatch: {:?} vs {:?}",
            img_a.dimensions(),
            img_b.dimensions()
        ));
    }
    let a_raw = img_a.as_raw();
    let b_raw = img_b.as_raw();
    let pixel_count = (a_raw.len() / 3).max(1) as f64;
    let channel_count = a_raw.len().max(1) as f64;

    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut differ_pixels = 0usize;

    for (pa, pb) in a_raw.chunks_exact(3).zip(b_raw.chunks_exact(3)) {
        let mut p_diff = 0.0f64;
        for c in 0..3 {
            let va = pa[c] as f64;
            let vb = pb[c] as f64;
            sum_a += va;
            sum_b += vb;
            let d = (va - vb).abs();
            sum_abs += d;
            p_diff += d;
        }
        if (p_diff / 3.0) > 5.0 {
            differ_pixels += 1;
        }
    }

    Ok(CompareStats {
        bright_a: sum_a / channel_count,
        bright_b: sum_b / channel_count,
        pct_differ: (differ_pixels as f64 / pixel_count) * 100.0,
        mae: sum_abs / channel_count,
    })
}

pub fn save_preview(
    img_a: &RgbImage,
    img_b: &RgbImage,
    preview_width: u32,
    preview_path: &Path,
) -> Result<(), String> {
    let (w, h) = img_a.dimensions();
    let pw = preview_width.max(1);
    let ph = (((h as f64) * (pw as f64 / w.max(1) as f64)).round() as u32).max(1);

    let mut diff_img: RgbImage = ImageBuffer::new(w, h);
    for (dst, (pa, pb)) in diff_img
        .as_mut()
        .chunks_exact_mut(3)
        .zip(img_a.as_raw().chunks_exact(3).zip(img_b.as_raw().chunks_exact(3)))
    {
        for c in 0..3 {
            let d = (pa[c] as i32 - pb[c] as i32).abs() * 4;
            dst[c] = d.clamp(0, 255) as u8;
        }
    }

    let panel_a = image::imageops::resize(img_a, pw, ph, FilterType::Lanczos3);
    let panel_b = image::imageops::resize(img_b, pw, ph, FilterType::Lanczos3);
    let panel_d = image::imageops::resize(&diff_img, pw, ph, FilterType::Lanczos3);

    let mut strip: RgbImage = ImageBuffer::new(pw * 3, ph);
    for y in 0..ph {
        for x in 0..pw {
            strip.put_pixel(x, y, *panel_a.get_pixel(x, y));
            strip.put_pixel(pw + x, y, *panel_b.get_pixel(x, y));
            strip.put_pixel(pw * 2 + x, y, *panel_d.get_pixel(x, y));
        }
    }
    if let Some(parent) = preview_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
    }
    strip
        .save(preview_path)
        .map_err(|e| format!("Failed to save {}: {e}", preview_path.display()))
}

pub fn load_rgb(path: &Path) -> Result<RgbImage, String> {
    image::open(path)
        .map(|img| img.to_rgb8())
        .map_err(|e| format!("Failed to load {}: {e}", path.display()))
}

/// Compute the `(x, y)` centroid of pixels differing from the top-left background pixel.
pub fn foreground_centroid(img: &RgbImage) -> Option<(f64, f64, usize)> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    let bg: Rgb<u8> = *img.get_pixel(0, 0);
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut count = 0usize;
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y);
            let diff = (p[0] as i32 - bg[0] as i32).abs()
                + (p[1] as i32 - bg[1] as i32).abs()
                + (p[2] as i32 - bg[2] as i32).abs();
            if diff > 12 {
                sum_x += x as f64;
                sum_y += y as f64;
                count += 1;
            }
        }
    }
    if count == 0 {
        None
    } else {
        Some((sum_x / count as f64, sum_y / count as f64, count))
    }
}

pub fn run(args: CompareArgs, repo_root: &Path) -> Result<(), String> {
    let bin_path = ensure_release_binary(repo_root, args.no_build)?;
    std::fs::create_dir_all(&args.out_dir)
        .map_err(|e| format!("Failed to create {}: {e}", args.out_dir.display()))?;

    let a_path = args.out_dir.join("a.png");
    let b_path = args.out_dir.join("b.png");
    let preview_path = args.out_dir.join("preview.png");

    let common_args = split_args(&args.common);
    let a_args = split_args(&args.a);
    let b_args = split_args(&args.b);

    run_render(
        &bin_path,
        &a_args,
        &common_args,
        &args.resolution,
        &a_path,
        false,
    )?;
    run_render(
        &bin_path,
        &b_args,
        &common_args,
        &args.resolution,
        &b_path,
        false,
    )?;

    let img_a = load_rgb(&a_path)?;
    let img_b = load_rgb(&b_path)?;
    let stats = compute_stats(&img_a, &img_b)?;

    println!("A ({}): mean brightness = {:.2}", args.a, stats.bright_a);
    println!("B ({}): mean brightness = {:.2}", args.b, stats.bright_b);
    println!(
        "Diff: {:.2}% pixels > 5/255, mean abs diff = {:.2}",
        stats.pct_differ, stats.mae
    );

    save_preview(&img_a, &img_b, args.preview_width, &preview_path)?;
    println!("Saved preview (A | B | 4x diff): {}", preview_path.display());
    Ok(())
}
