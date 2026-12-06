use std::path::PathBuf;

use clap::Parser;

use crate::modes::{ImpostorShadingMode, LightingMode, RendererMode, Shadow3dMode};

const INTERACTIVE_CONTROLS_HELP: &str = "\
Interactive controls:
  WASD / Left-drag                  Pan camera
  q / e / Right-drag                Rotate view yaw
  + / - / Scroll                    Zoom
  m                                 Cycle lighting mode
  g                                 Cycle 3D shadow mode (map / caster / proj)
  p                                 Cycle impostor shading (mesh / proj-checked / proj)
  r                                 Cycle renderer (sprite / scatter / 3d / impostor)
  f                                 Toggle 2x2 supersampling
  h                                 Toggle scatter pinhole resolve
  t                                 Toggle debug primitive world";

#[derive(Parser, Debug)]
#[command(name = "iso-hex-renderer", after_help = INTERACTIVE_CONTROLS_HELP)]
pub struct CliConfig {
    /// Launch interactive window (default: headless output.png)
    #[arg(short = 'i', long)]
    pub interactive: bool,

    /// List used tile variants after resolving the grid and exit
    #[arg(short = 'l', long)]
    pub list_tiles: bool,

    /// Lighting mode
    #[arg(long = "mode", value_enum, default_value_t = LightingMode::Shadowed)]
    pub lighting_mode: LightingMode,

    /// Renderer backend
    #[arg(long = "renderer", value_enum, default_value_t = RendererMode::Sprite)]
    pub renderer_mode: RendererMode,

    /// 3D renderer shadow mode
    #[arg(long = "3d-shadow", value_enum, default_value_t = Shadow3dMode::Map)]
    pub shadow_3d_mode: Shadow3dMode,

    /// Impostor shading mode
    #[arg(long = "impostor-shading", value_enum, default_value_t = ImpostorShadingMode::ProjChecked)]
    pub impostor_shading: ImpostorShadingMode,

    /// Initial view yaw in degrees
    #[arg(long = "yaw", default_value_t = 0.0, allow_hyphen_values = true, value_parser = parse_yaw_degrees)]
    pub initial_yaw_deg: f32,

    /// Load the debug colored primitive world instead of mangroves
    #[arg(long)]
    pub debug_world: bool,

    /// Disable 2x2 supersampling in the standard renderer
    #[arg(long = "no-supersample", action = clap::ArgAction::SetFalse)]
    pub supersample: bool,

    /// Skip scatter pinhole resolve (forces pinhole_radius = 0)
    #[arg(long = "no-pinhole", action = clap::ArgAction::SetFalse)]
    pub pinhole_resolve: bool,

    /// Headless output resolution (WxH)
    #[arg(short = 'r', long, default_value = "1280x720", value_parser = parse_resolution)]
    pub resolution: [u32; 2],

    /// Initial camera zoom factor
    #[arg(long, default_value_t = 1.0, value_parser = parse_zoom)]
    pub zoom: f32,

    /// Initial camera pan offset (X,Y)
    #[arg(long, default_value = "0,0", allow_hyphen_values = true, value_parser = parse_pan)]
    pub pan: [f32; 2],

    /// Profile N frames and print timing statistics
    #[arg(long = "profile", value_name = "FRAMES", value_parser = parse_profile_frames)]
    pub profile_frames: Option<usize>,

    /// Headless output PNG path
    #[arg(short = 'o', long = "output", default_value = "output.png")]
    pub out_path: PathBuf,
}

fn parse_yaw_degrees(s: &str) -> std::result::Result<f32, String> {
    let deg: f32 = s
        .trim()
        .parse()
        .map_err(|_| format!("Invalid --yaw '{s}'. Expected a finite angle in degrees"))?;
    if !deg.is_finite() {
        return Err(format!(
            "Invalid --yaw '{s}'. Expected a finite angle in degrees"
        ));
    }
    Ok(deg.rem_euclid(360.0))
}

fn parse_pan(s: &str) -> std::result::Result<[f32; 2], String> {
    let Some((x, y)) = s.split_once(',') else {
        return Err(format!("Invalid --pan '{s}'. Expected X,Y (e.g. 0,120)"));
    };
    let px = x
        .trim()
        .parse::<f32>()
        .map_err(|e| format!("Invalid --pan X '{x}': {e}"))?;
    let py = y
        .trim()
        .parse::<f32>()
        .map_err(|e| format!("Invalid --pan Y '{y}': {e}"))?;
    Ok([px, py])
}

fn parse_resolution(s: &str) -> std::result::Result<[u32; 2], String> {
    let (w_str, h_str) = s
        .trim()
        .split_once(['x', 'X', ','])
        .ok_or_else(|| format!("Invalid --resolution '{s}'. Expected WxH (e.g. 1920x1080)"))?;
    let w: u32 = w_str
        .trim()
        .parse()
        .map_err(|_| format!("Invalid width in --resolution '{s}'"))?;
    let h: u32 = h_str
        .trim()
        .parse()
        .map_err(|_| format!("Invalid height in --resolution '{s}'"))?;
    if w == 0 || h == 0 {
        return Err(format!(
            "Invalid --resolution '{s}'. Width and height must be > 0"
        ));
    }
    Ok([w, h])
}

fn parse_zoom(val: &str) -> std::result::Result<f32, String> {
    let zoom = val
        .parse::<f32>()
        .map_err(|e| format!("Invalid --zoom: {e}"))?;
    if !zoom.is_finite() || zoom <= 0.0 {
        return Err(format!("Invalid --zoom '{val}': must be > 0"));
    }
    Ok(zoom)
}

fn parse_profile_frames(val: &str) -> std::result::Result<usize, String> {
    Ok(val
        .parse::<usize>()
        .map_err(|e| format!("Invalid --profile: {e}"))?
        .max(1))
}
