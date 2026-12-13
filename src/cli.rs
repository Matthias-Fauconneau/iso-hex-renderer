use std::path::PathBuf;

use clap::{Args, Parser};

use crate::{modes::{ImpostorShadingMode, LightingMode, RendererMode, Shadow3dMode}, world::{ProceduralParams, WorldLayout}};

const INTERACTIVE_CONTROLS_HELP: &str = "\
Interactive controls:
  WASD / Left-drag                  Pan camera
  Left-click                        Pick tile under cursor (drag to pan instead)
  q / e / Right-drag                Rotate view yaw
  + / - / Scroll                    Zoom
  m                                 Cycle lighting mode
  g                                 Cycle shadow mode (map / caster / proj / both)
  p                                 Cycle impostor shading (mesh / proj-checked / proj)
  r                                 Cycle renderer (sprite / scatter / 3d / impostor)
  u (hold)                          Use assets/source for 3D renderer
  t                                 Toggle debug primitive world
  Print / F10                       Save screenshot (screenshot-NNN.png)";

#[derive(Args, Debug, Clone)]
pub struct AppConfig {
	/// Lighting mode
	#[arg(long = "lighting", value_enum, default_value_t = AppConfig::default().lighting_mode)]
	pub lighting_mode: LightingMode,

	/// Renderer backend
	#[arg(long = "renderer", value_enum, default_value_t = AppConfig::default().renderer_mode)]
	pub renderer_mode: RendererMode,

	/// Shadow mode for 3D, impostor, and scatter renderers
	#[arg(long = "3d-shadow", value_enum, default_value_t = AppConfig::default().shadow_3d_mode)]
	pub shadow_3d_mode: Shadow3dMode,

	/// Impostor shading mode
	#[arg(long = "impostor-shading", value_enum, default_value_t = AppConfig::default().impostor_shading)]
	pub impostor_shading: ImpostorShadingMode,

	/// Initial view yaw in degrees
	#[arg(long = "yaw", default_value_t = AppConfig::default().initial_yaw_deg, allow_hyphen_values = true, value_parser = parse_yaw_degrees)]
	pub initial_yaw_deg: f32,

	/// Load the debug colored primitive world instead of mangroves
	#[arg(long)]
	pub debug_world: bool,

	/// Load a radius=1 open-water world (7 tiles) instead of mangroves
	#[arg(long)]
	pub water_world: bool,

	/// Load a radius=1 full-land shrub world (7 tiles) instead of mangroves
	#[arg(long)]
	pub shrub_world: bool,

	/// Procedural world layout override (strait or archipelago)
	#[arg(long = "world-layout", value_enum)]
	pub world_layout: Option<WorldLayout>,

	/// Procedural world params file (default: world.json; e.g. worlds/reference.json)
	#[arg(long = "world-params", value_name = "PATH")]
	pub world_params: Option<PathBuf>,

	/// Initial camera zoom factor
	#[arg(long, default_value_t = AppConfig::default().zoom, value_parser = parse_zoom)]
	pub zoom: f32,

	/// Initial camera pan offset (X,Y)
	#[arg(long, default_value = "0,0", allow_hyphen_values = true, value_parser = parse_pan)]
	pub pan: [f32; 2],

	/// Centre the view on world point X,Z (overrides --pan; the resolved pan is printed as FRAME)
	#[arg(long = "frame-world", value_name = "X,Z", allow_hyphen_values = true, value_parser = parse_pan, conflicts_with = "frame_hex")]
	pub frame_world: Option<[f32; 2]>,

	/// Centre the view on axial hex Q,R (overrides --pan; the resolved pan is printed as FRAME)
	#[arg(long = "frame-hex", value_name = "Q,R", allow_hyphen_values = true, value_parser = parse_hex, conflicts_with = "frame_world")]
	pub frame_hex: Option<(i32, i32)>,

	/// Use half-res (mip + 1) scatter during rotation transitions
	#[arg(long = "rotate-half-res")]
	pub rotate_half_res: bool,

	/// Screen tile_px threshold below which scatter uses 2-pass depth-window averaging
	#[arg(long = "scatter-accum-tile-px", default_value_t = AppConfig::default().scatter_accum_tile_px)]
	pub scatter_accum_tile_px: f32,

	/// Screen tile_px threshold at or above which non-3D renderers switch to 3D (0 disables)
	#[arg(long = "3d-tile-px", default_value_t = AppConfig::default().close_3d_tile_px, value_parser = parse_non_negative_f32)]
	pub close_3d_tile_px: f32,

	/// Use unoptimized assets/source meshes for the 3D renderer
	#[arg(long = "3d-source")]
	pub source_3d: bool,

	/// Skip the color attachment clear (interactive only; headless clears magenta for hole detection).
	#[arg(skip)]
	pub skip_clear: bool,

	/// Interactive window mode (allows non-60° initial yaw in sprite mode by auto-snapping).
	#[arg(skip)]
	pub interactive: bool,
}

/// Which camera flags were passed explicitly, so a reference definition only
/// supplies defaults for the omitted ones. Headless batch jobs merge their own
/// flags with the batch invocation's, so they cannot scan `std::env::args()`
/// directly.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExplicitFlags {
	pub yaw: bool,
	pub zoom: bool,
	pub pan: bool,
}

impl ExplicitFlags {
	pub fn from_args(args: impl IntoIterator<Item = String>) -> Self {
		let mut explicit = Self::default();
		for arg in args {
			if arg == "--yaw" || arg.starts_with("--yaw=") {
				explicit.yaw = true;
			}
			if arg == "--zoom" || arg.starts_with("--zoom=") {
				explicit.zoom = true;
			}
			if arg == "--pan" || arg.starts_with("--pan=") {
				explicit.pan = true;
			}
		}
		explicit
	}

	/// Flags present on this process' command line (interactive and ordinary
	/// headless rendering).
	pub fn from_env() -> Self { Self::from_args(std::env::args()) }

	pub fn or(self, other: Self) -> Self { Self { yaw: self.yaw || other.yaw, zoom: self.zoom || other.zoom, pan: self.pan || other.pan } }
}

impl AppConfig {
	/// World-space target (`x`, `z`) requested via `--frame-world` /
	/// `--frame-hex`, if any. Framing is applied by `App` at first paint
	/// (it needs the actual viewport size), overriding `--pan`.
	pub fn frame_world_target(&self) -> Option<([f32; 2], String)> {
		if let Some((q, r)) = self.frame_hex {
			let (x, z) = crate::world::hex_to_world(q, r);
			Some(([(x as f32), (z as f32)], format!("hex ({q},{r}) world ({x:.3},{z:.3})")))
		} else {
			self.frame_world.map(|xz| (xz, format!("world ({:.3},{:.3})", xz[0], xz[1])))
		}
	}

	/// Effective initial camera (yaw_deg, zoom, pan_p ultimately used).
	/// For the Reference layout, the definition's camera block supplies
	/// defaults for any of --yaw/--zoom/--pan not passed explicitly.
	pub fn effective_camera(&self, params: &ProceduralParams) -> (f32, f32, [f32; 2], bool) { self.effective_camera_with(params, ExplicitFlags::from_env()) }

	/// [`effective_camera`](Self::effective_camera) with the caller supplying
	/// which flags were explicit (batch jobs parse their own flag list).
	pub fn effective_camera_with(&self, params: &ProceduralParams, explicit: ExplicitFlags) -> (f32, f32, [f32; 2], bool) {
		let (mut yaw, mut zoom, mut pan) = (self.initial_yaw_deg, self.zoom, self.pan);
		let mut yaw_from_def = false;
		if params.layout == WorldLayout::Reference {
			if let Some(def) = &params.reference {
				if !explicit.yaw {
					// Definition yaw is a compass bearing; convert to the internal view angle (see `parse_yaw_degrees`).
					yaw = (-(def.camera_yaw_deg as f32)).rem_euclid(360.);
					yaw_from_def = true;
				}
				if !explicit.zoom {
					zoom = def.camera_zoom as f32;
				}
				if !explicit.pan {
					pan = [def.camera_pan[0] as f32, def.camera_pan[1] as f32];
				}
			}
		}
		(yaw, zoom, pan, yaw_from_def)
	}
}

impl Default for AppConfig {
	fn default() -> Self {
		Self {
			lighting_mode: LightingMode::Shadowed,
			renderer_mode: RendererMode::Sprite,
			shadow_3d_mode: Shadow3dMode::Map,
			impostor_shading: ImpostorShadingMode::ProjChecked,
			initial_yaw_deg: 0.,
			debug_world: false,
			water_world: false,
			shrub_world: false,
			world_layout: None,
			world_params: None,
			zoom: 1.,
			pan: [0., 0.],
			frame_world: None,
			frame_hex: None,
			rotate_half_res: false,
			scatter_accum_tile_px: 64.,
			close_3d_tile_px: 1024.,
			source_3d: false,
			skip_clear: false,
			interactive: false,
		}
	}
}

#[derive(Parser, Debug)]
#[command(name = "iso-hex-renderer", after_help = INTERACTIVE_CONTROLS_HELP)]
pub struct CliConfig {
	/// Launch interactive window (default: headless output.png)
	#[arg(short = 'i', long, conflicts_with = "headless")]
	pub interactive: bool,

	/// Render a single headless frame to --output (default mode)
	#[arg(long, conflicts_with = "interactive")]
	pub headless: bool,

	/// List used tile variants after resolving the grid and exit
	#[arg(short = 'l', long)]
	pub list_tiles: bool,

	/// Export procedural terrain/seabed decal textures as PNGs into DIR and exit
	#[arg(long, value_name = "DIR")]
	pub export_decals: Option<PathBuf>,

	/// Export world-space maps (variant, classification, biome channels + cells.csv) into DIR and exit
	#[arg(long, value_name = "DIR")]
	pub export_world_map: Option<PathBuf>,

	/// Hex radius for --export-world-map
	#[arg(long, default_value_t = 32)]
	pub world_map_radius: i32,

	/// Generate the world map with the render's view-matching streaming
	/// pass (extend_for_view at the CLI resolution/zoom/pan/yaw) so cells
	/// match the rendered frame for grid overlays
	#[arg(long)]
	pub world_map_match_render: bool,

	#[command(flatten)]
	pub app: AppConfig,

	/// Headless output resolution (WxH)
	#[arg(short = 'r', long, default_value = "1280x720", value_parser = parse_resolution)]
	pub resolution: [u32; 2],

	/// Profile N frames and print timing statistics
	#[arg(long = "profile", value_name = "FRAMES", value_parser = parse_profile_frames)]
	pub profile_frames: Option<usize>,

	/// Sweep view yaw across a 60-degree transition during --profile
	#[arg(long = "profile-rotate")]
	pub profile_rotate: bool,

	/// Pan the camera linearly (1 world-px per frame along X and Y) during --profile, exercising streaming
	#[arg(long = "profile-pan", conflicts_with = "profile_rotate")]
	pub profile_pan: bool,

	/// Zoom out geometrically from --zoom to --zoom/8 during --profile, exercising world extension and tile-density scaling
	#[arg(long = "profile-zoom-out", conflicts_with_all = ["profile_rotate", "profile_pan"])]
	pub profile_zoom_out: bool,

	/// Enable the Vulkan validation layer (headless only; always on in debug builds, off by default in release)
	#[arg(long = "validation")]
	pub validation: bool,

	/// Headless output PNG path (defaults to output.png)
	#[arg(short = 'o', long = "output", alias = "out")]
	pub out_path: Option<PathBuf>,

	/// Headless output PNG path (positional, alternative to --output)
	#[arg(value_name = "OUT_PATH", conflicts_with = "out_path")]
	pub out_path_pos: Option<PathBuf>,

	/// Pick and print the world hex tile at screen pixel X,Y (repeatable)
	#[arg(long = "pick", value_name = "X,Y", value_parser = parse_pan)]
	pub pick_px: Vec<[f32; 2]>,

	/// Render a JSON-Lines batch of views with one device/assets load (see src/batch.rs)
	#[arg(long, value_name = "FILE", conflicts_with_all = ["interactive", "profile_frames"])]
	pub batch: Option<PathBuf>,
}

impl CliConfig {
	pub fn output_path(&self) -> PathBuf { self.out_path_pos.clone().or_else(|| self.out_path.clone()).unwrap_or_else(|| PathBuf::from("output.png")) }
}

fn parse_yaw_degrees(s: &str) -> std::result::Result<f32, String> {
	let deg: f32 = s.trim().parse().map_err(|_| format!("Invalid --yaw '{s}'. Expected a finite angle in degrees"))?;
	if !deg.is_finite() {
		return Err(format!("Invalid --yaw '{s}'. Expected a finite angle in degrees"));
	}
	// External yaw is a compass bearing (0=N, 90=E, 180=S, 270=W); the engine's internal view angle is its negation (see specs/coordinates.md). Convert here so `initial_yaw_deg` always holds the internal angle.
	Ok((-deg).rem_euclid(360.))
}

fn parse_pan(s: &str) -> std::result::Result<[f32; 2], String> {
	let Some((x, y)) = s.split_once(',') else {
		return Err(format!("Invalid --pan '{s}'. Expected X,Y (e.g. 0,120)"));
	};
	let px = x.trim().parse::<f32>().map_err(|e| format!("Invalid --pan X '{x}': {e}"))?;
	let py = y.trim().parse::<f32>().map_err(|e| format!("Invalid --pan Y '{y}': {e}"))?;
	Ok([px, py])
}

fn parse_hex(s: &str) -> std::result::Result<(i32, i32), String> {
	let Some((q, r)) = s.split_once(',') else {
		return Err(format!("Invalid --frame-hex '{s}'. Expected Q,R (e.g. -3,12)"));
	};
	let q = q.trim().parse::<i32>().map_err(|e| format!("Invalid --frame-hex Q '{q}': {e}"))?;
	let r = r.trim().parse::<i32>().map_err(|e| format!("Invalid --frame-hex R '{r}': {e}"))?;
	Ok((q, r))
}

fn parse_resolution(s: &str) -> std::result::Result<[u32; 2], String> {
	let (w_str, h_str) = s.trim().split_once(['x', 'X', ',']).ok_or_else(|| format!("Invalid --resolution '{s}'. Expected WxH (e.g. 1920x1080)"))?;
	let w: u32 = w_str.trim().parse().map_err(|_| format!("Invalid width in --resolution '{s}'"))?;
	let h: u32 = h_str.trim().parse().map_err(|_| format!("Invalid height in --resolution '{s}'"))?;
	if w == 0 || h == 0 {
		return Err(format!("Invalid --resolution '{s}'. Width and height must be > 0"));
	}
	Ok([w, h])
}

fn parse_zoom(val: &str) -> std::result::Result<f32, String> {
	let zoom = val.parse::<f32>().map_err(|e| format!("Invalid --zoom: {e}"))?;
	if !zoom.is_finite() || zoom <= 0. {
		return Err(format!("Invalid --zoom '{val}': must be > 0"));
	}
	Ok(zoom)
}

fn parse_profile_frames(val: &str) -> std::result::Result<usize, String> { Ok(val.parse::<usize>().map_err(|e| format!("Invalid --profile: {e}"))?.max(1)) }

fn parse_non_negative_f32(val: &str) -> std::result::Result<f32, String> {
	let v = val.parse::<f32>().map_err(|e| format!("Invalid threshold '{val}': {e}"))?;
	if !v.is_finite() || v < 0. {
		return Err(format!("Invalid threshold '{val}': must be >= 0"));
	}
	Ok(v)
}
