use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub(crate) const DEFAULT_SEED: u64 = 0x4D41_4E47_524F_5645; // "MANGROVE"

/// High-level procedural landmass layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum WorldLayout {
	#[default]
	Strait,
	Archipelago,
	Reference,
}

/// Hand-authored geography for the Reference benchmark world (see
/// `worlds/reference.json`). Runtime-loaded from the params file so the
/// geography can be tuned without recompiling. Tile derivation, biome
/// fields and spawning all derive from these fields/graphs — nothing
/// is hand-placed per tile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReferenceWorldDef {
	/// Strait centreline in axis coordinates (see `strait_angle_deg`):
	/// `tc(s) = strait_center_offset + strait_slope*s + strait_curve*sin(s*0.02)`.
	pub strait_center_offset: f32,
	pub strait_slope: f32,
	pub strait_curve: f32,
	pub half_width: f32,
	/// Bearing of the strait axis in world coordinates, in degrees
	/// from +x (east) toward +z (south). With `u = (cos, sin)` along
	/// the axis and `v = (-sin, cos)` across it (toward the far
	/// shore), a world point `p` has axis coordinates
	/// `s = p·u` (along-strait) and `t = p·v` (crossing). 45° makes
	/// the strait run NW–SE with crossing direction SW. All authored
	/// coordinates (`islets`, `bars`, `rivers`) are in world frame;
	/// `coast_bulges` centres are `s` coordinates.
	#[serde(default)]
	pub strait_angle_deg: f32,
	/// Delta-front bulges on the north-east coast: gaussian bulges of
	/// the shoreline toward the strait (+t), one per distributary
	/// mouth, reproducing the delta-front profile in specs/bab.jpeg.
	pub coast_bulges: Vec<ReferenceCoastBulge>,
	/// Rocky islets/rocklets in the strait (elevation bumps with reef aprons).
	pub islets: Vec<ReferenceIslet>,
	/// Shallow offshore shelf: width (world units) the near-threshold
	/// seabed plateau extends seaward before dropping to deep water
	/// (0 = old sharp drop-off).
	pub shelf_width: f32,
	/// Shelf plateau elevation (must stay below
	/// `water_elev_threshold` so it still classifies as water).
	pub shelf_depth: f32,
	/// Reef shelf width around the islet: fades from `shelf_depth` at
	/// the islet edge to deep water (0 = none).
	pub islet_shelf_width: f32,
	/// Authored elevation bumps centred between distributary mouths.
	pub bars: Vec<ReferenceBar>,
	/// Designed river polylines in world coords ([x, z]), authored
	/// inland -> offshore. Shared points form junctions/distributaries.
	/// When `stream_meander > 0`, intermediate points are replaced at
	/// load time by generated meandering walks between the authored
	/// endpoints (sources/mouths/apex preserved exactly).
	pub rivers: Vec<ReferenceRiver>,
	/// Meander amplitude for generated river paths (0 = authored points verbatim).
	pub stream_meander: f32,
	/// Benchmark camera (informational; CLI flags win): the viewpoint
	/// is the north-east (Arabia/Yemen) shore looking south-west
	/// across the strait (`camera_yaw_deg` is a compass bearing; see
	/// specs/coordinates.md for the yaw convention).
	pub camera_yaw_deg: f32,
	pub camera_pan: [f32; 2],
	pub camera_zoom: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReferenceCoastBulge {
	/// Centre position along the strait axis (`s` coordinate).
	pub along: f32,
	pub width: f32,
	pub protrusion: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReferenceIslet {
	pub x: f32,
	pub z: f32,
	pub radius: f32,
	pub height: f32,
}

fn default_bar_aspect() -> f32 { 1.0 }

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReferenceBar {
	pub x: f32,
	pub z: f32,
	pub radius: f32,
	pub height: f32,
	/// Direction of the bar's major axis in world (x, z), degrees from +x.
	pub angle_deg: f32,
	/// Major/minor axis ratio (>= 1; 1 = round bump).
	#[serde(default = "default_bar_aspect")]
	pub aspect: f32,
}

impl Default for ReferenceBar {
	fn default() -> Self {
		Self { x: 0., z: 0., radius: 0., height: 0., angle_deg: 0., aspect: 1. }
	}
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReferenceRiver {
	pub name: String,
	pub points: Vec<[f32; 2]>,
}

impl Default for ReferenceWorldDef {
	fn default() -> Self {
		Self {
			strait_center_offset: 0.0,
			strait_slope: 0.06,
			strait_curve: 1.2,
			half_width: 9.0,
			strait_angle_deg: 0.0,
			coast_bulges: vec![ReferenceCoastBulge { along: 0.0, width: 7.0, protrusion: 5.0 }],
			islets: Vec::new(),
			shelf_width: 0.0,
			shelf_depth: -0.225,
			islet_shelf_width: 0.0,
			bars: Vec::new(),
			rivers: Vec::new(),
			stream_meander: 0.0,
			camera_yaw_deg: 180.0,
			camera_pan: [0.0, 0.0],
			camera_zoom: 1.0,
		}
	}
}

/// User-editable parameters controlling procedural terrain, channels, and tree densities.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProceduralParams {
	pub layout: WorldLayout,
	pub seed: u64,
	pub water_warp_scale: f32,
	pub water_warp_amp: f32,
	pub water_elev_scale: f32,
	pub water_elev_threshold: f32,
	pub channel1_scale: f32,
	pub channel1_width: f32,
	pub channel2_scale: f32,
	pub channel2_width: f32,
	pub relief_amplitude: f32,
	pub acacia_min_dist: f32,
	pub acacia_density: f32,
	pub acacia_broad_scale: f32,
	pub acacia_clump_scale: f32,
	pub mangrove_min_dist: f32,
	pub mangrove_density_min: f32,
	pub mangrove_density_max: f32,
	pub mangrove_macro_scale: f32,
	pub mangrove_micro_scale: f32,
	pub mangrove_min_height: f32,
	pub mangrove_max_height: f32,
	/// Hand-authored geography when `layout == Reference` (see `ReferenceWorldDef`).
	pub reference: Option<ReferenceWorldDef>,
}

impl Default for ProceduralParams {
	fn default() -> Self {
		Self {
			layout: WorldLayout::default(),
			seed: DEFAULT_SEED,
			water_warp_scale: 0.065,
			water_warp_amp: 4.5,
			water_elev_scale: 0.045,
			water_elev_threshold: -0.21,
			channel1_scale: 0.042,
			channel1_width: 0.085,
			channel2_scale: 0.038,
			channel2_width: 0.075,
			relief_amplitude: 1.0,
			acacia_min_dist: 0.38,
			acacia_density: 0.72,
			acacia_broad_scale: 0.10,
			acacia_clump_scale: 0.34,
			mangrove_min_dist: 0.20,
			mangrove_density_min: 0.30,
			mangrove_density_max: 0.82,
			mangrove_macro_scale: 0.24,
			mangrove_micro_scale: 0.55,
			mangrove_min_height: -0.18,
			mangrove_max_height: 0.24,
			reference: None,
		}
	}
}

impl ProceduralParams {
	pub fn load(path: &Path) -> Result<Self, String> {
		let text = std::fs::read_to_string(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
		serde_json::from_str(&text).map_err(|e| format!("Failed to parse {}: {e}", path.display()))
	}

	pub fn load_or_default(path: &Path) -> Self {
		match Self::load(path) {
			Ok(p) => p,
			Err(err) => {
				if path.exists() {
					eprintln!("Warning: {err}; using default procedural parameters");
				}
				Self::default()
			},
		}
	}

	/// Fill `reference` for the Reference layout when it is missing.
	/// Loads `worlds/reference.json` when present (warning how to pick
	/// another file), else installs the built-in default geography.
	/// Idempotent: safe to call before the camera is resolved and again
	/// when the world is constructed.
	pub fn resolve_reference_definition(&mut self) {
		if self.layout != WorldLayout::Reference || self.reference.is_some() {
			return;
		}
		match std::fs::read_to_string("worlds/reference.json").ok().and_then(|text| serde_json::from_str::<ProceduralParams>(&text).ok()).and_then(|p| p.reference) {
			Some(def) => {
				eprintln!("reference layout: no definition in params; loaded worlds/reference.json (pass --world-params <PATH> to choose another)");
				self.reference = Some(def);
			},
			None => {
				eprintln!("reference layout: no definition in params and worlds/reference.json not found; using built-in default geography (pass --world-params worlds/reference.json for the authored delta)");
				self.reference = Some(ReferenceWorldDef::default());
			},
		}
	}

	pub(crate) fn acacia_cell_size(&self) -> f32 { self.acacia_min_dist.max(0.05) * std::f32::consts::FRAC_1_SQRT_2 }

	pub(crate) fn mangrove_cell_size(&self) -> f32 { self.mangrove_min_dist.max(0.05) * std::f32::consts::FRAC_1_SQRT_2 }
}
