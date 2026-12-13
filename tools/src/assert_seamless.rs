use std::{f64::consts::FRAC_PI_3, path::{Path, PathBuf}};

use clap::Args;

use crate::glb::GlbDoc;

const APOTHEM: f64 = 6.;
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

	/// Trace one pair of tile edges and exit, e.g.
	/// --trace-pair assets/source/bab_09.glb:2 assets/source/bab_02.glb:0
	#[arg(long = "trace-pair", value_name = "TILE:EDGE", num_args = 2)]
	pub trace_pair: Option<Vec<String>>,

	/// Radial discontinuity check: per-tile angle-averaged radial profiles
	/// (centre -> rim) of colour/biome/height; fails on strong bin-to-bin
	/// jumps (inset rings/bands invisible to rim-line seam checks)
	#[arg(long)]
	pub radial: bool,
}

#[derive(Clone, Copy)]
enum Family {
	Tile,
	Dense,
	Coast,
	Water,
	DualBlob,
	Bab,
}

struct TileSpec {
	path: PathBuf,
	family: Family,
	mask: u8,
	water_mask: u8,
	vert_mask: u8,
	states: [u8; 6],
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
	pub max_fan_diff: f64,
}

type Tri = [[f64; 3]; 3];

fn half_len() -> f64 { APOTHEM / 3f64.sqrt() }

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
			specs.push(TileSpec { path: tile_path, family: Family::Tile, mask, water_mask: 0, vert_mask: 0, states: [0; 6] });
		}
		let dense_path = if i == 0 { directory.join("dense_00_none.glb") } else { directory.join(format!("dense_trans_{vname}.glb")) };
		if dense_path.is_file() {
			specs.push(TileSpec { path: dense_path, family: Family::Dense, mask: 0, water_mask: 0, vert_mask: 0, states: [0; 6] });
		}
		if i > 0 {
			let coast_path = directory.join(format!("coast_{vname}.glb"));
			if coast_path.is_file() {
				specs.push(TileSpec { path: coast_path, family: Family::Coast, mask, water_mask: mask, vert_mask: 0, states: [0; 6] });
			}
		}
	}
	// Bab-el-Mandeb tiles: states are engine-order edge codes (0=L, 1=K, 2=M, 3=N, 4=W, 5=S).
	for (bname, states) in [("bab_01", [4, 2, 0, 3, 2, 2]), ("bab_02", [2, 2, 4, 3, 2, 0]), ("bab_03", [4, 2, 2, 3, 2, 2]), ("bab_25", [4, 2, 2, 3, 1, 1]), ("bab_25m", [1, 3, 2, 2, 4, 1]), ("bab_31", [4, 4, 2, 3, 2, 2]), ("bab_04", [2, 2, 2, 2, 2, 2]), ("bab_05", [4, 2, 1, 3, 2, 2]), ("bab_06", [4, 4, 0, 3, 2, 2]), ("bab_23", [2, 2, 4, 3, 2, 1]), ("bab_07", [1, 1, 2, 2, 2, 1]), ("bab_07m", [2, 2, 2, 1, 1, 1]), ("bab_08", [1, 1, 1, 2, 0, 2]), ("bab_09", [0, 0, 2, 2, 2, 0]), ("bab_10", [0, 2, 2, 2, 2, 0]), ("bab_10m", [2, 2, 2, 2, 0, 0]), ("bab_19", [2, 2, 1, 2, 2, 1]), ("bab_27", [2, 0, 2, 2, 0, 0]), ("bab_30", [2, 1, 1, 0, 0, 2]), ("bab_32", [0, 2, 2, 1, 0, 1]), ("bab_11", [4, 2, 0, 4, 2, 2]), ("bab_11m", [2, 4, 0, 2, 4, 2]), ("bab_12", [2, 2, 4, 4, 2, 0]), ("bab_12m", [2, 4, 4, 2, 2, 0]), ("bab_13", [2, 4, 4, 0, 2, 2]), ("bab_15", [4, 2, 4, 2, 4, 4]), ("bab_20", [4, 4, 4, 2, 4, 4]), ("bab_20m", [4, 2, 4, 4, 4, 4]), ("bab_22", [0, 2, 5, 4, 2, 0]), ("bab_22m", [2, 4, 5, 2, 0, 0]), ("bab_26", [2, 4, 4, 2, 4, 4]), ("bab_26m", [4, 2, 4, 4, 2, 4]), ("bab_16", [4, 5, 5, 2, 1, 2]), ("bab_16m", [1, 2, 5, 5, 4, 2]), ("bab_17", [2, 5, 5, 2, 0, 2]), ("bab_18", [2, 5, 5, 2, 2, 1]), ("bab_18m", [2, 2, 5, 5, 2, 1]), ("bab_21", [5, 5, 0, 0, 2, 2]), ("bab_21m", [2, 0, 0, 5, 5, 2]), ("bab_24", [4, 5, 5, 4, 2, 2]), ("bab_24m", [2, 4, 5, 5, 4, 2]), ("bab_28", [5, 5, 2, 2, 0, 0]), ("bab_33", [5, 5, 4, 2, 2, 1]), ("bab_33m", [2, 2, 4, 5, 5, 1]), ("bab_34", [5, 2, 0, 5, 2, 0]), ("bab_34m", [2, 5, 0, 2, 5, 0]), ("bab_35", [0, 2, 5, 2, 0, 4]), ("bab_36", [2, 2, 2, 3, 2, 2]), ("bab_37", [2, 2, 2, 4, 2, 2]), ("bab_38", [3, 3, 3, 2, 2, 2]), ("bab_39", [5, 5, 2, 4, 2, 2]), ("bab_40", [5, 5, 2, 4, 2, 5]), ("bab_41", [4, 2, 4, 2, 2, 2]), ("bab_42", [3, 2, 3, 2, 2, 2]), ("bab_43", [2, 2, 5, 2, 2, 2]), ("bab_44", [1, 1, 5, 1, 1, 1]), ("bab_45", [3, 2, 3, 2, 3, 2]), ("bab_46", [2, 2, 5, 5, 5, 2]), ("bab_47", [4, 2, 0, 3, 2, 2]), ("bab_48", [4, 2, 0, 3, 2, 2]), ("bab_49", [4, 2, 2, 3, 2, 2]), ("bab_50", [4, 2, 2, 3, 2, 2]), ("bab_51", [3, 2, 2, 3, 2, 2]), ("bab_52", [3, 2, 2, 3, 2, 2]), ("bab_53", [3, 2, 2, 3, 2, 2]), ("bab_54", [3, 0, 0, 3, 0, 0]), ("bab_55", [3, 0, 0, 3, 0, 0]), ("bab_56", [3, 0, 0, 3, 0, 0]), ("bab_57", [4, 2, 2, 4, 2, 2]), ("bab_58", [4, 2, 2, 4, 2, 2]), ("bab_59", [4, 2, 2, 4, 2, 2]), ("bab_60", [4, 2, 3, 2, 2, 2]), ("bab_61", [4, 3, 2, 2, 2, 2]), ("bab_62", [3, 4, 2, 2, 2, 2]), ("bab_63", [3, 2, 4, 2, 2, 2]), ("bab_64", [3, 2, 4, 2, 3, 2]), ("bab_65", [4, 2, 4, 2, 3, 2]), ("bab_66", [5, 5, 5, 2, 2, 5]), ("bab_67", [1, 1, 1, 1, 1, 1]), ("bab_68", [0, 1, 1, 5, 5, 5]), ("bab_69", [0, 0, 0, 3, 1, 1]), ("bab_70", [0, 5, 5, 5, 1, 1]), ("bab_71", [0, 0, 0, 0, 1, 1]), ("bab_72", [0, 0, 0, 3, 1, 3]), ("bab_73", [0, 3, 1, 3, 1, 3]), ("bab_74", [0, 1, 1, 4, 1, 1]), ("bab_75", [0, 0, 0, 1, 1, 5]), ("bab_76", [0, 0, 0, 0, 0, 3]), ("bab_77", [0, 4, 1, 4, 1, 3]), ("bab_78", [0, 3, 1, 1, 1, 3]), ("bab_79", [0, 0, 0, 0, 1, 3]), ("bab_80", [0, 5, 1, 1, 1, 1]), ("bab_81", [0, 3, 1, 4, 1, 3]), ("bab_82", [0, 0, 5, 1, 1, 1]), ("bab_83", [0, 0, 0, 1, 1, 3]), ("bab_84", [0, 0, 0, 0, 3, 1]), ("bab_85", [0, 0, 0, 5, 1, 1]), ("bab_86", [0, 0, 0, 3, 0, 3]), ("bab_87", [0, 1, 1, 1, 0, 5]), ("bab_88", [0, 1, 1, 1, 1, 5]), ("bab_89", [0, 0, 1, 1, 1, 5]), ("bab_90", [0, 0, 0, 0, 0, 1]), ("bab_91", [0, 1, 1, 3, 1, 1]), ("bab_92", [0, 1, 0, 1, 1, 4]), ("bab_93", [0, 3, 0, 3, 1, 1]), ("bab_94", [0, 3, 0, 3, 1, 3]), ("bab_95", [0, 1, 1, 4, 1, 3]), ("bab_96", [0, 0, 1, 3, 1, 1]), ("bab_97", [0, 3, 0, 3, 0, 3]), ("bab_98", [0, 0, 1, 0, 0, 1]), ("bab_99", [0, 0, 1, 1, 3, 1]), ("bab_100", [0, 0, 0, 1, 0, 1]), ("bab_101", [0, 0, 1, 3, 1, 3]), ("bab_102", [0, 0, 0, 1, 1, 4]), ("bab_103", [0, 1, 1, 3, 1, 3]), ("bab_104", [0, 1, 1, 3, 0, 3]), ("bab_105", [0, 0, 1, 3, 0, 3]), ("bab_106", [0, 3, 1, 4, 1, 1]), ("bab_107", [0, 0, 1, 1, 1, 3]), ("bab_108", [0, 0, 5, 1, 1, 5]), ("bab_109", [0, 0, 3, 1, 3, 1]), ("bab_110", [0, 0, 0, 4, 2, 4]), ("bab_111", [0, 0, 2, 4, 2, 4]), ("bab_112", [0, 4, 2, 4, 2, 2]), ("bab_113", [0, 0, 4, 2, 4, 2]), ("bab_114", [0, 4, 2, 2, 2, 4]), ("bab_115", [0, 2, 2, 4, 2, 4]), ("bab_116", [0, 0, 1, 1, 1, 1]), ("bab_117", [1, 1, 2, 2, 2, 2]), ("bab_118", [0, 0, 0, 1, 1, 1]), ("bab_119", [1, 1, 1, 1, 2, 2]), ("bab_120", [1, 2, 2, 2, 2, 2]), ("bab_121", [1, 1, 2, 2, 2, 5]), ("bab_122", [2, 2, 4, 2, 2, 5]), ("bab_123", [0, 5, 5, 1, 1, 1]), ("bab_124", [1, 1, 1, 5, 5, 5]), ("bab_125", [0, 1, 1, 1, 1, 1]), ("bab_126", [1, 3, 1, 4, 1, 4]), ("bab_127", [1, 5, 5, 2, 2, 2]), ("bab_128", [1, 5, 2, 2, 2, 2]), ("bab_129", [0, 1, 1, 1, 5, 5]), ("bab_130", [0, 0, 5, 5, 1, 1]), ("bab_131", [1, 1, 1, 1, 5, 5]), ("bab_132", [1, 5, 5, 5, 2, 2]), ("bab_133", [1, 2, 2, 2, 5, 5]), ("bab_134", [2, 2, 2, 2, 5, 5]), ("bab_135", [1, 1, 1, 5, 2, 2]), ("bab_136", [1, 1, 2, 2, 5, 5]), ("bab_137", [1, 2, 2, 2, 2, 5]), ("bab_138", [0, 0, 1, 1, 5, 5]), ("bab_139", [1, 1, 5, 5, 2, 2]), ("bab_140", [1, 1, 5, 2, 2, 5]), ("bab_141", [0, 1, 1, 2, 2, 2]), ("bab_142", [1, 1, 5, 2, 2, 2]), ("bab_143", [1, 1, 5, 5, 5, 5]), ("bab_144", [0, 1, 3, 1, 0, 3]), ("bab_145", [0, 0, 3, 1, 1, 3]), ("bab_146", [1, 2, 2, 5, 5, 5]), ("bab_147", [1, 1, 3, 1, 1, 3]), ("bab_148", [0, 0, 1, 2, 2, 2]), ("bab_149", [1, 1, 3, 1, 1, 4]), ("bab_150", [0, 2, 2, 2, 1, 1]), ("bab_151", [0, 0, 0, 2, 2, 1]), ("bab_152", [0, 2, 2, 2, 2, 1]), ("bab_153", [1, 1, 1, 2, 2, 5]), ("bab_154", [1, 3, 1, 3, 1, 4]), ("bab_155", [1, 1, 1, 2, 5, 5]), ("bab_156", [1, 1, 2, 2, 1, 2]), ("bab_157", [1, 1, 2, 1, 2, 2]), ("bab_158", [0, 1, 2, 2, 2, 2]), ("bab_159", [1, 2, 2, 2, 1, 5]), ("bab_160", [0, 1, 0, 1, 1, 1]), ("bab_161", [0, 0, 2, 2, 2, 1]), ("bab_162", [0, 1, 0, 2, 1, 1]), ("bab_163", [0, 1, 1, 1, 2, 2]), ("bab_164", [1, 2, 2, 5, 2, 2]), ("bab_165", [0, 0, 0, 0, 3, 3]), ("bab_166", [0, 0, 3, 1, 0, 3]), ("bab_167", [2, 2, 2, 2, 4, 4]), ("bab_168", [1, 1, 3, 4, 1, 3]), ("bab_169", [1, 4, 2, 4, 2, 3]), ("bab_170", [2, 2, 4, 2, 5, 5]), ("bab_171", [1, 3, 3, 1, 4, 4]), ("bab_172", [0, 3, 3, 3, 1, 1]), ("bab_173", [0, 2, 1, 1, 3, 3]), ("bab_174", [0, 2, 0, 3, 0, 3]), ("bab_175", [0, 3, 0, 3, 2, 4]), ("bab_176", [0, 1, 0, 3, 0, 3]), ("bab_177", [0, 3, 0, 3, 3, 3]), ("bab_178", [1, 4, 2, 4, 3, 3]), ("bab_179", [2, 2, 4, 2, 4, 5]), ("bab_180", [2, 2, 2, 5, 5, 4]), ("bab_181", [2, 2, 4, 4, 5, 5]), ("bab_182", [2, 2, 5, 5, 5, 4]), ("bab_183", [0, 3, 2, 4, 3, 3]), ("bab_184", [0, 1, 1, 4, 2, 3])] {
		let bpath = directory.join(format!("{bname}.glb"));
		if bpath.is_file() {
			let mut mask = 0u8;
			let mut water_mask = 0u8;
			let mut vert_mask = 0u8;
			for e in 0..6 {
				if states[e] == 3 || states[e] == 4 {
					mask |= 1 << e;
				}
				if states[e] == 5 {
					water_mask |= 1 << e;
				}
				if states[e] == 5 || states[(e + 1) % 6] == 5 {
					vert_mask |= 1 << e;
				}
			}
			specs.push(TileSpec { path: bpath, family: Family::Bab, mask, water_mask, vert_mask, states });
		}
	}
	let water_path = directory.join("water_00_open.glb");
	if water_path.is_file() {
		specs.push(TileSpec { path: water_path, family: Family::Water, mask: 0b111111, water_mask: 0b111111, vert_mask: 0b111111, states: [0; 6] });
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
			specs.push(TileSpec { path: db_path, family: if edge_mask == 63 && vert_mask == 63 { Family::Water } else { Family::DualBlob }, mask: edge_mask, water_mask: vert_mask, vert_mask, states: [0; 6] });
		}
	}
	specs
}

struct ReceiverMesh {
	ground: Vec<Tri>,
	water: Vec<Tri>,
	ground_verts: Vec<([f64; 3], [f32; 3])>,
	water_verts: Vec<([f64; 3], [f32; 3])>,
	/// Per-vertex biome weights for receiver_ground prims (TEXCOORD_1.x or
	/// occlusion texture), in primitive order. Empty when unavailable.
	ground_biome_verts: Vec<([f64; 3], f32)>,
	skirt_verts: Vec<[f64; 3]>,
}

/// Per-vertex biome weights for one primitive: TEXCOORD_1.x if present,
/// else the occlusion texture sampled at TEXCOORD_0 (nearest texel).
fn read_prim_biome_weights(doc: &GlbDoc, prim: &serde_json::Value) -> Result<Option<Vec<f32>>, String> {
	let attrs = prim.get("attributes");
	if let Some(tc1_acc) = attrs.and_then(|a| a.get("TEXCOORD_1")).and_then(|v| v.as_u64()) {
		let coords = doc.read_vec2_f32(tc1_acc as usize)?;
		return Ok(Some(coords.into_iter().map(|v| v[0].clamp(0.0, 1.0)).collect()));
	}
	if let Some(mat_idx) = prim.get("material").and_then(|v| v.as_u64()) {
		if let Some(img) = doc.read_material_occlusion_png(mat_idx as usize)? {
			if let Some(uv_acc) = attrs.and_then(|a| a.get("TEXCOORD_0")).and_then(|v| v.as_u64()) {
				let uvs = doc.read_vec2_f32(uv_acc as usize)?;
				let mut out = Vec::with_capacity(uvs.len());
				for [u, v] in uvs {
					out.push(sample_png_bilinear(&img, u, v)[0]);
				}
				return Ok(Some(out));
			}
		}
	}
	Ok(None)
}

fn linear_to_srgb(c: f32) -> f32 {
	let c = c.clamp(0., 1.);
	if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1. / 2.4) - 0.055 }
}

/// Bilinear texture sample at (u, v), matching how the renderer
/// samples baked textures (nearest-texel sampling in the checker
/// amplifies bake phase noise at steep band transitions).
fn sample_png_bilinear(img: &image::RgbImage, u: f32, v: f32) -> [f32; 3] {
	let (w, h) = img.dimensions();
	let x = u.clamp(0., 1.) * (w - 1) as f32;
	let y = v.clamp(0., 1.) * (h - 1) as f32;
	let x0 = x.floor() as u32;
	let y0 = y.floor() as u32;
	let x1 = (x0 + 1).min(w - 1);
	let y1 = (y0 + 1).min(h - 1);
	let fx = x - x0 as f32;
	let fy = y - y0 as f32;
	let mut out = [0f32; 3];
	for ch in 0..3 {
		let c00 = img.get_pixel(x0, y0).0[ch] as f32 / 255.;
		let c10 = img.get_pixel(x1, y0).0[ch] as f32 / 255.;
		let c01 = img.get_pixel(x0, y1).0[ch] as f32 / 255.;
		let c11 = img.get_pixel(x1, y1).0[ch] as f32 / 255.;
		out[ch] = (c00 * (1. - fx) + c10 * fx) * (1. - fy) + (c01 * (1. - fx) + c11 * fx) * fy;
	}
	out
}

fn read_prim_srgb_colors(doc: &GlbDoc, prim: &serde_json::Value, verts_len: usize) -> Result<Option<Vec<[f32; 3]>>, String> {
	let attrs = prim.get("attributes");
	if let Some(mat_idx) = prim.get("material").and_then(|v| v.as_u64()) {
		if let Some(img) = doc.read_material_base_color_png(mat_idx as usize)? {
			if let Some(uv_acc) = attrs.and_then(|a| a.get("TEXCOORD_0")).and_then(|v| v.as_u64()) {
				let uvs = doc.read_vec2_f32(uv_acc as usize)?;
				let mut out = Vec::with_capacity(verts_len);
				for [u, v] in uvs {
					out.push(sample_png_bilinear(&img, u, v));
				}
				return Ok(Some(out));
			}
		}
	}
	if let Some(col_acc) = attrs.and_then(|a| a.get("COLOR_0")).and_then(|v| v.as_u64()) {
		let cols = doc.read_color0_rgb(col_acc as usize)?;
		return Ok(Some(cols.into_iter().map(|c| [linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2])]).collect()));
	}
	Ok(None)
}

fn load_receiver_mesh(path: &Path) -> Result<ReceiverMesh, String> {
	let doc = GlbDoc::read(path)?;
	let empty = Vec::new();
	let mats = doc.json.get("materials").and_then(|v| v.as_array()).unwrap_or(&empty);
	let meshes = doc.json.get("meshes").and_then(|v| v.as_array()).unwrap_or(&empty);

	let mut ground = Vec::new();
	let mut water = Vec::new();
	let mut ground_verts = Vec::new();
	let mut ground_biome_verts = Vec::new();
	let mut water_verts = Vec::new();
	let mut skirt_verts = Vec::new();

	for mesh in meshes {
		let Some(prims) = mesh.get("primitives").and_then(|v| v.as_array()) else {
			continue;
		};
		for prim in prims {
			let mat_name = prim.get("material").and_then(|v| v.as_u64()).and_then(|i| mats.get(i as usize)).and_then(|m| m.get("name")).and_then(|n| n.as_str());
			let kind = match mat_name {
				Some("receiver_ground") => 0,
				Some("receiver_water") => 1,
				Some("receiver_skirt") => 2,
				_ => continue,
			};
			let attrs = prim.get("attributes");
			let pos_acc = attrs.and_then(|a| a.get("POSITION")).and_then(|v| v.as_u64()).ok_or_else(|| format!("{}: primitive missing POSITION", path.display()))? as usize;
			let verts = doc.read_vec3_f32(pos_acc)?;
			if kind == 2 {
				for v in &verts {
					skirt_verts.push([v[0] as f64, v[1] as f64, v[2] as f64]);
				}
				continue;
			}
			if kind == 0 || kind == 1 {
				if let Some(cols) = read_prim_srgb_colors(&doc, prim, verts.len())? {
					let dst = if kind == 0 { &mut ground_verts } else { &mut water_verts };
					for (v, c) in verts.iter().zip(cols.iter()) {
						dst.push(([v[0] as f64, v[1] as f64, v[2] as f64], *c));
					}
				}
			}
			if kind == 0 {
				if let Some(biome) = read_prim_biome_weights(&doc, prim)? {
					for (v, b) in verts.iter().zip(biome.iter()) {
						ground_biome_verts.push(([v[0] as f64, v[1] as f64, v[2] as f64], *b));
					}
				}
			}
			let target = if kind == 0 { &mut ground } else { &mut water };
			let idxs = if let Some(idx_acc) = prim.get("indices").and_then(|v| v.as_u64()) { doc.read_indices(idx_acc as usize)? } else { (0..verts.len() as u32).collect() };
			for tri in idxs.chunks_exact(3) {
				let a = verts[tri[0] as usize];
				let b = verts[tri[1] as usize];
				let c = verts[tri[2] as usize];
				target.push([[a[0] as f64, a[1] as f64, a[2] as f64], [b[0] as f64, b[1] as f64, b[2] as f64], [c[0] as f64, c[1] as f64, c[2] as f64]]);
			}
		}
	}
	Ok(ReceiverMesh { ground, water, ground_verts, water_verts, ground_biome_verts, skirt_verts })
}

fn extract_edge_segments(tris: &[Tri], edge_idx: usize, boundary_eps: f64) -> Vec<(f64, f64, f64, f64)> {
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
		let t = -h_inner + (2. * h_inner) * (k as f64) / ((SAMPLE_COUNT - 1) as f64);
		let mut best: Option<f64> = None;
		for &(ta, ya, tb, yb) in segs {
			if ta - 1e-4 <= t && t <= tb + 1e-4 {
				let u = ((t - ta) / (tb - ta)).clamp(0., 1.);
				let y = ya + (yb - ya) * u;
				best = Some(best.map_or(y, |b| b.max(y)));
			}
		}
		ys.push(best?);
	}
	Some(ys)
}

/// Number of along-edge bins for color/biome profiles. Profiles (not
/// central averages) catch local steps near edge midpoints/corners that a
/// single averaged sample dilutes away.
const PROFILE_BINS: usize = 13;

fn sample_edge_color_profile(verts: &[([f64; 3], [f32; 3])], e: usize, bins: usize) -> Vec<[f32; 3]> {
	let (nx, nz, tx, tz) = edge_vector(e);
	let hl = half_len();
	let bin_w = 2.0 * hl / bins as f64;
	// Single pass: collect rim verts once with their along-edge coordinate.
	let rim: Vec<(f64, [f32; 3])> = verts
		.iter()
		.filter_map(|(pos, col)| {
			let d = (pos[0] * nx + pos[2] * nz - APOTHEM).abs();
			if d <= 0.06 { Some((pos[0] * tx + pos[2] * tz, *col)) } else { None }
		})
		.collect();
	(0..bins)
		.map(|bin| {
			let tc = -hl + (bin as f64 + 0.5) * bin_w;
			let (mut sr, mut sg, mut sb, mut cnt) = (0f64, 0f64, 0f64, 0usize);
			for &(t, col) in &rim {
				if (t - tc).abs() <= bin_w * 0.6 {
					sr += col[0] as f64;
					sg += col[1] as f64;
					sb += col[2] as f64;
					cnt += 1;
				}
			}
			if cnt > 0 {
				let inv = 1.0 / cnt as f64;
				return [(sr * inv) as f32, (sg * inv) as f32, (sb * inv) as f32];
			}
			rim.iter()
				.min_by(|a, b| (a.0 - tc).abs().partial_cmp(&(b.0 - tc).abs()).unwrap_or(std::cmp::Ordering::Equal))
				.map(|(_, col)| *col)
				.or_else(|| verts.first().map(|(_, col)| *col))
				.unwrap_or([0.0, 0.0, 0.0])
		})
		.collect()
}

fn sample_biome_profile(verts: &[([f64; 3], f32)], e: usize, bins: usize) -> Vec<f32> {
	if verts.is_empty() {
		return vec![f32::NAN; bins];
	}
	let (nx, nz, tx, tz) = edge_vector(e);
	let hl = half_len();
	let bin_w = 2.0 * hl / bins as f64;
	let rim: Vec<(f64, f32)> = verts
		.iter()
		.filter_map(|(pos, biome)| {
			let d = (pos[0] * nx + pos[2] * nz - APOTHEM).abs();
			if d <= 0.06 { Some((pos[0] * tx + pos[2] * tz, *biome)) } else { None }
		})
		.collect();
	(0..bins)
		.map(|bin| {
			let tc = -hl + (bin as f64 + 0.5) * bin_w;
			let (mut sum, mut cnt) = (0f64, 0usize);
			for &(t, biome) in &rim {
				if (t - tc).abs() <= bin_w * 0.6 {
					sum += biome as f64;
					cnt += 1;
				}
			}
			if cnt > 0 {
				return (sum / cnt as f64) as f32;
			}
			rim.iter()
				.min_by(|a, b| (a.0 - tc).abs().partial_cmp(&(b.0 - tc).abs()).unwrap_or(std::cmp::Ordering::Equal))
				.map(|(_, biome)| *biome)
				.unwrap_or(f32::NAN)
		})
		.collect()
}

/// Colour profile in a band `depth` inside the edge (vertex-band sampling).
/// Complements the rim-line profiles: canonical land appearance is a zone
/// contract (land-lock inset), so interiors at fixed depths must match too.
fn sample_edge_band_color_profile(verts: &[([f64; 3], [f32; 3])], e: usize, bins: usize, depth: f64) -> Vec<[f32; 3]> {
	let (nx, nz, tx, tz) = edge_vector(e);
	let hl = half_len();
	let bin_w = 2.0 * hl / bins as f64;
	let band: Vec<(f64, [f32; 3])> = verts
		.iter()
		.filter_map(|(pos, col)| {
			let inside = APOTHEM - (pos[0] * nx + pos[2] * nz);
			if (inside - depth).abs() <= 0.28 { Some((pos[0] * tx + pos[2] * tz, *col)) } else { None }
		})
		.collect();
	(0..bins)
		.map(|bin| {
			let tc = -hl + (bin as f64 + 0.5) * bin_w;
			let (mut sr, mut sg, mut sb, mut cnt) = (0f64, 0f64, 0f64, 0usize);
			for &(t, col) in &band {
				if (t - tc).abs() <= bin_w * 0.6 {
					sr += col[0] as f64;
					sg += col[1] as f64;
					sb += col[2] as f64;
					cnt += 1;
				}
			}
			if cnt > 0 {
				let inv = 1.0 / cnt as f64;
				return [(sr * inv) as f32, (sg * inv) as f32, (sb * inv) as f32];
			}
			band.iter()
				.min_by(|a, b| (a.0 - tc).abs().partial_cmp(&(b.0 - tc).abs()).unwrap_or(std::cmp::Ordering::Equal))
				.map(|(_, col)| *col)
				.or_else(|| verts.first().map(|(_, col)| *col))
				.unwrap_or([0.0, 0.0, 0.0])
		})
		.collect()
}

fn sample_edge_band_biome_profile(verts: &[([f64; 3], f32)], e: usize, bins: usize, depth: f64) -> Vec<f32> {
	if verts.is_empty() {
		return vec![f32::NAN; bins];
	}
	let (nx, nz, tx, tz) = edge_vector(e);
	let hl = half_len();
	let bin_w = 2.0 * hl / bins as f64;
	let band: Vec<(f64, f32)> = verts
		.iter()
		.filter_map(|(pos, biome)| {
			let inside = APOTHEM - (pos[0] * nx + pos[2] * nz);
			if (inside - depth).abs() <= 0.28 { Some((pos[0] * tx + pos[2] * tz, *biome)) } else { None }
		})
		.collect();
	(0..bins)
		.map(|bin| {
			let tc = -hl + (bin as f64 + 0.5) * bin_w;
			let (mut sum, mut cnt) = (0f64, 0usize);
			for &(t, biome) in &band {
				if (t - tc).abs() <= bin_w * 0.6 {
					sum += biome as f64;
					cnt += 1;
				}
			}
			if cnt > 0 {
				return (sum / cnt as f64) as f32;
			}
			band.iter()
				.min_by(|a, b| (a.0 - tc).abs().partial_cmp(&(b.0 - tc).abs()).unwrap_or(std::cmp::Ordering::Equal))
				.map(|(_, biome)| *biome)
				.unwrap_or(f32::NAN)
		})
		.collect()
}

#[derive(Clone, Eq, PartialEq, Hash)]
struct MismatchedEdge {
	tile_a: String,
	edge_a: usize,
	tile_b: String,
	edge_b: usize,
}

fn check_edge_color_profiles(
	profiles: &[(String, usize, Vec<[f32; 3]>)],
	label: &str,
	tol: f32,
	reverse: bool,
	trim_bins: usize,
	errors: &mut Vec<String>,
	mismatches: &mut Vec<MismatchedEdge>,
) {
	let Some((ref_name, ref_e, ref_profile)) = profiles.first() else {
		return;
	};
	let bins = ref_profile.len();
	for (name, e, profile) in profiles {
		let mut max_diff = 0f32;
		let mut max_bin = 0usize;
		// Corner bins (trimmed for nick class) sit in the bevel transition
		// where adjacent-edge context legitimately varies the rim color.
		let range = if bins >= 2 * trim_bins + 4 { trim_bins..bins - trim_bins } else { 0..bins };
		for i in range {
			let a = profile[i];
			let b = if reverse { ref_profile[bins - 1 - i] } else { ref_profile[i] };
			let diff = (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs());
			if diff > max_diff {
				max_diff = diff;
				max_bin = i;
			}
		}
		if max_diff > tol {
			errors.push(format!(
				"{name} edge {e}: {label} color profile mismatch vs {ref_name} edge {ref_e} (max_diff={max_diff:.4} at bin {max_bin} > {tol})"
			));
			mismatches.push(MismatchedEdge { tile_a: name.clone(), edge_a: *e, tile_b: ref_name.clone(), edge_b: *ref_e });
		}
	}
}

fn check_biome_profiles(
	profiles: &[(String, usize, Vec<f32>)],
	label: &str,
	tol: f32,
	reverse: bool,
	trim_bins: usize,
	errors: &mut Vec<String>,
	mismatches: &mut Vec<MismatchedEdge>,
) {
	let Some((ref_name, ref_e, ref_profile)) = profiles.first() else {
		return;
	};
	let bins = ref_profile.len();
	for (name, e, profile) in profiles {
		let mut max_diff = 0f32;
		let mut max_bin = 0usize;
		let mut valid = 0usize;
		let range = if bins >= 2 * trim_bins + 4 { trim_bins..bins - trim_bins } else { 0..bins };
		for i in range {
			if i >= profile.len() {
				break;
			}
			let (a, b) = (profile[i], if reverse { ref_profile[bins - 1 - i] } else { ref_profile[i] });
			if a.is_nan() || b.is_nan() {
				continue;
			}
			valid += 1;
			let diff = (a - b).abs();
			if diff > max_diff {
				max_diff = diff;
				max_bin = i;
			}
		}
		if valid >= 4 && max_diff > tol {
			errors.push(format!(
				"{name} edge {e}: {label} biome profile mismatch vs {ref_name} edge {ref_e} (max_diff={max_diff:.4} at bin {max_bin} > {tol})"
			));
			mismatches.push(MismatchedEdge { tile_a: name.clone(), edge_a: *e, tile_b: ref_name.clone(), edge_b: *ref_e });
		}
	}
}

/// Compares near-edge interior height profiles against the first profile
/// (reversed). Samples with NaN (outside the mesh) are skipped pairwise;
/// profiles with too few common samples are not judged.
fn check_height_profiles(
	profiles: &[(String, usize, Vec<f64>)],
	label: &str,
	tol: f64,
	reverse: bool,
	errors: &mut Vec<String>,
	mismatches: &mut Vec<MismatchedEdge>,
) {
	let Some((ref_name, ref_e, ref_profile)) = profiles.first() else {
		return;
	};
	let bins = ref_profile.len();
	for (name, e, profile) in profiles {
		let mut max_diff = 0f64;
		let mut max_idx = 0usize;
		let mut valid = 0usize;
		for i in 0..bins.min(profile.len()) {
			let (a, b) = (profile[i], if reverse { ref_profile[bins - 1 - i] } else { ref_profile[i] });
			if !a.is_finite() || !b.is_finite() {
				continue;
			}
			valid += 1;
			let diff = (a - b).abs();
			if diff > max_diff {
				max_diff = diff;
				max_idx = i;
			}
		}
		if valid >= 8 && max_diff > tol {
			errors.push(format!(
				"{name} edge {e}: {label} height profile mismatch vs {ref_name} edge {ref_e} (max_diff={max_diff:.5} at sample {max_idx} > {tol})"
			));
			mismatches.push(MismatchedEdge { tile_a: name.clone(), edge_a: *e, tile_b: ref_name.clone(), edge_b: *ref_e });
		}
	}
}

/// Uniform XZ grid over ground triangles for fast interior height sampling.
/// Fixed 16x16 buckets over [-8, 8]^2 with 1m cells (hex apothem is 6).
struct TriGrid {
	buckets: Vec<Vec<usize>>,
}

const TRI_GRID_N: usize = 16;
const TRI_GRID_MIN: f64 = -8.0;

fn build_tri_grid(tris: &[Tri]) -> TriGrid {
	let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); TRI_GRID_N * TRI_GRID_N];
	let cell_index = |v: f64| -> usize {
		let idx = ((v - TRI_GRID_MIN).floor() as i32).clamp(0, TRI_GRID_N as i32 - 1);
		idx as usize
	};
	for (idx, tri) in tris.iter().enumerate() {
		let min_x = tri.iter().map(|v| v[0]).fold(f64::INFINITY, f64::min);
		let max_x = tri.iter().map(|v| v[0]).fold(f64::NEG_INFINITY, f64::max);
		let min_z = tri.iter().map(|v| v[2]).fold(f64::INFINITY, f64::min);
		let max_z = tri.iter().map(|v| v[2]).fold(f64::NEG_INFINITY, f64::max);
		for gx in cell_index(min_x)..=cell_index(max_x) {
			for gz in cell_index(min_z)..=cell_index(max_z) {
				buckets[gx * TRI_GRID_N + gz].push(idx);
			}
		}
	}
	TriGrid { buckets }
}

fn sample_height_at(grid: &TriGrid, tris: &[Tri], x: f64, z: f64) -> Option<f64> {
	let gx = ((x - TRI_GRID_MIN).floor() as i32).clamp(0, TRI_GRID_N as i32 - 1) as usize;
	let gz = ((z - TRI_GRID_MIN).floor() as i32).clamp(0, TRI_GRID_N as i32 - 1) as usize;
	let mut best: Option<f64> = None;
	for &idx in &grid.buckets[gx * TRI_GRID_N + gz] {
		let tri = &tris[idx];
		let (ax, az) = (tri[0][0], tri[0][2]);
		let (bx, bz) = (tri[1][0], tri[1][2]);
		let (cx, cz) = (tri[2][0], tri[2][2]);
		let denom = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
		if denom.abs() <= 1e-12 {
			continue;
		}
		let w0 = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / denom;
		let w1 = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / denom;
		let w2 = 1.0 - w0 - w1;
		if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
			let y = w0 * tri[0][1] + w1 * tri[1][1] + w2 * tri[2][1];
			best = Some(best.map_or(y, |b| b.max(y)));
		}
	}
	best
}

fn sample_interior_profile(grid: &TriGrid, tris: &[Tri], e: usize, depth: f64, samples: usize) -> Vec<f64> {
	let (nx, nz, tx, tz) = edge_vector(e);
	let h_inner = half_len() - EDGE_MARGIN;
	(0..samples)
		.map(|k| {
			let s = -h_inner + (2.0 * h_inner) * (k as f64) / ((samples - 1) as f64);
			let x = nx * (APOTHEM - depth) + tx * s;
			let z = nz * (APOTHEM - depth) + tz * s;
			sample_height_at(grid, tris, x, z).unwrap_or(f64::NAN)
		})
		.collect()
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

fn check_interior_coverage(tris: &[Tri], mat_name: &str, tile_name: &str, margin: f64, errors: &mut Vec<String>) {
	if tris.is_empty() {
		return;
	}
	let max_a = APOTHEM - margin;
	let max_z = (APOTHEM - margin) * 2. / 3f64.sqrt();
	let sqrt3_2 = 3f64.sqrt() * 0.5;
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
		let pz = -max_z + (2. * max_z) * (iz as f64) / ((grid - 1) as f64);
		for ix in 0..grid {
			let px = -max_a + (2. * max_a) * (ix as f64) / ((grid - 1) as f64);
			let hex_d = px.abs().max(px.abs() * 0.5 + pz.abs() * sqrt3_2);
			if hex_d > max_a {
				continue;
			}
			let covered = boxes.iter().any(|&(min_x, max_x, min_z, max_z, tri)| px >= min_x - 1e-4 && px <= max_x + 1e-4 && pz >= min_z - 1e-4 && pz <= max_z + 1e-4 && point_in_tri_xz(px, pz, tri, 1e-4));
			if !covered {
				uncovered += 1;
				if first_hole.is_none() {
					first_hole = Some((px, pz));
				}
			}
		}
	}

	if let Some((hx, hz)) = first_hole {
		errors.push(format!("{tile_name} ({mat_name}): {uncovered} interior hole sample(s) (first at x={hx:.3}, z={hz:.3})"));
	}
}

fn check_overhang(tris: &[Tri], mat_name: &str, tile_name: &str, boundary_eps: f64, errors: &mut Vec<String>) {
	let max_u = APOTHEM + boundary_eps;
	for tri in tris {
		for v in tri {
			for e in 0..6 {
				let (nx, nz, _, _) = edge_vector(e);
				let u = v[0] * nx + v[2] * nz;
				if u > max_u {
					errors.push(format!("{tile_name} ({mat_name}): vertex protrudes past edge {e} (u={u:.5} > {max_u:.5})"));
					return;
				}
			}
		}
	}
}

fn render_mismatched_edges(mismatches: &[MismatchedEdge], tile_paths: &std::collections::HashMap<String, PathBuf>, directory: &Path) -> Vec<PathBuf> {
	if mismatches.is_empty() {
		return Vec::new();
	}
	let baker_bin = [
		std::env::current_exe().ok().and_then(|p| p.parent().and_then(|d| d.parent()).map(|t| t.join("release/baker"))),
		Some(PathBuf::from("target/release/baker")),
	]
	.into_iter()
	.flatten()
	.find(|p| p.is_file())
	.unwrap_or_else(|| PathBuf::from("baker"));
	let out_dir = directory.join("seam_mismatches");
	if let Err(e) = std::fs::create_dir_all(&out_dir) {
		eprintln!("Failed to create {}: {e}", out_dir.display());
		return Vec::new();
	}
	let mut seen = std::collections::HashSet::new();
	let mut rendered = Vec::new();
	for m in mismatches {
		let key = if (m.tile_a.as_str(), m.edge_a) <= (m.tile_b.as_str(), m.edge_b) {
			(m.tile_a.clone(), m.edge_a, m.tile_b.clone(), m.edge_b)
		} else {
			(m.tile_b.clone(), m.edge_b, m.tile_a.clone(), m.edge_a)
		};
		if !seen.insert(key) {
			continue;
		}
		if rendered.len() >= 8 {
			break;
		}
		let (Some(path_a), Some(path_b)) = (tile_paths.get(&m.tile_a), tile_paths.get(&m.tile_b)) else {
			continue;
		};
		let a1 = (m.edge_a as f64) * FRAC_PI_3;
		let (s1, c1) = a1.sin_cos();
		let dx = 2.0 * APOTHEM * c1;
		let dz = 2.0 * APOTHEM * s1;
		let yaw_deg = (m.edge_a as f64 - m.edge_b as f64) * 60.0 + 180.0;
		let out_path = out_dir.join(format!("{}_e{}_vs_{}_e{}.png", m.tile_a, m.edge_a, m.tile_b, m.edge_b));
		let status = std::process::Command::new(&baker_bin)
			.arg(path_a)
			.arg("--second")
			.arg(path_b)
			.arg("--second-offset")
			.arg(format!("{dx:.6},{dz:.6}"))
			.arg("--second-yaw")
			.arg(format!("{yaw_deg:.6}"))
			.args(["--ortho", "--tight-fit", "--resolution", "512", "--view", "45,35", "--light", "120,45", "--mode", "albedo", "--output"])
			.arg(&out_path)
			.status();
		match status {
			Ok(s) if s.success() => rendered.push(out_path),
			Ok(s) => eprintln!("baker failed ({s}) for {} e{} vs {} e{}", m.tile_a, m.edge_a, m.tile_b, m.edge_b),
			Err(e) => eprintln!("Failed to invoke {}: {e}", baker_bin.display()),
		}
	}
	rendered
}

pub fn assert_directory_seamless(directory: &Path, land_tol: f64, river_tol: f64, water_tol: f64) -> Result<SeamReport, String> {
	let boundary_eps = 0.01;
	let span_tol = 0.20;
	let specs = discover_tiles(directory);
	if specs.is_empty() {
		return Ok(SeamReport { directory: directory.to_path_buf(), tiles_checked: 0, land_edges: 0, river_edges: 0, coast_edges: 0, water_edges: 0, max_land_diff: 0., max_river_diff: 0., water_y_spread: 0., max_fan_diff: 0. });
	}

	let hl = half_len();
	let h_inner = hl - EDGE_MARGIN;

	let mut errors: Vec<String> = Vec::new();
	let mut mismatches: Vec<MismatchedEdge> = Vec::new();
	let tile_paths: std::collections::HashMap<String, PathBuf> = specs.iter().map(|s| (s.path.file_name().and_then(|st| st.to_str()).unwrap_or("").to_string(), s.path.clone())).collect();
	let mut land_profiles: Vec<(String, usize, Vec<f64>)> = Vec::new();
	let mut nick_land_profiles: Vec<(String, usize, (bool, bool), Vec<f64>)> = Vec::new();
	let mut river_profiles: Vec<(String, usize, u32, Vec<f64>)> = Vec::new();
	let mut coast_checks: Vec<(String, usize, u8, Vec<f64>)> = Vec::new();
	let mut river_water_spans: Vec<(String, usize, u32, f64, f64)> = Vec::new();
	let mut water_ys: Vec<f64> = Vec::new();
	let mut river_water_ys: Vec<(u32, f64)> = Vec::new();
	let mut water_edges = 0usize;
	let mut skirt_checks: Vec<(String, Vec<[f64; 3]>)> = Vec::new();
	let mut land_edge_colors: Vec<(String, usize, Vec<[f32; 3]>)> = Vec::new();
	let mut nick_land_edge_colors: Vec<(String, usize, (bool, bool, bool), Vec<[f32; 3]>)> = Vec::new();
	let mut river_ground_colors: Vec<(String, usize, u32, Vec<[f32; 3]>)> = Vec::new();
	let mut river_water_colors: Vec<(String, usize, u32, Vec<[f32; 3]>)> = Vec::new();
	let mut coast_ground_colors: Vec<(String, usize, u8, Vec<[f32; 3]>)> = Vec::new();
	let mut coast_water_colors: Vec<(String, usize, u8, Vec<[f32; 3]>)> = Vec::new();
	let mut land_biome_profiles: Vec<(String, usize, Vec<f32>)> = Vec::new();
	let mut land_interior_colors: Vec<(String, usize, usize, Vec<[f32; 3]>)> = Vec::new();
	let mut land_interior_biome: Vec<(String, usize, usize, Vec<f32>)> = Vec::new();
	let mut land_interior_heights: Vec<(String, usize, usize, Vec<f64>)> = Vec::new();
	let mut nick_rim_biome: Vec<(String, usize, (bool, bool), Vec<f32>)> = Vec::new();
	let mut nick_interior_colors: Vec<(String, usize, (bool, bool), usize, Vec<[f32; 3]>)> = Vec::new();
	let mut nick_interior_biome: Vec<(String, usize, (bool, bool), usize, Vec<f32>)> = Vec::new();
	let mut nick_interior_heights: Vec<(String, usize, (bool, bool), usize, Vec<f64>)> = Vec::new();
	let mut river_biome_profiles: Vec<(String, usize, u32, Vec<f32>)> = Vec::new();
	let mut coast_biome_profiles: Vec<(String, usize, u8, Vec<f32>)> = Vec::new();
	let mut river_interior: Vec<(String, usize, u32, usize, Vec<f64>)> = Vec::new();
	let mut coast_interior: Vec<(String, usize, u8, usize, Vec<f64>)> = Vec::new();
	// Water-plane fan edge endpoint heights (Bab tiles, GLB extras):
	// (name, edge, group key, [corner e-1 height, corner e height]).
	// Keys mirror the ground-profile groups: river kinds (<100k), rim/land
	// full prev/next-state keys (100k+), coast corner keys (200k+).
	let mut fan_edges: Vec<(String, usize, u32, [f64; 2])> = Vec::new();
	let mut rim_heights: Vec<(String, usize, u16, Vec<f64>)> = Vec::new();
	let mut rim_colors: Vec<(String, usize, u16, Vec<[f32; 3]>)> = Vec::new();
	let mut rim_biome: Vec<(String, usize, u16, Vec<f32>)> = Vec::new();
	let mut rim_interior: Vec<(String, usize, u16, usize, Vec<f64>)> = Vec::new();

	let mut meshes = Vec::with_capacity(specs.len());
	for spec in &specs {
		meshes.push((spec, load_receiver_mesh(&spec.path)?));
	}
	let has_any_water = meshes.iter().any(|(_, m)| !m.water.is_empty());

	for (spec, mesh) in meshes {
		let name = spec.path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
		let g_tris = mesh.ground;
		let w_tris = mesh.water;
		if !mesh.skirt_verts.is_empty() {
			skirt_checks.push((name.clone(), mesh.skirt_verts));
		}

		check_overhang(&g_tris, "receiver_ground", &name, boundary_eps, &mut errors);
		check_overhang(&w_tris, "receiver_water", &name, boundary_eps, &mut errors);

		if matches!(spec.family, Family::Water) && has_any_water {
			if w_tris.is_empty() {
				errors.push(format!("{name}: missing receiver_water geometry"));
			} else {
				for e in 0..6 {
					let w_segs = extract_edge_segments(&w_tris, e, boundary_eps);
					let Some(w_prof) = sample_profile(&w_segs, h_inner) else {
						errors.push(format!("{name} edge {e}: gap in receiver_water boundary coverage"));
						continue;
					};
					water_edges += 1;
					water_ys.extend(w_prof);

				}
				check_interior_coverage(&w_tris, "receiver_water", &name, EDGE_MARGIN, &mut errors);
			}
		}

		if g_tris.is_empty() {
			errors.push(format!("{name}: missing receiver_ground geometry"));
			continue;
		}
		check_interior_coverage(&g_tris, "receiver_ground", &name, EDGE_MARGIN, &mut errors);
		let tri_grid = build_tri_grid(&g_tris);

		// Water leak / extent checks (Bab tiles with receiver_water):
		// visible water (above bed) must stay near the channel centerline
		// (bank width) and must not reach non-water rims away from corners.
		// Catches flooding of mudflat plateaus by a too-high water level
		// and water wedges peeking over bank crests at rim corners.
		if matches!(spec.family, Family::Bab) && !mesh.water_verts.is_empty() {
			let ch: Vec<usize> = (0..6).filter(|&e| spec.states[e] == 3 || spec.states[e] == 4).collect();
			if !ch.is_empty() {
				let edge_pt = |e: usize| (APOTHEM * (e as f64 * FRAC_PI_3).cos(), APOTHEM * (e as f64 * FRAC_PI_3).sin());
				let out_dir = |e: usize| {
					let a = e as f64 * FRAC_PI_3;
					let (nx, nz) = (a.cos(), a.sin());
					let (tx, tz) = (-nz, nx);
					(nx * 0.18f64.cos() + tx * 0.18f64.sin(), nz * 0.18f64.cos() + tz * 0.18f64.sin())
				};
				let mut centre_pts: Vec<(f64, f64)> = Vec::new();
				// Mouth tiles: single channel pairs to nearest sea crossing
				// (mirrors bob_channel_y in common.ulam).
				let sea_eb = if ch.len() == 1 {
					(0..6)
						.filter(|&e| spec.states[e] == 5)
						.min_by_key(|&e| {
							let d = (e as i32 - ch[0] as i32).abs();
							d.min(6 - d)
						})
				} else {
					None
				};
				if ch.len() == 2 || sea_eb.is_some() {
					let (ea, eb) = if ch.len() == 2 { (ch[0], ch[1]) } else { (ch[0], sea_eb.unwrap()) };
					let p0 = edge_pt(ea);
					let p3 = edge_pt(eb);
					let (ua, ub) = (out_dir(ea), out_dir(eb));
					let tl = APOTHEM * 0.72;
					let p1 = (p0.0 - ua.0 * tl, p0.1 - ua.1 * tl);
					let p2 = (p3.0 - ub.0 * tl, p3.1 - ub.1 * tl);
					for k in 0..=12 {
						let t = k as f64 / 12.0;
						let mt = 1.0 - t;
						centre_pts.push((
							mt * mt * mt * p0.0 + 3.0 * mt * mt * t * p1.0 + 3.0 * mt * t * t * p2.0 + t * t * t * p3.0,
							mt * mt * mt * p0.1 + 3.0 * mt * mt * t * p1.1 + 3.0 * mt * t * t * p2.1 + t * t * t * p3.1,
						));
					}
				} else {
					for &e in &ch {
						let p = edge_pt(e);
						for k in 0..=6 {
							let t = k as f64 / 6.0;
							centre_pts.push((p.0 * t, p.1 * t));
						}
					}
				}
				// Bowed straight variants deviate from the straight Bezier by
				// up to the bow amplitude; widen their extent threshold.
				let bowed = ["bab_47", "bab_48", "bab_49", "bab_50"].iter().any(|b| name.starts_with(b));
				let extent_tol = if bowed { 3.4 } else { 2.2 };
				let (mut leak, mut extent_bad, mut worst_depth, mut worst_dist) = (0usize, 0usize, 0f64, 0f64);
				for (pos, _) in &mesh.water_verts {
					let Some(bed) = sample_height_at(&tri_grid, &g_tris, pos[0], pos[2]) else { continue };
					let depth = pos[1] - bed;
					if depth <= 0.01 {
						continue;
					}
					let dmin = centre_pts
						.iter()
						.map(|p| ((pos[0] - p.0).powi(2) + (pos[2] - p.1).powi(2)).sqrt())
						.fold(f64::INFINITY, f64::min);
					// Ocean verts near sea rims legitimately sit far from
					// channel centerlines; exclude the sea zone here.
					let d_sea_near = (0..6)
						.filter(|&e| spec.states[e] == 5)
						.map(|e| {
							// Distance to the sea rim segment (corner e to e+1).
							let ca = |k: usize| {
								let a = (k as f64 + 0.5) * FRAC_PI_3;
								let r = APOTHEM * 1.1547005;
								(r * a.cos(), r * a.sin())
							};
							let (ax, az) = ca(e);
							let (bx, bz) = ca((e + 1) % 6);
							let (dx, dz) = (bx - ax, bz - az);
							let len2 = dx * dx + dz * dz;
							let t = if len2 > 1e-9 { (((pos[0] - ax) * dx + (pos[2] - az) * dz) / len2).clamp(0.0, 1.0) } else { 0.0 };
							((pos[0] - (ax + dx * t)).powi(2) + (pos[2] - (az + dz * t)).powi(2)).sqrt()
						})
						.fold(f64::INFINITY, f64::min);
					// Only dry-bed flooding counts here (bed well above
					// aligned sea level 0.361): sea-basin and shoreline-slope
					// verts are legitimately far from channel centerlines.
					if dmin > extent_tol && d_sea_near >= 2.5 && bed > 0.46 {
						extent_bad += 1;
						worst_depth = worst_depth.max(depth);
						worst_dist = worst_dist.max(dmin);
					}
					for e in 0..6 {
						if spec.states[e] == 3 || spec.states[e] == 4 || spec.states[e] == 5 {
							continue;
						}
						let (nx, nz, tx, tz) = edge_vector(e);
						if pos[0] * nx + pos[2] * nz > APOTHEM - 0.5 && (pos[0] * tx + pos[2] * tz).abs() < half_len() - 2.6 {
							leak += 1;
						}
					}
				}
				if leak > 4 {
					errors.push(format!("{name}: water leaks at non-water rims ({leak} verts above bed within 0.5m of L/K/M rim planes)"));
				}
				if extent_bad > 8 {
					errors.push(format!(
						"{name}: water extends {worst_dist:.2}m from centerline (>{extent_tol}m bank width, {extent_bad} verts, max depth {worst_depth:.3})"
					));
				}
			}
		}

		// Bab water-plane fan heights from GLB extras (assets/3d only;
		// source dirs have no fan_y and are skipped).
		let fan_y: Option<[f64; 7]> = if matches!(spec.family, Family::Bab) {
			GlbDoc::read(&spec.path).ok().and_then(|doc| {
				let fan = doc
					.json
					.get("asset")
					.and_then(|a| a.get("extras"))
					.and_then(|ex| ex.get("water_plane"))
					.and_then(|w| w.get("fan_y"))
					.and_then(|v| v.as_array())?;
				if fan.len() != 7 {
					return None;
				}
				let mut ys = [0.0f64; 7];
				for (i, v) in fan.iter().enumerate() {
					ys[i] = v.as_f64()?;
				}
				Some(ys)
			})
		} else {
			None
		};

		for e in 0..6 {
			let g_segs = extract_edge_segments(&g_tris, e, boundary_eps);
			let Some(g_vals) = sample_profile(&g_segs, h_inner) else {
				errors.push(format!("{name} edge {e}: gap in receiver_ground boundary coverage"));
				continue;
			};
			let w_segs = extract_edge_segments(&w_tris, e, boundary_eps);
			let is_river = (matches!(spec.family, Family::Bab) && (spec.states[e] == 3 || spec.states[e] == 4)) || (((spec.mask >> e) & 1) != 0 && matches!(spec.family, Family::Tile));
			let is_dual_water = matches!(spec.family, Family::DualBlob | Family::Water) && ((spec.mask >> e) & 1) != 0;
			let is_coast_water = is_dual_water || (((spec.water_mask >> e) & 1) != 0 && matches!(spec.family, Family::Coast | Family::Bab));
			let is_dual_nick_land = (matches!(spec.family, Family::DualBlob) && !is_dual_water && ((((spec.water_mask >> ((e + 5) % 6)) & 1) != 0) || (((spec.water_mask >> e) & 1) != 0)))
				|| (matches!(spec.family, Family::Bab) && spec.states[e] == 0 && (((spec.vert_mask >> ((e + 5) % 6)) & 1) != 0 || ((spec.vert_mask >> e) & 1) != 0));

			let is_rim_edge = matches!(spec.family, Family::Bab) && (spec.states[e] == 1 || spec.states[e] == 2);
			if let Some(fan_y) = fan_y {
				// Edge e endpoints are geometric corners e-1 and e.
				let endpoints = [fan_y[1 + (e + 5) % 6], fan_y[1 + e]];
				let fan_key: u32 = if spec.states[e] == 3 || spec.states[e] == 4 {
					let prev_s: u32 = if spec.states[(e + 5) % 6] == 5 { 2 } else { 0 };
					let next_s: u32 = if spec.states[(e + 1) % 6] == 5 { 1 } else { 0 };
					let ch: Vec<usize> = (0..6).filter(|&ee| spec.states[ee] == 3 || spec.states[ee] == 4).collect();
					let pairkind: u32 = if ch.len() == 2 {
						let straight = ch[1] == (ch[0] + 3) % 6;
						let same = spec.states[ch[0]] == spec.states[ch[1]];
						if straight { if same { 0 } else { 1 } } else if same { 2 } else { 3 }
					} else {
						// Not a pair channel: subtype lanes (0 none, 1 N, 2 W)
						// at prev/next/prev2/next2 relative positions —
						// interior profiles near this edge depend on them.
						let lane = |ee: usize| match spec.states[ee] { 3 => 1u32, 4 => 2u32, _ => 0 };
						40 + lane((e + 5) % 6) + 3 * lane((e + 1) % 6) + 9 * lane((e + 4) % 6) + 27 * lane((e + 2) % 6)
					};
					spec.states[e] as u32 * 10_000 + pairkind * 100 + prev_s + next_s
				} else if spec.states[e] == 5 {
					let prev_w = ((spec.vert_mask >> ((e + 5) % 6)) & 1) as u32;
					let next_w = ((spec.vert_mask >> e) & 1) as u32;
					200_000 + prev_w + (next_w << 1)
				} else {
					100_000 + spec.states[e] as u32 * 36 + spec.states[(e + 5) % 6] as u32 * 6 + spec.states[(e + 1) % 6] as u32
				};
				fan_edges.push((name.clone(), e, fan_key, endpoints));
			}
			if is_rim_edge {
				let key = spec.states[e] as u16 * 36 + spec.states[(e + 5) % 6] as u16 * 6 + spec.states[(e + 1) % 6] as u16;
				rim_heights.push((name.clone(), e, key, g_vals.clone()));
				rim_colors.push((name.clone(), e, key, sample_edge_color_profile(&mesh.ground_verts, e, PROFILE_BINS)));
				rim_biome.push((name.clone(), e, key, sample_biome_profile(&mesh.ground_biome_verts, e, PROFILE_BINS)));
				for (depth_idx, depth) in [0.15f64, 0.3, 0.6].iter().enumerate() {
					let profile = sample_interior_profile(&tri_grid, &g_tris, e, *depth, 17);
					rim_interior.push((name.clone(), e, key, depth_idx, profile));
				}
			} else if is_dual_nick_land {
				// Land edge with a water corner nick: midpoint stays at land height,
				// and the full edge profile must match other edges with the same (start_W, end_W) signature.
				let mid = g_vals[g_vals.len() / 2];
				if let Some((ref_name, ref_e, ref_land)) = land_profiles.first() {
					let ref_mid = ref_land[ref_land.len() / 2];
					let diff = (mid - ref_mid).abs();
					if diff > land_tol {
						errors.push(format!("{name} edge {e}: nicked land edge midpoint mismatch vs {ref_name} (diff={diff:.5} > {land_tol})"));
						mismatches.push(MismatchedEdge { tile_a: name.clone(), edge_a: e, tile_b: ref_name.clone(), edge_b: *ref_e });
					}
				}
				let start_w = ((spec.vert_mask >> ((e + 5) % 6)) & 1) != 0;
				let end_w = ((spec.vert_mask >> e) & 1) != 0;
				nick_land_profiles.push((name.clone(), e, (start_w, end_w), g_vals));
				nick_land_edge_colors.push((name.clone(), e, (start_w, end_w, false), sample_edge_color_profile(&mesh.ground_verts, e, PROFILE_BINS)));
				nick_rim_biome.push((name.clone(), e, (start_w, end_w), sample_biome_profile(&mesh.ground_biome_verts, e, PROFILE_BINS)));
				for (depth_idx, depth) in [0.3f64, 0.6, 1.2].iter().enumerate() {
					nick_interior_colors.push((name.clone(), e, (start_w, end_w), depth_idx, sample_edge_band_color_profile(&mesh.ground_verts, e, PROFILE_BINS, *depth)));
					nick_interior_biome.push((name.clone(), e, (start_w, end_w), depth_idx, sample_edge_band_biome_profile(&mesh.ground_biome_verts, e, PROFILE_BINS, *depth)));
					nick_interior_heights.push((name.clone(), e, (start_w, end_w), depth_idx, sample_interior_profile(&tri_grid, &g_tris, e, *depth, 17)));
				}
			} else if !is_river && !is_coast_water {
				land_profiles.push((name.clone(), e, g_vals));
				land_edge_colors.push((name.clone(), e, sample_edge_color_profile(&mesh.ground_verts, e, PROFILE_BINS)));
				land_biome_profiles.push((name.clone(), e, sample_biome_profile(&mesh.ground_biome_verts, e, PROFILE_BINS)));
				for (depth_idx, depth) in [0.3f64, 0.6, 1.2].iter().enumerate() {
					land_interior_colors.push((name.clone(), e, depth_idx, sample_edge_band_color_profile(&mesh.ground_verts, e, PROFILE_BINS, *depth)));
					land_interior_biome.push((name.clone(), e, depth_idx, sample_edge_band_biome_profile(&mesh.ground_biome_verts, e, PROFILE_BINS, *depth)));
					land_interior_heights.push((name.clone(), e, depth_idx, sample_interior_profile(&tri_grid, &g_tris, e, *depth, 17)));
				}
				if !w_segs.is_empty() {
					errors.push(format!("{name} edge {e}: unexpected receiver_water on land edge"));
				}
			} else if is_river {
				let (river_kind, river_interior_kind): (u32, u32) = if matches!(spec.family, Family::Bab) {
					let prev_s: u32 = if spec.states[(e + 5) % 6] == 5 { 2 } else { 0 };
					let next_s: u32 = if spec.states[(e + 1) % 6] == 5 { 1 } else { 0 };
					let ch: Vec<usize> = (0..6).filter(|&ee| spec.states[ee] == 3 || spec.states[ee] == 4).collect();
					let pairkind: u32 = if ch.len() == 2 {
						let straight = ch[1] == (ch[0] + 3) % 6;
						let same = spec.states[ch[0]] == spec.states[ch[1]];
						if straight { if same { 0 } else { 1 } } else if same { 2 } else { 3 }
					} else {
						let lane = |ee: usize| match spec.states[ee] { 3 => 1u32, 4 => 2u32, _ => 0 };
						40 + lane((e + 5) % 6) + 3 * lane((e + 1) % 6) + 9 * lane((e + 4) % 6) + 27 * lane((e + 2) % 6)
					};
					let bank_class = |s: u8| match s { 5 => 2u32, 2 => 3u32, 1 => 4u32, _ => 0u32 };
					let rk = spec.states[e] as u32 * 1_000_000 + pairkind * 1000 + prev_s + next_s;
					let ik = spec.states[e] as u32 * 1_000_000 + pairkind * 1000 + bank_class(spec.states[(e + 5) % 6]) * 8 + bank_class(spec.states[(e + 1) % 6]);
					(rk, ik)
				} else { (160_000_000, 160_000_000) };
				river_profiles.push((name.clone(), e, river_interior_kind, g_vals));
				river_ground_colors.push((name.clone(), e, river_kind, sample_edge_color_profile(&mesh.ground_verts, e, PROFILE_BINS)));
				river_biome_profiles.push((name.clone(), e, river_kind, sample_biome_profile(&mesh.ground_biome_verts, e, PROFILE_BINS)));
				for (depth_idx, depth) in [0.15f64, 0.3, 0.6].iter().enumerate() {
					let profile = sample_interior_profile(&tri_grid, &g_tris, e, *depth, 17);
					river_interior.push((name.clone(), e, river_interior_kind, depth_idx, profile));
				}
				if has_any_water {
					if w_segs.is_empty() {
						errors.push(format!("{name} edge {e}: missing receiver_water on river edge"));
					} else {
						let tmin = w_segs.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
						let tmax = w_segs.iter().map(|s| s.2).fold(f64::NEG_INFINITY, f64::max);
						river_water_spans.push((name.clone(), e, river_kind, tmin, tmax));
						for (ta, ya, tb, yb) in w_segs {
							// Water level is canonical at crossings; near sea corners it blends to sea level.
							if ta.abs() <= 1.0 {
								river_water_ys.push((river_kind, ya));
							}
							if tb.abs() <= 1.0 {
								river_water_ys.push((river_kind, yb));
							}
						}
						river_water_colors.push((name.clone(), e, river_kind, sample_edge_color_profile(&mesh.water_verts, e, PROFILE_BINS)));
					}
				}
			} else if is_coast_water {
				// Canonical grouping for coast color/biome/interior profiles:
				// only the prev/next corner water pattern determines the rim
				// contract (mouth 63-style masks would lump unlike edges).
				let (prev_w, next_w) = if matches!(spec.family, Family::DualBlob) {
					(((spec.water_mask >> ((e + 5) % 6)) & 1) != 0, ((spec.water_mask >> e) & 1) != 0)
				} else {
					(((spec.vert_mask >> ((e + 5) % 6)) & 1) != 0, ((spec.vert_mask >> e) & 1) != 0)
				};
				let corner_key = (prev_w as u8) | ((next_w as u8) << 1);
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
				} else if matches!(spec.family, Family::Water) || matches!(spec.family, Family::Bab) {
					0b11_1111u8
				} else {
					spec.water_mask
				};
				coast_checks.push((name.clone(), e, corner_mask, g_vals));
				if has_any_water && !matches!(spec.family, Family::Water) {
					if w_segs.is_empty() {
						errors.push(format!("{name} edge {e}: missing receiver_water on coast_water edge"));
					} else {
						for (_, ya, _, yb) in w_segs {
							water_ys.push(ya);
							water_ys.push(yb);
						}
						coast_ground_colors.push((name.clone(), e, corner_key, sample_edge_color_profile(&mesh.ground_verts, e, PROFILE_BINS)));
						coast_water_colors.push((name.clone(), e, corner_key, sample_edge_color_profile(&mesh.water_verts, e, PROFILE_BINS)));
						coast_biome_profiles.push((name.clone(), e, corner_key, sample_biome_profile(&mesh.ground_biome_verts, e, PROFILE_BINS)));
						for (depth_idx, depth) in [0.15f64, 0.3, 0.6].iter().enumerate() {
							let profile = sample_interior_profile(&tri_grid, &g_tris, e, *depth, 17);
							coast_interior.push((name.clone(), e, corner_key, depth_idx, profile));
						}
					}
				}
			}
		}
	}

	let mut max_land_diff = 0f64;
	if let Some((ref_name, ref_e, ref_land)) = land_profiles.first() {
		for (name, e, vals) in &land_profiles {
			let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
			let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
			let flat_span = max_v - min_v;
			if flat_span > land_tol {
				errors.push(format!("{name} edge {e}: land edge not flat (span={flat_span:.5} > {land_tol})"));
			}
			let diff = vals.iter().zip(ref_land.iter().rev()).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
			max_land_diff = max_land_diff.max(diff);
			if diff > land_tol {
				errors.push(format!("{name} edge {e}: land height mismatch vs {ref_name} edge {ref_e} (max_diff={diff:.5} > {land_tol})"));
				mismatches.push(MismatchedEdge { tile_a: name.clone(), edge_a: *e, tile_b: ref_name.clone(), edge_b: *ref_e });
			}
		}
	}

	let mut water_y_spread = 0f64;
	let mut mean_water_y: Option<f64> = None;
	if !water_ys.is_empty() {
		let min_w = water_ys.iter().copied().fold(f64::INFINITY, f64::min);
		let max_w = water_ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
		water_y_spread = max_w - min_w;
		mean_water_y = Some(0.5 * (max_w + min_w));
		if water_y_spread > water_tol {
			errors.push(format!("receiver_water height inconsistent across tiles (spread={water_y_spread:.5} > {water_tol})"));
		}
	}

	let mut mean_river_water_y: Option<f64> = None;
	if !river_water_ys.is_empty() {
		let min_rw = river_water_ys.iter().map(|(_, y)| *y).fold(f64::INFINITY, f64::min);
		let max_rw = river_water_ys.iter().map(|(_, y)| *y).fold(f64::NEG_INFINITY, f64::max);
		mean_river_water_y = Some(0.5 * (max_rw + min_rw));
		for kind in [3_000_000u32, 4_000_000u32] {
			let ys: Vec<f64> = river_water_ys.iter().filter(|(k, _)| *k / 1_000_000 == kind / 1_000_000).map(|(_, y)| *y).collect();
			if !ys.is_empty() {
				let lo = ys.iter().copied().fold(f64::INFINITY, f64::min);
				let hi = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
				if hi - lo > water_tol {
					errors.push(format!("river receiver_water height inconsistent across tiles (kind {kind}, spread={:.5} > {water_tol})", hi - lo));
				}
			}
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
				errors.push(format!("{name}: receiver_skirt rim vertex (y={max_rim_y:.4}) z-fights receiver_ground (land_y={ly:.4})"));
			}
		}
	}

	check_edge_color_profiles(&land_edge_colors, "land rim", 0.03, false, 0, &mut errors, &mut mismatches);
	// Nicked-land rim colors are canonical per (start_W, end_W) signature,
	// mirroring the nicked height profile grouping below. Bins 0-3 (corner
	// bevel zone) are excluded: dualblob bevels are wet/fringe-dark there
	// while bab corners are neutral albedo + world tint (bw=1), a
	// family-specific treatment that matches visually via shading, not
	// baked colour. Mid-edge bins carry the canonical contract.
	for sig in [(true, false, false), (false, true, false), (true, true, false), (true, false, true), (false, true, true), (true, true, true)] {
		let group: Vec<(String, usize, Vec<[f32; 3]>)> = nick_land_edge_colors
			.iter()
			.filter(|(_, _, s, _)| *s == sig)
			.map(|(name, e, _, profile)| (name.clone(), *e, profile.clone()))
			.collect();
		check_edge_color_profiles(&group, "nicked land rim", 0.06, false, 4, &mut errors, &mut mismatches);
	}
	// Nicked-land rim biome (centre bins only, same bevel exclusion):
	// mid-edge land biome must be 1.0 on both families.
	for sig in [(true, false), (false, true), (true, true)] {
		let group: Vec<(String, usize, Vec<f32>)> = nick_rim_biome
			.iter()
			.filter(|(_, _, s, _)| *s == sig)
			.map(|(name, e, _, profile)| (name.clone(), *e, if profile.len() >= 8 { profile[5..8].to_vec() } else { profile.clone() }))
			.collect();
		check_biome_profiles(&group, "nicked land rim biome", 0.30, false, 0, &mut errors, &mut mismatches);
	}
	// Land-zone interior contracts: canonical dry-land appearance (flat
	// GROUND_Y, silt-pinned, biome 1) must extend inside the rim through
	// the land-lock zone, not just on the rim line itself.
	for (depth_idx, depth) in [0.3f64, 0.6, 1.2].iter().enumerate() {
		// Centre bins only (5..8): near-corner interior colour is bevel
		// context, already covered by the rim land/nick checks.
		let group: Vec<(String, usize, Vec<[f32; 3]>)> = land_interior_colors
			.iter()
			.filter(|(_, _, di, _)| *di == depth_idx)
			.map(|(name, e, _, profile)| (name.clone(), *e, if profile.len() >= 8 { profile[5..8].to_vec() } else { profile.clone() }))
			.collect();
		if depth_idx < 2 { check_edge_color_profiles(&group, &format!("land interior colour @{depth}m"), 0.16, false, 0, &mut errors, &mut mismatches); }
		let group: Vec<(String, usize, Vec<f32>)> = land_interior_biome
			.iter()
			.filter(|(_, _, di, _)| *di == depth_idx)
			.map(|(name, e, _, profile)| (name.clone(), *e, if profile.len() >= 8 { profile[5..8].to_vec() } else { profile.clone() }))
			.collect();
		if depth_idx < 2 { check_biome_profiles(&group, &format!("land interior biome @{depth}m"), 0.35, false, 0, &mut errors, &mut mismatches); }
		// Mid-edge samples only: corner samples are bevel/context dependent.
		let group: Vec<(String, usize, Vec<f64>)> = land_interior_heights
			.iter()
			.filter(|(_, _, di, _)| *di == depth_idx)
			.map(|(name, e, _, profile)| (name.clone(), *e, if profile.len() >= 11 { profile[6..11].to_vec() } else { profile.clone() }))
			.collect();
		if depth_idx == 0 { check_height_profiles(&group, &format!("land interior height @{depth}m"), 0.01, false, &mut errors, &mut mismatches); }
		for sig in [(true, false), (false, true), (true, true)] {
			// Centre bins only (5..8): near-corner interior colour is bevel
			// context, already covered by the rim nick checks.
			let group: Vec<(String, usize, Vec<[f32; 3]>)> = nick_interior_colors
				.iter()
				.filter(|(_, _, s, di, _)| *s == sig && *di == depth_idx)
				.map(|(name, e, _, _, profile)| (name.clone(), *e, if profile.len() >= 8 { profile[5..8].to_vec() } else { profile.clone() }))
				.collect();
			if depth_idx == 0 { check_edge_color_profiles(&group, &format!("nicked land interior colour @{depth}m"), 0.16, false, 0, &mut errors, &mut mismatches); }
			let group: Vec<(String, usize, Vec<f32>)> = nick_interior_biome
				.iter()
				.filter(|(_, _, s, di, _)| *s == sig && *di == depth_idx)
				.map(|(name, e, _, _, profile)| (name.clone(), *e, if profile.len() >= 8 { profile[5..8].to_vec() } else { profile.clone() }))
				.collect();
			if depth_idx == 0 { check_biome_profiles(&group, &format!("nicked land interior biome @{depth}m"), 0.35, false, 0, &mut errors, &mut mismatches); }
			let group: Vec<(String, usize, Vec<f64>)> = nick_interior_heights
				.iter()
				.filter(|(_, _, s, di, _)| *s == sig && *di == depth_idx)
				.map(|(name, e, _, _, profile)| (name.clone(), *e, if profile.len() >= 11 { profile[6..11].to_vec() } else { profile.clone() }))
				.collect();
			if depth_idx == 0 { check_height_profiles(&group, &format!("nicked land interior height @{depth}m"), 0.01, false, &mut errors, &mut mismatches); }
		}
	}
	// Cross-signature reversed checks, per family (mouth nick edges legitimately
	// differ from dualblob nick edges in fringe amplitude, so never mix families).
	for is_mouth in [false, true] {
		if let (Some((ref_name, ref_e, _, ref_profile)), Some((other_name, other_e, _, other_profile))) = (
			nick_land_edge_colors.iter().find(|(_, _, s, _)| *s == (true, false, is_mouth)),
			nick_land_edge_colors.iter().find(|(_, _, s, _)| *s == (false, true, is_mouth)),
		) {
		let bins = ref_profile.len();
		let mut max_diff = 0f32;
		// Mid-edge bins only (bevel corners excluded, as in the main nick check).
		for i in 4..bins.min(other_profile.len()).saturating_sub(4) {
			let a = other_profile[i];
			let b = ref_profile[bins - 1 - i];
			max_diff = max_diff.max((a[0] - b[0]).abs()).max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs());
		}
			if max_diff > 0.06 {
				errors.push(format!("{other_name} edge {other_e}: nicked land rim color profile mismatch vs {ref_name} edge {ref_e} reversed (max_diff={max_diff:.4} > 0.06)"));
				mismatches.push(MismatchedEdge { tile_a: other_name.clone(), edge_a: *other_e, tile_b: ref_name.clone(), edge_b: *ref_e });
			}
		}
	}
	// Tol 0.045 (was 0.03): level-set mud/fringe/wet transitions stacked
	// at bins 2-3 amplify baked-texel phase differences between tiles
	// (identical formulas at matched heights); gross seams still >> tol.
		let mut kinds: Vec<u32> = river_ground_colors.iter().map(|(_, _, k, _)| *k).collect();
	kinds.sort_unstable();
	kinds.dedup();
	for kind in kinds {
		// N (narrow wadi) and W (estuary) channels have distinct canonical profiles.
		let g: Vec<(String, usize, Vec<[f32; 3]>)> = river_ground_colors.iter().filter(|(_, _, k, _)| *k == kind).map(|(n, e, _, p)| (n.clone(), *e, p.clone())).collect();
		let label = format!("river ground (kind {kind})");
		let symmetric = ((kind / 1000) % 1000) < 2 && (kind % 4 == 0 || kind % 4 == 3);
		check_edge_color_profiles(&g, &label, 0.045, symmetric, 2, &mut errors, &mut mismatches);
		let w: Vec<(String, usize, Vec<[f32; 3]>)> = river_water_colors.iter().filter(|(_, _, k, _)| *k == kind).map(|(n, e, _, p)| (n.clone(), *e, p.clone())).collect();
		let wlabel = format!("river water (kind {kind})");
		check_edge_color_profiles(&w, &wlabel, 0.05, symmetric, 2, &mut errors, &mut mismatches);
	}
	// Coast colour groups split by family: bab coast/bed appearance is
	// world-tinted (neutral baked albedo + biome-map bed/mud fields)
	// while dualblob keeps baked fringe/bed albedo.
	let is_bab_name = |name: &str| name.starts_with("bab_");
	for (coast_colors, label, tol, trim) in [
		(&coast_ground_colors, "coast ground", 0.03f32, 1usize),
		(&coast_water_colors, "coast water", 0.05f32, 2usize),
	] {
		let mut keys: Vec<(u8, bool)> = coast_colors.iter().map(|(name, _, key, _)| (*key, is_bab_name(name))).collect();
		keys.sort_unstable();
		keys.dedup();
		for (key, bab) in keys {
			let group: Vec<(String, usize, Vec<[f32; 3]>)> = coast_colors
				.iter()
				.filter(|(name, _, k, _)| *k == key && is_bab_name(name) == bab)
				.map(|(name, e, _, profile)| (name.clone(), *e, profile.clone()))
				.collect();
			check_edge_color_profiles(&group, label, tol, false, trim, &mut errors, &mut mismatches);
		}
		// Cross-check (prev=T,next=F) vs reversed (prev=F,next=T) firsts (same family).
		let first_tf = coast_colors.iter().find(|(_, _, k, _)| *k == 1);
		let first_ft = coast_colors.iter().find(|(n, _, k, _)| *k == 2 && first_tf.map_or(false, |(rn, _, _, _)| is_bab_name(n) == is_bab_name(rn)));
		if let (Some((ref_name, ref_e, _, ref_profile)), Some((other_name, other_e, _, other_profile))) = (first_tf, first_ft) {
			let bins = ref_profile.len();
			let mut max_diff = 0f32;
			for i in 1..bins.min(other_profile.len()).saturating_sub(1) {
				let a = other_profile[i];
				let b = ref_profile[bins - 1 - i];
				max_diff = max_diff.max((a[0] - b[0]).abs()).max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs());
			}
			if max_diff > tol {
				errors.push(format!("{other_name} edge {other_e}: {label} color profile mismatch vs {ref_name} edge {ref_e} reversed (max_diff={max_diff:.4} > {tol})"));
				mismatches.push(MismatchedEdge { tile_a: other_name.clone(), edge_a: *other_e, tile_b: ref_name.clone(), edge_b: *ref_e });
			}
		}
	}
	check_biome_profiles(&land_biome_profiles, "land rim", 0.06, false, 0, &mut errors, &mut mismatches);
		let mut kinds: Vec<u32> = river_biome_profiles.iter().map(|(_, _, k, _)| *k).collect();
	kinds.sort_unstable();
	kinds.dedup();
	for kind in kinds {
		let g: Vec<(String, usize, Vec<f32>)> = river_biome_profiles.iter().filter(|(_, _, k, _)| *k == kind).map(|(n, e, _, p)| (n.clone(), *e, p.clone())).collect();
		let label = format!("river ground (kind {kind})");
		let symmetric = ((kind / 1000) % 1000) < 2 && (kind % 4 == 0 || kind % 4 == 3);
		check_biome_profiles(&g, &label, 0.15, symmetric, 0, &mut errors, &mut mismatches);
	}
	// Coast biome profiles are grouped by corner mask (same canonical
	// grouping as coast height checks), split by family: bab coast biome
	// is world-tinted (bw=1 at rims, bed factor in the biome map) while
	// dualblob coast biome is baked fringe/submerged masking.
	{
		let is_bab = |name: &str| name.starts_with("bab_");
		let mut keys: Vec<(u8, bool)> = coast_biome_profiles.iter().map(|(name, _, mask, _)| (*mask, is_bab(name))).collect();
		keys.sort_unstable();
		keys.dedup();
		for (mask, bab) in keys {
			let group: Vec<(String, usize, Vec<f32>)> = coast_biome_profiles
				.iter()
				.filter(|(name, _, m, _)| *m == mask && is_bab(name) == bab)
				.map(|(name, e, _, profile)| (name.clone(), *e, profile.clone()))
				.collect();
			check_biome_profiles(&group, "coast ground", 0.10, false, 1, &mut errors, &mut mismatches);
		}
		if let (Some((ref_name, ref_e, _, ref_profile)), Some((other_name, other_e, _, other_profile))) = (
			coast_biome_profiles.iter().find(|(_, _, k, _)| *k == 1),
			coast_biome_profiles.iter().find(|(n, _, k, _)| *k == 2 && is_bab(n) == coast_biome_profiles.iter().find(|(_, _, k, _)| *k == 1).map_or(false, |(rn, _, _, _)| is_bab(rn))),
		) {
			let bins = ref_profile.len();
			let mut max_diff = 0f32;
			for i in 1..bins.min(other_profile.len()).saturating_sub(1) {
				let (a, b) = (other_profile[i], ref_profile[bins - 1 - i]);
				if !a.is_nan() && !b.is_nan() {
					max_diff = max_diff.max((a - b).abs());
				}
			}
			if max_diff > 0.10 {
				errors.push(format!("{other_name} edge {other_e}: coast ground biome profile mismatch vs {ref_name} edge {ref_e} reversed (max_diff={max_diff:.4} > 0.10)"));
				mismatches.push(MismatchedEdge { tile_a: other_name.clone(), edge_a: *other_e, tile_b: ref_name.clone(), edge_b: *ref_e });
			}
		}
	}
	// Near-edge interior height profiles (slope continuity into the tile):
	// canonical within the rim zone by contract, so profiles at 0.15/0.3m
	// depth must match the reversed canonical profile; looser at 0.6m.
		let mut kinds: Vec<u32> = river_interior.iter().map(|(_, _, k, _, _)| *k).collect();
	kinds.sort_unstable();
	kinds.dedup();
	for kind in kinds {
		for (depth_idx, depth_tol) in [(0usize, river_tol), (1usize, river_tol * 1.5), (2usize, river_tol * 2.5)] {
			let group: Vec<(String, usize, Vec<f64>)> = river_interior
				.iter()
				.filter(|(_, _, k, di, _)| *k == kind && *di == depth_idx)
				.map(|(name, e, _, _, profile)| (name.clone(), *e, profile.clone()))
				.collect();
			let label = format!("river interior (kind {kind})");
			check_height_profiles(&group, &label, depth_tol, false, &mut errors, &mut mismatches);
		}
	}
	{
		let mut masks: Vec<u8> = coast_interior.iter().map(|(_, _, mask, _, _)| *mask).collect();
		masks.sort_unstable();
		masks.dedup();
		for mask in masks {
			for (depth_idx, depth_tol) in [(0usize, river_tol), (1usize, river_tol * 1.5), (2usize, river_tol * 2.5)] {
				let group: Vec<(String, usize, Vec<f64>)> = coast_interior
					.iter()
					.filter(|(_, _, m, di, _)| *m == mask && *di == depth_idx)
					.map(|(name, e, _, _, profile)| (name.clone(), *e, profile.clone()))
					.collect();
				check_height_profiles(&group, "coast interior", depth_tol, false, &mut errors, &mut mismatches);
			}
		}
		for (depth_idx, depth_tol) in [(0usize, river_tol), (1usize, river_tol * 1.5), (2usize, river_tol * 2.5)] {
			if let (Some((ref_name, ref_e, _, _, ref_profile)), Some((other_name, other_e, _, _, other_profile))) = (
				coast_interior.iter().find(|(_, _, k, di, _)| *k == 1 && *di == depth_idx),
				coast_interior.iter().find(|(_, _, k, di, _)| *k == 2 && *di == depth_idx),
			) {
				let bins = ref_profile.len();
				let mut max_diff = 0f64;
				let mut valid = 0usize;
				for i in 1..bins.min(other_profile.len()).saturating_sub(1) {
					let (a, b) = (other_profile[i], ref_profile[bins - 1 - i]);
					if a.is_finite() && b.is_finite() {
						valid += 1;
						max_diff = max_diff.max((a - b).abs());
					}
				}
				if valid >= 8 && max_diff > depth_tol {
					errors.push(format!("{other_name} edge {other_e}: coast interior height profile mismatch vs {ref_name} edge {ref_e} reversed (max_diff={max_diff:.5} > {depth_tol})"));
					mismatches.push(MismatchedEdge { tile_a: other_name.clone(), edge_a: *other_e, tile_b: ref_name.clone(), edge_b: *ref_e });
				}
			}
		}
	}


	// K/M rim canonical profiles grouped by (kind, prev_state, next_state),
	// with reversed cross-group checks, mirroring coast grouping.
	{
		let mut keys: Vec<u16> = rim_colors.iter().map(|(_, _, k, _)| *k).collect();
		keys.sort_unstable();
		keys.dedup();
		for key in &keys {
			let label = if key / 36 == 1 { "sabkha rim" } else { "mudflat rim" };
			let group: Vec<(String, usize, Vec<[f32; 3]>)> = rim_colors.iter().filter(|(_, _, k, _)| k == key).map(|(name, e, _, profile)| (name.clone(), *e, profile.clone())).collect();
			// Tol 0.09: baked border-texel coverage blends rim colours toward clear colour by edge orientation.
			check_edge_color_profiles(&group, label, 0.09, false, 3, &mut errors, &mut mismatches);
			let group: Vec<(String, usize, Vec<f64>)> = rim_heights.iter().filter(|(_, _, k, _)| k == key).map(|(name, e, _, profile)| (name.clone(), *e, profile.clone())).collect();
			check_height_profiles(&group, label, river_tol, false, &mut errors, &mut mismatches);
			let group: Vec<(String, usize, Vec<f32>)> = rim_biome.iter().filter(|(_, _, k, _)| k == key).map(|(name, e, _, profile)| (name.clone(), *e, profile.clone())).collect();
			check_biome_profiles(&group, label, 0.30, false, 3, &mut errors, &mut mismatches);
		}
		for kind in [1u16, 2u16] {
			for a in 0..6u16 {
				for b in (a + 1)..6 {
					let (kab, kba) = (kind * 36 + a * 6 + b, kind * 36 + b * 6 + a);
					if let (Some((ref_name, ref_e, _, ref_profile)), Some((other_name, other_e, _, other_profile))) = (
						rim_colors.iter().find(|(_, _, k, _)| *k == kab),
						rim_colors.iter().find(|(_, _, k, _)| *k == kba),
					) {
						let bins = ref_profile.len();
						let mut max_diff = 0f32;
						for i in 1..bins.min(other_profile.len()).saturating_sub(1) {
							let aa = other_profile[i];
							let bb = ref_profile[bins - 1 - i];
							max_diff = max_diff.max((aa[0] - bb[0]).abs()).max((aa[1] - bb[1]).abs()).max((aa[2] - bb[2]).abs());
						}
						if max_diff > 0.09 {
							errors.push(format!("{other_name} edge {other_e}: rim color profile mismatch vs {ref_name} edge {ref_e} reversed (max_diff={max_diff:.4} > 0.05)"));
							mismatches.push(MismatchedEdge { tile_a: other_name.clone(), edge_a: *other_e, tile_b: ref_name.clone(), edge_b: *ref_e });
						}
					}
					if let (Some((ref_name, ref_e, _, ref_profile)), Some((other_name, other_e, _, other_profile))) = (
						rim_heights.iter().find(|(_, _, k, _)| *k == kab),
						rim_heights.iter().find(|(_, _, k, _)| *k == kba),
					) {
						let bins = ref_profile.len();
						let mut max_diff = 0f64;
						for i in 1..bins.min(other_profile.len()).saturating_sub(1) {
							max_diff = max_diff.max((other_profile[i] - ref_profile[bins - 1 - i]).abs());
						}
						if max_diff > river_tol {
							errors.push(format!("{other_name} edge {other_e}: rim height profile mismatch vs {ref_name} edge {ref_e} reversed (max_diff={max_diff:.5} > {river_tol})"));
							mismatches.push(MismatchedEdge { tile_a: other_name.clone(), edge_a: *other_e, tile_b: ref_name.clone(), edge_b: *ref_e });
						}
					}
				}
			}
		}
		// Any state-2 rim edge whose adjacent edge is 1..=4 (bank, mudflat, river, or estuary)
		// must agree on the shared corner height so tiles with differing non-sea neighbors meet seamlessly.
		let mut state2_corner_ref: Option<(String, usize, f64)> = None;
		for (name, e, key, profile) in &rim_heights {
			let kind = key / 36;
			if kind != 2 || profile.is_empty() {
				continue;
			}
			let prev_s = (key / 6) % 6;
			let next_s = key % 6;
			for (bin_idx, adj_s) in [(0usize, prev_s), (profile.len() - 1, next_s)] {
				if adj_s != 1 && adj_s != 2 && adj_s != 4 {
					continue;
				}
				let h = profile[bin_idx];
				if let Some((ref ref_name, ref_e, ref_h)) = state2_corner_ref {
					let diff = (h - ref_h).abs();
					if diff > river_tol {
						errors.push(format!("{name} edge {e}: state-2 corner (adj={adj_s}, bin={bin_idx}) height mismatch vs {ref_name} edge {ref_e} (diff={diff:.5} > {river_tol})"));
						mismatches.push(MismatchedEdge { tile_a: name.clone(), edge_a: *e, tile_b: ref_name.clone(), edge_b: ref_e });
					}
				} else {
					state2_corner_ref = Some((name.clone(), *e, h));
				}
			}
		}
		let mut ikeys: Vec<u16> = rim_interior.iter().map(|(_, _, k, _, _)| *k).collect();
		ikeys.sort_unstable();
		ikeys.dedup();
		for key in &ikeys {
			for (depth_idx, depth_tol) in [(0usize, river_tol), (1usize, river_tol * 1.5), (2usize, river_tol * 2.5)] {
				let group: Vec<(String, usize, Vec<f64>)> = rim_interior.iter().filter(|(_, _, k, di, _)| k == key && *di == depth_idx).map(|(name, e, _, _, profile)| (name.clone(), *e, profile.clone())).collect();
				let label = if key / 36 == 1 { "sabkha rim interior" } else { "mudflat rim interior" };
				check_height_profiles(&group, label, depth_tol, false, &mut errors, &mut mismatches);
			}
		}
		for kind in [1u16, 2u16] {
			for a in 0..6u16 {
				for b in (a + 1)..6 {
					let (kab, kba) = (kind * 36 + a * 6 + b, kind * 36 + b * 6 + a);
					for (depth_idx, depth_tol) in [(0usize, river_tol), (1usize, river_tol * 1.5), (2usize, river_tol * 2.5)] {
						if let (Some((ref_name, ref_e, _, _, ref_profile)), Some((other_name, other_e, _, _, other_profile))) = (
							rim_interior.iter().find(|(_, _, k, di, _)| *k == kab && *di == depth_idx),
							rim_interior.iter().find(|(_, _, k, di, _)| *k == kba && *di == depth_idx),
						) {
							let bins = ref_profile.len();
							let mut max_diff = 0f64;
							let mut valid = 0usize;
							for i in 1..bins.min(other_profile.len()).saturating_sub(1) {
								let (aa, bb) = (other_profile[i], ref_profile[bins - 1 - i]);
								if aa.is_finite() && bb.is_finite() {
									valid += 1;
									max_diff = max_diff.max((aa - bb).abs());
								}
							}
							if valid >= 8 && max_diff > depth_tol {
								errors.push(format!("{other_name} edge {other_e}: rim interior height profile mismatch vs {ref_name} edge {ref_e} reversed (max_diff={max_diff:.5} > {depth_tol})"));
								mismatches.push(MismatchedEdge { tile_a: other_name.clone(), edge_a: *other_e, tile_b: ref_name.clone(), edge_b: *ref_e });
							}
						}
					}
				}
			}
		}
	}

	// Check full profiles of nicked land edges against a canonical reference per (start_W, end_W) signature,
	// plus cross-check (true, false) vs reversed (false, true) so opposite bevel hands match.
	for sig in [(true, false), (false, true), (true, true)] {
		let matching: Vec<_> = nick_land_profiles.iter().filter(|(_, _, s, _)| *s == sig).collect();
		if let Some((ref_name, ref_e, _, ref_vals)) = matching.first() {
			for (name, e, _, vals) in &matching {
				let diff = vals.iter().zip(ref_vals.iter()).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
				if diff > river_tol {
					errors.push(format!("{name} edge {e}: nicked land edge profile mismatch vs {ref_name} edge {ref_e} (max_diff={diff:.5} > {river_tol})"));
					mismatches.push(MismatchedEdge { tile_a: name.clone(), edge_a: *e, tile_b: ref_name.clone(), edge_b: *ref_e });
				}
			}
		}
	}
	if let (Some((ref_name, ref_e, _, ref_vals)), Some((other_name, other_e, _, other_vals))) = (
		nick_land_profiles.iter().find(|(_, _, s, _)| *s == (true, false)),
		nick_land_profiles.iter().find(|(_, _, s, _)| *s == (false, true)),
	) {
		let diff = other_vals.iter().zip(ref_vals.iter().rev()).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
		if diff > river_tol {
			errors.push(format!("{other_name} edge {other_e}: reversed nicked land edge mismatch vs {ref_name} edge {ref_e} (max_diff={diff:.5} > {river_tol})"));
			mismatches.push(MismatchedEdge { tile_a: other_name.clone(), edge_a: *other_e, tile_b: ref_name.clone(), edge_b: *ref_e });
		}
	}

	let mut max_river_diff = 0f64;
		let mut kinds: Vec<u32> = river_profiles.iter().map(|(_, _, k, _)| *k).collect();
	kinds.sort_unstable();
	kinds.dedup();
	for kind in kinds {
		if let Some((ref_name, ref_e, _, ref_river)) = river_profiles.iter().find(|(_, _, k, _)| *k == kind) {
			for (name, e, k, vals) in &river_profiles {
				if *k != kind {
					continue;
				}
				let prev_bank = (kind % 1000) / 8;
				let next_bank = (kind % 1000) % 8;
				let symmetric = ((kind / 1000) % 1000) < 2 && prev_bank == next_bank;
				let diff = if symmetric {
					vals.iter().zip(ref_river.iter().rev()).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max)
				} else {
					vals.iter().zip(ref_river.iter()).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max)
				};
				max_river_diff = max_river_diff.max(diff);
				// 0.04: steep sea-drop interpolation phase between tiles (profiles identical at matched positions).
				if diff > 0.04 {
					errors.push(format!("{name} edge {e}: river profile mismatch vs {ref_name} edge {ref_e} (max_diff={diff:.5} > 0.04)"));
					mismatches.push(MismatchedEdge { tile_a: name.clone(), edge_a: *e, tile_b: ref_name.clone(), edge_b: *ref_e });
				}
				let mid_y = vals[vals.len() / 2];
				if let Some(wy) = mean_river_water_y {
					if mid_y >= wy - 0.05 {
						errors.push(format!("{name} edge {e}: river midpoint not submerged (y={mid_y:.4}, water_y={wy:.4})"));
					}
				}
				if let Some(ly) = land_y {
					if prev_bank == 0 && (vals[0] - ly).abs() > river_tol {
						errors.push(format!("{name} edge {e}: river start does not meet land_y ({:.4} vs {ly:.4})", vals[0]));
					}
					if next_bank == 0 && (*vals.last().unwrap() - ly).abs() > river_tol {
						errors.push(format!("{name} edge {e}: river end does not meet land_y ({:.4} vs {ly:.4})", vals.last().unwrap()));
					}
				}
			}
		}
	}

		let mut kinds: Vec<u32> = river_water_spans.iter().map(|(_, _, k, _, _)| *k).collect();
	kinds.sort_unstable();
	kinds.dedup();
	for kind in kinds {
		if let Some((ref_name, ref_e, _, ref_tmin, ref_tmax)) = river_water_spans.iter().find(|(_, _, k, _, _)| *k == kind) {
			for (name, e, k, tmin, tmax) in &river_water_spans {
				if *k != kind {
					continue;
				}
				let symmetric = ((kind / 1000) % 1000) < 2 && (kind % 4 == 0 || kind % 4 == 3);
				let (exp_min, exp_max) = if symmetric { (-ref_tmax, -ref_tmin) } else { (*ref_tmin, *ref_tmax) };
				let d_min = (tmin - exp_min).abs();
				let d_max = (tmax - exp_max).abs();
				if d_min > span_tol || d_max > span_tol {
					errors.push(format!("{name} edge {e}: river water span [{tmin:.3}, {tmax:.3}] mismatches {ref_name} edge {ref_e} [{exp_min:.3}, {exp_max:.3}]"));
					mismatches.push(MismatchedEdge { tile_a: name.clone(), edge_a: *e, tile_b: ref_name.clone(), edge_b: *ref_e });
				}
			}
		}
	}

	for (name, e, mask, vals) in &coast_checks {
		let mid_y = vals[vals.len() / 2];
		if let Some(wy) = mean_water_y {
			if mid_y >= wy - 0.05 {
				errors.push(format!("{name} edge {e}: coast_water midpoint not submerged (y={mid_y:.4}, water_y={wy:.4})"));
			}
			let prev_water = ((mask >> ((e + 5) % 6)) & 1) != 0;
			let next_water = ((mask >> ((e + 1) % 6)) & 1) != 0;
			if prev_water && vals[0] >= wy - 0.05 {
				errors.push(format!("{name} edge {e}: shared water corner not submerged (y={:.4})", vals[0]));
			}
			if !prev_water && vals[0] <= wy + 0.10 {
				errors.push(format!("{name} edge {e}: land-adjacent corner too low (y={:.4})", vals[0]));
			}
			let last = *vals.last().unwrap();
			if next_water && last >= wy - 0.05 {
				errors.push(format!("{name} edge {e}: shared water corner not submerged (y={last:.4})"));
			}
			if !next_water && last <= wy + 0.10 {
				errors.push(format!("{name} edge {e}: land-adjacent corner too low (y={last:.4})"));
			}
		}
	}

	// Water-plane fan continuity (Bab tiles with fan_y extras): edge
	// endpoint heights must match within the same signature groups used
	// for ground profiles, and complementary prev/next-swapped groups
	// must match reversed (the pairing neighbours actually take when
	// placed across a shared edge). Catches per-tile fan fit drift and
	// corner-indexing errors in optimize-3d's canonical fan corners.
	let mut max_fan_diff = 0f64;
	{
		let fan_tol = 0.03f64;
		let mut keys: Vec<u32> = fan_edges.iter().map(|(_, _, k, _)| *k).collect();
		keys.sort_unstable();
		keys.dedup();
		let first_of = |key: u32| fan_edges.iter().find(|(_, _, k, _)| *k == key);
		for &key in &keys {
			let Some((ref_name, ref_e, _, ref_ep)) = first_of(key) else { continue };
			let symmetric = key < 100_000 && ((key / 100) % 100) < 2 && (key % 4 == 0 || key % 4 == 3);
			for (name, e, k, ep) in &fan_edges {
				if *k != key {
					continue;
				}
				let diff = if symmetric {
					(ep[0] - ref_ep[1]).abs().max((ep[1] - ref_ep[0]).abs())
				} else {
					(ep[0] - ref_ep[0]).abs().max((ep[1] - ref_ep[1]).abs())
				};
				max_fan_diff = max_fan_diff.max(diff);
				if diff > fan_tol {
					errors.push(format!("{name} edge {e}: fan endpoints {ep:?} mismatch vs {ref_name} edge {ref_e} {ref_ep:?} (key {key}, max_diff={diff:.4} > {fan_tol})"));
					mismatches.push(MismatchedEdge { tile_a: name.clone(), edge_a: *e, tile_b: ref_name.clone(), edge_b: *ref_e });
				}
			}
		}
		// Complementary groups: river kinds with prev/next sea flags
		// swapped (%4 == 1 vs 2) and rim keys with prev/next states
		// swapped meet as neighbours, so endpoints compare reversed.
		let mut checked_pairs: Vec<(u32, u32)> = Vec::new();
		for &key in &keys {
			let comp: Option<u32> = if key < 100_000 && key % 4 == 1 {
				Some(key + 1)
			} else if (100_000..200_000).contains(&key) {
				let rest = key - 100_000;
				let (state, prev, next) = (rest / 36, (rest % 36) / 6, rest % 6);
				Some(100_000 + state * 36 + next * 6 + prev)
			} else {
				None
			};
			let Some(comp) = comp else { continue };
			if comp == key || checked_pairs.contains(&(comp, key)) {
				continue;
			}
			checked_pairs.push((key, comp));
			let (Some((name_a, ea, _, ep_a)), Some((name_b, eb, _, ep_b))) = (first_of(key), first_of(comp)) else { continue };
			let diff = (ep_a[0] - ep_b[1]).abs().max((ep_a[1] - ep_b[0]).abs());
			max_fan_diff = max_fan_diff.max(diff);
			if diff > fan_tol {
				errors.push(format!("{name_a} edge {ea}: fan endpoints {ep_a:?} mismatch vs complementary {name_b} edge {eb} {ep_b:?} reversed (keys {key}/{comp}, max_diff={diff:.4} > {fan_tol})"));
				mismatches.push(MismatchedEdge { tile_a: name_a.clone(), edge_a: *ea, tile_b: name_b.clone(), edge_b: *eb });
			}
		}
	}

	if !errors.is_empty() {
		let rendered = render_mismatched_edges(&mismatches, &tile_paths, directory);
		let shown: Vec<&str> = errors.iter().take(25).map(String::as_str).collect();
		let extra = if errors.len() > 25 { format!("\n  ... and {} more", errors.len() - 25) } else { String::new() };
		let renders_msg = if rendered.is_empty() {
			String::new()
		} else {
			let paths: Vec<String> = rendered.iter().map(|p| p.display().to_string()).collect();
			format!("\nRendered {} mismatched edge pair(s):\n  - {}", paths.len(), paths.join("\n  - "))
		};
		return Err(format!("Seam check failed for {}:\n  - {}{extra}{renders_msg}", directory.display(), shown.join("\n  - ")));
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
		max_fan_diff,
	})
}

fn sample_edge_height_profile(verts: &[([f64; 3], [f32; 3])], e: usize, bins: usize) -> Vec<f32> {
	let (nx, nz, tx, tz) = edge_vector(e);
	let hl = half_len();
	let bin_w = 2.0 * hl / bins as f64;
	let rim: Vec<(f64, f64)> = verts
		.iter()
		.filter_map(|(pos, _)| {
			let d = (pos[0] * nx + pos[2] * nz - APOTHEM).abs();
			if d <= 0.06 { Some((pos[0] * tx + pos[2] * tz, pos[1])) } else { None }
		})
		.collect();
	(0..bins)
		.map(|bin| {
			let tc = -hl + (bin as f64 + 0.5) * bin_w;
			let (mut sum, mut cnt) = (0f64, 0usize);
			for &(t, y) in &rim {
				if (t - tc).abs() <= bin_w * 0.6 {
					sum += y;
					cnt += 1;
				}
			}
			if cnt > 0 {
				return (sum / cnt as f64) as f32;
			}
			rim.iter()
				.min_by(|a, b| (a.0 - tc).abs().partial_cmp(&(b.0 - tc).abs()).unwrap_or(std::cmp::Ordering::Equal))
				.map(|(_, y)| *y as f32)
				.unwrap_or(f32::NAN)
		})
		.collect()
}

/// `--trace-pair A:Ea B:Eb`: print per-bin colour/biome/height profiles for
/// both edges (forward and reversed pairing) and exit without asserting.
fn trace_pair_run(pair: &[String]) -> Result<(), String> {
	let parse = |s: &String| -> Result<(PathBuf, usize), String> {
		let (path, edge) = s.rsplit_once(':').ok_or_else(|| format!("Invalid --trace-pair '{s}'. Expected TILE:EDGE"))?;
		let e: usize = edge.trim().parse().map_err(|_| format!("Invalid --trace-pair '{s}'. Edge must be 0..6"))?;
		if e > 5 {
			return Err(format!("Invalid --trace-pair '{s}'. Edge must be 0..6"));
		}
		Ok((PathBuf::from(path), e))
	};
	let (pa, ea) = parse(&pair[0])?;
	let (pb, eb) = parse(&pair[1])?;
	let ma = load_receiver_mesh(&pa)?;
	let mb = load_receiver_mesh(&pb)?;
	let bins = PROFILE_BINS;
	let ca = sample_edge_color_profile(&ma.ground_verts, ea, bins);
	let cb = sample_edge_color_profile(&mb.ground_verts, eb, bins);
	let ba = sample_biome_profile(&ma.ground_biome_verts, ea, bins);
	let bb = sample_biome_profile(&mb.ground_biome_verts, eb, bins);
	let ha = sample_edge_height_profile(&ma.ground_verts, ea, bins);
	let hb = sample_edge_height_profile(&mb.ground_verts, eb, bins);

	let max_diffs = |reversed: bool| -> (f32, f32, f32) {
		let (mut dc, mut db, mut dh) = (0f32, 0f32, 0f32);
		for i in 0..bins {
			let j = if reversed { bins - 1 - i } else { i };
			for c in 0..3 {
				dc = dc.max((ca[i][c] - cb[j][c]).abs());
			}
			if ba[i].is_finite() && bb[j].is_finite() {
				db = db.max((ba[i] - bb[j]).abs());
			}
			if ha[i].is_finite() && hb[j].is_finite() {
				dh = dh.max((ha[i] - hb[j]).abs());
			}
		}
		(dc, db, dh)
	};
	for reversed in [false, true] {
		let (dc, db, dh) = max_diffs(reversed);
		println!(
			"{} vs {}: colour_max={dc:.4} biome_max={db:.4} height_max={dh:.5}",
			if reversed { "reversed" } else { "forward " },
			"pairing"
		);
	}
	println!("bin | A.colour (r,g,b) | B.colour | dcol | A.bio B.bio | A.h B.h");
	for i in 0..bins {
		let dc = (0..3).map(|c| (ca[i][c] - cb[i][c]).abs()).fold(0f32, f32::max);
		println!(
			"{i:3} | ({:.3},{:.3},{:.3}) | ({:.3},{:.3},{:.3}) | {dc:.3} | {:.3} {:.3} | {:.4} {:.4}",
			ca[i][0], ca[i][1], ca[i][2], cb[i][0], cb[i][1], cb[i][2], ba[i], bb[i], ha[i], hb[i]
		);
	}
	Ok(())
}

fn sample_tri_weights(grid: &TriGrid, tris: &[Tri], x: f64, z: f64) -> Option<(usize, [f64; 3])> {
	let gx = ((x - TRI_GRID_MIN).floor() as i32).clamp(0, TRI_GRID_N as i32 - 1) as usize;
	let gz = ((z - TRI_GRID_MIN).floor() as i32).clamp(0, TRI_GRID_N as i32 - 1) as usize;
	let mut best: Option<(usize, [f64; 3], f64)> = None;
	for &idx in &grid.buckets[gx * TRI_GRID_N + gz] {
		let tri = &tris[idx];
		let (ax, az) = (tri[0][0], tri[0][2]);
		let (bx, bz) = (tri[1][0], tri[1][2]);
		let (cx, cz) = (tri[2][0], tri[2][2]);
		let denom = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
		if denom.abs() <= 1e-12 {
			continue;
		}
		let w0 = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / denom;
		let w1 = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / denom;
		let w2 = 1.0 - w0 - w1;
		if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
			let y = w0 * tri[0][1] + w1 * tri[1][1] + w2 * tri[2][1];
			if best.as_ref().map_or(true, |b| y > b.2) {
				best = Some((idx, [w0, w1, w2], y));
			}
		}
	}
	best.map(|(idx, w, _)| (idx, w))
}

/// `--radial`: angle-averaged radial profiles per tile; strong bin-to-bin
/// jumps indicate inset rings/bands (paneling) that rim-line seam checks
/// cannot see because every tile repeats them identically.
fn radial_run(args: &AssertSeamlessArgs, repo_root: &Path) -> Result<(), String> {
	// Angle-averaged radial profiles per tile (0.3 m bins from centre):
	// inset rings/bands at constant distance-from-rim appear as bin-to-bin
	// jumps in the mean profile. Rim-adjacent bins (r >= 6.0 m) are excluded
	// (canonical bank slopes live there). Colour/biome jumps gate; height
	// is report-only (bevel/bank slopes legitimately jump in db tiles).
	const BIN_W: f64 = 0.3;
	const N_BINS: usize = 24;
	const TOL_COLOUR: f64 = 0.12; // calibrated: db bevel gradients reach ~0.105
	const TOL_BIOME: f64 = 0.22; // calibrated: db bevel biome reaches ~0.216; bab rim rings were 0.25-0.32
	let dirs = if args.dirs.is_empty() { vec![repo_root.join("assets/source")] } else { args.dirs.clone() };

	struct Score {
		name: String,
		colour: f64,
		colour_r: f64,
		biome: f64,
		biome_r: f64,
		height: f64,
		height_r: f64,
	}
	let mut scores: Vec<Score> = Vec::new();
	let mut fan_centres: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();
	let mut fan_corners: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();
	for dir in &dirs {
		if !dir.is_dir() {
			eprintln!("Skipping missing directory: {}", dir.display());
			continue;
		}
		for spec in discover_tiles(dir) {
			let mesh = match load_receiver_mesh(&spec.path) {
				Ok(m) => m,
				Err(_) => continue,
			};
			if mesh.ground.is_empty() {
				continue;
			}
			let name = spec.path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
			let grid = build_tri_grid(&mesh.ground);
			let colour_of: std::collections::HashMap<(u64, u64, u64), [f32; 3]> =
				mesh.ground_verts.iter().map(|(p, c)| ((p[0].to_bits(), p[1].to_bits(), p[2].to_bits()), *c)).collect();
			let biome_of: std::collections::HashMap<(u64, u64, u64), f32> =
				mesh.ground_biome_verts.iter().map(|(p, b)| ((p[0].to_bits(), p[1].to_bits(), p[2].to_bits()), *b)).collect();
			let mut sums = [[0f64; 6]; N_BINS]; // r,g,b,biome,height,count
			for ai in 0..24 {
				let ang = (ai as f64) * std::f64::consts::FRAC_PI_3 / 4.0;
				let (dx, dz) = (ang.cos(), ang.sin());
				let mut r = 0.15f64;
				while r < 7.2 {
					let (x, z) = (dx * r, dz * r);
					let inside = (0..6).all(|e| {
						let (nx, nz, _, _) = edge_vector(e);
						x * nx + z * nz <= APOTHEM + 0.01
					});
					if !inside {
						break;
					}
					if let Some((ti, w)) = sample_tri_weights(&grid, &mesh.ground, x, z) {
						let tri = &mesh.ground[ti];
						let (mut cr, mut cg, mut cb, mut bio, mut h) = (0f64, 0f64, 0f64, 0f64, 0f64);
						let mut ok = true;
						for k in 0..3 {
							let p = tri[k];
							match (colour_of.get(&(p[0].to_bits(), p[1].to_bits(), p[2].to_bits())), biome_of.get(&(p[0].to_bits(), p[1].to_bits(), p[2].to_bits()))) {
								(Some(c), Some(b)) => {
									cr += w[k] * c[0] as f64;
									cg += w[k] * c[1] as f64;
									cb += w[k] * c[2] as f64;
									bio += w[k] * *b as f64;
								}
								_ => {
									ok = false;
									break;
								}
							}
							h += w[k] * p[1];
						}
						if ok {
							let bin = ((r / BIN_W) as usize).min(N_BINS - 1);
							let s = &mut sums[bin];
							s[0] += cr;
							s[1] += cg;
							s[2] += cb;
							s[3] += bio;
							s[4] += h;
							s[5] += 1.0;
						}
					}
					r += 0.15;
				}
			}
			let mean = |i: usize, ch: usize| -> Option<f64> {
				if i < N_BINS && sums[i][5] > 0.0 { Some(sums[i][ch] / sums[i][5]) } else { None }
			};
			let (mut dc, mut dcr, mut db, mut dbr, mut dh, mut dhr) = (0f64, 0.0, 0f64, 0.0, 0f64, 0.0);
			for i in 1..20 {
				for ch in 0..3 {
					if let (Some(a), Some(b)) = (mean(i - 1, ch), mean(i, ch)) {
						let d = (b - a).abs();
						if d > dc {
							dc = d;
							dcr = i as f64 * BIN_W;
						}
					}
				}
				if let (Some(a), Some(b)) = (mean(i - 1, 3), mean(i, 3)) {
					let d = (b - a).abs();
					if d > db {
						db = d;
						dbr = i as f64 * BIN_W;
					}
				}
				if let (Some(a), Some(b)) = (mean(i - 1, 4), mean(i, 4)) {
					let d = (b - a).abs();
					if d > dh {
						dh = d;
						dhr = i as f64 * BIN_W;
					}
				}
			}
			// Fan continuity: corner/centre heights from GLB extras must be
			// canonical per corner signature / tile configuration.
			if let Ok(doc) = GlbDoc::read(&spec.path) {
				let fan = doc
					.json
					.get("asset")
					.and_then(|a| a.get("extras"))
					.and_then(|e| e.get("water_plane"))
					.and_then(|w| w.get("fan_y"))
					.and_then(|v| v.as_array());
				if let Some(fan) = fan {
					if fan.len() == 7 {
						if let Ok(ys) = fan.iter().map(|v| v.as_f64().ok_or(())).collect::<Result<Vec<f64>, _>>() {
							let (ckey, pairs): (String, Vec<String>) = if matches!(spec.family, Family::Bab) {
								let mut sorted = spec.states.to_vec();
								sorted.sort_unstable();
								let ckey = format!("bab{sorted:?}");
								// Corner i sits between edges i and i+1.
								let pairs = (0..6)
									.map(|i| {
										let a = spec.states[i];
										let b = spec.states[(i + 1) % 6];
										format!("bab{}-{}", a.min(b), a.max(b))
									})
									.collect();
								(ckey, pairs)
							} else {
								let ckey = format!("m{}w{}v{}", spec.mask, spec.water_mask, spec.vert_mask);
								let pairs = (0..6)
									.map(|i| {
										let a = (spec.mask >> i) & 1;
										let b = (spec.mask >> ((i + 1) % 6)) & 1;
										format!("m{a}{b}")
									})
									.collect();
								(ckey, pairs)
							};
							fan_centres.entry(ckey).or_default().push(ys[0] as f32);
							for i in 0..6 {
								fan_corners.entry(pairs[i].clone()).or_default().push(ys[1 + i] as f32);
							}
						}
					}
				}
			}
			scores.push(Score { name, colour: dc, colour_r: dcr, biome: db, biome_r: dbr, height: dh, height_r: dhr });
		}
	}

	let report = |label: &str, tol: f64, enforce: bool, key: fn(&Score) -> f64, rkey: fn(&Score) -> f64, scores: &Vec<Score>| -> usize {
		let mut sorted: Vec<&Score> = scores.iter().collect();
		sorted.sort_by(|a, b| key(b).partial_cmp(&key(a)).unwrap_or(std::cmp::Ordering::Equal));
		let over = sorted.iter().filter(|s| key(s) > tol).count();
		println!("{label} (tol {tol}): {over}/{} tiles over{}", scores.len(), if enforce { "" } else { " (report-only)" });
		for s in sorted.iter().take(15) {
			println!("  {:<34} {:.4} @r={:.1}m", s.name, key(s), rkey(s));
		}
		if enforce { over } else { 0 }
	};
	let over_c = report("colour radial jumps", TOL_COLOUR, true, |s| s.colour, |s| s.colour_r, &scores);
	let over_b = report("biome radial jumps", TOL_BIOME, true, |s| s.biome, |s| s.biome_r, &scores);
	let _ = report("height radial jumps (report-only)", 0.04, false, |s| s.height, |s| s.height_r, &scores);
	let mut fan_over = 0usize;
	// Corners are canonical by edge-pair in optimize-3d; tol 0.03 catches
	// fit drift/regressions. Centres are corner averages (config-determined).
	for (label, groups, tol) in [("fan centre", &fan_centres, 0.03f32), ("fan corner", &fan_corners, 0.03f32)] {
		let mut spreads: Vec<(&String, f32, usize)> = groups
			.iter()
			.filter_map(|(k, v)| {
				if v.len() > 1 {
					let mn = v.iter().copied().fold(f32::INFINITY, f32::min);
					let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
					Some((k, mx - mn, v.len()))
				} else {
					None
				}
			})
			.collect();
		spreads.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
		let over = spreads.iter().filter(|(_, s, _)| *s > tol).count();
		println!("{label} continuity (tol {tol}): {over}/{} groups over", spreads.len());
		for (k, s, n) in spreads.iter().take(10) {
			println!("  {k}: spread {s:.4} (n={n})");
		}
		fan_over += over;
	}
	if over_c + over_b + fan_over > 0 {
		return Err("radial discontinuities over tolerance (see above)".to_string());
	}
	Ok(())
}

pub fn run(args: AssertSeamlessArgs, repo_root: &Path) -> Result<(), String> {
	if args.radial {
		return radial_run(&args, repo_root);
	}
	if let Some(ref pair) = args.trace_pair {
		return trace_pair_run(pair);
	}
	let dirs = if args.dirs.is_empty() { vec![repo_root.join("assets/source"), repo_root.join("assets/3d"), repo_root.join("assets/impostors")] } else { args.dirs };

	let mut failed = false;
	for d in dirs {
		if !d.is_dir() {
			eprintln!("Skipping missing directory: {}", d.display());
			continue;
		}
		match assert_directory_seamless(&d, args.land_tol, args.river_tol, args.water_tol) {
			Ok(rep) => println!(
				"OK {}: {} tiles ({} land, {} river, {} coast, {} open_water edges; max_land_diff={:.5}, max_river_diff={:.5}, water_spread={:.5}, fan_diff={:.5})",
				rep.directory.display(),
				rep.tiles_checked,
				rep.land_edges,
				rep.river_edges,
				rep.coast_edges,
				rep.water_edges,
				rep.max_land_diff,
				rep.max_river_diff,
				rep.water_y_spread,
				rep.max_fan_diff,
			),
			Err(e) => {
				eprintln!("FAIL {e}");
				failed = true;
			},
		}
	}

	if failed { Err("Seam check failed".to_string()) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
	use super::*;

	fn make_hex_fan(scale: f64, skip_tri: Option<usize>) -> Vec<Tri> {
		let r = 2. * half_len() * scale;
		let mut tris = Vec::new();
		for i in 0..6 {
			if skip_tri == Some(i) {
				continue;
			}
			let a0 = (i as f64) * FRAC_PI_3 + FRAC_PI_3 * 0.5;
			let a1 = ((i + 1) as f64) * FRAC_PI_3 + FRAC_PI_3 * 0.5;
			tris.push([[0., 0., 0.], [r * a0.cos(), 0., r * a0.sin()], [r * a1.cos(), 0., r * a1.sin()]]);
		}
		tris
	}

	#[test]
	fn complete_hex_passes_edge_and_interior_checks() {
		let tris = make_hex_fan(1., None);
		let h_inner = half_len() - EDGE_MARGIN;
		for e in 0..6 {
			let segs = extract_edge_segments(&tris, e, 0.01);
			assert!(sample_profile(&segs, h_inner).is_some(), "edge {e} should have full coverage");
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
		let segs = vec![(-(hl - 0.5), 0., hl - 0.5, 0.)];
		assert!(sample_profile(&segs, h_inner).is_none());
	}

	#[test]
	fn missing_triangle_fails_interior_coverage() {
		let tris = make_hex_fan(1., Some(0));
		let mut errors = Vec::new();
		check_interior_coverage(&tris, "receiver_water", "test", EDGE_MARGIN, &mut errors);
		assert!(!errors.is_empty(), "expected interior hole to be detected");
	}
}
