//! Canonical tile-variant catalogue shared by the world generator and
//! the renderer.
//!
//! Variants are declared as name-keyed tables below (dualblob masks,
//! bab edge-state signatures, slope masks, feature families). A single
//! `VariantRegistry` (built once per process) assigns dense runtime
//! ids in table order. **No code may assume numeric id ranges or
//! hand-maintained start/count constants** — always go through
//! `registry()` kind/range/name/group lookups. Adding a variant is
//! appending one table entry (see `scripts/add_archetypes.py`); ids
//! of later variants shift automatically and correctly by
//! construction, because every consumer resolves through the registry.
//!
//! World generation must be usable without any renderer or GPU code,
//! so the catalogue lives here rather than in the renderer crate.

use std::{collections::HashMap, ops::Range, sync::OnceLock};

/// `.glb` tiles have center-to-side = 6.0 (width = 12.0), while world hex width is sqrt(3).
pub const GLB_TO_WORLD_SCALE: f32 = std::f32::consts::SQRT_3 / 12.;

/// Dual-blob terrain variants as `(name, edge_mask, vert_mask)` at yaw 0.
/// Entry 0 is the full-water tile.
pub const DUAL_BLOB_VARIANTS: &[(&str, u8, u8)] = &[
	("db_01_full_water", 63, 63),
	("db_02_full_land", 0, 0),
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
];

/// Bab-el-Mandeb variants as `(name, edge_states, bow)` at yaw 0
/// (states: 0=L, 1=K, 2=M, 3=N, 4=W, 5=S in engine e0..e5 order).
pub const BAB_VARIANTS: &[(&str, [u8; 6], f32)] = &[
	("bab_01", [4, 2, 0, 3, 2, 2], 0.0),
	("bab_02", [2, 2, 4, 3, 2, 0], 0.0),
	("bab_03", [4, 2, 2, 3, 2, 2], 0.0),
	("bab_25", [4, 2, 2, 3, 1, 1], 0.0),
	("bab_25m", [1, 3, 2, 2, 4, 1], 0.0),
	("bab_31", [4, 4, 2, 3, 2, 2], 0.0),
	("bab_04", [2, 2, 2, 2, 2, 2], 0.0),
	("bab_05", [4, 2, 1, 3, 2, 2], 0.0),
	("bab_06", [4, 4, 0, 3, 2, 2], 0.0),
	("bab_23", [2, 2, 4, 3, 2, 1], 0.0),
	("bab_07", [1, 1, 2, 2, 2, 1], 0.0),
	("bab_07m", [2, 2, 2, 1, 1, 1], 0.0),
	("bab_08", [1, 1, 1, 2, 0, 2], 0.0),
	("bab_09", [0, 0, 2, 2, 2, 0], 0.0),
	("bab_10", [0, 2, 2, 2, 2, 0], 0.0),
	("bab_10m", [2, 2, 2, 2, 0, 0], 0.0),
	("bab_19", [2, 2, 1, 2, 2, 1], 0.0),
	("bab_27", [2, 0, 2, 2, 0, 0], 0.0),
	("bab_30", [2, 1, 1, 0, 0, 2], 0.0),
	("bab_32", [0, 2, 2, 1, 0, 1], 0.0),
	("bab_11", [4, 2, 0, 4, 2, 2], 0.0),
	("bab_11m", [2, 4, 0, 2, 4, 2], 0.0),
	("bab_12", [2, 2, 4, 4, 2, 0], 0.0),
	("bab_12m", [2, 4, 4, 2, 2, 0], 0.0),
	("bab_13", [2, 4, 4, 0, 2, 2], 0.0),
	("bab_15", [4, 2, 4, 2, 4, 4], 0.0),
	("bab_20", [4, 4, 4, 2, 4, 4], 0.0),
	("bab_20m", [4, 2, 4, 4, 4, 4], 0.0),
	("bab_22", [0, 2, 5, 4, 2, 0], 0.0),
	("bab_22m", [2, 4, 5, 2, 0, 0], 0.0),
	("bab_26", [2, 4, 4, 2, 4, 4], 0.0),
	("bab_26m", [4, 2, 4, 4, 2, 4], 0.0),
	("bab_16", [4, 5, 5, 2, 1, 2], 0.0),
	("bab_16m", [1, 2, 5, 5, 4, 2], 0.0),
	("bab_17", [2, 5, 5, 2, 0, 2], 0.0),
	("bab_18", [2, 5, 5, 2, 2, 1], 0.0),
	("bab_18m", [2, 2, 5, 5, 2, 1], 0.0),
	("bab_21", [5, 5, 0, 0, 2, 2], 0.0),
	("bab_21m", [2, 0, 0, 5, 5, 2], 0.0),
	("bab_24", [4, 5, 5, 4, 2, 2], 0.0),
	("bab_24m", [2, 4, 5, 5, 4, 2], 0.0),
	("bab_28", [5, 5, 2, 2, 0, 0], 0.0),
	("bab_33", [5, 5, 4, 2, 2, 1], 0.0),
	("bab_33m", [2, 2, 4, 5, 5, 1], 0.0),
	("bab_34", [5, 2, 0, 5, 2, 0], 0.0),
	("bab_34m", [2, 5, 0, 2, 5, 0], 0.0),
	("bab_35", [0, 2, 5, 2, 0, 4], 0.0),
	("bab_36", [2, 2, 2, 3, 2, 2], 0.0),
	("bab_37", [2, 2, 2, 4, 2, 2], 0.0),
	("bab_38", [3, 3, 3, 2, 2, 2], 0.0),
	("bab_39", [5, 5, 2, 4, 2, 2], 0.0),
	("bab_40", [5, 5, 2, 4, 2, 5], 0.0),
	("bab_41", [4, 2, 4, 2, 2, 2], 0.0),
	("bab_42", [3, 2, 3, 2, 2, 2], 0.0),
	("bab_43", [2, 2, 5, 2, 2, 2], 0.0),
	("bab_44", [1, 1, 5, 1, 1, 1], 0.0),
	("bab_45", [3, 2, 3, 2, 3, 2], 0.0),
	("bab_46", [2, 2, 5, 5, 5, 2], 0.0),
	("bab_47", [4, 2, 0, 3, 2, 2], 1.2),
	("bab_48", [4, 2, 0, 3, 2, 2], -1.2),
	("bab_49", [4, 2, 2, 3, 2, 2], 1.2),
	("bab_50", [4, 2, 2, 3, 2, 2], -1.2),
	("bab_51", [3, 2, 2, 3, 2, 2], 0.0),
	("bab_52", [3, 2, 2, 3, 2, 2], 1.2),
	("bab_53", [3, 2, 2, 3, 2, 2], -1.2),
	("bab_54", [3, 0, 0, 3, 0, 0], 0.0),
	("bab_55", [3, 0, 0, 3, 0, 0], 1.2),
	("bab_56", [3, 0, 0, 3, 0, 0], -1.2),
	("bab_57", [4, 2, 2, 4, 2, 2], 0.0),
	("bab_58", [4, 2, 2, 4, 2, 2], 1.05),
	("bab_59", [4, 2, 2, 4, 2, 2], -1.05),
	("bab_60", [4, 2, 3, 2, 2, 2], 0.0),
	("bab_61", [4, 3, 2, 2, 2, 2], 0.0),
	("bab_62", [3, 4, 2, 2, 2, 2], 0.0),
	("bab_63", [3, 2, 4, 2, 2, 2], 0.0),
	("bab_64", [3, 2, 4, 2, 3, 2], 0.0),
	("bab_65", [4, 2, 4, 2, 3, 2], 0.0),
	("bab_66", [5, 5, 5, 2, 2, 5], 0.0),
	("bab_67", [1, 1, 1, 1, 1, 1], 0.0),
	("bab_68", [0, 1, 1, 5, 5, 5], 0.0),
	("bab_69", [0, 0, 0, 3, 1, 1], 0.0),
	("bab_70", [0, 5, 5, 5, 1, 1], 0.0),
	("bab_71", [0, 0, 0, 0, 1, 1], 0.0),
	("bab_72", [0, 0, 0, 3, 1, 3], 0.0),
	("bab_73", [0, 3, 1, 3, 1, 3], 0.0),
	("bab_74", [0, 1, 1, 4, 1, 1], 0.0),
	("bab_75", [0, 0, 0, 1, 1, 5], 0.0),
	("bab_76", [0, 0, 0, 0, 0, 3], 0.0),
	("bab_77", [0, 4, 1, 4, 1, 3], 0.0),
	("bab_78", [0, 3, 1, 1, 1, 3], 0.0),
	("bab_79", [0, 0, 0, 0, 1, 3], 0.0),
	("bab_80", [0, 5, 1, 1, 1, 1], 0.0),
	("bab_81", [0, 3, 1, 4, 1, 3], 0.0),
	("bab_82", [0, 0, 5, 1, 1, 1], 0.0),
	("bab_83", [0, 0, 0, 1, 1, 3], 0.0),
	("bab_84", [0, 0, 0, 0, 3, 1], 0.0),
	("bab_85", [0, 0, 0, 5, 1, 1], 0.0),
	("bab_86", [0, 0, 0, 3, 0, 3], 0.0),
	("bab_87", [0, 1, 1, 1, 0, 5], 0.0),
	("bab_88", [0, 1, 1, 1, 1, 5], 0.0),
	("bab_89", [0, 0, 1, 1, 1, 5], 0.0),
	("bab_90", [0, 0, 0, 0, 0, 1], 0.0),
	("bab_91", [0, 1, 1, 3, 1, 1], 0.0),
	("bab_92", [0, 1, 0, 1, 1, 4], 0.0),
	("bab_93", [0, 3, 0, 3, 1, 1], 0.0),
	("bab_94", [0, 3, 0, 3, 1, 3], 0.0),
	("bab_95", [0, 1, 1, 4, 1, 3], 0.0),
	("bab_96", [0, 0, 1, 3, 1, 1], 0.0),
	("bab_97", [0, 3, 0, 3, 0, 3], 0.0),
	("bab_98", [0, 0, 1, 0, 0, 1], 0.0),
	("bab_99", [0, 0, 1, 1, 3, 1], 0.0),
	("bab_100", [0, 0, 0, 1, 0, 1], 0.0),
	("bab_101", [0, 0, 1, 3, 1, 3], 0.0),
	("bab_102", [0, 0, 0, 1, 1, 4], 0.0),
	("bab_103", [0, 1, 1, 3, 1, 3], 0.0),
	("bab_104", [0, 1, 1, 3, 0, 3], 0.0),
	("bab_105", [0, 0, 1, 3, 0, 3], 0.0),
	("bab_106", [0, 3, 1, 4, 1, 1], 0.0),
	("bab_107", [0, 0, 1, 1, 1, 3], 0.0),
	("bab_108", [0, 0, 5, 1, 1, 5], 0.0),
	("bab_109", [0, 0, 3, 1, 3, 1], 0.0),
	("bab_110", [0, 0, 0, 4, 2, 4], 0.0),
	("bab_111", [0, 0, 2, 4, 2, 4], 0.0),
	("bab_112", [0, 4, 2, 4, 2, 2], 0.0),
	("bab_113", [0, 0, 4, 2, 4, 2], 0.0),
	("bab_114", [0, 4, 2, 2, 2, 4], 0.0),
	("bab_115", [0, 2, 2, 4, 2, 4], 0.0),
	("bab_116", [0, 0, 1, 1, 1, 1], 0.0),
	("bab_117", [1, 1, 2, 2, 2, 2], 0.0),
	("bab_118", [0, 0, 0, 1, 1, 1], 0.0),
	("bab_119", [1, 1, 1, 1, 2, 2], 0.0),
	("bab_120", [1, 2, 2, 2, 2, 2], 0.0),
	("bab_121", [1, 1, 2, 2, 2, 5], 0.0),
	("bab_122", [2, 2, 4, 2, 2, 5], 0.0),
	("bab_123", [0, 5, 5, 1, 1, 1], 0.0),
	("bab_124", [1, 1, 1, 5, 5, 5], 0.0),
	("bab_125", [0, 1, 1, 1, 1, 1], 0.0),
	("bab_126", [1, 3, 1, 4, 1, 4], 0.0),
	("bab_127", [1, 5, 5, 2, 2, 2], 0.0),
	("bab_128", [1, 5, 2, 2, 2, 2], 0.0),
	("bab_129", [0, 1, 1, 1, 5, 5], 0.0),
	("bab_130", [0, 0, 5, 5, 1, 1], 0.0),
	("bab_131", [1, 1, 1, 1, 5, 5], 0.0),
	("bab_132", [1, 5, 5, 5, 2, 2], 0.0),
	("bab_133", [1, 2, 2, 2, 5, 5], 0.0),
	("bab_134", [2, 2, 2, 2, 5, 5], 0.0),
	("bab_135", [1, 1, 1, 5, 2, 2], 0.0),
	("bab_136", [1, 1, 2, 2, 5, 5], 0.0),
	("bab_137", [1, 2, 2, 2, 2, 5], 0.0),
	("bab_138", [0, 0, 1, 1, 5, 5], 0.0),
	("bab_139", [1, 1, 5, 5, 2, 2], 0.0),
	("bab_140", [1, 1, 5, 2, 2, 5], 0.0),
	("bab_141", [0, 1, 1, 2, 2, 2], 0.0),
	("bab_142", [1, 1, 5, 2, 2, 2], 0.0),
	("bab_143", [1, 1, 5, 5, 5, 5], 0.0),
	("bab_144", [0, 1, 3, 1, 0, 3], 0.0),
	("bab_145", [0, 0, 3, 1, 1, 3], 0.0),
	("bab_146", [1, 2, 2, 5, 5, 5], 0.0),
	("bab_147", [1, 1, 3, 1, 1, 3], 0.0),
	("bab_148", [0, 0, 1, 2, 2, 2], 0.0),
	("bab_149", [1, 1, 3, 1, 1, 4], 0.0),
	("bab_150", [0, 2, 2, 2, 1, 1], 0.0),
	("bab_151", [0, 0, 0, 2, 2, 1], 0.0),
	("bab_152", [0, 2, 2, 2, 2, 1], 0.0),
	("bab_153", [1, 1, 1, 2, 2, 5], 0.0),
	("bab_154", [1, 3, 1, 3, 1, 4], 0.0),
	("bab_155", [1, 1, 1, 2, 5, 5], 0.0),
	("bab_156", [1, 1, 2, 2, 1, 2], 0.0),
	("bab_157", [1, 1, 2, 1, 2, 2], 0.0),
	("bab_158", [0, 1, 2, 2, 2, 2], 0.0),
	("bab_159", [1, 2, 2, 2, 1, 5], 0.0),
	("bab_160", [0, 1, 0, 1, 1, 1], 0.0),
	("bab_161", [0, 0, 2, 2, 2, 1], 0.0),
	("bab_162", [0, 1, 0, 2, 1, 1], 0.0),
	("bab_163", [0, 1, 1, 1, 2, 2], 0.0),
	("bab_164", [1, 2, 2, 5, 2, 2], 0.0),
	("bab_165", [0, 0, 0, 0, 3, 3], 0.0),
	("bab_166", [0, 0, 3, 1, 0, 3], 0.0),
	("bab_167", [2, 2, 2, 2, 4, 4], 0.0),
	("bab_168", [1, 1, 3, 4, 1, 3], 0.0),
	("bab_169", [1, 4, 2, 4, 2, 3], 0.0),
	("bab_170", [2, 2, 4, 2, 5, 5], 0.0),
	("bab_171", [1, 3, 3, 1, 4, 4], 0.0),
	("bab_172", [0, 3, 3, 3, 1, 1], 0.0),
	("bab_173", [0, 2, 1, 1, 3, 3], 0.0),
	("bab_174", [0, 2, 0, 3, 0, 3], 0.0),
	("bab_175", [0, 3, 0, 3, 2, 4], 0.0),
	("bab_176", [0, 1, 0, 3, 0, 3], 0.0),
	("bab_177", [0, 3, 0, 3, 3, 3], 0.0),
	("bab_178", [1, 4, 2, 4, 3, 3], 0.0),
	("bab_179", [2, 2, 4, 2, 4, 5], 0.0),
	("bab_180", [2, 2, 2, 5, 5, 4], 0.0),
	("bab_181", [2, 2, 4, 4, 5, 5], 0.0),
	("bab_182", [2, 2, 5, 5, 5, 4], 0.0),
	("bab_183", [0, 3, 2, 4, 3, 3], 0.0),
	("bab_184", [0, 1, 1, 4, 2, 3], 0.0),
	("bab_185", [0, 1, 3, 1, 1, 3], 1.1),
	("bab_186", [1, 1, 1, 4, 1, 3], -0.95),
	("bab_187", [2, 4, 2, 5, 2, 4], 0.85),
	("bab_188", [2, 5, 5, 4, 4, 2], -0.3),
	("bab_189", [3, 0, 3, 1, 0, 0], 0.85),
	("bab_190", [3, 0, 3, 3, 0, 3], 0.7),
	("bab_191", [3, 3, 3, 0, 0, 0], -0.65),
	("bab_192", [4, 4, 5, 2, 2, 2], -0.3),
	("bab_193", [4, 5, 5, 2, 2, 2], 0.85),
	("bab_194", [0, 0, 3, 3, 0, 3], 0.55),
	("bab_195", [0, 3, 0, 3, 3, 0], -0.5),
	("bab_196", [0, 3, 3, 3, 3, 0], 0.45),
	("bab_197", [0, 4, 1, 1, 3, 0], -0.75),
	("bab_198", [2, 5, 4, 2, 4, 2], 0.65),
	("bab_199", [4, 1, 2, 0, 3, 1], -0.8),
	("bab_200", [0, 0, 0, 2, 3, 3], 0.55),
	("bab_201", [0, 0, 1, 0, 3, 3], -0.5),
	("bab_202", [0, 1, 1, 3, 3, 0], 0.65),
	("bab_203", [0, 3, 3, 0, 1, 0], -0.7),
	("bab_204", [0, 3, 4, 2, 1, 1], 0.6),
	("bab_205", [1, 2, 4, 3, 0, 1], -0.85),
	("bab_206", [2, 4, 5, 2, 4, 2], 0.75),
	("bab_207", [3, 0, 0, 3, 2, 0], -0.6),
	("bab_208", [3, 0, 0, 3, 2, 2], 0.8),
	("bab_209", [3, 0, 5, 5, 2, 2], 0.55),
	("bab_210", [3, 1, 0, 0, 0, 3], -0.75),
	("bab_211", [3, 1, 4, 1, 0, 0], 0.7),
	("bab_212", [3, 2, 1, 1, 3, 0], -0.65),
	("bab_213", [4, 2, 5, 2, 2, 2], -0.6),
	("bab_214", [4, 5, 5, 5, 4, 2], 0.5),
	("bab_215", [0, 3, 2, 3, 0, 0], 0.65),
	("bab_216", [2, 5, 5, 4, 2, 4], -0.55),
	("bab_217", [3, 2, 2, 2, 3, 0], 0.8),
	("bab_218", [3, 3, 1, 1, 0, 0], -0.7),
	("bab_219", [3, 5, 5, 2, 3, 0], 0.6),
	("bab_220", [2, 1, 3, 0, 1, 1], 0.6),
	("bab_221", [5, 5, 5, 3, 0, 0], 0.7),
	("bab_222", [0, 0, 0, 3, 5, 3], 0.0),
	("bab_223", [0, 0, 3, 0, 1, 3], 0.0),
	("bab_224", [0, 0, 3, 1, 3, 3], 0.0),
	("bab_225", [0, 0, 3, 4, 3, 3], 0.0),
	("bab_226", [0, 3, 0, 3, 0, 5], 0.0),
	("bab_227", [0, 3, 0, 3, 5, 5], 0.0),
	("bab_228", [0, 3, 0, 5, 5, 3], 0.0),
	("bab_229", [0, 3, 1, 1, 3, 1], 0.0),
	("bab_230", [0, 3, 2, 1, 3, 1], 0.0),
	("bab_231", [0, 3, 3, 1, 1, 3], 0.0),
	("bab_232", [0, 3, 3, 1, 2, 3], 0.0),
	("bab_233", [2, 2, 4, 2, 5, 4], 0.0),
	("bab_234", [2, 2, 4, 5, 5, 5], 0.0),
	("bab_235", [0, 0, 1, 4, 1, 3], 0.0), // derived-signature coverage
	("bab_236", [0, 0, 3, 0, 1, 4], 0.0), // derived-signature coverage
	("bab_237", [0, 0, 3, 0, 3, 5], 0.0), // derived-signature coverage
	("bab_238", [0, 0, 3, 0, 5, 3], 0.0), // derived-signature coverage
	("bab_239", [0, 1, 0, 3, 1, 3], 0.0), // derived-signature coverage
	("bab_240", [0, 1, 1, 1, 4, 3], 0.0), // derived-signature coverage
	("bab_241", [0, 1, 3, 0, 3, 3], 0.0), // derived-signature coverage
	("bab_242", [0, 2, 1, 0, 3, 3], 0.0), // derived-signature coverage
	("bab_243", [0, 3, 0, 3, 3, 1], 0.0), // derived-signature coverage
	("bab_244", [0, 3, 1, 1, 2, 3], 0.0), // derived-signature coverage
	("bab_245", [0, 3, 1, 1, 3, 3], 0.0), // derived-signature coverage
	("bab_246", [0, 3, 3, 1, 1, 1], 0.0), // derived-signature coverage
	("bab_247", [0, 3, 3, 2, 1, 1], 0.0), // derived-signature coverage
	("bab_248", [0, 3, 3, 5, 5, 3], 0.0), // derived-signature coverage
	("bab_249", [0, 0, 1, 1, 4, 3], 0.0), // derived-signature coverage
	("bab_250", [2, 2, 2, 2, 4, 5], 0.0), // derived-signature coverage
	("bab_251", [0, 0, 3, 1, 2, 3], 0.0), // derived-signature coverage
	("bab_252", [0, 0, 3, 3, 4, 1], 0.0), // derived-signature coverage
	("bab_253", [0, 1, 1, 0, 3, 3], 0.0), // derived-signature coverage
	("bab_254", [0, 1, 1, 5, 5, 1], 0.0), // derived-signature coverage
	("bab_255", [0, 1, 1, 5, 5, 3], 0.0), // derived-signature coverage
	("bab_256", [0, 1, 5, 5, 1, 1], 0.0), // derived-signature coverage
	("bab_257", [0, 3, 3, 2, 3, 3], 0.0), // derived-signature coverage
	("bab_258", [1, 1, 2, 4, 1, 3], 0.0), // derived-signature coverage
	("bab_259", [2, 2, 2, 4, 5, 4], 0.0), // derived-signature coverage
	("bab_260", [0, 0, 0, 1, 4, 1], 0.0), // derived-signature coverage
	("bab_261", [0, 1, 1, 2, 2, 1], 0.0), // derived-signature coverage
	("bab_262", [0, 1, 2, 2, 1, 1], 0.0), // derived-signature coverage
	("bab_263", [0, 3, 1, 1, 1, 1], 0.0), // derived-signature coverage
	("bab_264", [2, 2, 2, 5, 2, 4], 0.0), // derived-signature coverage
	("bab_265", [0, 0, 1, 1, 4, 1], 0.0), // derived-signature coverage
	("bab_266", [0, 3, 1, 3, 1, 1], 0.0), // derived-signature coverage
	("bab_267", [1, 1, 1, 5, 5, 2], 0.0), // derived-signature coverage
	("bab_268", [1, 2, 2, 1, 5, 2], 0.0), // derived-signature coverage
	("bab_269", [5, 1, 2, 2, 1, 2], 0.0), // derived-signature coverage
	("bab_270", [0, 0, 0, 1, 3, 3], 0.0), // derived-signature coverage
	("bab_271", [0, 0, 3, 0, 5, 5], 0.0), // derived-signature coverage
	("bab_272", [0, 1, 1, 2, 3, 3], 0.0), // derived-signature coverage
	("bab_273", [0, 1, 3, 0, 1, 3], 0.0), // derived-signature coverage
	("bab_274", [0, 3, 1, 2, 3, 1], 0.0), // derived-signature coverage
	("bab_275", [0, 3, 4, 4, 1, 1], 0.0), // derived-signature coverage
	("bab_276", [1, 1, 2, 2, 3, 3], 0.0), // derived-signature coverage
	("bab_277", [1, 2, 5, 2, 2, 2], 0.0), // derived-signature coverage
	("bab_278", [2, 2, 5, 2, 4, 4], 0.0), // derived-signature coverage
	("bab_279", [2, 4, 4, 5, 5, 4], 0.0), // derived-signature coverage
	("bab_280", [2, 4, 5, 5, 4, 4], 0.0), // derived-signature coverage
];

/// Slope variants as `(name, low_edge_mask, low_vert_mask)` at yaw 0.
pub const SLOPE_VARIANTS: &[(&str, u8, u8)] = &[
	("slope_01_half_plane", 7, 39),
	("slope_02_concave_bay", 3, 35),
	("slope_03_convex_ridge", 15, 47),
	("slope_04_low_pocket", 1, 33),
	("slope_05_bend120", 5, 39),
	("slope_06_double_bends", 36, 54),
	("slope_07_bifurcation_left", 52, 62),
	("slope_08_dogleg_right", 44, 62),
	("slope_09_birdsfoot", 42, 63),
	("slope_10_straight_channel", 54, 63),
	("slope_11_dogleg_left", 58, 63),
	("slope_12_high_tongue", 55, 63),
];

/// Full-land pick order for interior land hexes (index 0 is the
/// dual-blob `db_02_full_land` entry itself).
pub const FULL_LAND_NAMES: &[&str; 4] = &["db_02_full_land", "db_02b_full_land_grove", "db_02d_full_land_meadow", "db_02c_full_land_tallgrass"];

/// Extra full-land variants registered after the bab table.
pub const FULL_LAND_EXTRA_NAMES: &[&str] = &["db_02b_full_land_grove", "db_02d_full_land_meadow", "db_02c_full_land_tallgrass"];

pub const DEBUG_NAME: &str = "debug_tile";

/// Feature overlay families as `(family_key, variant_names)`.
pub const FEATURE_GROUPS: &[(&str, &[&str])] = &[
	("acacia", &["features/vachellia_tortilis_01", "features/vachellia_tortilis_02", "features/vachellia_tortilis_03", "features/vachellia_tortilis_04", "features/vachellia_tortilis_05", "features/vachellia_tortilis_06", "features/vachellia_tortilis_07"]),
	("mangrove", &["features/mangrove_01", "features/mangrove_02", "features/mangrove_03", "features/mangrove_04", "features/mangrove_05", "features/mangrove_06"]),
	("mangrove_bush", &["features/mangrove_bush_01", "features/mangrove_bush_02", "features/mangrove_bush_03", "features/mangrove_bush_04"]),
	("mangrove_shore", &["features/mangrove_shore_01", "features/mangrove_shore_02", "features/mangrove_shore_03"]),
	("mangrove_estuary", &["features/mangrove_estuary_01", "features/mangrove_estuary_02", "features/mangrove_estuary_03"]),
	("mangrove_islet", &["features/mangrove_islet_01", "features/mangrove_islet_02", "features/mangrove_islet_03"]),
	("scrub_tree", &["features/scrub_tree_01", "features/scrub_tree_02", "features/scrub_tree_03", "features/scrub_tree_04"]),
	("deadwood", &["features/deadwood_01", "features/deadwood_02", "features/deadwood_03", "features/deadwood_04"]),
	("tussock", &["features/tussock_01", "features/tussock_02", "features/tussock_03", "features/tussock_04"]),
	("salicornia_mat", &["features/salicornia_mat_01", "features/salicornia_mat_02", "features/salicornia_mat_03", "features/salicornia_mat_04"]),
	("reed_bed", &["features/reed_bed_01", "features/reed_bed_02", "features/reed_bed_03"]),
	("palm", &["features/coastal_palm_01", "features/coastal_palm_02", "features/coastal_palm_03", "features/coastal_palm_04"]),
	("fever_tree", &["features/fever_tree_01", "features/fever_tree_02", "features/fever_tree_03", "features/fever_tree_04"]),
	("baobab", &["features/baobab_01", "features/baobab_02", "features/baobab_03", "features/baobab_04"]),
	("algae", &["features/algae_01", "features/algae_02", "features/algae_03", "features/algae_04", "features/algae_05", "features/algae_06"]),
	("underwater_rock", &["features/underwater_rock_01", "features/underwater_rock_02", "features/underwater_rock_03"]),
	("rock_outcrop", &["features/rock_outcrop_01", "features/rock_outcrop_02", "features/rock_outcrop_03"]),
	("fish_school", &["features/fish_school_01", "features/fish_school_02"]),
	("sea_turtle", &["features/sea_turtle_01", "features/sea_turtle_02", "features/sea_turtle_03"]),
	("pneumatophores", &["features/pneumatophores_01", "features/pneumatophores_02"]),
	("shorebird", &["features/shorebird_01", "features/shorebird_02"]),
	("dugout_canoe", &["features/dugout_canoe_01"]),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariantKind {
	Water,
	DualBlob,
	Bab,
	FullLand,
	Debug,
	Slope,
	Feature,
}

/// Runtime-assigned variant ids over the name-keyed tables above.
/// Built once per process; ids are dense and stable for a given
/// binary, but must never be persisted or hand-computed.
pub struct VariantRegistry {
	names: Vec<&'static str>,
	kinds: Vec<VariantKind>,
	by_name: HashMap<&'static str, usize>,
	dualblob_range: Range<usize>,
	bab_range: Range<usize>,
	full_land_ids: [usize; 4],
	debug_id: usize,
	slope_range: Range<usize>,
	feature_start: usize,
	feature_groups: HashMap<&'static str, (usize, usize)>,
}

impl VariantRegistry {
	fn build() -> Self {
		let mut names: Vec<&'static str> = Vec::new();
		let mut kinds: Vec<VariantKind> = Vec::new();
		let push = |name: &'static str, kind: VariantKind, names: &mut Vec<&'static str>, kinds: &mut Vec<VariantKind>| {
			names.push(name);
			kinds.push(kind);
		};
		for (i, &(name, _, _)) in DUAL_BLOB_VARIANTS.iter().enumerate() {
			push(name, if i == 0 { VariantKind::Water } else { VariantKind::DualBlob }, &mut names, &mut kinds);
		}
		let dualblob_range = 0..names.len();
		let bab_start = names.len();
		for &(name, _, _) in BAB_VARIANTS {
			push(name, VariantKind::Bab, &mut names, &mut kinds);
		}
		let bab_range = bab_start..names.len();
		for &name in FULL_LAND_EXTRA_NAMES {
			push(name, VariantKind::FullLand, &mut names, &mut kinds);
		}
		let debug_id = names.len();
		push(DEBUG_NAME, VariantKind::Debug, &mut names, &mut kinds);
		let slope_start = names.len();
		for &(name, _, _) in SLOPE_VARIANTS {
			push(name, VariantKind::Slope, &mut names, &mut kinds);
		}
		let slope_range = slope_start..names.len();
		let feature_start = names.len();
		let mut feature_groups: HashMap<&'static str, (usize, usize)> = HashMap::new();
		for &(group, group_names) in FEATURE_GROUPS {
			let start = names.len();
			for &name in group_names {
				push(name, VariantKind::Feature, &mut names, &mut kinds);
			}
			feature_groups.insert(group, (start, names.len() - start));
		}
		let mut by_name: HashMap<&'static str, usize> = HashMap::with_capacity(names.len());
		for (id, &name) in names.iter().enumerate() {
			assert!(by_name.insert(name, id).is_none(), "duplicate variant name {name}");
		}
		let mut full_land_ids = [0usize; 4];
		for (i, &name) in FULL_LAND_NAMES.iter().enumerate() {
			full_land_ids[i] = by_name[name];
		}
		Self { names, kinds, by_name, dualblob_range, bab_range, full_land_ids, debug_id, slope_range, feature_start, feature_groups }
	}

	pub fn len(&self) -> usize { self.names.len() }
	pub fn is_empty(&self) -> bool { self.names.is_empty() }
	pub fn names(&self) -> &[&'static str] { &self.names }
	pub fn name(&self, id: usize) -> &'static str { self.names[id] }
	pub fn kind(&self, id: usize) -> VariantKind { self.kinds[id] }
	pub fn try_id(&self, name: &str) -> Option<usize> { self.by_name.get(name).copied() }
	/// Runtime id for a variant declared in the tables (panics if unknown).
	pub fn id(&self, name: &str) -> usize { self.try_id(name).unwrap_or_else(|| panic!("unknown variant {name}")) }

	pub fn water_id(&self) -> usize { self.dualblob_range.start }
	pub fn debug_id(&self) -> usize { self.debug_id }
	pub fn full_land_ids(&self) -> &[usize; 4] { &self.full_land_ids }

	pub fn is_water(&self, id: usize) -> bool { id == self.water_id() }
	pub fn is_debug(&self, id: usize) -> bool { id == self.debug_id }
	pub fn is_bab(&self, id: usize) -> bool { self.bab_range.contains(&id) }
	pub fn is_slope(&self, id: usize) -> bool { self.slope_range.contains(&id) }
	pub fn is_dualblob(&self, id: usize) -> bool { self.dualblob_range.contains(&id) }
	pub fn is_full_land(&self, id: usize) -> bool { self.full_land_ids.contains(&id) }
	pub fn is_feature(&self, id: usize) -> bool { id >= self.feature_start }
	pub fn is_underwater_feature(&self, id: usize) -> bool {
		self.in_feature_group(id, "algae") || self.in_feature_group(id, "underwater_rock") || self.in_feature_group(id, "fish_school") || self.in_feature_group(id, "sea_turtle")
	}
	pub fn is_above_ground_feature(&self, id: usize) -> bool { self.is_feature(id) && !self.is_underwater_feature(id) }

	pub fn dualblob_range(&self) -> Range<usize> { self.dualblob_range.clone() }
	pub fn dualblob_id(&self, pos: usize) -> usize { self.dualblob_range.start + pos }
	pub fn dualblob_pos(&self, id: usize) -> Option<usize> { self.dualblob_range.contains(&id).then(|| id - self.dualblob_range.start) }
	pub fn dualblob_spec(&self, pos: usize) -> (u8, u8) { let (_, e, v) = DUAL_BLOB_VARIANTS[pos]; (e, v) }

	pub fn bab_range(&self) -> Range<usize> { self.bab_range.clone() }
	pub fn bab_id(&self, pos: usize) -> usize { self.bab_range.start + pos }
	pub fn bab_pos(&self, id: usize) -> Option<usize> { self.bab_range.contains(&id).then(|| id - self.bab_range.start) }
	pub fn bab_spec(&self, pos: usize) -> (&'static str, [u8; 6], f32) { BAB_VARIANTS[pos] }
	pub fn bab_spec_by_id(&self, id: usize) -> (&'static str, [u8; 6], f32) { BAB_VARIANTS[self.bab_pos(id).expect("not a bab variant")] }

	pub fn slope_range(&self) -> Range<usize> { self.slope_range.clone() }
	pub fn slope_id(&self, pos: usize) -> usize { self.slope_range.start + pos }
	pub fn slope_pos(&self, id: usize) -> Option<usize> { self.slope_range.contains(&id).then(|| id - self.slope_range.start) }
	pub fn slope_spec(&self, pos: usize) -> (&'static str, u8, u8) { SLOPE_VARIANTS[pos] }

	pub fn feature_start(&self) -> usize { self.feature_start }
	/// `(start, count)` runtime range for a feature family key
	/// (see `FEATURE_GROUPS`).
	pub fn feature_group(&self, family: &str) -> (usize, usize) {
		self.feature_groups[family]
	}
	/// Runtime id for the `idx`-th variant of a feature family (wraps).
	pub fn feature_variant(&self, family: &str, idx: usize) -> usize {
		let (start, count) = self.feature_group(family);
		start + idx % count
	}
	pub fn in_feature_group(&self, id: usize, family: &str) -> bool {
		let (start, count) = self.feature_group(family);
		(start..start + count).contains(&id)
	}
}

/// The process-wide variant registry (built once, lazily).
pub fn registry() -> &'static VariantRegistry {
	static REGISTRY: OnceLock<VariantRegistry> = OnceLock::new();
	REGISTRY.get_or_init(VariantRegistry::build)
}
