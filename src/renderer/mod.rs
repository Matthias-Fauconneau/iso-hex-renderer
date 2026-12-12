pub mod ktx2_loader;
pub mod mesh3d;

use std::{cell::RefCell, path::{Path, PathBuf}, sync::Arc};

use ui::{
	shader,
	vulkan::{
		BufferContents, BufferUsage, Commands, Context, DescriptorBufferInfo, DescriptorImageInfo, Format, Image, ImageCreateInfo, ImageType, ImageUsage, ImageView, Result, Shader as _, Subbuffer, Vertex, WriteDescriptorSet, default,
		from_iter, from_slice,
	},
};
use vulkano::{
	buffer::{Buffer, BufferCreateInfo, IndexBuffer}, command_buffer::{CopyBufferToImageInfo, CopyImageInfo, RenderingAttachmentInfo, RenderingInfo},
	descriptor_set::{DescriptorSet, layout::{DescriptorSetLayout, DescriptorSetLayoutBinding, DescriptorSetLayoutCreateInfo, DescriptorType}}, device::Device,
	image::{ImageAspects, sampler::{Filter, Sampler, SamplerAddressMode, SamplerCreateInfo, SamplerMipmapMode}, view::ImageViewCreateInfo}, memory::allocator::{AllocationCreateInfo, MemoryTypeFilter},
	pipeline::{
		ComputePipeline, DynamicState, GraphicsPipeline, PipelineBindPoint, PipelineLayout, PipelineShaderStageCreateInfo, compute::ComputePipelineCreateInfo,
		graphics::{
			GraphicsPipelineCreateInfo, color_blend::{AttachmentBlend, BlendFactor, BlendOp, ColorBlendAttachmentState, ColorBlendState},
			depth_stencil::{CompareOp, DepthState, DepthStencilState, StencilOp, StencilOpState, StencilOps, StencilState}, input_assembly::{InputAssemblyState, PrimitiveTopology}, multisample::MultisampleState,
			rasterization::{CullMode, RasterizationState}, subpass::PipelineRenderingCreateInfo, vertex_input::{VertexDefinition, VertexInputState}, viewport::Viewport,
		},
		layout::{PipelineLayoutCreateInfo, PushConstantRange},
	},
	render_pass::{AttachmentLoadOp, AttachmentStoreOp}, shader::{ShaderModule, ShaderModuleCreateInfo, ShaderStages, spirv::bytes_to_words},
};

use crate::world::{GroundDecal, generate_mangrove_mud_decal_rgba, generate_seagrass_decal_rgba, generate_swale_decal_rgba, generate_turf_algae_decal_rgba};

pub const MIN_SHADOW_MAP_SIZE: u32 = 256;
pub const MAX_SHADOW_MAP_SIZE: u32 = 4096;
pub const SHADOW_FORMAT: Format = Format::R16G16_UNORM;
/// Background clear color shared by every render path. Linear `[1, 0, 1]` maps
/// to sRGB #FF00FF (magenta), a hue no baked asset uses, so holes are unambiguous.
pub const BACKGROUND_CLEAR: [f32; 4] = [1., 0., 1., 1.];
include!(concat!(env!("OUT_DIR"), "/bindless.rs"));

/// Fails early if the device cannot bind `MAX_BINDLESS_TEXTURES` sampled images (the array size is fixed at shader compile time in `build.rs`).
pub fn check_bindless_limits(device: &Device) -> Result<()> {
	let props = device.physical_device().properties();
	let limit = props.max_per_stage_descriptor_sampled_images.min(props.max_descriptor_set_sampled_images);
	if limit < MAX_BINDLESS_TEXTURES {
		return Err(format!("Device supports only {limit} sampled images per descriptor set, but the bindless array needs {MAX_BINDLESS_TEXTURES} (BINDLESS_TEXTURES in build.rs)").into());
	}
	Ok(())
}

/// Snap a 2D world/light-space AABB to a 64px-aligned shadow texture extent
/// matching screen pixel density, and snap its center to shadow texels.
/// Returns `(center, span, extent)`.
pub fn snap_shadow_bounds(min_xy: [f32; 2], max_xy: [f32; 2], px_per_unit: [f32; 2]) -> ([f32; 2], [f32; 2], [u32; 2]) {
	let span_x = (max_xy[0] - min_xy[0]).max(1e-3);
	let span_y = (max_xy[1] - min_xy[1]).max(1e-3);
	let ideal_w = (span_x * px_per_unit[0].max(1.)).ceil() as u32;
	let ideal_h = (span_y * px_per_unit[1].max(1.)).ceil() as u32;
	let shadow_w = ((ideal_w + 63) / 64 * 64).clamp(MIN_SHADOW_MAP_SIZE, MAX_SHADOW_MAP_SIZE);
	let shadow_h = ((ideal_h + 63) / 64 * 64).clamp(MIN_SHADOW_MAP_SIZE, MAX_SHADOW_MAP_SIZE);
	let texel_x = span_x / shadow_w as f32;
	let texel_y = span_y / shadow_h as f32;
	let cx = (0.5 * (min_xy[0] + max_xy[0]) / texel_x).floor() * texel_x;
	let cy = (0.5 * (min_xy[1] + max_xy[1]) / texel_y).floor() * texel_y;
	([cx, cy], [span_x, span_y], [shadow_w, shadow_h])
}

/// Compute view-dependent `world_to_shadow_uv` and shadow buffer extent for the 2.5D sun-caster shadow pass.
pub fn build_caster_shadow_uv(width: f32, height: f32, px_per_world: f32, sin_pitch: f32, cos_pitch: f32, cam_off_px: [f32; 2]) -> ([f32; 4], [u32; 2]) {
	let ppw = px_per_world.max(1e-4);
	let ppw_z = (ppw * sin_pitch).max(1e-4);
	let cam_wx = cam_off_px[0] / ppw;
	let cam_wz = cam_off_px[1] / ppw_z;

	let half_w = 0.5 * width / ppw;
	let half_h = 0.5 * height / ppw_z;
	let height_ext_z = 1.5 * cos_pitch / sin_pitch.max(1e-4);
	let pad = 2f32;

	let min_wx = cam_wx - half_w - pad;
	let max_wx = cam_wx + half_w + pad;
	let min_wz = cam_wz - half_h - height_ext_z - pad;
	let max_wz = cam_wz + half_h + pad;

	let ([cx, cz], [span_x, span_z], shadow_size) = snap_shadow_bounds([min_wx, min_wz], [max_wx, max_wz], [ppw, ppw_z]);

	let inv_x = 1. / span_x;
	let inv_z = 1. / span_z;
	let world_to_shadow_uv = [inv_x, inv_z, 0.5 - cx * inv_x, 0.5 - cz * inv_z];
	(world_to_shadow_uv, shadow_size)
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents, Vertex)]
pub struct QuadCornerVertex {
	#[format(R32G32_SFLOAT)]
	pub corner: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents, Vertex)]
pub struct ShadowCasterInstance {
	#[format(R32G32B32_SFLOAT)]
	pub caster_pos: [f32; 3],
	#[format(R32_SFLOAT)]
	pub caster_height: f32,
	#[format(R32G32_SFLOAT)]
	pub quad_size: [f32; 2],
	#[format(R32G32_SFLOAT)]
	pub center_offset: [f32; 2],
	#[format(R32_UINT)]
	pub caster_tex_id: u32,
	#[format(R32_UINT)]
	pub receiver_h_tex_id: u32,
	#[format(R32_SFLOAT)]
	pub yaw_radians: f32,
	#[format(R32_SFLOAT)]
	pub height_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents, Vertex)]
pub struct HexTileInstance {
	#[format(R32G32_SFLOAT)]
	pub screen_pos: [f32; 2],
	#[format(R32G32B32_SFLOAT)]
	pub world_pos: [f32; 3],
	#[format(R32G32_SFLOAT)]
	pub sprite_size: [f32; 2],
	#[format(R32_SFLOAT)]
	pub yaw_radians: f32,
	#[format(R32_UINT)]
	pub albedo_tex_id: u32,
	#[format(R32_UINT)]
	pub normal_tex_id: u32,
	#[format(R32_UINT)]
	pub height_tex_id: u32,
	#[format(R32_UINT)]
	pub shadow_tex_id: u32,
	#[format(R32_UINT)]
	pub biome_mask_tex_id: u32,
	#[format(R32_UINT)]
	pub decal_slice: u32,
	#[format(R32_SFLOAT)]
	pub height_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents)]
pub struct ShadowUniforms {
	pub world_to_shadow_uv: [f32; 4],
	pub sun_dir: [f32; 3],
	pub penumbra_scale: f32,
	/// Global normalization for the shadow buffer's encoded caster height.
	pub height_scale: f32,
	pub _pad: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents)]
pub struct HexTileUniforms {
	pub view_proj_scale: [f32; 2],
	pub camera_offset: [f32; 2],
	pub world_to_shadow_uv: [f32; 4],
	pub sun_dir: [f32; 3],
	pub ambient_strength: f32,
	pub sun_color: [f32; 3],
	pub y_scale: f32,
	pub sky_ambient: [f32; 3],
	pub lighting_mode: u32,
	pub ground_ambient: [f32; 3],
	pub _pad0: u32,
	pub px_per_world: f32,
	pub sin_pitch: f32,
	/// Global normalization for the shadow buffer's encoded caster height.
	pub height_scale: f32,
	pub cos_pitch: f32,
	pub view_sin_cos: [f32; 2],
	pub biome_map_tex_id: u32,
	pub _pad1: u32,
	pub world_to_biome_uv: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents)]
pub struct ScatterUniforms {
	pub viewport_size: [u32; 2],
	pub camera_offset: [f32; 2],
	pub world_to_shadow_uv: [f32; 4],
	pub sun_dir: [f32; 3],
	pub ambient_strength: f32,
	pub sun_color: [f32; 3],
	pub y_scale: f32,
	pub sky_ambient: [f32; 3],
	pub lighting_mode: u32,
	pub ground_ambient: [f32; 3],
	pub sin_pitch: f32,
	pub rot_sin_cos: [f32; 2],
	pub tile_count: u32,
	pub view_tie: u32,
	pub px_per_world: f32,
	pub cos_pitch: f32,
	pub has_impostor_depth: u32,
	pub shadow_flags: u32,
	pub caster_rot_sin_cos: [f32; 2],
	/// Global normalization for the shadow buffer's encoded caster height.
	pub height_scale: f32,
	pub tex_lod: f32,
	pub view_sin_cos: [f32; 2],
	pub biome_map_tex_id: u32,
	pub _pad_view: u32,
	pub world_to_biome_uv: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents)]
pub struct ScatterTile {
	pub screen_pos: [f32; 2],
	pub sprite_size: [f32; 2],
	pub world_pos: [f32; 3],
	pub yaw_radians: f32,
	pub center_offset: [f32; 2],
	pub tex_size: [u32; 2],
	pub tex_ids: [u32; 4],
	pub point_offset: u32,
	pub point_count: u32,
	pub prefix_end: u32,
	pub variant_yaw: u32,
	pub biome_mask_id: u32,
	pub height_scale: f32,
	pub _pad_biome: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents)]
struct ResolveUniforms {
	scatter_size: [u32; 2],
	inv_scale: [f32; 2],
	mode: u32,
	_pad0: u32,
	_pad1: u32,
	_pad2: u32,
}

#[derive(Default)]
struct LazyYawTextures {
	meta: Option<TileMeta>,
	albedo_id: Option<u32>,
	normal_id: Option<u32>,
	height_id: Option<u32>,
	biome_mask_id: Option<u32>,
	foliage_mips: Option<Vec<(u32, u32)>>,
	shadow_ids: [Option<u32>; 6],
}

#[derive(Default)]
struct LazyTileVariant {
	caster_tex_ids: [Option<u32>; 6],
	sun_metas: [Option<TileMeta>; 6],
	yaws: [LazyYawTextures; 6],
}

impl LazyTileVariant {
	fn clear_evicted_ids(&mut self, evicted: &[bool]) {
		for slot in &mut self.caster_tex_ids {
			if let Some(id) = *slot {
				if evicted.get(id as usize).copied().unwrap_or(false) {
					*slot = None;
				}
			}
		}
		for yaw in &mut self.yaws {
			for slot in [&mut yaw.albedo_id, &mut yaw.normal_id, &mut yaw.height_id, &mut yaw.biome_mask_id] {
				if let Some(id) = *slot {
					if evicted.get(id as usize).copied().unwrap_or(false) {
						*slot = None;
					}
				}
			}
			for slot in &mut yaw.shadow_ids {
				if let Some(id) = *slot {
					if evicted.get(id as usize).copied().unwrap_or(false) {
						*slot = None;
					}
				}
			}
		}
	}
}

/// Tracks bindless texture slot usage and evicts the least-recently-used
/// non-pinned slots when the descriptor array reaches capacity.
struct TextureSlotTracker {
	pinned_count: usize,
	capacity: usize,
	last_used: Vec<u64>,
	free_slots: Vec<u32>,
	access_seq: u64,
	generation: u64,
}

impl TextureSlotTracker {
	fn new(pinned_count: usize, capacity: usize) -> Self { Self { pinned_count, capacity, last_used: vec![0; pinned_count], free_slots: Vec::new(), access_seq: 0, generation: 0 } }

	fn generation(&self) -> u64 { self.generation }

	fn bump_generation(&mut self) { self.generation += 1; }

	fn touch(&mut self, id: u32) {
		let idx = id as usize;
		if idx >= self.pinned_count && idx < self.last_used.len() {
			self.access_seq += 1;
			self.last_used[idx] = self.access_seq;
		}
	}

	/// Allocate a slot for a newly loaded texture, running LRU GC if at capacity.
	/// Returns `(slot_id, is_new_push, evicted_any)`.
	fn alloc_slot(&mut self, variants: &mut [LazyTileVariant], mut on_evict: impl FnMut(u32)) -> (u32, bool, bool) {
		if let Some(id) = self.free_slots.pop() {
			self.access_seq += 1;
			self.last_used[id as usize] = self.access_seq;
			self.generation += 1;
			return (id, false, false);
		}
		if self.last_used.len() < self.capacity {
			let id = self.last_used.len() as u32;
			self.access_seq += 1;
			self.last_used.push(self.access_seq);
			self.generation += 1;
			return (id, true, false);
		}
		self.evict_lru(variants, &mut on_evict);
		let id = self.free_slots.pop().expect("LRU GC must free at least one bindless texture slot");
		self.access_seq += 1;
		self.last_used[id as usize] = self.access_seq;
		self.generation += 1;
		(id, false, true)
	}

	fn evict_lru(&mut self, variants: &mut [LazyTileVariant], on_evict: &mut impl FnMut(u32)) {
		let mut candidates: Vec<(u64, u32)> = (self.pinned_count..self.last_used.len()).map(|i| (self.last_used[i], i as u32)).collect();
		assert!(!candidates.is_empty(), "Cannot GC bindless textures: no non-pinned slots exist (capacity={}, pinned={})", self.capacity, self.pinned_count);
		let evict_count = (self.capacity / 4).max(1).min(candidates.len());
		candidates.select_nth_unstable_by_key(evict_count - 1, |&(seq, _)| seq);
		let mut evicted = vec![false; self.last_used.len()];
		for &(_, id) in &candidates[..evict_count] {
			evicted[id as usize] = true;
			self.last_used[id as usize] = 0;
			self.free_slots.push(id);
			on_evict(id);
		}
		for variant in variants {
			variant.clear_evicted_ids(&evicted);
		}
		self.generation += 1;
	}
}

pub struct ResolvedProjTextures {
	pub albedo_id: u32,
	pub height_id: u32,
	pub meta: TileMeta,
}

#[derive(Clone, Copy)]
pub struct ResolvedTileTextures {
	pub albedo_id: u32,
	pub normal_id: u32,
	pub height_id: u32,
	pub shadow_id: u32,
	pub biome_mask_id: u32,
	pub meta: TileMeta,
}

pub const WATER_VARIANT_INDEX: usize = 0;
pub const FULL_LAND_VARIANTS: [usize; 4] = [1, 269, 270, 271];
pub const BAB_VARIANT_START: usize = 71;
pub const BAB_VARIANT_COUNT: usize = 198;
pub const DEBUG_VARIANT_INDEX: usize = 272;
pub const SLOPE_VARIANT_START: usize = 273;
pub const SLOPE_VARIANT_COUNT: usize = 12;
pub const FEATURE_VARIANT_START: usize = 285;
pub const ACACIA_FEATURE_START: usize = 285;
pub const ACACIA_FEATURE_COUNT: usize = 7;
pub const MANGROVE_FEATURE_START: usize = 292;
pub const MANGROVE_FEATURE_COUNT: usize = 6;
pub const MANGROVE_BUSH_FEATURE_START: usize = 298;
pub const MANGROVE_BUSH_FEATURE_COUNT: usize = 4;
pub const MANGROVE_ISLET_FEATURE_START: usize = 302;
pub const MANGROVE_ISLET_FEATURE_COUNT: usize = 3;
pub const SCRUB_TREE_FEATURE_START: usize = 305;
pub const SCRUB_TREE_FEATURE_COUNT: usize = 4;
pub const DEADWOOD_FEATURE_START: usize = 309;
pub const DEADWOOD_FEATURE_COUNT: usize = 4;
pub const TUSSOCK_FEATURE_START: usize = 313;
pub const TUSSOCK_FEATURE_COUNT: usize = 4;
pub const SALICORNIA_MAT_FEATURE_START: usize = 317;
pub const SALICORNIA_MAT_FEATURE_COUNT: usize = 4;
pub const PALM_FEATURE_START: usize = 321;
pub const PALM_FEATURE_COUNT: usize = 4;
pub const FEVER_TREE_FEATURE_START: usize = 325;
pub const FEVER_TREE_FEATURE_COUNT: usize = 4;
pub const BAOBAB_FEATURE_START: usize = 329;
pub const BAOBAB_FEATURE_COUNT: usize = 4;
pub const ALGAE_FEATURE_START: usize = 333;
pub const ALGAE_FEATURE_COUNT: usize = 6;
pub const UNDERWATER_ROCK_FEATURE_START: usize = 339;
pub const UNDERWATER_ROCK_FEATURE_COUNT: usize = 3;
pub const FISH_SCHOOL_FEATURE_START: usize = 342;
pub const FISH_SCHOOL_FEATURE_COUNT: usize = 2;
pub const SEA_TURTLE_FEATURE_START: usize = 344;
pub const SEA_TURTLE_FEATURE_COUNT: usize = 3;

pub const TILE_VARIANT_DIRS: [&str; 347] = [
	"db_01_full_water",
	"db_02_full_land",
	"db_03_half_plane",
	"db_04_convex_coast",
	"db_05_concave_bay",
	"db_06_straight_channel",
	"db_07_land_tongue",
	"db_08_water_pocket",
	"db_09_land_corner_nick",
	"db_10_convex_bevel",
	"db_11_half_plane_nick_left",
	"db_12_half_plane_nick_right",
	"db_13_concave_bay_nick",
	"db_14_dogleg_left",
	"db_15_dogleg_right",
	"db_16_angled_cove_left",
	"db_17_angled_cove_right",
	"db_18_bifurcation_left",
	"db_19_bifurcation_right",
	"db_20_double_bends",
	"db_21_birdsfoot_delta",
	"db_22_bend120",
	"db_23_half_plane_nick_both",
	"db_24_half_plane_bevel_left",
	"db_25_half_plane_bevel_right",
	"db_26_half_plane_bevel_both",
	"db_27_concave_bay_bevel_left",
	"db_28_concave_bay_bevel_right",
	"db_29_concave_bay_bevel_both",
	"db_30_convex_coast_bevel_left",
	"db_31_convex_coast_bevel_right",
	"db_32_convex_coast_bevel_both",
	"db_33_water_pocket_bevel_left",
	"db_34_water_pocket_bevel_right",
	"db_35_water_pocket_bevel_both",
	"db_36_bend120_bevel_v01",
	"db_37_bend120_bevel_v02",
	"db_38_bend120_bevel_v03",
	"db_39_bend120_bevel_v04",
	"db_40_bend120_bevel_v07",
	"db_41_bend120_bevel_v33",
	"db_42_bend120_bevel_v35",
	"db_43_double_bends_bevel_v48",
	"db_44_dogleg_right_bevel_v12",
	"db_45_dogleg_right_bevel_v28",
	"db_46_dogleg_right_bevel_v52",
	"db_47_dogleg_right_bevel_v06",
	"db_48_dogleg_right_bevel_v14",
	"db_49_dogleg_right_bevel_v30",
	"db_50_bifurcation_left_bevel_v24",
	"db_51_bifurcation_left_bevel_v28",
	"db_52_bifurcation_left_bevel_v48",
	"db_53_bifurcation_left_bevel_v56",
	"db_54_bifurcation_left_bevel_v18",
	"db_55_dogleg_left_bevel_v56",
	"db_56_dogleg_left_bevel_v57",
	"db_57_dogleg_left_bevel_v28",
	"db_58_straight_channel_bevel_v22",
	"db_59_straight_channel_bevel_v26",
	"db_60_straight_channel_bevel_v58",
	"db_61_straight_channel_bevel_v31",
	"db_62_land_tongue_bevel_v55",
	"db_63_land_tongue_bevel_v59",
	"db_64_land_tongue_bevel_v63",
	"db_65_straight_channel_bevel_all",
	"db_66_dogleg_left_bevel_all",
	"db_67_dogleg_right_bevel_all",
	"db_68_bifurcation_left_bevel_all",
	"db_69_double_bends_bevel_all",
	"db_70_birdsfoot_delta_bevel_all",
	"db_71_bend120_bevel_all",
	"bab_01",
	"bab_02",
	"bab_03",
	"bab_25",
	"bab_25m",
	"bab_31",
	"bab_04",
	"bab_05",
	"bab_06",
	"bab_23",
	"bab_07",
	"bab_07m",
	"bab_08",
	"bab_09",
	"bab_10",
	"bab_10m",
	"bab_19",
	"bab_19m",
	"bab_27",
	"bab_30",
	"bab_32",
	"bab_11",
	"bab_11m",
	"bab_12",
	"bab_12m",
	"bab_13",
	"bab_14",
	"bab_15",
	"bab_20",
	"bab_20m",
	"bab_22",
	"bab_22m",
	"bab_26",
	"bab_26m",
	"bab_16",
	"bab_16m",
	"bab_17",
	"bab_18",
	"bab_18m",
	"bab_21",
	"bab_21m",
	"bab_24",
	"bab_24m",
	"bab_28",
	"bab_33",
	"bab_33m",
	"bab_34",
	"bab_34m",
	"bab_35",
	"bab_36",
	"bab_37",
	"bab_38",
	"bab_39",
	"bab_40",
	"bab_41",
	"bab_42",
	"bab_43",
	"bab_44",
	"bab_45",
	"bab_46",
	"bab_47",
	"bab_48",
	"bab_49",
	"bab_50",
	"bab_51",
	"bab_52",
	"bab_53",
	"bab_54",
	"bab_55",
	"bab_56",
	"bab_57",
	"bab_58",
	"bab_59",
	"bab_60",
	"bab_61",
	"bab_62",
	"bab_63",
	"bab_64",
	"bab_65",
	"bab_66",
	"bab_67",
	"bab_68",
	"bab_69",
	"bab_70",
	"bab_71",
	"bab_72",
	"bab_73",
	"bab_74",
	"bab_75",
	"bab_76",
	"bab_77",
	"bab_78",
	"bab_79",
	"bab_80",
	"bab_81",
	"bab_82",
	"bab_83",
	"bab_84",
	"bab_85",
	"bab_86",
	"bab_87",
	"bab_88",
	"bab_89",
	"bab_90",
	"bab_91",
	"bab_92",
	"bab_93",
	"bab_94",
	"bab_95",
	"bab_96",
	"bab_97",
	"bab_98",
	"bab_99",
	"bab_100",
	"bab_101",
	"bab_102",
	"bab_103",
	"bab_104",
	"bab_105",
	"bab_106",
	"bab_107",
	"bab_108",
	"bab_109",
	"bab_110",
	"bab_111",
	"bab_112",
	"bab_113",
	"bab_114",
	"bab_115",
	"bab_116",
	"bab_117",
	"bab_118",
	"bab_119",
	"bab_120",
	"bab_121",
	"bab_122",
	"bab_123",
	"bab_124",
	"bab_125",
	"bab_126",
	"bab_127",
	"bab_128",
	"bab_129",
	"bab_130",
	"bab_131",
	"bab_132",
	"bab_133",
	"bab_134",
	"bab_135",
	"bab_136",
	"bab_137",
	"bab_138",
	"bab_139",
	"bab_140",
	"bab_141",
	"bab_142",
	"bab_143",
	"bab_144",
	"bab_145",
	"bab_146",
	"bab_147",
	"bab_148",
	"bab_149",
	"bab_150",
	"bab_151",
	"bab_152",
	"bab_153",
	"bab_154",
	"bab_155",
	"bab_156",
	"bab_157",
	"bab_158",
	"bab_159",
	"bab_160",
	"bab_161",
	"bab_162",
	"bab_163",
	"bab_164",
	"bab_165",
	"bab_166",
	"bab_167",
	"bab_168",
	"bab_169",
	"bab_170",
	"bab_171",
	"bab_172",
	"bab_173",
	"bab_174",
	"bab_175",
	"bab_176",
	"bab_177",
	"bab_178",
	"bab_179",
	"bab_180",
	"bab_181",
	"bab_182",
	"bab_183",
	"bab_184",
	"db_02b_full_land_grove",
	"db_02d_full_land_meadow",
	"db_02c_full_land_tallgrass",
	"debug_tile",
	"slope_01_half_plane",
	"slope_02_concave_bay",
	"slope_03_convex_ridge",
	"slope_04_low_pocket",
	"slope_05_bend120",
	"slope_06_double_bends",
	"slope_07_bifurcation_left",
	"slope_08_dogleg_right",
	"slope_09_birdsfoot",
	"slope_10_straight_channel",
	"slope_11_dogleg_left",
	"slope_12_high_tongue",
	"features/vachellia_tortilis_01",
	"features/vachellia_tortilis_02",
	"features/vachellia_tortilis_03",
	"features/vachellia_tortilis_04",
	"features/vachellia_tortilis_05",
	"features/vachellia_tortilis_06",
	"features/vachellia_tortilis_07",
	"features/mangrove_01",
	"features/mangrove_02",
	"features/mangrove_03",
	"features/mangrove_04",
	"features/mangrove_05",
	"features/mangrove_06",
	"features/mangrove_bush_01",
	"features/mangrove_bush_02",
	"features/mangrove_bush_03",
	"features/mangrove_bush_04",
	"features/mangrove_islet_01",
	"features/mangrove_islet_02",
	"features/mangrove_islet_03",
	"features/scrub_tree_01",
	"features/scrub_tree_02",
	"features/scrub_tree_03",
	"features/scrub_tree_04",
	"features/deadwood_01",
	"features/deadwood_02",
	"features/deadwood_03",
	"features/deadwood_04",
	"features/tussock_01",
	"features/tussock_02",
	"features/tussock_03",
	"features/tussock_04",
	"features/salicornia_mat_01",
	"features/salicornia_mat_02",
	"features/salicornia_mat_03",
	"features/salicornia_mat_04",
	"features/coastal_palm_01",
	"features/coastal_palm_02",
	"features/coastal_palm_03",
	"features/coastal_palm_04",
	"features/fever_tree_01",
	"features/fever_tree_02",
	"features/fever_tree_03",
	"features/fever_tree_04",
	"features/baobab_01",
	"features/baobab_02",
	"features/baobab_03",
	"features/baobab_04",
	"features/algae_01",
	"features/algae_02",
	"features/algae_03",
	"features/algae_04",
	"features/algae_05",
	"features/algae_06",
	"features/underwater_rock_01",
	"features/underwater_rock_02",
	"features/underwater_rock_03",
	"features/fish_school_01",
	"features/fish_school_02",
	"features/sea_turtle_01",
	"features/sea_turtle_02",
	"features/sea_turtle_03",
];

struct ScatterBuffers {
	extent: [u32; 2],
	buf: Subbuffer<[u32]>,
	depth_buf: Option<Subbuffer<[u32]>>,
}

struct CachedCasterShadow {
	cov_min_wx: f32,
	cov_max_wx: f32,
	cov_min_wz: f32,
	cov_max_wz: f32,
	world_to_shadow_uv: [f32; 4],
	shadow_size: [u32; 2],
	view_angle_bits: u32,
	sun_dir_bits: [u32; 3],
	px_per_world_bits: u32,
	scene_key: u64,
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents)]
pub struct WaterPlaneUniforms {
	pub view_proj: [[f32; 4]; 4],
	pub glb_to_world: f32,
	pub use_world_y_depth: u32,
	pub sin_pitch: f32,
	pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents, Vertex)]
pub struct WaterPlaneInstance {
	#[format(R32G32B32_SFLOAT)]
	pub world_pos: [f32; 3],
	#[format(R32_SFLOAT)]
	pub yaw_radians: f32,
	#[format(R32G32B32A32_SFLOAT)]
	pub fan_y_0: [f32; 4],
	#[format(R32G32B32_SFLOAT)]
	pub fan_y_1: [f32; 3],
}

pub struct HexRenderer {
	shadow_pipeline: Arc<GraphicsPipeline>,
	hex_pipeline: Arc<GraphicsPipeline>,
	scatter_pipeline: Arc<ComputePipeline>,
	scatter_depth_pipeline: Arc<ComputePipeline>,
	scatter_accum_pipeline: Arc<ComputePipeline>,
	resolve_pipeline: Arc<GraphicsPipeline>,
	water_pipeline: Arc<GraphicsPipeline>,
	quad_vb: Subbuffer<[QuadCornerVertex]>,
	quad_ib: Subbuffer<[u16]>,
	shadow_sampler: Arc<Sampler>,
	shadow_buffer: RefCell<Arc<ImageView>>,
	dummy_depth: Arc<ImageView>,
	depth_buffer: RefCell<Option<Arc<ImageView>>>,
	water_depth_copy: RefCell<Option<Arc<ImageView>>>,
	scatter_buffers: RefCell<Option<ScatterBuffers>>,
	cached_shadow_set1: RefCell<Option<(u64, Arc<DescriptorSet>)>>,
	cached_hex_set1: RefCell<Option<((u64, usize), Arc<DescriptorSet>)>>,
	cached_scatter_set1: RefCell<Option<((u64, usize, usize), Arc<DescriptorSet>)>>,
	cached_caster_shadow: RefCell<Option<CachedCasterShadow>>,
	foliage_points_cpu: Vec<u32>,
	foliage_points_buf: RefCell<Option<Subbuffer<[u32]>>>,
	foliage_buf_dirty: std::cell::Cell<bool>,
	asset_root: PathBuf,
	skip_clear: bool,
	textures: Vec<Arc<ImageView>>,
	slot_tracker: TextureSlotTracker,
	biome_map_tex_id: u32,
	world_to_biome_uv: [f32; 4],
	swale_decal_tex_ids: Vec<u32>,
	mud_decal_tex_ids: Vec<u32>,
	turf_decal_tex_ids: Vec<u32>,
	seagrass_decal_tex_ids: Vec<u32>,
	decal_buf: Subbuffer<[GroundDecal]>,
	decal_index_buf: Subbuffer<[u32]>,
	variants: Vec<LazyTileVariant>,
	water_planes: Vec<Option<[f32; 7]>>,
	align_y_offset: f32,
	pub pitch: f32,
	pub sun_elev: f32,
	pub debug_sun_elev: f32,
	pub height_scale: f32,
	height_scales: Vec<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct TileMeta {
	pub width: u32,
	pub height: u32,
	pub base_resolution: u32,
	pub center_offset_px: [f32; 2],
}

impl Default for TileMeta {
	fn default() -> Self { Self { width: 512, height: 512, base_resolution: 512, center_offset_px: [0., 0.] } }
}

fn parse_foliage_bin(bytes: &[u8], dst: &mut Vec<u32>) -> Result<Vec<(u32, u32)>> {
	if bytes.len() < 8 || &bytes[0..4] != b"FOL1" {
		return Err("Invalid foliage bin header".into());
	}
	let mip_count = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
	let table_end = 8 + mip_count * 8;
	if bytes.len() < table_end {
		return Err("Truncated foliage bin mip table".into());
	}
	let base_offset = dst.len() as u32;
	let mut mips = Vec::with_capacity(mip_count);
	for m in 0..mip_count {
		let off = 8 + m * 8;
		let rel_offset = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
		let count = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
		mips.push((base_offset + rel_offset, count));
	}
	for chunk in bytes[table_end..].chunks_exact(4) {
		dst.push(u32::from_le_bytes(chunk.try_into().unwrap()));
	}
	Ok(mips)
}

fn read_glb_json(path: &Path) -> Option<serde_json::Value> {
	use std::io::Read;
	let mut f = std::fs::File::open(path).ok()?;
	let mut hdr = [0u8; 20];
	f.read_exact(&mut hdr).ok()?;
	let magic = u32::from_le_bytes(hdr[0..4].try_into().ok()?);
	let version = u32::from_le_bytes(hdr[4..8].try_into().ok()?);
	let json_len = u32::from_le_bytes(hdr[12..16].try_into().ok()?) as usize;
	let json_type = u32::from_le_bytes(hdr[16..20].try_into().ok()?);
	if magic != 0x4654_6C67 || version != 2 || json_type != 0x4E4F_534A || json_len > 16 * 1024 * 1024 {
		return None;
	}
	let mut json_buf = vec![0u8; json_len];
	f.read_exact(&mut json_buf).ok()?;
	serde_json::from_slice(&json_buf).ok()
}

fn read_glb_water_plane(json: &serde_json::Value) -> Option<[f32; 7]> {
	let arr = json.get("asset")?.get("extras")?.get("water_plane")?.get("fan_y")?.as_array()?;
	if arr.len() != 7 {
		return None;
	}
	let mut out = [0f32; 7];
	for (i, v) in arr.iter().enumerate() {
		out[i] = v.as_f64()? as f32;
	}
	Some(out)
}

fn read_glb_align_y_offset(json: &serde_json::Value) -> Option<f32> {
	json.get("asset")?.get("extras")?.get("align_y_offset")?.as_f64().map(|v| v as f32)
}

fn load_tile_meta_or_default(path: &Path) -> TileMeta {
	let Ok(text) = std::fs::read_to_string(path) else {
		return TileMeta::default();
	};
	let mut meta = TileMeta::default();
	for line in text.lines() {
		let line = line.trim().trim_end_matches(',');
		if let Some(val) = line.strip_prefix("\"width\":") {
			if let Ok(v) = val.trim().parse::<u32>() {
				meta.width = v;
			}
		} else if let Some(val) = line.strip_prefix("\"height\":") {
			if let Ok(v) = val.trim().parse::<u32>() {
				meta.height = v;
			}
		} else if let Some(val) = line.strip_prefix("\"base_resolution\":") {
			if let Ok(v) = val.trim().parse::<u32>() {
				meta.base_resolution = v;
			}
		}
	}
	if let Some(start) = text.find("\"center_offset_px\":") {
		let rest = &text[start..];
		if let (Some(l), Some(r)) = (rest.find('['), rest.find(']')) {
			let inner = &rest[l + 1..r];
			let nums: Vec<f32> = inner.split(',').filter_map(|s| s.trim().parse::<f32>().ok()).collect();
			if nums.len() == 2 {
				meta.center_offset_px = [nums[0], nums[1]];
			}
		}
	}
	meta
}

shader!(shadow_pass);
shader!(hex_tile);

fn load_spv_module(device: &Arc<Device>, bytes: &[u8]) -> Result<Arc<ShaderModule>> {
	let words = bytes_to_words(bytes)?;
	unsafe { Ok(ShaderModule::new(device, &ShaderModuleCreateInfo::new(&words))?) }
}

fn upload_2d_texture(context: &Context, commands: &mut Commands, format: Format, width: u32, height: u32, bytes: &[u8]) -> Result<Arc<ImageView>> {
	let image = Image::new(
		&context.memory_allocator,
		&ImageCreateInfo { image_type: ImageType::Dim2d, format, extent: [width.max(1), height.max(1), 1], usage: ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED, ..default() },
		&default(),
	)?;
	let staging = from_slice(context, BufferUsage::TRANSFER_SRC, bytes)?;
	commands.copy_buffer_to_image(CopyBufferToImageInfo::new(staging, image.clone()))?;
	Ok(ImageView::new_default(&image)?)
}

fn create_solid_texture(context: &Context, commands: &mut Commands, format: Format, bytes: &[u8]) -> Result<Arc<ImageView>> { upload_2d_texture(context, commands, format, 1, 1, bytes) }

fn load_texture_or_fallback(context: &Context, commands: &mut Commands, path: &Path, fallback_format: Format, fallback_bytes: &[u8]) -> Result<Arc<ImageView>> {
	if path.exists() { ktx2_loader::load_ktx2(context, commands, path) } else { create_solid_texture(context, commands, fallback_format, fallback_bytes) }
}

fn create_set_layouts(device: &Arc<Device>, include_shadow_buffer: bool) -> Result<[Arc<DescriptorSetLayout>; 2]> {
	let set0 = DescriptorSetLayout::new(device, &DescriptorSetLayoutCreateInfo {
		bindings: &[DescriptorSetLayoutBinding { stages: ShaderStages::VERTEX | ShaderStages::FRAGMENT, ..DescriptorSetLayoutBinding::new(DescriptorType::UniformBuffer) }],
		..default()
	})?;

	let mut set1_bindings = vec![
		DescriptorSetLayoutBinding { binding: 0, descriptor_count: MAX_BINDLESS_TEXTURES, stages: ShaderStages::FRAGMENT, ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage) },
		DescriptorSetLayoutBinding { binding: 1, stages: ShaderStages::FRAGMENT, ..DescriptorSetLayoutBinding::new(DescriptorType::Sampler) },
	];

	if include_shadow_buffer {
		set1_bindings.push(DescriptorSetLayoutBinding { binding: 2, stages: ShaderStages::FRAGMENT, ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage) });
		set1_bindings.push(DescriptorSetLayoutBinding { binding: 3, stages: ShaderStages::FRAGMENT, ..DescriptorSetLayoutBinding::new(DescriptorType::StorageBuffer) });
		set1_bindings.push(DescriptorSetLayoutBinding { binding: 4, stages: ShaderStages::FRAGMENT, ..DescriptorSetLayoutBinding::new(DescriptorType::StorageBuffer) });
	}

	let set1 = DescriptorSetLayout::new(device, &DescriptorSetLayoutCreateInfo { bindings: &set1_bindings, ..default() })?;

	Ok([set0, set1])
}

impl HexRenderer {
	pub fn new(context: &Context, commands: &mut Commands, asset_root: &Path, skip_clear: bool) -> Result<Self> {
		let device = &context.device;
		check_bindless_limits(device)?;

		let shadow_module = shadow_pass::Shader::load(device)?;
		let hex_module = hex_tile::Shader::load(device)?;

		let shadow_vs = shadow_module.entry_point("vertex").unwrap();
		let shadow_fs = shadow_module.entry_point("fragment").unwrap();
		let shadow_stages = [PipelineShaderStageCreateInfo::new(&shadow_vs), PipelineShaderStageCreateInfo::new(&shadow_fs)];
		let shadow_set_layouts = create_set_layouts(device, false)?;
		let shadow_layout = PipelineLayout::new(device, &PipelineLayoutCreateInfo { set_layouts: &[&shadow_set_layouts[0], &shadow_set_layouts[1]], push_constant_ranges: &[] as &[PushConstantRange], ..default() })?;
		let shadow_vertex_input = [QuadCornerVertex::per_vertex(), ShadowCasterInstance::per_instance()].definition(&shadow_vs)?;

		let shadow_pipeline = GraphicsPipeline::new(device, None, &GraphicsPipelineCreateInfo {
			stages: &shadow_stages,
			vertex_input_state: Some(&shadow_vertex_input),
			input_assembly_state: Some(&InputAssemblyState { topology: PrimitiveTopology::TriangleList, ..default() }),
			viewport_state: Some(&default()),
			rasterization_state: Some(&RasterizationState { cull_mode: CullMode::None, ..default() }),
			multisample_state: Some(&MultisampleState::default()),
			color_blend_state: Some(&ColorBlendState {
				attachments: &[ColorBlendAttachmentState {
					blend: Some(AttachmentBlend {
						color_blend_op: BlendOp::Max,
						src_color_blend_factor: BlendFactor::One,
						dst_color_blend_factor: BlendFactor::One,
						alpha_blend_op: BlendOp::Max,
						src_alpha_blend_factor: BlendFactor::One,
						dst_alpha_blend_factor: BlendFactor::One,
					}),
					..default()
				}],
				..default()
			}),
			dynamic_state: &[DynamicState::Viewport],
			subpass: Some((&PipelineRenderingCreateInfo { color_attachment_formats: &[Some(SHADOW_FORMAT)], ..default() }).into()),
			..GraphicsPipelineCreateInfo::new(&shadow_layout)
		})?;

		let hex_vs = hex_module.entry_point("vertex").unwrap();
		let hex_fs = hex_module.entry_point("fragment").unwrap();
		let hex_stages = [PipelineShaderStageCreateInfo::new(&hex_vs), PipelineShaderStageCreateInfo::new(&hex_fs)];
		let hex_set_layouts = create_set_layouts(device, true)?;
		let hex_layout = PipelineLayout::new(device, &PipelineLayoutCreateInfo { set_layouts: &[&hex_set_layouts[0], &hex_set_layouts[1]], push_constant_ranges: &[] as &[PushConstantRange], ..default() })?;
		let hex_vertex_input = [QuadCornerVertex::per_vertex(), HexTileInstance::per_instance()].definition(&hex_vs)?;

		let hex_pipeline = GraphicsPipeline::new(device, None, &GraphicsPipelineCreateInfo {
			stages: &hex_stages,
			vertex_input_state: Some(&hex_vertex_input),
			input_assembly_state: Some(&InputAssemblyState { topology: PrimitiveTopology::TriangleList, ..default() }),
			viewport_state: Some(&default()),
			rasterization_state: Some(&RasterizationState { cull_mode: CullMode::None, ..default() }),
			multisample_state: Some(&MultisampleState::default()),
			depth_stencil_state: Some(&DepthStencilState { depth: Some(DepthState { write_enable: true, compare_op: CompareOp::LessOrEqual }), ..default() }),
			color_blend_state: Some(&ColorBlendState { attachments: &[ColorBlendAttachmentState { blend: Some(AttachmentBlend::alpha()), ..default() }], ..default() }),
			dynamic_state: &[DynamicState::Viewport],
			subpass: Some((&PipelineRenderingCreateInfo { color_attachment_formats: &[Some(context.format)], depth_attachment_format: Some(Format::D32_SFLOAT_S8_UINT), stencil_attachment_format: Some(Format::D32_SFLOAT_S8_UINT), ..default() }).into()),
			..GraphicsPipelineCreateInfo::new(&hex_layout)
		})?;

		let scatter_module = load_spv_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/scatter.spv")))?;
		let scatter_cs = scatter_module.entry_point("scatter_main").unwrap();
		let scatter_depth_cs = scatter_module.entry_point("scatter_depth").unwrap();
		let scatter_accum_cs = scatter_module.entry_point("scatter_accum").unwrap();
		let scatter_set0 = DescriptorSetLayout::new(device, &DescriptorSetLayoutCreateInfo {
			bindings: &[
				DescriptorSetLayoutBinding { binding: 0, stages: ShaderStages::COMPUTE, ..DescriptorSetLayoutBinding::new(DescriptorType::UniformBuffer) },
				DescriptorSetLayoutBinding { binding: 1, stages: ShaderStages::COMPUTE, ..DescriptorSetLayoutBinding::new(DescriptorType::StorageBuffer) },
				DescriptorSetLayoutBinding { binding: 2, stages: ShaderStages::COMPUTE, ..DescriptorSetLayoutBinding::new(DescriptorType::StorageBuffer) },
				DescriptorSetLayoutBinding { binding: 3, stages: ShaderStages::COMPUTE, ..DescriptorSetLayoutBinding::new(DescriptorType::StorageBuffer) },
				DescriptorSetLayoutBinding { binding: 4, stages: ShaderStages::COMPUTE, ..DescriptorSetLayoutBinding::new(DescriptorType::StorageBuffer) },
				DescriptorSetLayoutBinding { binding: 5, stages: ShaderStages::COMPUTE, ..DescriptorSetLayoutBinding::new(DescriptorType::StorageBuffer) },
			],
			..default()
		})?;
		let scatter_set1 = DescriptorSetLayout::new(device, &DescriptorSetLayoutCreateInfo {
			bindings: &[
				DescriptorSetLayoutBinding { binding: 0, descriptor_count: MAX_BINDLESS_TEXTURES, stages: ShaderStages::COMPUTE, ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage) },
				DescriptorSetLayoutBinding { binding: 1, stages: ShaderStages::COMPUTE, ..DescriptorSetLayoutBinding::new(DescriptorType::Sampler) },
				DescriptorSetLayoutBinding { binding: 2, stages: ShaderStages::COMPUTE, ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage) },
				DescriptorSetLayoutBinding { binding: 3, stages: ShaderStages::COMPUTE, ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage) },
			],
			..default()
		})?;
		let scatter_layout = PipelineLayout::new(device, &PipelineLayoutCreateInfo { set_layouts: &[&scatter_set0, &scatter_set1], push_constant_ranges: &[] as &[PushConstantRange], ..default() })?;
		let scatter_pipeline = ComputePipeline::new(device, None, &ComputePipelineCreateInfo::new(PipelineShaderStageCreateInfo::new(&scatter_cs), &scatter_layout))?;
		let scatter_depth_pipeline = ComputePipeline::new(device, None, &ComputePipelineCreateInfo::new(PipelineShaderStageCreateInfo::new(&scatter_depth_cs), &scatter_layout))?;
		let scatter_accum_pipeline = ComputePipeline::new(device, None, &ComputePipelineCreateInfo::new(PipelineShaderStageCreateInfo::new(&scatter_accum_cs), &scatter_layout))?;

		let resolve_module = load_spv_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/scatter_resolve.spv")))?;
		let resolve_vs = resolve_module.entry_point("vertex").unwrap();
		let resolve_fs = resolve_module.entry_point("fragment").unwrap();
		let resolve_stages = [PipelineShaderStageCreateInfo::new(&resolve_vs), PipelineShaderStageCreateInfo::new(&resolve_fs)];
		let resolve_set0 = DescriptorSetLayout::new(device, &DescriptorSetLayoutCreateInfo {
			bindings: &[DescriptorSetLayoutBinding { binding: 0, stages: ShaderStages::FRAGMENT, ..DescriptorSetLayoutBinding::new(DescriptorType::UniformBuffer) }, DescriptorSetLayoutBinding {
				binding: 1,
				stages: ShaderStages::FRAGMENT,
				..DescriptorSetLayoutBinding::new(DescriptorType::StorageBuffer)
			}],
			..default()
		})?;
		let resolve_layout = PipelineLayout::new(device, &PipelineLayoutCreateInfo { set_layouts: &[&resolve_set0], push_constant_ranges: &[] as &[PushConstantRange], ..default() })?;
		let resolve_vertex_input = VertexInputState::new();
		let resolve_pipeline = GraphicsPipeline::new(device, None, &GraphicsPipelineCreateInfo {
			stages: &resolve_stages,
			vertex_input_state: Some(&resolve_vertex_input),
			input_assembly_state: Some(&InputAssemblyState { topology: PrimitiveTopology::TriangleList, ..default() }),
			viewport_state: Some(&default()),
			rasterization_state: Some(&RasterizationState { cull_mode: CullMode::None, ..default() }),
			multisample_state: Some(&MultisampleState::default()),
			color_blend_state: Some(&ColorBlendState { attachments: &[ColorBlendAttachmentState { blend: Some(AttachmentBlend::alpha()), ..default() }], ..default() }),
			dynamic_state: &[DynamicState::Viewport],
			subpass: Some((&PipelineRenderingCreateInfo { color_attachment_formats: &[Some(context.format)], ..default() }).into()),
			..GraphicsPipelineCreateInfo::new(&resolve_layout)
		})?;

		let water_module = load_spv_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/water_plane.spv")))?;
		let water_vs = water_module.entry_point("vs_main").unwrap();
		let water_fs = water_module.entry_point("fs_main").unwrap();
		let water_stages = [PipelineShaderStageCreateInfo::new(&water_vs), PipelineShaderStageCreateInfo::new(&water_fs)];
		let water_set0 = DescriptorSetLayout::new(device, &DescriptorSetLayoutCreateInfo {
			bindings: &[
				DescriptorSetLayoutBinding { binding: 0, stages: ShaderStages::VERTEX | ShaderStages::FRAGMENT, ..DescriptorSetLayoutBinding::new(DescriptorType::UniformBuffer) },
				DescriptorSetLayoutBinding { binding: 1, stages: ShaderStages::FRAGMENT, ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage) },
			],
			..default()
		})?;
		let water_layout = PipelineLayout::new(device, &PipelineLayoutCreateInfo { set_layouts: &[&water_set0], push_constant_ranges: &[] as &[PushConstantRange], ..default() })?;
		let water_vi = [WaterPlaneInstance::per_instance()].definition(&water_vs)?;
		let water_stencil = StencilOpState {
			ops: StencilOps { fail_op: StencilOp::Keep, pass_op: StencilOp::Replace, depth_fail_op: StencilOp::Keep, compare_op: CompareOp::NotEqual },
			compare_mask: 0xff,
			write_mask: 0xff,
			reference: 1,
		};
		let water_pipeline = GraphicsPipeline::new(device, None, &GraphicsPipelineCreateInfo {
			stages: &water_stages,
			vertex_input_state: Some(&water_vi),
			input_assembly_state: Some(&InputAssemblyState { topology: PrimitiveTopology::TriangleList, ..default() }),
			viewport_state: Some(&default()),
			rasterization_state: Some(&RasterizationState { cull_mode: CullMode::None, ..default() }),
			multisample_state: Some(&MultisampleState::default()),
			depth_stencil_state: Some(&DepthStencilState { depth: Some(DepthState { write_enable: true, compare_op: CompareOp::Less }), stencil: Some(StencilState { front: water_stencil, back: water_stencil }), ..default() }),
			color_blend_state: Some(&ColorBlendState { attachments: &[ColorBlendAttachmentState { blend: Some(AttachmentBlend::alpha()), ..default() }], ..default() }),
			dynamic_state: &[DynamicState::Viewport],
			subpass: Some((&PipelineRenderingCreateInfo { color_attachment_formats: &[Some(context.format)], depth_attachment_format: Some(Format::D32_SFLOAT_S8_UINT), stencil_attachment_format: Some(Format::D32_SFLOAT_S8_UINT), ..default() }).into()),
			..GraphicsPipelineCreateInfo::new(&water_layout)
		})?;

		let quad_vb = from_iter(context, BufferUsage::VERTEX_BUFFER, [
			QuadCornerVertex { corner: [-0.5, -0.5] },
			QuadCornerVertex { corner: [0.5, -0.5] },
			QuadCornerVertex { corner: [-0.5, 0.5] },
			QuadCornerVertex { corner: [0.5, 0.5] },
		])?;
		let quad_ib = from_iter(context, BufferUsage::INDEX_BUFFER, [0u16, 1, 2, 2, 1, 3])?;

		let shadow_sampler = Sampler::new(device, &SamplerCreateInfo {
			mag_filter: Filter::Linear,
			min_filter: Filter::Linear,
			mipmap_mode: SamplerMipmapMode::Linear,
			address_mode: [SamplerAddressMode::ClampToEdge; 3],
			min_lod: 0.,
			max_lod: None,
			..default()
		})?;

		let shadow_image = Image::new(
			&context.memory_allocator,
			&ImageCreateInfo { image_type: ImageType::Dim2d, format: SHADOW_FORMAT, extent: [MIN_SHADOW_MAP_SIZE, MIN_SHADOW_MAP_SIZE, 1], usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::SAMPLED, ..default() },
			&default(),
		)?;
		let shadow_buffer = RefCell::new(ImageView::new_default(&shadow_image)?);

		let fallback_tex = create_solid_texture(context, commands, Format::R8G8B8A8_UNORM, &[0, 0, 0, 0])?;
		let biome_map_tex = create_solid_texture(context, commands, Format::R8G8B8A8_UNORM, &[128, 0, 0, 255])?;
		let biome_map_tex_id = 1u32;
		let mut textures = vec![fallback_tex, biome_map_tex];
		let mut swale_decal_tex_ids = Vec::with_capacity(2);
		for seed in [0x5A1E_A001u64, 0x5A1E_B002u64] {
			let rgba = generate_swale_decal_rgba(256, 256, seed);
			let view = upload_2d_texture(context, commands, Format::R8G8B8A8_SRGB, 256, 256, &rgba)?;
			let id = textures.len() as u32;
			textures.push(view);
			swale_decal_tex_ids.push(id);
		}
		let mut mud_decal_tex_ids = Vec::with_capacity(2);
		for seed in [0xE0D1_A001u64, 0xE0D1_B002u64] {
			let rgba = generate_mangrove_mud_decal_rgba(256, 256, seed);
			let view = upload_2d_texture(context, commands, Format::R8G8B8A8_SRGB, 256, 256, &rgba)?;
			let id = textures.len() as u32;
			textures.push(view);
			mud_decal_tex_ids.push(id);
		}
		let mut turf_decal_tex_ids = Vec::with_capacity(2);
		for seed in [0x70AF_A001u64, 0x70AF_B002u64] {
			let rgba = generate_turf_algae_decal_rgba(256, 256, seed);
			let view = upload_2d_texture(context, commands, Format::R8G8B8A8_SRGB, 256, 256, &rgba)?;
			let id = textures.len() as u32;
			textures.push(view);
			turf_decal_tex_ids.push(id);
		}
		let mut seagrass_decal_tex_ids = Vec::with_capacity(2);
		for seed in [0x5EA6_A001u64, 0x5EA6_B002u64] {
			let rgba = generate_seagrass_decal_rgba(256, 256, seed);
			let view = upload_2d_texture(context, commands, Format::R8G8B8A8_SRGB, 256, 256, &rgba)?;
			let id = textures.len() as u32;
			textures.push(view);
			seagrass_decal_tex_ids.push(id);
		}
		let dummy_decal = GroundDecal { center_xz: [0., 0.], inv_half_extents: [1., 1.], rot_sin_cos: [0., 1.], tex_id: 0, opacity: 0. };
		let decal_buf = from_iter(context, BufferUsage::STORAGE_BUFFER, [dummy_decal])?;
		let decal_index_buf = from_iter(context, BufferUsage::STORAGE_BUFFER, [0u32])?;
		let mut variants = Vec::with_capacity(TILE_VARIANT_DIRS.len());
		let mut pitch = None;
		let mut sun_elev: Option<f32> = None;
		let mut debug_sun_elev: Option<f32> = None;
		let mut height_scales = Vec::with_capacity(TILE_VARIANT_DIRS.len());

		for dir_name in TILE_VARIANT_DIRS {
			let asset_dir = asset_root.join(dir_name);
			variants.push(LazyTileVariant::default());

			if pitch.is_none() {
				let pitch_path = asset_dir.join("pitch");
				let pitch_str = std::fs::read_to_string(&pitch_path).map_err(|e| format!("Failed to read {}: {e}", pitch_path.display()))?;
				pitch = Some(pitch_str.trim().parse::<f32>().map_err(|e| format!("Failed to parse {}: {e}", pitch_path.display()))?.to_radians());
			}

			let elev_path = asset_dir.join("sun_elev");
			let elev_str = std::fs::read_to_string(&elev_path).map_err(|e| format!("Failed to read {}: {e}", elev_path.display()))?;
			let elev_rad = elev_str.trim().parse::<f32>().map_err(|e| format!("Failed to parse {}: {e}", elev_path.display()))?.to_radians();
			if dir_name == "debug_tile" {
				debug_sun_elev = Some(elev_rad);
			} else if let Some(expected) = sun_elev {
				assert!((elev_rad - expected).abs() < 1e-4, "Mismatched sun_elev in {}: {} vs {}", elev_path.display(), elev_rad.to_degrees(), expected.to_degrees());
			} else {
				sun_elev = Some(elev_rad);
			}

			let hs_path = asset_dir.join("height_scale");
			let hs_str = std::fs::read_to_string(&hs_path).map_err(|e| format!("Failed to read {}: {e}", hs_path.display()))?;
			let hs = hs_str.trim().parse::<f32>().map_err(|e| format!("Failed to parse {}: {e}", hs_path.display()))?;
			assert!(hs > 0. && hs.is_finite(), "Invalid height_scale in {}: {hs}", hs_path.display());
			height_scales.push(hs);
		}

		let pitch = pitch.ok_or("No tile variants configured")?;
		let sun_elev = sun_elev.ok_or("No tile variants configured")?;
		let debug_sun_elev = debug_sun_elev.unwrap_or(sun_elev);
		// The shared shadow buffer stores caster heights normalized by a single
		// global scale, while each variant's height textures use their own scale.
		let height_scale = height_scales.iter().copied().reduce(f32::max).ok_or("No tile variants configured")?;

		let dummy_depth_img = Image::new(
			&context.memory_allocator,
			&ImageCreateInfo { image_type: ImageType::Dim2d, format: Format::D32_SFLOAT, extent: [1, 1, 1], usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED, ..default() },
			&default(),
		)?;
		let dummy_depth = ImageView::new_default(&dummy_depth_img)?;
		commands
			.begin_rendering(RenderingInfo {
				render_area_extent: [1, 1],
				depth_attachment: Some(RenderingAttachmentInfo { load_op: AttachmentLoadOp::Clear, store_op: AttachmentStoreOp::Store, clear_value: Some(1f32.into()), ..RenderingAttachmentInfo::new(dummy_depth.clone()) }),
				..default()
			})?
			.end_rendering()?;

		let glb_3d_dir = asset_root.parent().unwrap_or(asset_root).join("3d");
		let mut align_y_offset = None;
		let water_planes = TILE_VARIANT_DIRS
			.iter()
			.map(|name| {
				let json = read_glb_json(&glb_3d_dir.join(format!("{name}.glb")))?;
				if align_y_offset.is_none() {
					align_y_offset = read_glb_align_y_offset(&json);
				}
				read_glb_water_plane(&json)
			})
			.collect();
		let align_y_offset = align_y_offset.unwrap_or(0.52);

		Ok(Self {
			shadow_pipeline,
			hex_pipeline,
			scatter_pipeline,
			scatter_depth_pipeline,
			scatter_accum_pipeline,
			resolve_pipeline,
			water_pipeline,
			quad_vb,
			quad_ib,
			shadow_sampler,
			shadow_buffer,
			dummy_depth,
			depth_buffer: RefCell::new(None),
			water_depth_copy: RefCell::new(None),
			scatter_buffers: RefCell::new(None),
			cached_shadow_set1: RefCell::new(None),
			cached_hex_set1: RefCell::new(None),
			cached_scatter_set1: RefCell::new(None),
			cached_caster_shadow: RefCell::new(None),
			foliage_points_cpu: vec![0u32],
			foliage_points_buf: RefCell::new(None),
			foliage_buf_dirty: std::cell::Cell::new(true),
			asset_root: asset_root.to_path_buf(),
			skip_clear,
			slot_tracker: TextureSlotTracker::new(textures.len(), MAX_BINDLESS_TEXTURES as usize),
			textures,
			biome_map_tex_id,
			world_to_biome_uv: [0., 0., 0.5, 0.5],
			swale_decal_tex_ids,
			mud_decal_tex_ids,
			turf_decal_tex_ids,
			seagrass_decal_tex_ids,
			decal_buf,
			decal_index_buf,
			variants,
			water_planes,
			align_y_offset,
			pitch,
			sun_elev,
			debug_sun_elev,
			height_scale,
			height_scales,
		})
	}

	fn load_and_cache_texture(&mut self, context: &Context, commands: &mut Commands, path: &Path, fallback_format: Format, fallback_bytes: &[u8]) -> Result<u32> {
		let view = load_texture_or_fallback(context, commands, path, fallback_format, fallback_bytes)?;
		let fallback = self.textures[0].clone();
		let textures = &mut self.textures;
		let (id, is_new, evicted_any) = self.slot_tracker.alloc_slot(&mut self.variants, |evicted_id| {
			textures[evicted_id as usize] = fallback.clone();
		});
		if is_new {
			textures.push(view);
		} else {
			textures[id as usize] = view;
		}
		if evicted_any {
			*self.cached_shadow_set1.borrow_mut() = None;
			*self.cached_hex_set1.borrow_mut() = None;
			*self.cached_scatter_set1.borrow_mut() = None;
		}
		Ok(id)
	}

	pub fn ensure_sun_caster(&mut self, context: &Context, commands: &mut Commands, variant_idx: usize, sun_rel: usize) -> Result<(u32, TileMeta)> {
		let sun_rel = sun_rel % 6;
		if let (Some(meta), Some(caster_tex_id)) = (self.variants[variant_idx].sun_metas[sun_rel], self.variants[variant_idx].caster_tex_ids[sun_rel]) {
			self.slot_tracker.touch(caster_tex_id);
			return Ok((caster_tex_id, meta));
		}
		let asset_dir = self.asset_root.join(TILE_VARIANT_DIRS[variant_idx]);
		let sun_meta = match self.variants[variant_idx].sun_metas[sun_rel] {
			Some(meta) => meta,
			None => {
				let per_rel_meta = asset_dir.join(format!("sun_meta_{sun_rel}.json"));
				let meta_path = if per_rel_meta.exists() { per_rel_meta } else { asset_dir.join("sun_meta.json") };
				let meta = load_tile_meta_or_default(&meta_path);
				self.variants[variant_idx].sun_metas[sun_rel] = Some(meta);
				meta
			},
		};
		let caster_tex_id = if let Some(id) = self.variants[variant_idx].caster_tex_ids[sun_rel] {
			self.slot_tracker.touch(id);
			id
		} else {
			let per_rel_caster = asset_dir.join(format!("sun_caster_{sun_rel}.ktx2"));
			let sun_caster_path = asset_dir.join("sun_caster.ktx2");
			let sun_tex_path = if per_rel_caster.exists() {
				per_rel_caster
			} else if sun_caster_path.exists() {
				sun_caster_path
			} else {
				asset_dir.join("sun_sdf_16bit.ktx2")
			};
			let id = self.load_and_cache_texture(context, commands, &sun_tex_path, Format::R8G8_UNORM, &[0, 0])?;
			self.variants[variant_idx].caster_tex_ids[sun_rel] = Some(id);
			id
		};
		Ok((caster_tex_id, sun_meta))
	}

	pub fn ensure_yaw_meta(&mut self, variant_idx: usize, yaw_idx: usize) -> TileMeta {
		let yaw_state = &mut self.variants[variant_idx].yaws[yaw_idx];
		if let Some(meta) = yaw_state.meta {
			return meta;
		}
		let yaw = yaw_idx * 60;
		let meta = load_tile_meta_or_default(&self.asset_root.join(TILE_VARIANT_DIRS[variant_idx]).join(format!("{yaw}_meta.json")));
		yaw_state.meta = Some(meta);
		meta
	}

	pub fn ensure_proj_textures(&mut self, context: &Context, commands: &mut Commands, variant_idx: usize, yaw_idx: usize) -> Result<ResolvedProjTextures> {
		if let (Some(albedo_id), Some(height_id), Some(meta)) = (self.variants[variant_idx].yaws[yaw_idx].albedo_id, self.variants[variant_idx].yaws[yaw_idx].height_id, self.variants[variant_idx].yaws[yaw_idx].meta) {
			self.slot_tracker.touch(albedo_id);
			self.slot_tracker.touch(height_id);
			return Ok(ResolvedProjTextures { albedo_id, height_id, meta });
		}
		let meta = self.ensure_yaw_meta(variant_idx, yaw_idx);
		let yaw = yaw_idx * 60;
		let asset_dir = self.asset_root.join(TILE_VARIANT_DIRS[variant_idx]);
		let albedo_id = if let Some(id) = self.variants[variant_idx].yaws[yaw_idx].albedo_id {
			self.slot_tracker.touch(id);
			id
		} else {
			let id = self.load_and_cache_texture(context, commands, &asset_dir.join(format!("{yaw}_albedo.ktx2")), Format::R8G8B8A8_SRGB, &[76, 130, 88, 255])?;
			self.variants[variant_idx].yaws[yaw_idx].albedo_id = Some(id);
			id
		};
		let height_id = if let Some(id) = self.variants[variant_idx].yaws[yaw_idx].height_id {
			self.slot_tracker.touch(id);
			id
		} else {
			let id = self.load_and_cache_texture(context, commands, &asset_dir.join(format!("{yaw}_height.ktx2")), Format::R8_UNORM, &[0])?;
			self.variants[variant_idx].yaws[yaw_idx].height_id = Some(id);
			id
		};
		Ok(ResolvedProjTextures { albedo_id, height_id, meta })
	}

	pub fn ensure_sprite_textures(&mut self, context: &Context, commands: &mut Commands, variant_idx: usize, yaw_idx: usize, sun_rel: usize) -> Result<ResolvedTileTextures> {
		if let (Some(albedo_id), Some(normal_id), Some(height_id), Some(shadow_id), Some(biome_mask_id), Some(meta), Some(_)) = (
			self.variants[variant_idx].yaws[yaw_idx].albedo_id,
			self.variants[variant_idx].yaws[yaw_idx].normal_id,
			self.variants[variant_idx].yaws[yaw_idx].height_id,
			self.variants[variant_idx].yaws[yaw_idx].shadow_ids[sun_rel],
			self.variants[variant_idx].yaws[yaw_idx].biome_mask_id,
			self.variants[variant_idx].yaws[yaw_idx].meta,
			self.variants[variant_idx].yaws[yaw_idx].foliage_mips.as_ref(),
		) {
			self.slot_tracker.touch(albedo_id);
			self.slot_tracker.touch(normal_id);
			self.slot_tracker.touch(height_id);
			self.slot_tracker.touch(shadow_id);
			self.slot_tracker.touch(biome_mask_id);
			return Ok(ResolvedTileTextures { albedo_id, normal_id, height_id, shadow_id, biome_mask_id, meta });
		}
		let proj = self.ensure_proj_textures(context, commands, variant_idx, yaw_idx)?;
		let yaw = yaw_idx * 60;
		let asset_dir = self.asset_root.join(TILE_VARIANT_DIRS[variant_idx]);
		let normal_id = if let Some(id) = self.variants[variant_idx].yaws[yaw_idx].normal_id {
			self.slot_tracker.touch(id);
			id
		} else {
			let id = self.load_and_cache_texture(context, commands, &asset_dir.join(format!("{yaw}_normal.ktx2")), Format::R8G8_UNORM, &[128, 128])?;
			self.variants[variant_idx].yaws[yaw_idx].normal_id = Some(id);
			id
		};
		let shadow_id = if let Some(id) = self.variants[variant_idx].yaws[yaw_idx].shadow_ids[sun_rel] {
			self.slot_tracker.touch(id);
			id
		} else {
			let path = asset_dir.join(format!("{yaw}_shadow_{sun_rel}.ktx2"));
			let legacy_shadow = asset_dir.join(format!("{yaw}_shadow.ktx2"));
			let shadow_path = if path.exists() { &path } else { &legacy_shadow };
			let id = self.load_and_cache_texture(context, commands, shadow_path, Format::R8_UNORM, &[255])?;
			self.variants[variant_idx].yaws[yaw_idx].shadow_ids[sun_rel] = Some(id);
			id
		};
		let biome_mask_id = if let Some(id) = self.variants[variant_idx].yaws[yaw_idx].biome_mask_id {
			self.slot_tracker.touch(id);
			id
		} else {
			let mask_path = asset_dir.join(format!("{yaw}_biome_mask.ktx2"));
			let id = self.load_and_cache_texture(context, commands, &mask_path, Format::R8_UNORM, &[0])?;
			self.variants[variant_idx].yaws[yaw_idx].biome_mask_id = Some(id);
			id
		};
		if self.variants[variant_idx].yaws[yaw_idx].foliage_mips.is_none() {
			let bin_path = asset_dir.join(format!("{yaw}_foliage.bin"));
			let mips = if bin_path.exists() { parse_foliage_bin(&std::fs::read(&bin_path)?, &mut self.foliage_points_cpu)? } else { Vec::new() };
			self.variants[variant_idx].yaws[yaw_idx].foliage_mips = Some(mips);
			self.foliage_buf_dirty.set(true);
		}
		Ok(ResolvedTileTextures { albedo_id: proj.albedo_id, normal_id, height_id: proj.height_id, shadow_id, biome_mask_id, meta: proj.meta })
	}

	pub fn textures(&self) -> &[Arc<ImageView>] { &self.textures }

	pub fn textures_gen(&self) -> u64 { self.slot_tracker.generation() }

	pub fn biome_map_tex_id(&self) -> u32 { self.biome_map_tex_id }

	pub fn biome_map_view(&self) -> &Arc<ImageView> { &self.textures[self.biome_map_tex_id as usize] }

	pub fn world_to_biome_uv(&self) -> [f32; 4] { self.world_to_biome_uv }

	pub fn set_biome_map(&mut self, context: &Context, commands: &mut Commands, width: u32, height: u32, data: &[u8], world_to_biome_uv: [f32; 4]) -> Result {
		let view = upload_2d_texture(context, commands, Format::R8G8B8A8_UNORM, width, height, data)?;
		self.textures[self.biome_map_tex_id as usize] = view;
		self.world_to_biome_uv = world_to_biome_uv;
		self.slot_tracker.bump_generation();
		*self.cached_hex_set1.borrow_mut() = None;
		*self.cached_scatter_set1.borrow_mut() = None;
		Ok(())
	}


	pub fn swale_decal_tex_ids(&self) -> &[u32] { &self.swale_decal_tex_ids }

	pub fn mud_decal_tex_ids(&self) -> &[u32] { &self.mud_decal_tex_ids }


	pub fn turf_decal_tex_ids(&self) -> &[u32] { &self.turf_decal_tex_ids }

	pub fn seagrass_decal_tex_ids(&self) -> &[u32] { &self.seagrass_decal_tex_ids }

	pub fn decal_buffers(&self) -> (&Subbuffer<[GroundDecal]>, &Subbuffer<[u32]>) { (&self.decal_buf, &self.decal_index_buf) }

	pub fn set_decals(&mut self, context: &Context, decals: &[GroundDecal], indices: &[u32]) -> Result {
		let dummy_decal = GroundDecal { center_xz: [0., 0.], inv_half_extents: [1., 1.], rot_sin_cos: [0., 1.], tex_id: 0, opacity: 0. };
		self.decal_buf = if decals.is_empty() { from_iter(context, BufferUsage::STORAGE_BUFFER, [dummy_decal])? } else { from_iter(context, BufferUsage::STORAGE_BUFFER, decals.iter().copied())? };
		self.decal_index_buf = if indices.is_empty() { from_iter(context, BufferUsage::STORAGE_BUFFER, [0u32])? } else { from_iter(context, BufferUsage::STORAGE_BUFFER, indices.iter().copied())? };
		*self.cached_hex_set1.borrow_mut() = None;
		Ok(())
	}

	pub fn texture_descriptors(&self) -> Vec<DescriptorImageInfo<'_>> {
		let fallback = &self.textures[0];
		(0..MAX_BINDLESS_TEXTURES as usize)
			.map(|i| {
				let view = self.textures.get(i).unwrap_or(fallback);
				DescriptorImageInfo { image_view: Some(view), ..default() }
			})
			.collect()
	}

	fn ensure_shadow_buffer(&self, context: &Context, shadow_size: [u32; 2]) -> Result<(Arc<ImageView>, [u32; 2])> {
		let shadow_extent = [shadow_size[0].clamp(MIN_SHADOW_MAP_SIZE, MAX_SHADOW_MAP_SIZE), shadow_size[1].clamp(MIN_SHADOW_MAP_SIZE, MAX_SHADOW_MAP_SIZE)];
		let mut slot = self.shadow_buffer.borrow_mut();
		if slot.image().extent() != [shadow_extent[0], shadow_extent[1], 1] {
			let shadow_image = Image::new(
				&context.memory_allocator,
				&ImageCreateInfo { image_type: ImageType::Dim2d, format: SHADOW_FORMAT, extent: [shadow_extent[0], shadow_extent[1], 1], usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::SAMPLED, ..default() },
				&default(),
			)?;
			*slot = ImageView::new_default(&shadow_image)?;
		}
		Ok((slot.clone(), shadow_extent))
	}

	#[allow(clippy::too_many_arguments)]
	fn render_shadow_pass(&self, context: &Context, commands: &mut Commands, shadow_uniforms: &ShadowUniforms, shadow_casters: &[ShadowCasterInstance], shadow_size: [u32; 2]) -> Result<Arc<ImageView>> {
		let (shadow_view, shadow_extent) = self.ensure_shadow_buffer(context, shadow_size)?;
		let shadow_u_buf = from_iter(context, BufferUsage::UNIFORM_BUFFER, [*shadow_uniforms])?;
		let shadow_u_info = DescriptorBufferInfo { buffer: Some(shadow_u_buf.buffer()), offset: shadow_u_buf.offset(), range: None };
		let shadow_layouts = self.shadow_pipeline.layout().set_layouts();
		let shadow_set0 = DescriptorSet::new(&context.descriptor_set_allocator, &shadow_layouts[0], &[WriteDescriptorSet::buffer(0, &shadow_u_info)], &[])?;
		let tex_gen = self.slot_tracker.generation();
		let shadow_set1 = {
			let mut slot = self.cached_shadow_set1.borrow_mut();
			if let Some((cached_gen, ds)) = slot.as_ref().filter(|(g, _)| *g == tex_gen) {
				let _ = cached_gen;
				ds.clone()
			} else {
				let tex_infos = self.texture_descriptors();
				let sampler_info = DescriptorImageInfo { sampler: Some(&self.shadow_sampler), ..default() };
				let ds = DescriptorSet::new(&context.descriptor_set_allocator, &shadow_layouts[1], &[WriteDescriptorSet::image_array(0, 0, &tex_infos), WriteDescriptorSet::image(1, &sampler_info)], &[])?;
				*slot = Some((tex_gen, ds.clone()));
				ds
			}
		};

		commands
			.begin_rendering(RenderingInfo {
				render_area_extent: shadow_extent,
				color_attachments: vec![Some(RenderingAttachmentInfo {
					load_op: AttachmentLoadOp::Clear,
					store_op: AttachmentStoreOp::Store,
					clear_value: Some([0f32, 0., 0., 0.].into()),
					..RenderingAttachmentInfo::new(shadow_view.clone())
				})],
				..default()
			})?
			.set_viewport(0, [Viewport { offset: [0., shadow_extent[1] as f32], extent: [shadow_extent[0] as f32, -(shadow_extent[1] as f32)], ..default() }].into_iter().collect())?
			.bind_pipeline_graphics(self.shadow_pipeline.clone())?
			.bind_descriptor_sets(PipelineBindPoint::Graphics, self.shadow_pipeline.layout().clone(), 0, (shadow_set0, shadow_set1))?;

		if !shadow_casters.is_empty() {
			let caster_ib = from_iter(context, BufferUsage::VERTEX_BUFFER, shadow_casters.iter().copied())?;
			commands.bind_vertex_buffers(0, (self.quad_vb.clone(), caster_ib))?.bind_index_buffer(IndexBuffer::U16(self.quad_ib.clone()))?;
			unsafe {
				commands.draw_indexed(6, shadow_casters.len() as u32, 0, 0, 0)?;
			}
		}
		commands.end_rendering()?;
		Ok(shadow_view)
	}

	#[allow(clippy::too_many_arguments)]
	pub fn render(
		&self,
		context: &Context,
		commands: &mut Commands,
		target: Arc<ImageView>,
		shadow_uniforms: &ShadowUniforms,
		shadow_casters: &[ShadowCasterInstance],
		shadow_size: [u32; 2],
		tile_uniforms: &HexTileUniforms,
		tiles: &[HexTileInstance],
	) -> Result {
		// Pass 1: Shadow Pass -> offscreen shadow buffer
		*self.cached_caster_shadow.borrow_mut() = None;
		let shadow_view = self.render_shadow_pass(context, commands, shadow_uniforms, shadow_casters, shadow_size)?;

		// Pass 2: Hex Tile Pass -> target swapchain/dmabuf image
		let extent = target.image().extent();
		let [w, h, _] = extent.map(|v| v as f32);
		let depth_view = {
			let mut slot = self.depth_buffer.borrow_mut();
			let needs_new = slot.as_ref().is_none_or(|v| v.image().extent() != extent);
			if needs_new {
				let depth_img = Image::new(
					&context.memory_allocator,
					&ImageCreateInfo { image_type: ImageType::Dim2d, format: Format::D32_SFLOAT_S8_UINT, extent, usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::TRANSFER_SRC, ..default() },
					&default(),
				)?;
				*slot = Some(ImageView::new_default(&depth_img)?);
			}
			slot.as_ref().unwrap().clone()
		};
		let hex_u_buf = from_iter(context, BufferUsage::UNIFORM_BUFFER, [*tile_uniforms])?;
		let hex_u_info = DescriptorBufferInfo { buffer: Some(hex_u_buf.buffer()), offset: hex_u_buf.offset(), range: None };
		let shadow_view_info = DescriptorImageInfo { image_view: Some(&shadow_view), ..default() };
		let hex_layouts = self.hex_pipeline.layout().set_layouts();
		let hex_set0 = DescriptorSet::new(&context.descriptor_set_allocator, &hex_layouts[0], &[WriteDescriptorSet::buffer(0, &hex_u_info)], &[])?;
		let hex_key = (self.slot_tracker.generation(), Arc::as_ptr(&shadow_view) as usize);
		let hex_set1 = {
			let mut slot = self.cached_hex_set1.borrow_mut();
			if let Some((_, ds)) = slot.as_ref().filter(|(k, _)| *k == hex_key) {
				ds.clone()
			} else {
				let tex_infos = self.texture_descriptors();
				let sampler_info = DescriptorImageInfo { sampler: Some(&self.shadow_sampler), ..default() };
				let decal_buf_info = DescriptorBufferInfo { buffer: Some(self.decal_buf.buffer()), offset: self.decal_buf.offset(), range: None };
				let decal_idx_info = DescriptorBufferInfo { buffer: Some(self.decal_index_buf.buffer()), offset: self.decal_index_buf.offset(), range: None };
				let ds = DescriptorSet::new(
					&context.descriptor_set_allocator,
					&hex_layouts[1],
					&[
						WriteDescriptorSet::image_array(0, 0, &tex_infos),
						WriteDescriptorSet::image(1, &sampler_info),
						WriteDescriptorSet::image(2, &shadow_view_info),
						WriteDescriptorSet::buffer(3, &decal_buf_info),
						WriteDescriptorSet::buffer(4, &decal_idx_info),
					],
					&[],
				)?;
				*slot = Some((hex_key, ds.clone()));
				ds
			}
		};

		commands
			.begin_rendering(RenderingInfo {
				color_attachments: vec![Some(RenderingAttachmentInfo {
					load_op: if self.skip_clear { AttachmentLoadOp::DontCare } else { AttachmentLoadOp::Clear },
					store_op: AttachmentStoreOp::Store,
					clear_value: if self.skip_clear { None } else { Some(BACKGROUND_CLEAR.into()) },
					..RenderingAttachmentInfo::new(target)
				})],
				depth_attachment: Some(RenderingAttachmentInfo { load_op: AttachmentLoadOp::Clear, store_op: AttachmentStoreOp::Store, clear_value: Some(1f32.into()), ..RenderingAttachmentInfo::new(depth_view.clone()) }),
				stencil_attachment: Some(RenderingAttachmentInfo { load_op: AttachmentLoadOp::Clear, store_op: AttachmentStoreOp::Store, clear_value: Some(0u32.into()), ..RenderingAttachmentInfo::new(depth_view) }),
				..default()
			})?
			.set_viewport(0, [Viewport { offset: [0., h], extent: [w, -h], ..default() }].into_iter().collect())?
			.bind_pipeline_graphics(self.hex_pipeline.clone())?
			.bind_descriptor_sets(PipelineBindPoint::Graphics, self.hex_pipeline.layout().clone(), 0, (hex_set0, hex_set1))?;

		if !tiles.is_empty() {
			let tile_ib = from_iter(context, BufferUsage::VERTEX_BUFFER, tiles.iter().copied())?;
			commands.bind_vertex_buffers(0, (self.quad_vb.clone(), tile_ib))?.bind_index_buffer(IndexBuffer::U16(self.quad_ib.clone()))?;
			unsafe {
				commands.draw_indexed(6, tiles.len() as u32, 0, 0, 0)?;
			}
		}
		commands.end_rendering()?;

		Ok(())
	}

	#[allow(clippy::too_many_arguments)]
	pub fn cached_caster_shadow(
		&self,
		width: f32,
		height: f32,
		px_per_world: f32,
		sin_pitch: f32,
		cos_pitch: f32,
		cam_off_px: [f32; 2],
		view_angle: f32,
		sun_dir: [f32; 3],
		scene_key: u64,
	) -> Option<([f32; 4], [u32; 2], Arc<ImageView>)> {
		let ppw = px_per_world.max(1e-4);
		let ppw_z = (ppw * sin_pitch).max(1e-4);
		let cam_wx = cam_off_px[0] / ppw;
		let cam_wz = cam_off_px[1] / ppw_z;
		let half_w = 0.5 * width / ppw;
		let half_h = 0.5 * height / ppw_z;
		let cos30 = 3f32.sqrt() * 0.5;
		let sin30 = 0.5f32;
		let rot_half_w = half_w * cos30 + half_h * sin30;
		let rot_half_h = half_w * sin30 + half_h * cos30;
		let height_ext_z = 1.5 * cos_pitch / sin_pitch.max(1e-4);
		let pad = 2f32;
		let req_min_wx = cam_wx - rot_half_w - pad;
		let req_max_wx = cam_wx + rot_half_w + pad;
		let req_min_wz = cam_wz - rot_half_h - height_ext_z - pad;
		let req_max_wz = cam_wz + rot_half_h + pad;

		let slot = self.cached_caster_shadow.borrow();
		let c = slot.as_ref()?;
		let sun_bits = sun_dir.map(f32::to_bits);
		if c.view_angle_bits == view_angle.to_bits()
			&& c.sun_dir_bits == sun_bits
			&& c.px_per_world_bits == px_per_world.to_bits()
			&& c.scene_key == scene_key
			&& req_min_wx >= c.cov_min_wx
			&& req_max_wx <= c.cov_max_wx
			&& req_min_wz >= c.cov_min_wz
			&& req_max_wz <= c.cov_max_wz
		{
			Some((c.world_to_shadow_uv, c.shadow_size, self.shadow_buffer.borrow().clone()))
		} else {
			None
		}
	}

	#[allow(clippy::too_many_arguments)]
	pub fn prepare_caster_shadow_bounds(&self, width: f32, height: f32, px_per_world: f32, sin_pitch: f32, cos_pitch: f32, cam_off_px: [f32; 2], view_angle: f32, sun_dir: [f32; 3], scene_key: u64) -> ([f32; 4], [u32; 2]) {
		const PAN_PAD: f32 = 3.;
		let ppw = px_per_world.max(1e-4);
		let ppw_z = (ppw * sin_pitch).max(1e-4);
		let cam_wx = cam_off_px[0] / ppw;
		let cam_wz = cam_off_px[1] / ppw_z;
		let half_w = 0.5 * width / ppw;
		let half_h = 0.5 * height / ppw_z;
		let cos30 = 3f32.sqrt() * 0.5;
		let sin30 = 0.5f32;
		let rot_half_w = half_w * cos30 + half_h * sin30;
		let rot_half_h = half_w * sin30 + half_h * cos30;
		let height_ext_z = 1.5 * cos_pitch / sin_pitch.max(1e-4);
		let pad = 2f32 + PAN_PAD;

		let min_wx = cam_wx - rot_half_w - pad;
		let max_wx = cam_wx + rot_half_w + pad;
		let min_wz = cam_wz - rot_half_h - height_ext_z - pad;
		let max_wz = cam_wz + rot_half_h + pad;

		let ([cx, cz], [span_x, span_z], shadow_size) = snap_shadow_bounds([min_wx, min_wz], [max_wx, max_wz], [ppw, ppw_z]);

		let inv_x = 1. / span_x;
		let inv_z = 1. / span_z;
		let world_to_shadow_uv = [inv_x, inv_z, 0.5 - cx * inv_x, 0.5 - cz * inv_z];
		*self.cached_caster_shadow.borrow_mut() = Some(CachedCasterShadow {
			cov_min_wx: cx - 0.5 * span_x,
			cov_max_wx: cx + 0.5 * span_x,
			cov_min_wz: cz - 0.5 * span_z,
			cov_max_wz: cz + 0.5 * span_z,
			world_to_shadow_uv,
			shadow_size,
			view_angle_bits: view_angle.to_bits(),
			sun_dir_bits: sun_dir.map(f32::to_bits),
			px_per_world_bits: px_per_world.to_bits(),
			scene_key,
		});
		(world_to_shadow_uv, shadow_size)
	}

	pub fn water_plane(&self, variant_index: usize) -> Option<[f32; 7]> { self.water_planes.get(variant_index).copied().flatten() }

	pub fn height_scale_for(&self, variant_index: usize) -> f32 { self.height_scales.get(variant_index).copied().unwrap_or(self.height_scale) }

	pub fn align_y_offset(&self) -> f32 { self.align_y_offset }

	pub fn depth_view(&self) -> Option<Arc<ImageView>> { self.depth_buffer.borrow().clone() }

	pub fn render_water_planes(&self, context: &Context, commands: &mut Commands, target: Arc<ImageView>, depth_view: Arc<ImageView>, uniforms: &WaterPlaneUniforms, instances: &[WaterPlaneInstance]) -> Result {
		if instances.is_empty() {
			return Ok(());
		}
		let extent = target.image().extent();
		let [w, h, _] = extent.map(|v| v as f32);
		let depth_extent = depth_view.image().extent();
		let copy_view = {
			let mut slot = self.water_depth_copy.borrow_mut();
			if slot.as_ref().is_none_or(|v| v.image().extent() != depth_extent) {
				let img = Image::new(
					&context.memory_allocator,
					&ImageCreateInfo { image_type: ImageType::Dim2d, format: Format::D32_SFLOAT_S8_UINT, extent: depth_extent, usage: ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED, ..default() },
					&default(),
				)?;
				let mut view_info = ImageViewCreateInfo::from_image(&img);
				view_info.subresource_range.aspects = ImageAspects::DEPTH;
				*slot = Some(ImageView::new(&img, &view_info)?);
			}
			slot.as_ref().unwrap().clone()
		};
		commands.copy_image(CopyImageInfo::new(depth_view.image().clone(), copy_view.image().clone()))?;

		let u_buf = from_iter(context, BufferUsage::UNIFORM_BUFFER, [*uniforms])?;
		let u_info = DescriptorBufferInfo { buffer: Some(u_buf.buffer()), offset: u_buf.offset(), range: None };
		let depth_info = DescriptorImageInfo { image_view: Some(&copy_view), ..default() };
		let set0 = DescriptorSet::new(
			&context.descriptor_set_allocator,
			&self.water_pipeline.layout().set_layouts()[0],
			&[WriteDescriptorSet::buffer(0, &u_info), WriteDescriptorSet::image(1, &depth_info)],
			&[],
		)?;
		let inst_vb = from_slice(context, BufferUsage::VERTEX_BUFFER, instances)?;

		commands
			.begin_rendering(RenderingInfo {
				color_attachments: vec![Some(RenderingAttachmentInfo { load_op: AttachmentLoadOp::Load, store_op: AttachmentStoreOp::Store, ..RenderingAttachmentInfo::new(target) })],
				depth_attachment: Some(RenderingAttachmentInfo { load_op: AttachmentLoadOp::Load, store_op: AttachmentStoreOp::DontCare, ..RenderingAttachmentInfo::new(depth_view.clone()) }),
				stencil_attachment: Some(RenderingAttachmentInfo { load_op: AttachmentLoadOp::Load, store_op: AttachmentStoreOp::DontCare, ..RenderingAttachmentInfo::new(depth_view) }),
				..default()
			})?
			.set_viewport(0, [Viewport { offset: [0., h], extent: [w, -h], min_depth: 0., max_depth: 1. }].into_iter().collect())?
			.bind_pipeline_graphics(self.water_pipeline.clone())?
			.bind_descriptor_sets(PipelineBindPoint::Graphics, self.water_pipeline.layout().clone(), 0, set0)?
			.bind_vertex_buffers(0, inst_vb)?;
		unsafe {
			commands.draw(18, instances.len() as u32, 0, 0)?;
		}
		commands.end_rendering()?;
		Ok(())
	}

	pub fn render_caster_shadows(&self, context: &Context, commands: &mut Commands, shadow_uniforms: &ShadowUniforms, shadow_casters: &[ShadowCasterInstance], shadow_size: [u32; 2]) -> Result<Arc<ImageView>> {
		self.render_shadow_pass(context, commands, shadow_uniforms, shadow_casters, shadow_size)
	}

	#[allow(clippy::too_many_arguments)]
	pub fn render_scatter(
		&self,
		context: &Context,
		commands: &mut Commands,
		target: Arc<ImageView>,
		shadow_uniforms: &ShadowUniforms,
		shadow_casters: &[ShadowCasterInstance],
		shadow_size: [u32; 2],
		uniforms_a: &ScatterUniforms,
		tiles_a: &[ScatterTile],
		uniforms_b: &ScatterUniforms,
		tiles_b: &[ScatterTile],
		impostor_depth: Option<&Arc<ImageView>>,
		skip_shadow_pass: bool,
	) -> Result {
		// Pass 1: Shadow Pass -> offscreen shadow buffer
		let shadow_view = if !skip_shadow_pass { self.render_shadow_pass(context, commands, shadow_uniforms, shadow_casters, shadow_size)? } else { self.shadow_buffer.borrow().clone() };

		let extent = target.image().extent();
		let [w, h, _] = extent;
		let [sw, sh] = uniforms_a.viewport_size;
		let sw = sw.max(1);
		let sh = sh.max(1);
		let pixel_count = (sw * sh) as u64;

		let use_accum = (uniforms_a.shadow_flags & 4) != 0;
		let (scatter_buf, accum_depth_buf) = {
			let mut slot = self.scatter_buffers.borrow_mut();
			let needs_new = slot.as_ref().is_none_or(|b| b.extent != [sw, sh]);
			if needs_new {
				let buf = Buffer::new_slice::<u32>(
					&context.memory_allocator,
					&BufferCreateInfo { usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST, ..default() },
					&AllocationCreateInfo { memory_type_filter: MemoryTypeFilter::PREFER_DEVICE, ..default() },
					pixel_count * 2,
				)?;
				*slot = Some(ScatterBuffers { extent: [sw, sh], buf, depth_buf: None });
			}
			let sb = slot.as_mut().unwrap();
			if use_accum && sb.depth_buf.is_none() {
				sb.depth_buf = Some(Buffer::new_slice::<u32>(
					&context.memory_allocator,
					&BufferCreateInfo { usage: BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST, ..default() },
					&AllocationCreateInfo { memory_type_filter: MemoryTypeFilter::PREFER_DEVICE, ..default() },
					pixel_count,
				)?);
			}
			(sb.buf.clone(), sb.depth_buf.clone().unwrap_or_else(|| sb.buf.clone()))
		};

		let depth_view_ref = impostor_depth.unwrap_or(&self.dummy_depth);
		let scatter_layouts = self.scatter_pipeline.layout().set_layouts();
		let scatter_key = (self.slot_tracker.generation(), Arc::as_ptr(&shadow_view) as usize, Arc::as_ptr(depth_view_ref) as usize);
		let scatter_set1 = {
			let mut slot = self.cached_scatter_set1.borrow_mut();
			if let Some((_, ds)) = slot.as_ref().filter(|(k, _)| *k == scatter_key) {
				ds.clone()
			} else {
				let tex_infos = self.texture_descriptors();
				let sampler_info = DescriptorImageInfo { sampler: Some(&self.shadow_sampler), ..default() };
				let shadow_view_info = DescriptorImageInfo { image_view: Some(&shadow_view), ..default() };
				let impostor_depth_info = DescriptorImageInfo { image_view: Some(depth_view_ref), ..default() };
				let ds = DescriptorSet::new(
					&context.descriptor_set_allocator,
					&scatter_layouts[1],
					&[
						WriteDescriptorSet::image_array(0, 0, &tex_infos),
						WriteDescriptorSet::image(1, &sampler_info),
						WriteDescriptorSet::image(2, &shadow_view_info),
						WriteDescriptorSet::image(3, &impostor_depth_info),
					],
					&[],
				)?;
				*slot = Some((scatter_key, ds.clone()));
				ds
			}
		};

		if use_accum {
			commands.fill_buffer(accum_depth_buf.clone(), u32::MAX)?.fill_buffer(scatter_buf.clone(), 0u32)?;
		} else {
			commands.fill_buffer(scatter_buf.clone(), u32::MAX)?;
		}

		let foliage_buf = {
			let mut slot = self.foliage_points_buf.borrow_mut();
			if self.foliage_buf_dirty.get() || slot.is_none() {
				let buf = from_iter(context, BufferUsage::STORAGE_BUFFER, self.foliage_points_cpu.iter().copied())?;
				*slot = Some(buf);
				self.foliage_buf_dirty.set(false);
			}
			slot.as_ref().unwrap().clone()
		};

		let prepare_pass = |uniforms: &ScatterUniforms, tiles: &[ScatterTile]| -> Result<Option<(Arc<DescriptorSet>, [u32; 3])>> {
			if tiles.is_empty() {
				return Ok(None);
			}
			let req_mip = (uniforms.shadow_flags >> 8) & 0xFF;
			let min_tex_mips = tiles.iter().flat_map(|t| t.tex_ids).filter_map(|id| self.textures.get(id as usize)).map(|v| v.image().mip_levels()).min().unwrap_or(1);
			let min_fol_mips = tiles
				.iter()
				.filter_map(|t| {
					let v = (t.variant_yaw >> 8) as usize;
					let y = (t.variant_yaw & 0xFF) as usize;
					self.variants.get(v)?.yaws.get(y)?.foliage_mips.as_ref()
				})
				.map(|m| m.len() as u32)
				.filter(|&n| n > 0)
				.min()
				.unwrap_or(1);
			let mip = req_mip.min(min_tex_mips.min(min_fol_mips).saturating_sub(1));
			let mut adjusted = *uniforms;
			adjusted.shadow_flags = (adjusted.shadow_flags & 0xFF) | (mip << 8);
			adjusted.tex_lod = adjusted.tex_lod.min(min_tex_mips.saturating_sub(1) as f32);

			let mut packed_tiles = tiles.to_vec();
			let mut running = 0u32;
			for t in &mut packed_tiles {
				let v = (t.variant_yaw >> 8) as usize;
				let y = (t.variant_yaw & 0xFF) as usize;
				let (offset, count) = self.variants.get(v).and_then(|var| var.yaws.get(y)).and_then(|ys| ys.foliage_mips.as_ref()).and_then(|m| m.get(mip as usize)).copied().unwrap_or((0, 0));
				t.point_offset = offset;
				t.point_count = count;
				running += count;
				t.prefix_end = running;
			}
			if running == 0 {
				return Ok(None);
			}

			let u_buf = from_iter(context, BufferUsage::UNIFORM_BUFFER, [adjusted])?;
			let t_buf = from_iter(context, BufferUsage::STORAGE_BUFFER, packed_tiles)?;
			let set0 = DescriptorSet::new(
				&context.descriptor_set_allocator,
				&scatter_layouts[0],
				&[
					WriteDescriptorSet::buffer(0, &DescriptorBufferInfo { buffer: Some(u_buf.buffer()), offset: u_buf.offset(), range: None }),
					WriteDescriptorSet::buffer(1, &DescriptorBufferInfo { buffer: Some(t_buf.buffer()), offset: t_buf.offset(), range: None }),
					WriteDescriptorSet::buffer(2, &DescriptorBufferInfo { buffer: Some(scatter_buf.buffer()), offset: scatter_buf.offset(), range: None }),
					WriteDescriptorSet::buffer(3, &DescriptorBufferInfo { buffer: Some(foliage_buf.buffer()), offset: foliage_buf.offset(), range: None }),
					WriteDescriptorSet::buffer(4, &DescriptorBufferInfo { buffer: Some(accum_depth_buf.buffer()), offset: accum_depth_buf.offset(), range: None }),
					WriteDescriptorSet::buffer(5, &DescriptorBufferInfo { buffer: Some(scatter_buf.buffer()), offset: scatter_buf.offset(), range: None }),
				],
				&[],
			)?;
			Ok(Some((set0, [running.div_ceil(64), 1, 1])))
		};

		let pass_a = prepare_pass(uniforms_a, tiles_a)?;
		let pass_b = prepare_pass(uniforms_b, tiles_b)?;

		if use_accum {
			for pass in [&pass_a, &pass_b].into_iter().flatten() {
				commands
					.bind_pipeline_compute(self.scatter_depth_pipeline.clone())?
					.bind_descriptor_sets(PipelineBindPoint::Compute, self.scatter_depth_pipeline.layout().clone(), 0, (pass.0.clone(), scatter_set1.clone()))?;
				unsafe {
					commands.dispatch(pass.1)?;
				}
			}
			for pass in [&pass_a, &pass_b].into_iter().flatten() {
				commands
					.bind_pipeline_compute(self.scatter_accum_pipeline.clone())?
					.bind_descriptor_sets(PipelineBindPoint::Compute, self.scatter_accum_pipeline.layout().clone(), 0, (pass.0.clone(), scatter_set1.clone()))?;
				unsafe {
					commands.dispatch(pass.1)?;
				}
			}
		} else {
			// Single-pass 64-bit atomicMin scatter for both bracketing yaws
			for pass in [&pass_a, &pass_b].into_iter().flatten() {
				commands
					.bind_pipeline_compute(self.scatter_pipeline.clone())?
					.bind_descriptor_sets(PipelineBindPoint::Compute, self.scatter_pipeline.layout().clone(), 0, (pass.0.clone(), scatter_set1.clone()))?;
				unsafe {
					commands.dispatch(pass.1)?;
				}
			}
		}

		// Pass 4: Resolve fullscreen pass -> target
		let resolve_u = ResolveUniforms { scatter_size: [sw, sh], inv_scale: [sw as f32 / w.max(1) as f32, sh as f32 / h.max(1) as f32], mode: u32::from(use_accum), _pad0: 0, _pad1: 0, _pad2: 0 };
		let resolve_u_buf = from_iter(context, BufferUsage::UNIFORM_BUFFER, [resolve_u])?;
		let resolve_layouts = self.resolve_pipeline.layout().set_layouts();
		let resolve_set0 = DescriptorSet::new(
			&context.descriptor_set_allocator,
			&resolve_layouts[0],
			&[
				WriteDescriptorSet::buffer(0, &DescriptorBufferInfo { buffer: Some(resolve_u_buf.buffer()), offset: resolve_u_buf.offset(), range: None }),
				WriteDescriptorSet::buffer(1, &DescriptorBufferInfo { buffer: Some(scatter_buf.buffer()), offset: scatter_buf.offset(), range: None }),
			],
			&[],
		)?;

		let resolve_load_op = if impostor_depth.is_some() { AttachmentLoadOp::Load } else if self.skip_clear { AttachmentLoadOp::DontCare } else { AttachmentLoadOp::Clear };
		commands
			.begin_rendering(RenderingInfo {
				color_attachments: vec![Some(RenderingAttachmentInfo {
					load_op: resolve_load_op,
					store_op: AttachmentStoreOp::Store,
					clear_value: if impostor_depth.is_none() && !self.skip_clear { Some(BACKGROUND_CLEAR.into()) } else { None },
					..RenderingAttachmentInfo::new(target)
				})],
				..default()
			})?
			.set_viewport(0, [Viewport { offset: [0., h as f32], extent: [w as f32, -(h as f32)], ..default() }].into_iter().collect())?
			.bind_pipeline_graphics(self.resolve_pipeline.clone())?
			.bind_descriptor_sets(PipelineBindPoint::Graphics, self.resolve_pipeline.layout().clone(), 0, resolve_set0)?;
		unsafe {
			commands.draw(3, 1, 0, 0)?;
		}
		commands.end_rendering()?;

		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn caster_shadow_uv_scales_dynamically_with_viewport_and_zoom() {
		let sin = std::f32::consts::FRAC_PI_4.sin();
		let cos = std::f32::consts::FRAC_PI_4.cos();
		let ppw_1x = 128. / 3f32.sqrt();
		let (uv_1x, size_1x) = build_caster_shadow_uv(1920., 1080., ppw_1x, sin, cos, [0., 0.]);
		assert_eq!(size_1x[0] % 64, 0);
		assert_eq!(size_1x[1] % 64, 0);
		assert!(size_1x[0] > 1024 && size_1x[1] > 1024);

		// Zooming in 4x keeps shadow pixel density matched to screen without shrinking resolution
		let (uv_4x, size_4x) = build_caster_shadow_uv(1920., 1080., ppw_1x * 4., sin, cos, [0., 0.]);
		assert!(uv_4x[0] > uv_1x[0] * 2.);
		assert!(size_4x[0] >= 1024);
	}

	#[test]
	fn texture_slot_tracker_gcs_lru_without_exceeding_capacity() {
		let pinned = 6;
		let capacity = 14; // 8 non-pinned slots
		let mut tracker = TextureSlotTracker::new(pinned, capacity);
		let mut variants = vec![LazyTileVariant::default(), LazyTileVariant::default()];

		// Fill all 8 non-pinned slots (IDs 6..14).
		let mut allocated = Vec::new();
		for i in 0..8 {
			let (id, is_new, evicted) = tracker.alloc_slot(&mut variants, |_| {});
			assert!(is_new);
			assert!(!evicted);
			assert_eq!(id as usize, pinned + i);
			allocated.push(id);
		}
		variants[0].caster_tex_ids[0] = Some(allocated[0]); // oldest
		variants[0].yaws[0].albedo_id = Some(allocated[1]); // second oldest
		variants[0].yaws[0].normal_id = Some(allocated[2]); // third oldest
		variants[1].yaws[2].shadow_ids[3] = Some(allocated[3]); // will be touched

		// Touch the oldest slot (allocated[0]) and allocated[3] so they survive GC.
		tracker.touch(allocated[0]);
		tracker.touch(allocated[3]);
		// Touch pinned slot should be a no-op.
		tracker.touch(0);

		let gen_before_gc = tracker.generation();
		let mut evicted_ids = Vec::new();
		let (reused_id, is_new, evicted) = tracker.alloc_slot(&mut variants, |id| {
			evicted_ids.push(id);
		});

		assert!(!is_new);
		assert!(evicted);
		assert!(tracker.generation() > gen_before_gc);
		// capacity / 4 = 3 slots evicted: allocated[1], allocated[2], allocated[4].
		assert_eq!(evicted_ids.len(), 3);
		assert!(!evicted_ids.contains(&allocated[0]));
		assert!(!evicted_ids.contains(&allocated[3]));
		assert!(evicted_ids.iter().all(|&id| (id as usize) >= pinned));
		assert!(evicted_ids.contains(&reused_id));

		// Touched slots remain cached; evicted slots were cleared.
		assert_eq!(variants[0].caster_tex_ids[0], Some(allocated[0]));
		assert_eq!(variants[0].yaws[0].albedo_id, None);
		assert_eq!(variants[0].yaws[0].normal_id, None);
		assert_eq!(variants[1].yaws[2].shadow_ids[3], Some(allocated[3]));

		// Next 2 allocations reuse the remaining 2 freed slots without triggering GC.
		for _ in 0..2 {
			let (id, is_new, evicted) = tracker.alloc_slot(&mut variants, |_| {
				panic!("unexpected GC while free slots remain");
			});
			assert!(!is_new);
			assert!(!evicted);
			assert!(evicted_ids.contains(&id));
		}
	}
}
