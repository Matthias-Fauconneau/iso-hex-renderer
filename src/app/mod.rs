mod paint;

use std::{f32::consts::FRAC_PI_3, path::{Path, PathBuf}, sync::Arc, time::{Duration, Instant}};

use ui::{Event, EventContext, Result, Widget, int2, size, vulkan::{BufferUsage, Commands, Context, Image, ImageCreateInfo, ImageType, ImageUsage, ImageView, default}};
use vulkano::{buffer::{Buffer, BufferCreateInfo}, command_buffer::{AutoCommandBufferBuilder, CommandBufferUsage, CopyImageToBufferInfo}, memory::allocator::{AllocationCreateInfo, MemoryTypeFilter}, sync::{self, GpuFuture}};

use crate::{
	cli::{AppConfig, ExplicitFlags}, modes::{ImpostorShadingMode, LightingMode, RendererMode, Shadow3dMode}, renderer::{HexRenderer, ShadowCasterInstance, TileMeta, mesh3d::{Mesh3dCell, Mesh3dRenderer}},
	world::{DEFAULT_WORLD_PARAMS_PATH, DEFAULT_WORLD_RADIUS, HexCell, ProceduralParams, ProceduralWorld, WorldLayout, build_debug_grid, build_shrub_grid, build_water_grid},
};

pub const REF_HEIGHT: f32 = 2400.;
pub const REF_TILE_PX: f32 = 512.;
const MAX_ZOOM_RATE_PER_SEC: f32 = std::f32::consts::E;
/// Max pointer travel (window px) between press and release for a left-click
/// to count as a pick instead of a pan drag.
const PICK_CLICK_SLOP_PX: f32 = 4.0;

/// True when `position` is within click slop of the press point `start` —
/// i.e. the press/release pair was an undragged left-click, not a pan drag.
fn is_undragged_click(start: int2, position: int2) -> bool {
	let dx = (position.x - start.x) as f32;
	let dy = (position.y - start.y) as f32;
	dx * dx + dy * dy <= PICK_CLICK_SLOP_PX * PICK_CLICK_SLOP_PX
}

/// Caps how quickly `zoom` can change across rapid zoom-in and zoom-out events.
fn throttle_zoom_factor(factor: f32, last_zoom: &mut Option<Instant>, now: Instant) -> f32 {
	if (factor - 1.).abs() < f32::EPSILON {
		return factor;
	}
	let throttled = match *last_zoom {
		Some(prev) => {
			let dt = now.saturating_duration_since(prev).as_secs_f32();
			let max_ratio = (MAX_ZOOM_RATE_PER_SEC * dt).exp();
			factor.clamp(1. / max_ratio, max_ratio)
		},
		None => factor,
	};
	*last_zoom = Some(now);
	throttled
}

struct YawTransition {
	from_angle: f32,
	to_angle: f32,
	start_time: Instant,
	duration: Duration,
}

impl YawTransition {
	fn progress(&self, now: Instant) -> f32 {
		let secs = now.saturating_duration_since(self.start_time).as_secs_f32();
		let dur = self.duration.as_secs_f32().max(1e-6);
		(secs / dur).clamp(0., 1.)
	}

	fn current_angle(&self, now: Instant) -> f32 {
		let t = self.progress(now);
		let eased = t * t * (3. - 2. * t);
		self.from_angle + (self.to_angle - self.from_angle) * eased
	}
}

pub fn rotate_iso(v: [f32; 2], angle: f32, sin_pitch: f32) -> [f32; 2] {
	let sin_p = sin_pitch.max(1e-4);
	let (sin_a, cos_a) = angle.sin_cos();
	let uy = v[1] / sin_p;
	[v[0] * cos_a - uy * sin_a, (v[0] * sin_a + uy * cos_a) * sin_p]
}

/// Base-space camera pan that centres world point `target_xz` (on the
/// `y = plane_y` plane) in a `width`x`height` viewport — the analytic
/// inverse of the screen mapping in `view_px_to_tile` /
/// `build_iso_ortho_view_proj` (centre NDC is 0,0, so the camera offset
/// in pixels must equal the target's unpanned screen position).
fn camera_offset_for_centre(width: f32, height: f32, zoom: f32, pitch: f32, view_angle: f32, target_xz: [f32; 2], plane_y: f32) -> [f32; 2] {
	let w = width.max(1.);
	let h = height.max(1.);
	let viewport_scale = h / REF_HEIGHT;
	let tile_px = REF_TILE_PX * viewport_scale * zoom;
	// Clip position of the target with a zero camera offset. The mesh
	// shaders feed engine `(x, y, z)` straight into the VP, and
	// `screen_px_to_world_xz` (pick) inverts exactly that system, so
	// framing in the same convention centres the picked hex on screen.
	// The VP translation terms are `-(2/width) * cam_off_px[0]` (x) and
	// `+(2/height) * cam_off_px[1]` (y), so zeroing the clip centre gives
	// the required pixel offset.
	let vp = crate::renderer::mesh3d::build_iso_ortho_view_proj(w, h, tile_px, pitch, view_angle, [0., 0.]);
	let t = [target_xz[0], plane_y, target_xz[1]];
	let clip_x = vp[0][0] * t[0] + vp[1][0] * t[1] + vp[2][0] * t[2];
	let clip_y = vp[0][1] * t[0] + vp[1][1] * t[1] + vp[2][1] * t[2];
	let cam_off_px = [clip_x * w * 0.5, -clip_y * h * 0.5];
	let screen_offset = [cam_off_px[0] / (viewport_scale * zoom), cam_off_px[1] / (viewport_scale * zoom)];
	rotate_iso(screen_offset, -view_angle, pitch.sin())
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
	let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
	[v[0] / len, v[1] / len, v[2] / len]
}

fn resolve_effective_renderer_mode(base_mode: RendererMode, tile_px: f32, close_3d_tile_px: f32) -> RendererMode { if close_3d_tile_px > 0. && tile_px >= close_3d_tile_px { RendererMode::Mesh3d } else { base_mode } }

pub struct PickedHexTile {
	pub q: i32,
	pub r: i32,
	pub world_xz: [f32; 2],
	pub variant_index: Option<usize>,
	pub variant_name: Option<&'static str>,
	pub yaw_index: usize,
}

impl PickedHexTile {
	pub fn format_pick(&self, px: [f32; 2]) -> String {
		format!(
			"PICK ({:.1},{:.1}) -> world=({:.3},{:.3}) hex=({},{}) variant={}({:?}) yaw={}deg",
			px[0],
			px[1],
			self.world_xz[0],
			self.world_xz[1],
			self.q,
			self.r,
			self.variant_name.unwrap_or("<none>"),
			self.variant_index,
			self.yaw_index * 60,
		)
	}
}

pub struct App {
	renderer: HexRenderer,
	mesh3d_renderer: Option<Mesh3dRenderer>,
	source_3d_renderer: Option<Mesh3dRenderer>,
	impostor_renderer: Option<Mesh3dRenderer>,
	renderer_mode: RendererMode,
	source_3d: bool,
	source_3d_held: bool,
	shadow_3d_mode: Shadow3dMode,
	impostor_shading: ImpostorShadingMode,
	cells: Vec<HexCell>,
	debug_world: bool,
	water_world: bool,
	shrub_world: bool,
	world_layout_override: Option<WorldLayout>,
	mangrove_world: ProceduralWorld,
	world_params_path: PathBuf,
	world_epoch: u64,
	biome_map_epoch: Option<u64>,
	/// Camera pan stored in base (yaw = 0, zoom = 1.0) screen-pixel space.
	pub camera_offset: [f32; 2],
	/// One-shot `--frame-world`/`--frame-hex` target applied at first paint
	/// (needs the real viewport size), then cleared.
	pending_frame: Option<([f32; 2], String)>,
	pub rotate_half_res: bool,
	pub scatter_accum_tile_px: f32,
	pub close_3d_tile_px: f32,
	pub zoom: f32,
	last_zoom: Option<Instant>,
	view_yaw_index: usize,
	free_yaw: f32,
	yaw_transition: Option<YawTransition>,
	dragging: bool,
	/// Left-button press point; a pick fires on release only when the pointer
	/// stayed within `PICK_CLICK_SLOP_PX` of it (undragged click).
	drag_start: Option<int2>,
	rotating: bool,
	drag_angle: f32,
	last_pointer: Option<int2>,
	sun_dir: [f32; 3],
	lighting_mode: LightingMode,
	/// Wall-clock ms spent in `HexRenderer::new` and initial world generation, for `--profile`.
	pub load_renderer_ms: f64,
	pub load_world_ms: f64,
	skip_clear: bool,
	start_time: Instant,
}

/// Camera/yaw state derived from an [`AppConfig`] at startup. Shared by
/// [`App::new`] and headless batch reconfiguration so both produce identical
/// frames for the same flags.
pub struct InitialView {
	pub yaw_deg: f32,
	pub yaw_from_def: bool,
	pub zoom: f32,
	pub camera_offset: [f32; 2],
	pub view_yaw_index: usize,
	pub free_yaw: f32,
	pub drag_angle: f32,
	pub rotating: bool,
	pub snap_yaw_angles: Option<(f32, f32)>,
}

impl App {
	pub fn new(context: &Context, commands: &mut Commands, cfg: &AppConfig) -> Result<Self> {
		let props = context.device.physical_device().properties();
		println!("Using GPU: {} ({:?})", props.device_name, props.device_type);
		let world_params_path = cfg.world_params.clone().unwrap_or_else(|| PathBuf::from(DEFAULT_WORLD_PARAMS_PATH));
		let mut params = ProceduralParams::load_or_default(&world_params_path);
		if let Some(layout) = cfg.world_layout {
			params.layout = layout;
		}
		// Resolve the reference definition first so its camera block is
		// available to effective_camera even when only --world-layout
		// reference was passed.
		params.resolve_reference_definition();
		let view = Self::initial_view(cfg, &params, ExplicitFlags::from_env())?;
		let (initial_yaw_deg, yaw_from_def) = (view.yaw_deg, view.yaw_from_def);
		let _ = (initial_yaw_deg, yaw_from_def);
		let base_renderer_mode = cfg.renderer_mode;
		let t_renderer = std::time::Instant::now();
		let renderer = HexRenderer::new(context, commands, Path::new("assets/baked"), cfg.skip_clear)?;
		let mesh3d_renderer = if base_renderer_mode == RendererMode::Mesh3d && !cfg.source_3d { Some(Mesh3dRenderer::new(context, commands, Path::new("assets"), cfg.skip_clear)?) } else { None };
		let source_3d_renderer = if base_renderer_mode == RendererMode::Mesh3d && cfg.source_3d { Some(Mesh3dRenderer::new_source(context, commands, Path::new("assets"), cfg.skip_clear)?) } else { None };
		let impostor_renderer = if matches!(base_renderer_mode, RendererMode::Impostor3d | RendererMode::Scatter) { Some(Mesh3dRenderer::new_impostors(context, commands, Path::new("assets"), cfg.skip_clear)?) } else { None };
		let load_renderer_ms = t_renderer.elapsed().as_secs_f64() * 1000.;
		let t_world = std::time::Instant::now();
		let mut mangrove_world = ProceduralWorld::with_params_and_align(params, renderer.align_y_offset());
		let cells = if cfg.debug_world {
			build_debug_grid(1)
		} else if cfg.water_world {
			build_water_grid(1)
		} else if cfg.shrub_world {
			build_shrub_grid(1)
		} else {
			mangrove_world.extend_radius(DEFAULT_WORLD_RADIUS);
			mangrove_world.cells().to_vec()
		};
		let load_world_ms = t_world.elapsed().as_secs_f64() * 1000.;
		// Sun at 13 deg zenith angle (77 deg elevation) for natural world, 45 deg for debug_tile
		let expected_elev = (90f32 - 13f32).to_radians();
		assert!(
			(renderer.sun_elev - expected_elev).abs() < 1e-3,
			"Baked sun_elev ({:.2} deg) does not match runtime sun elevation ({:.2} deg)",
			renderer.sun_elev.to_degrees(),
			expected_elev.to_degrees()
		);
		let elev = if cfg.debug_world { renderer.debug_sun_elev } else { renderer.sun_elev };
		let sun_dir = normalize3([0., elev.sin(), elev.cos()]);

		Ok(Self {
			renderer,
			mesh3d_renderer,
			source_3d_renderer,
			impostor_renderer,
			renderer_mode: base_renderer_mode,
			source_3d: cfg.source_3d,
			source_3d_held: false,
			shadow_3d_mode: cfg.shadow_3d_mode,
			impostor_shading: cfg.impostor_shading,
			cells,
			debug_world: cfg.debug_world,
			water_world: cfg.water_world,
			shrub_world: cfg.shrub_world,
			world_layout_override: cfg.world_layout,
			mangrove_world,
			world_params_path,
			world_epoch: 0,
			biome_map_epoch: None,
			camera_offset: view.camera_offset,
			pending_frame: cfg.frame_world_target(),
			rotate_half_res: cfg.rotate_half_res,
			scatter_accum_tile_px: cfg.scatter_accum_tile_px,
			close_3d_tile_px: cfg.close_3d_tile_px,
			zoom: view.zoom,
			last_zoom: None,
			view_yaw_index: view.view_yaw_index,
			free_yaw: view.free_yaw,
			yaw_transition: view.snap_yaw_angles.map(|(from_angle, to_angle)| YawTransition { from_angle, to_angle, start_time: Instant::now(), duration: Duration::from_millis(180) }),
			dragging: false,
			drag_start: None,
			rotating: view.rotating,
			drag_angle: view.drag_angle,
			last_pointer: None,
			sun_dir,
			lighting_mode: cfg.lighting_mode,
			load_renderer_ms,
			load_world_ms,
			skip_clear: cfg.skip_clear,
			start_time: Instant::now(),
		})
	}

	/// Camera/rotation state `App::new` starts from for `cfg`. Split out so
	/// headless batch jobs can reset an existing `App` to exactly the same
	/// state without reloading GPU resources.
	pub fn initial_view(cfg: &AppConfig, params: &ProceduralParams, explicit: ExplicitFlags) -> std::result::Result<InitialView, String> {
		let (yaw_deg, zoom, pan, yaw_from_def) = cfg.effective_camera_with(params, explicit);
		let nearest_step = (yaw_deg / 60.).round() as isize;
		let snapped_deg = (nearest_step as f32) * 60.;
		let is_exact_step = (yaw_deg - snapped_deg).abs() < 1e-3;
		let snap_yaw_angles = if cfg.renderer_mode == RendererMode::Sprite && !is_exact_step {
			if !cfg.interactive {
				let source = if yaw_from_def { "from world definition camera_yaw_deg" } else { "from --yaw" };
				return Err(format!(
					"sprite mode requires a 60° yaw step (got {yaw_deg}° {source}, nearest {snapped_deg}°); pass a multiple of 60° via --yaw or use --renderer scatter/impostor/3d"
				));
			}
			Some((yaw_deg.to_radians(), (nearest_step as f32) * FRAC_PI_3))
		} else {
			None
		};
		Ok(InitialView {
			yaw_deg,
			yaw_from_def,
			zoom,
			camera_offset: pan,
			view_yaw_index: nearest_step.rem_euclid(6) as usize,
			free_yaw: yaw_deg.to_radians(),
			drag_angle: yaw_deg.to_radians(),
			rotating: false,
			snap_yaw_angles,
		})
	}

	/// Apply a batch job's view/renderer configuration in place. Everything
	/// view-related is reset to the state `App::new` would start with; GPU
	/// caches (device, baked assets, world) are kept. World selection is fixed
	/// for the lifetime of a batch process and yields an error if changed.
	pub fn apply_view_config(&mut self, cfg: &AppConfig, explicit: ExplicitFlags) -> std::result::Result<(), String> {
		let requested_params = cfg.world_params.clone().unwrap_or_else(|| PathBuf::from(DEFAULT_WORLD_PARAMS_PATH));
		if cfg.debug_world != self.debug_world || cfg.water_world != self.water_world || cfg.shrub_world != self.shrub_world || cfg.world_layout != self.world_layout_override || requested_params != self.world_params_path {
			return Err(format!(
				"batch job changes the world selection (--debug-world/--water-world/--shrub-world/--world-layout/--world-params); run it in its own batch process (this batch: {})",
				self.world_params_path.display()
			));
		}
		let view = Self::initial_view(cfg, self.mangrove_world.params(), explicit)?;
		self.renderer_mode = cfg.renderer_mode;
		self.source_3d = cfg.source_3d;
		self.source_3d_held = false;
		self.shadow_3d_mode = cfg.shadow_3d_mode;
		self.impostor_shading = cfg.impostor_shading;
		self.camera_offset = view.camera_offset;
		self.pending_frame = cfg.frame_world_target();
		self.rotate_half_res = cfg.rotate_half_res;
		self.scatter_accum_tile_px = cfg.scatter_accum_tile_px;
		self.close_3d_tile_px = cfg.close_3d_tile_px;
		self.zoom = view.zoom;
		self.last_zoom = None;
		self.view_yaw_index = view.view_yaw_index;
		self.free_yaw = view.free_yaw;
		self.yaw_transition = view.snap_yaw_angles.map(|(from_angle, to_angle)| YawTransition { from_angle, to_angle, start_time: Instant::now(), duration: Duration::from_millis(180) });
		self.dragging = false;
		self.drag_start = None;
		self.rotating = view.rotating;
		self.drag_angle = view.drag_angle;
		self.last_pointer = None;
		self.lighting_mode = cfg.lighting_mode;
		Ok(())
	}

	pub(super) fn effective_renderer_mode(&self, tile_px: f32) -> RendererMode { resolve_effective_renderer_mode(self.renderer_mode, tile_px, self.close_3d_tile_px) }

	pub(super) fn use_source_3d(&self) -> bool { self.source_3d || self.source_3d_held }

	fn tile_px_for_height(&self, height: f32) -> f32 {
		let viewport_scale = (height.max(1.) / REF_HEIGHT).max(1e-3);
		REF_TILE_PX * viewport_scale * self.zoom
	}

	fn apply_zoom(&mut self, factor: f32, viewport_height: f32, prev_free_yaw: bool, cur_angle: f32, now: Instant) {
		let factor = throttle_zoom_factor(factor, &mut self.last_zoom, now);
		self.zoom *= factor;
		let new_free_yaw = self.effective_renderer_mode(self.tile_px_for_height(viewport_height)).has_free_yaw();
		self.sync_yaw_mode(prev_free_yaw, new_free_yaw, cur_angle, now);
	}

	fn sync_yaw_mode(&mut self, prev_free_yaw: bool, new_free_yaw: bool, cur_angle: f32, now: Instant) {
		if !prev_free_yaw && new_free_yaw {
			self.free_yaw = match &self.yaw_transition {
				Some(tr) => tr.to_angle,
				None => cur_angle,
			};
		} else if prev_free_yaw && !new_free_yaw {
			let nearest_step = (cur_angle / FRAC_PI_3).round() as isize;
			self.view_yaw_index = nearest_step.rem_euclid(6) as usize;
			let to_angle = (nearest_step as f32) * FRAC_PI_3;
			if !self.rotating && (cur_angle - to_angle).abs() > 1e-4 {
				self.yaw_transition = Some(YawTransition { from_angle: cur_angle, to_angle, start_time: now, duration: Duration::from_millis(180) });
			} else {
				self.yaw_transition = None;
			}
		}
	}

	pub(super) fn scene_key(&self) -> u64 { (self.world_epoch << 1) | u64::from(self.debug_world) }

	pub(super) fn reload_world_params_if_changed(&mut self) -> bool {
		match ProceduralParams::load(&self.world_params_path) {
			Ok(mut params) => {
				if let Some(layout) = self.world_layout_override {
					params.layout = layout;
				}
				if params == *self.mangrove_world.params() {
					return false;
				}
				let mut world = ProceduralWorld::with_params_and_align(params, self.renderer.align_y_offset());
				world.extend_radius(DEFAULT_WORLD_RADIUS);
				self.mangrove_world = world;
				if !self.debug_world && !self.water_world && !self.shrub_world {
					self.cells = self.mangrove_world.cells().to_vec();
				}
				self.world_epoch += 1;
				println!("Reloaded {} (reset procedural world)", self.world_params_path.display());
				true
			},
			Err(err) => {
				eprintln!("Warning: {err}");
				false
			},
		}
	}

	pub(super) fn ensure_mangrove_coverage(&mut self, width: f32, height: f32, px_per_world: f32, sin_pitch: f32, view_angle: f32, cam_off_px: [f32; 2]) {
		if self.debug_world || self.water_world || self.shrub_world {
			return;
		}
		if self.mangrove_world.extend_for_view(width, height, px_per_world, sin_pitch, view_angle, cam_off_px) {
			self.cells = self.mangrove_world.cells().to_vec();
			self.world_epoch += 1;
		}
	}

	/// Apply a pending `--frame-world`/`--frame-hex` request for this
	/// viewport size by solving the camera pan analytically (see
	/// `camera_offset_for_centre`). Called at the start of every paint;
	/// a no-op once consumed. Prints the resolved pan so it can be baked
	/// into a world definition's camera block.
	pub(super) fn apply_pending_frame(&mut self, width: f32, height: f32) {
		let Some((target_xz, label)) = self.pending_frame.take() else { return };
		let tile_px = self.tile_px_for_height(height);
		let effective_mode = self.effective_renderer_mode(tile_px);
		let pitch = self.renderer.pitch;
		let view_angle = self.current_view_angle(Instant::now(), effective_mode.has_free_yaw());
		self.camera_offset = camera_offset_for_centre(width, height, self.zoom, pitch, view_angle, target_xz, 0.);
		println!("FRAME {label} -> pan=({:.1},{:.1}) zoom={:.3} yaw={:.1}deg", self.camera_offset[0], self.camera_offset[1], self.zoom, view_angle.to_degrees());
	}

	/// Map a top-left screen pixel coordinate onto `world_y = plane_y` and resolve the nearest ground hex tile.
	pub fn view_px_to_tile(&self, width: f32, height: f32, screen_px: [f32; 2], plane_y: f32) -> Option<PickedHexTile> {
		let w = width.max(1.);
		let h = height.max(1.);
		let viewport_scale = h / REF_HEIGHT;
		let tile_px = REF_TILE_PX * viewport_scale * self.zoom;
		let effective_mode = self.effective_renderer_mode(tile_px);
		let pitch = self.renderer.pitch;
		let view_angle = self.current_view_angle(Instant::now(), effective_mode.has_free_yaw());
		let screen_camera_offset = rotate_iso(self.camera_offset, view_angle, pitch.sin());
		let cam_off_px = [screen_camera_offset[0] * viewport_scale * self.zoom, screen_camera_offset[1] * viewport_scale * self.zoom];
		let vp = crate::renderer::mesh3d::build_iso_ortho_view_proj(w, h, tile_px, pitch, view_angle, cam_off_px);
		let world_xz = crate::renderer::mesh3d::screen_px_to_world_xz(vp, w, h, screen_px, plane_y)?;
		let (q, r) = crate::world::world_to_nearest_hex(world_xz[0] as f32, world_xz[1] as f32);
		let cell = self.cells.iter().find(|c| c.q == q && c.r == r && !crate::world::catalogue::registry().is_feature(c.variant_index));
		let variant_index = cell.map(|c| c.variant_index);
		let variant_name = variant_index.and_then(|idx| crate::world::catalogue::registry().names().get(idx).copied());
		let yaw_index = cell.map_or(0, |c| c.yaw_index);
		Some(PickedHexTile { q, r, world_xz, variant_index, variant_name, yaw_index })
	}

	pub(super) fn build_proj_mesh_cells(renderer: &mut HexRenderer, cells: &[HexCell], context: &Context, commands: &mut Commands, yaw_a_idx: usize, yaw_b_idx: usize, use_proj: bool) -> Result<Vec<Mesh3dCell>> {
		let sqrt3 = 3f32.sqrt();
		let mut mesh_cells = Vec::with_capacity(cells.len());
		for c in cells {
			let (tex_a_albedo, tex_a_height, tex_a_shadow, rect_a, tex_b_albedo, tex_b_height, tex_b_shadow, rect_b) = if use_proj {
				let sun_rel = c.yaw_index % 6;
				let a = renderer.ensure_sprite_textures(context, commands, c.variant_index, (c.yaw_index + yaw_a_idx) % 6, sun_rel)?;
				let b = if yaw_b_idx == yaw_a_idx { a } else { renderer.ensure_sprite_textures(context, commands, c.variant_index, (c.yaw_index + yaw_b_idx) % 6, sun_rel)? };
				let ppw_a = a.meta.base_resolution.max(1) as f32 / sqrt3;
				let ppw_b = b.meta.base_resolution.max(1) as f32 / sqrt3;
				(
					a.albedo_id,
					a.height_id,
					a.shadow_id,
					[a.meta.width as f32 / ppw_a, a.meta.height as f32 / ppw_a, a.meta.center_offset_px[0] / ppw_a, a.meta.center_offset_px[1] / ppw_a],
					b.albedo_id,
					b.height_id,
					b.shadow_id,
					[b.meta.width as f32 / ppw_b, b.meta.height as f32 / ppw_b, b.meta.center_offset_px[0] / ppw_b, b.meta.center_offset_px[1] / ppw_b],
				)
			} else {
				(0, 0, 0, [1., 1., 0., 0.], 0, 0, 0, [1., 1., 0., 0.])
			};
			mesh_cells.push(Mesh3dCell {
				variant_index: c.variant_index,
				world_pos: c.world_pos,
				yaw_index: c.yaw_index,
				proj_tex_ids: [tex_a_albedo, tex_b_albedo],
				proj_rect_a: rect_a,
				proj_rect_b: rect_b,
				proj_height_ids: [tex_a_height, tex_b_height],
				proj_shadow_ids: [tex_a_shadow, tex_b_shadow],
				height_scale: renderer.height_scale_for(c.variant_index),
				decal_slice: c.decal_slice,
			});
		}
		Ok(mesh_cells)
	}

	pub(super) fn make_shadow_caster(caster_pos: [f32; 3], caster_height: f32, caster_tex_id: u32, sun_meta: &TileMeta, yaw_radians: f32, sin_sun_elev: f32, height_scale: f32) -> ShadowCasterInstance {
		let sun_base_res = sun_meta.base_resolution.max(1) as f32;
		let sun_world_scale = 3f32.sqrt() / sun_base_res;
		// Sun-view vertical axis is foreshortened by sin(sun_elev); unscale to world Z on Y=0.
		let sun_z_scale = sun_world_scale / sin_sun_elev.max(1e-4);
		ShadowCasterInstance {
			caster_pos,
			caster_height,
			quad_size: [(sun_meta.width + 8) as f32 * sun_world_scale, (sun_meta.height + 8) as f32 * sun_z_scale],
			center_offset: [sun_meta.center_offset_px[0] * sun_world_scale, sun_meta.center_offset_px[1] * sun_z_scale],
			caster_tex_id,
			receiver_h_tex_id: u32::MAX,
			yaw_radians,
			height_scale,
		}
	}

	pub(super) fn build_shadow_casters(renderer: &mut HexRenderer, cells: &[HexCell], context: &Context, commands: &mut Commands, view_angle: f32, sin_sun_elev: f32) -> Result<Vec<ShadowCasterInstance>> {
		let (sin_v, cos_v) = view_angle.sin_cos();
		let mut casters = Vec::with_capacity(cells.len());
		for cell in cells {
			let wx0 = cell.world_pos[0];
			let wz0 = cell.world_pos[2];
			let wx = wx0 * cos_v - wz0 * sin_v;
			let wz = wx0 * sin_v + wz0 * cos_v;
			let sun_rel = cell.yaw_index % 6;
			let (caster_tex_id, sun_meta) = renderer.ensure_sun_caster(context, commands, cell.variant_index, sun_rel)?;
			let height_scale = renderer.height_scale_for(cell.variant_index);
			casters.push(Self::make_shadow_caster([wx, cell.world_pos[1], wz], cell.caster_height, caster_tex_id, &sun_meta, view_angle, sin_sun_elev, height_scale));
		}
		Ok(casters)
	}

	pub fn set_profile_angle(&mut self, angle: f32) {
		self.rotating = true;
		self.drag_angle = angle;
	}

	pub(super) fn current_view_angle(&self, now: Instant, has_free_yaw: bool) -> f32 {
		if self.rotating {
			self.drag_angle
		} else {
			match &self.yaw_transition {
				Some(tr) => tr.current_angle(now),
				None if has_free_yaw => self.free_yaw,
				None => (self.view_yaw_index as f32) * FRAC_PI_3,
			}
		}
	}

	fn rotate_view_yaw(&mut self, delta_steps: isize, has_free_yaw: bool) {
		if delta_steps == 0 {
			return;
		}
		let now = Instant::now();
		let from_angle = self.current_view_angle(now, has_free_yaw);
		self.rotating = false;
		if has_free_yaw {
			let base_target = match &self.yaw_transition {
				Some(tr) => tr.to_angle,
				None => self.free_yaw,
			};
			let to_angle = base_target + (delta_steps as f32) * FRAC_PI_3;
			self.free_yaw = to_angle;
			self.yaw_transition = Some(YawTransition { from_angle, to_angle, start_time: now, duration: Duration::from_millis(240) });
			return;
		}
		let base_target = match &self.yaw_transition {
			Some(tr) => tr.to_angle,
			None => (self.view_yaw_index as f32) * FRAC_PI_3,
		};
		let to_angle = base_target + (delta_steps as f32) * FRAC_PI_3;
		self.view_yaw_index = (self.view_yaw_index as isize + delta_steps).rem_euclid(6) as usize;
		self.yaw_transition = Some(YawTransition { from_angle, to_angle, start_time: now, duration: Duration::from_millis(240) });
	}

	/// Render the current view offscreen and save it as an RGBA PNG.
	pub fn capture_png(&mut self, context: &Context, mut commands: Commands, size: size, out_path: &Path) -> Result {
		let width = size.x;
		let height = size.y;
		let target_image = Image::new(
			&context.memory_allocator,
			&ImageCreateInfo { image_type: ImageType::Dim2d, format: context.format, extent: [width, height, 1], usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_SRC, ..default() },
			&default(),
		)?;
		let target_view = ImageView::new_default(&target_image)?;

		self.paint(context, &mut commands, target_view, size, int2 { x: 0, y: 0 })?;

		let readback = Buffer::new_slice::<u8>(
			&context.memory_allocator,
			&BufferCreateInfo { usage: BufferUsage::TRANSFER_DST, ..default() },
			&AllocationCreateInfo { memory_type_filter: MemoryTypeFilter::PREFER_HOST | MemoryTypeFilter::HOST_RANDOM_ACCESS, ..default() },
			(width * height * 4) as u64,
		)?;

		commands.copy_image_to_buffer(CopyImageToBufferInfo::new(target_image, readback.clone()))?;

		let cmd_buf = commands.build()?;
		sync::now(context.device.clone()).then_execute(context.queue.clone(), cmd_buf)?.then_signal_fence_and_flush()?.wait(None)?;

		let bgra = readback.read()?;
		let mut rgba = Vec::with_capacity((width * height * 4) as usize);
		for px in bgra.chunks_exact(4) {
			rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
		}

		image::save_buffer(out_path, &rgba, width, height, image::ColorType::Rgba8)?;
		Ok(())
	}
}

fn next_screenshot_path() -> PathBuf {
	for i in 1u32.. {
		let path = PathBuf::from(format!("screenshot-{i:03}.png"));
		if !path.exists() {
			return path;
		}
	}
	unreachable!()
}

impl Widget for App {
	fn paint(&mut self, context: &Context, commands: &mut Commands, target: Arc<ImageView>, size: size, _offset: int2) -> Result { self.paint_frame(context, commands, target, size) }

	fn event(&mut self, context: &Context, _commands: &mut Commands, size: size, _event_context: &mut EventContext, event: &Event) -> Result<bool> {
		let viewport_scale = (size.y as f32 / REF_HEIGHT).max(1e-3);
		let sin_pitch = self.renderer.pitch.sin();
		let now = Instant::now();
		let tile_px = self.tile_px_for_height(size.y as f32);
		let has_free_yaw = self.effective_renderer_mode(tile_px).has_free_yaw();
		let view_angle = self.current_view_angle(now, has_free_yaw);
		match *event {
			Event::Trigger => Ok(self.reload_world_params_if_changed()),
			Event::Idle => {
				if let Some(tr) = &self.yaw_transition {
					if tr.progress(Instant::now()) >= 1. {
						self.yaw_transition = None;
					}
					Ok(true)
				} else {
					Ok(false)
				}
			},
			Event::Button { position, button: 0, state } => {
				if state != 0 {
					self.dragging = true;
					self.drag_start = Some(position);
				} else {
					self.dragging = false;
					// Pick only on release of an undragged click; a press that
					// turned into a pan drag must not emit a spurious pick.
					if let Some(start) = self.drag_start.take() {
						if is_undragged_click(start, position) {
							let px = [position.x as f32, position.y as f32];
							if let Some(pick) = self.view_px_to_tile(size.x as f32, size.y as f32, px, 0.) {
								println!("{}", pick.format_pick(px));
							}
						}
					}
				}
				self.last_pointer = if self.dragging || self.rotating { Some(position) } else { None };
				Ok(false)
			},
			Event::Button { position, button: 1, state } => {
				let now = Instant::now();
				if state != 0 {
					self.drag_angle = self.current_view_angle(now, has_free_yaw);
					self.yaw_transition = None;
					self.rotating = true;
					self.last_pointer = Some(position);
					Ok(true) // temporary override: to test scatter match
				//Ok(false)
				} else if self.rotating {
					self.rotating = false;
					self.last_pointer = if self.dragging { Some(position) } else { None };
					if has_free_yaw {
						self.free_yaw = self.drag_angle;
						self.yaw_transition = None;
					} else {
						let nearest_step = (self.drag_angle / FRAC_PI_3).round() as isize;
						self.view_yaw_index = nearest_step.rem_euclid(6) as usize;
						let to_angle = (nearest_step as f32) * FRAC_PI_3;
						self.yaw_transition = Some(YawTransition { from_angle: self.drag_angle, to_angle, start_time: now, duration: Duration::from_millis(180) });
					}
					Ok(true)
				} else {
					Ok(false)
				}
			},
			Event::Motion { position, .. } if self.dragging || self.rotating => {
				if let Some(prev) = self.last_pointer {
					if self.dragging {
						let delta = [-(position.x - prev.x) as f32 / (viewport_scale * self.zoom), -(position.y - prev.y) as f32 / (viewport_scale * self.zoom)];
						let base_delta = rotate_iso(delta, -view_angle, sin_pitch);
						self.camera_offset[0] += base_delta[0];
						self.camera_offset[1] += base_delta[1];
					}
					if self.rotating {
						let dx = (position.x - prev.x) as f32 / viewport_scale;
						self.drag_angle += dx * 0.006;
					}
				}
				self.last_pointer = Some(position);
				Ok(true)
			},
			Event::Scroll(delta) => {
				let factor = if delta < 0 { 1.1 } else { 1. / 1.1 };
				self.apply_zoom(factor, size.y as f32, has_free_yaw, view_angle, now);
				Ok(true)
			},
			Event::Key(ch) => {
				let step = 4. * (REF_HEIGHT / 720.) / self.zoom;
				let mut pan_screen = None;
				match ch {
					'w' => pan_screen = Some([0., step]),
					's' => pan_screen = Some([0., -step]),
					'a' => pan_screen = Some([-step, 0.]),
					'd' => pan_screen = Some([step, 0.]),
					'=' | '+' => {
						self.apply_zoom(1.05, size.y as f32, has_free_yaw, view_angle, now);
					},
					'-' => {
						self.apply_zoom(1. / 1.05, size.y as f32, has_free_yaw, view_angle, now);
					},
					'q' | 'Q' => self.rotate_view_yaw(-1, has_free_yaw),
					'e' | 'E' => self.rotate_view_yaw(1, has_free_yaw),
					'm' => {
						self.lighting_mode = self.lighting_mode.next();
					},
					'g' => {
						self.shadow_3d_mode = self.shadow_3d_mode.toggle();
						println!("3D shadow mode: {}", self.shadow_3d_mode.as_str());
					},
					'p' => {
						self.impostor_shading = self.impostor_shading.next();
						println!("Impostor shading: {}", self.impostor_shading.as_str());
					},
					'r' => {
						let next_mode = self.renderer_mode.next();
						self.rotating = false;
						self.yaw_transition = None;
						self.renderer_mode = next_mode;
						let new_free_yaw = self.effective_renderer_mode(self.tile_px_for_height(size.y as f32)).has_free_yaw();
						self.sync_yaw_mode(has_free_yaw, new_free_yaw, view_angle, now);
						println!("Renderer: {}", self.renderer_mode.as_str());
					},
					'u' | 'U' => {
						if self.source_3d_held {
							return Ok(false);
						}
						self.source_3d_held = true;
					},
					't' => {
						self.debug_world = !self.debug_world;
						self.cells = if self.debug_world {
							build_debug_grid(1)
						} else if self.water_world {
							build_water_grid(1)
						} else if self.shrub_world {
							build_shrub_grid(1)
						} else {
							self.mangrove_world.cells().to_vec()
						};
						self.world_epoch += 1;
						let elev = if self.debug_world { self.renderer.debug_sun_elev } else { self.renderer.sun_elev };
						self.sun_dir = normalize3([0., elev.sin(), elev.cos()]);
					},
					'⎙' | '\u{F70A}' => {
						if size.x == 0 || size.y == 0 {
							return Ok(false);
						}
						let commands = AutoCommandBufferBuilder::primary(context.command_buffer_allocator.clone(), context.queue.queue_family_index(), CommandBufferUsage::OneTimeSubmit)?;
						let out_path = next_screenshot_path();
						self.capture_png(context, commands, size, &out_path)?;
						println!("Saved screenshot to {}", out_path.display());
						return Ok(false);
					},
					_ => return Ok(false),
				}
				if let Some(delta) = pan_screen {
					let base_delta = rotate_iso(delta, -view_angle, sin_pitch);
					self.camera_offset[0] += base_delta[0];
					self.camera_offset[1] += base_delta[1];
				}
				Ok(true)
			},
			Event::KeyRelease('u' | 'U') => {
				if self.source_3d_held {
					self.source_3d_held = false;
					Ok(true)
				} else {
					Ok(false)
				}
			},
			_ => Ok(false),
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::renderer::mesh3d::build_iso_ortho_view_proj;

	#[test]
	fn yaw_transition_interpolates_and_clamps() {
		let start = Instant::now();
		let tr = YawTransition { from_angle: 0., to_angle: FRAC_PI_3, start_time: start, duration: Duration::from_millis(200) };
		assert!((tr.current_angle(start) - 0.).abs() < 1e-6);
		assert!((tr.current_angle(start + Duration::from_millis(100)) - FRAC_PI_3 * 0.5).abs() < 1e-5);
		assert!((tr.current_angle(start + Duration::from_millis(200)) - FRAC_PI_3).abs() < 1e-6);
		assert!((tr.current_angle(start + Duration::from_millis(500)) - FRAC_PI_3).abs() < 1e-6);
	}

	#[test]
	fn rotate_iso_roundtrips_and_matches_60_deg() {
		let sin_pitch = std::f32::consts::FRAC_PI_4.sin();
		let v = [10., -5.];
		let r = rotate_iso(v, FRAC_PI_3, sin_pitch);
		let back = rotate_iso(r, -FRAC_PI_3, sin_pitch);
		assert!((back[0] - v[0]).abs() < 1e-4);
		assert!((back[1] - v[1]).abs() < 1e-4);
	}

	#[test]
	fn ortho_view_proj_matches_25d_screen_mapping() {
		let width = 1280.;
		let height = 720.;
		let tile_px = 512. * (height / REF_HEIGHT);
		let pitch = std::f32::consts::FRAC_PI_4;
		let view_angle = 0.42f32;
		let cam_off = [15f32, -8f32];
		let vp = build_iso_ortho_view_proj(width, height, tile_px, pitch, view_angle, cam_off);

		let world = [2.3f32, 0.7f32, -1.5f32];
		let world_3d = [world[0], world[1], -world[2]];
		let (sin_v, cos_v) = view_angle.sin_cos();
		let vx = world[0] * cos_v + world[2] * sin_v;
		let vz = -world[0] * sin_v + world[2] * cos_v;
		let sqrt3 = 3f32.sqrt();
		let sx = (tile_px / sqrt3) * vx;
		let sy = (tile_px * sqrt3 * 0.5 * pitch.sin() / 1.5) * vz + world[1] * (tile_px / sqrt3) * pitch.cos();
		let expected_ndc_x = (sx - cam_off[0]) * (2. / width);
		let expected_clip_y = (sy + cam_off[1]) * (2. / height);

		let clip_x = vp[0][0] * world_3d[0] + vp[1][0] * world_3d[1] + vp[2][0] * world_3d[2] + vp[3][0];
		let clip_y = vp[0][1] * world_3d[0] + vp[1][1] * world_3d[1] + vp[2][1] * world_3d[2] + vp[3][1];
		assert!((clip_x - expected_ndc_x).abs() < 1e-5);
		assert!((clip_y - expected_clip_y).abs() < 1e-5);
	}

	#[test]
	fn camera_offset_for_centre_roundtrips_through_pick_unprojection() {
		use crate::renderer::mesh3d::screen_px_to_world_xz;
		let pitch = std::f32::consts::FRAC_PI_4;
		for &(width, height, zoom, view_deg, target) in &[
			(1280f32, 720f32, 1.0f32, 0f32, [0f32, 0f32]),
			(1920., 1080., 0.17, 180., [2.5, -19.5]),
			(1280., 720., 4.0, 225., [-13.86, -21.]),
			(800., 600., 2.5, 15., [40., 12.]),
			(2560., 1440., 0.5, 310., [-30., -33.]),
		] {
			let view_angle = view_deg.to_radians();
			let offset = camera_offset_for_centre(width, height, zoom, pitch, view_angle, target, 0.);
			let viewport_scale = height / REF_HEIGHT;
			let tile_px = REF_TILE_PX * viewport_scale * zoom;
			let screen_offset = rotate_iso(offset, view_angle, pitch.sin());
			let cam_off = [screen_offset[0] * viewport_scale * zoom, screen_offset[1] * viewport_scale * zoom];
			let vp = build_iso_ortho_view_proj(width, height, tile_px, pitch, view_angle, cam_off);
			let recovered = screen_px_to_world_xz(vp, width, height, [width / 2., height / 2.], 0.).unwrap();
			assert!(
				(recovered[0] - target[0]).abs() < 1e-3 && (recovered[1] - target[1]).abs() < 1e-3,
				"centre roundtrip failed for target {target:?} yaw {view_deg} zoom {zoom}: recovered {recovered:?} via offset {offset:?}"
			);
		}
	}

	#[test]
	fn close_zoom_switches_non_3d_modes_to_3d() {
		for mode in [RendererMode::Sprite, RendererMode::Scatter, RendererMode::Impostor3d, RendererMode::Mesh3d] {
			assert_eq!(resolve_effective_renderer_mode(mode, 511.9, 512.), mode);
			assert_eq!(resolve_effective_renderer_mode(mode, 512., 512.), RendererMode::Mesh3d);
			assert_eq!(resolve_effective_renderer_mode(mode, 800., 512.), RendererMode::Mesh3d);
			assert_eq!(resolve_effective_renderer_mode(mode, 800., 0.), mode);
		}
	}

	#[test]
	fn zoom_throttle_caps_rapid_zoom_out_and_zoom_in() {
		let start = Instant::now();
		let mut last_zoom = None;

		// First zoom-out step is unthrottled.
		let first = throttle_zoom_factor(1. / 1.1, &mut last_zoom, start);
		assert!((first - 1. / 1.1).abs() < 1e-6);

		// Rapid zoom-out steps within 1 second cannot exceed exp(-MAX_ZOOM_RATE_PER_SEC).
		let mut zoom = 1f32;
		for i in 1..=100 {
			let t = start + Duration::from_millis(i * 10);
			zoom *= throttle_zoom_factor(1. / 1.1, &mut last_zoom, t);
		}
		let expected_min = (-MAX_ZOOM_RATE_PER_SEC).exp();
		assert!((zoom - expected_min).abs() < 1e-4);

		// Rapid zoom-in steps within 1 second cannot exceed exp(MAX_ZOOM_RATE_PER_SEC).
		let zoom_in_start = start + Duration::from_secs(2);
		let first_in = throttle_zoom_factor(1.1, &mut last_zoom, zoom_in_start);
		assert!((first_in - 1.1).abs() < 1e-6);

		let mut zoom_in = 1f32;
		for i in 1..=100 {
			let t = zoom_in_start + Duration::from_millis(i * 10);
			zoom_in *= throttle_zoom_factor(1.1, &mut last_zoom, t);
		}
		let expected_max = MAX_ZOOM_RATE_PER_SEC.exp();
		assert!((zoom_in - expected_max).abs() < 1e-3);

		// Slow zoom-out after a long pause is unthrottled.
		let slow = throttle_zoom_factor(1. / 1.1, &mut last_zoom, zoom_in_start + Duration::from_secs(2));
		assert!((slow - 1. / 1.1).abs() < 1e-6);
	}

	#[test]
	fn pick_fires_only_on_undragged_clicks() {
		let start = int2 { x: 100, y: 100 };
		// Stationary click and sub-slop jitter count as clicks.
		assert!(is_undragged_click(start, int2 { x: 100, y: 100 }));
		assert!(is_undragged_click(start, int2 { x: 103, y: 102 }));
		assert!(is_undragged_click(start, int2 { x: 104, y: 100 }));
		// Diagonal travel beyond the slop radius is a drag, not a click.
		assert!(!is_undragged_click(start, int2 { x: 103, y: 103 }));
		assert!(!is_undragged_click(start, int2 { x: 105, y: 100 }));
		assert!(!is_undragged_click(start, int2 { x: 100, y: 95 }));
	}

	#[test]
	fn sprite_initial_view_rejects_non_60_headless_and_snaps_interactive() {
		let params = ProceduralParams::default();
		let explicit = ExplicitFlags::default();

		let mut headless_cfg = AppConfig::default();
		headless_cfg.renderer_mode = RendererMode::Sprite;
		headless_cfg.initial_yaw_deg = 25.;
		assert!(App::initial_view(&headless_cfg, &params, explicit).is_err());

		let mut interactive_cfg = headless_cfg.clone();
		interactive_cfg.interactive = true;
		let view = App::initial_view(&interactive_cfg, &params, explicit).unwrap();
		assert_eq!(view.view_yaw_index, 0);
		let (from, to) = view.snap_yaw_angles.expect("expected snap transition");
		assert!((from - 25f32.to_radians()).abs() < 1e-6);
		assert!((to - 0.).abs() < 1e-6);

		interactive_cfg.initial_yaw_deg = 195.;
		let view_195 = App::initial_view(&interactive_cfg, &params, explicit).unwrap();
		assert_eq!(view_195.view_yaw_index, 3);
		let (from, to) = view_195.snap_yaw_angles.expect("expected snap transition");
		assert!((from - 195f32.to_radians()).abs() < 1e-6);
		assert!((to - 180f32.to_radians()).abs() < 1e-5);

		interactive_cfg.initial_yaw_deg = 60.;
		let aligned = App::initial_view(&interactive_cfg, &params, explicit).unwrap();
		assert_eq!(aligned.view_yaw_index, 1);
		assert!(aligned.snap_yaw_angles.is_none());
	}
}
