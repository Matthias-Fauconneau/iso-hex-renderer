#![feature(slice_from_ptr_range)]

mod renderer;
mod world;

use std::{
    f32::consts::FRAC_PI_3,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};
use renderer::{
    mesh3d::{
        build_iso_ortho_view_proj, build_sun_shadow_view_proj, Mesh3dCell, Mesh3dRenderer,
        Mesh3dUniforms, GLB_TO_WORLD_SCALE,
    },
    build_sdf_shadow_uv, HexRenderer, HexTileInstance, HexTileUniforms, ScatterTile,
    ScatterUniforms, ShadowCasterInstance, ShadowUniforms, TileMeta,
};
use ui::{
    int2, run_with_gpu, size,
    vulkan::{default, BufferUsage, Commands, Context, Format, Image, ImageCreateInfo, ImageType, ImageUsage, ImageView},
    Event, EventContext, GpuPreference, Result, Widget,
};
use vulkano::{
    buffer::{Buffer, BufferCreateInfo},
    command_buffer::{allocator::StandardCommandBufferAllocator, AutoCommandBufferBuilder, CommandBufferUsage, CopyImageToBufferInfo},
    descriptor_set::allocator::StandardDescriptorSetAllocator,
    device::{Device, DeviceCreateInfo, DeviceFeatures, QueueCreateInfo, QueueFlags},
    instance::{Instance, InstanceCreateInfo},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    sync::{self, GpuFuture},
    VulkanLibrary,
};

use world::{build_debug_grid, build_river_grid, print_used_tiles, HexCell, DEFAULT_WORLD_RADIUS};

const REF_HEIGHT: f32 = 2400.0;
const REF_TILE_PX: f32 = 512.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum LightingMode {
    Albedo = 0,
    DiffuseOnly = 1,
    Shadowed = 2,
    ShadowDebug = 3,
}

impl LightingMode {
    fn has_shadows(self) -> bool {
        matches!(self, Self::Shadowed | Self::ShadowDebug)
    }

    fn next(self) -> Self {
        match self {
            Self::Albedo => Self::DiffuseOnly,
            Self::DiffuseOnly => Self::Shadowed,
            Self::Shadowed => Self::ShadowDebug,
            Self::ShadowDebug => Self::Albedo,
        }
    }

    #[allow(unused)] fn as_str(self) -> &'static str {
        match self {
            Self::Albedo => "albedo",
            Self::DiffuseOnly => "diffuse-only",
            Self::Shadowed => "shadowed",
            Self::ShadowDebug => "shadow-debug",
        }
    }

    fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "albedo" => Ok(Self::Albedo),
            "diffuse-only" | "diffuse" => Ok(Self::DiffuseOnly),
            "shadowed" | "shadow" => Ok(Self::Shadowed),
            "shadow-debug" => Ok(Self::ShadowDebug),
            _ => Err(format!(
                "Invalid --mode '{s}'. Expected one of: albedo, diffuse-only, shadowed, shadow-debug"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RendererMode {
    Sprite,
    Scatter,
    Mesh3d,
    Impostor3d,
}

impl RendererMode {
    fn is_3d(self) -> bool {
        matches!(self, Self::Mesh3d | Self::Impostor3d)
    }

    fn has_free_yaw(self) -> bool {
        matches!(self, Self::Scatter | Self::Mesh3d | Self::Impostor3d)
    }

    fn next(self) -> Self {
        match self {
            Self::Sprite => Self::Scatter,
            Self::Scatter => Self::Mesh3d,
            Self::Mesh3d => Self::Impostor3d,
            Self::Impostor3d => Self::Sprite,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Sprite => "sprite",
            Self::Scatter => "scatter",
            Self::Mesh3d => "3d",
            Self::Impostor3d => "impostor",
        }
    }

    fn preferred_gpu(self) -> GpuPreference {
        match self {
            Self::Mesh3d => GpuPreference::Discrete,
            Self::Sprite | Self::Scatter | Self::Impostor3d => GpuPreference::Integrated,
        }
    }

    fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "sprite" | "sprites" => Ok(Self::Sprite),
            "scatter" => Ok(Self::Scatter),
            "3d" | "mesh3d" => Ok(Self::Mesh3d),
            "impostor" | "impostors" | "impostor3d" | "3d-impostor" => Ok(Self::Impostor3d),
            _ => Err(format!(
                "Invalid --renderer '{s}'. Expected one of: sprite, scatter, 3d, impostor"
            )),
        }
    }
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
        (secs / dur).clamp(0.0, 1.0)
    }

    fn current_angle(&self, now: Instant) -> f32 {
        let t = self.progress(now);
        let eased = t * t * (3.0 - 2.0 * t);
        self.from_angle + (self.to_angle - self.from_angle) * eased
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shadow3dMode {
    Map,
    Sdf,
    Proj,
}

impl Shadow3dMode {
    fn toggle(self) -> Self {
        match self {
            Self::Map => Self::Sdf,
            Self::Sdf => Self::Proj,
            Self::Proj => Self::Map,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Map => "map",
            Self::Sdf => "sdf",
            Self::Proj => "proj",
        }
    }

    fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "map" | "depth" => Ok(Self::Map),
            "sdf" => Ok(Self::Sdf),
            "proj" => Ok(Self::Proj),
            _ => Err(format!("Invalid --3d-shadow '{s}'. Expected one of: map, sdf, proj")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ImpostorShadingMode {
    Mesh = 0,
    Proj = 1,
    ProjChecked = 2,
}

impl ImpostorShadingMode {
    fn next(self) -> Self {
        match self {
            Self::Mesh => Self::ProjChecked,
            Self::ProjChecked => Self::Proj,
            Self::Proj => Self::Mesh,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Mesh => "mesh",
            Self::Proj => "proj",
            Self::ProjChecked => "proj-checked",
        }
    }

    fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "mesh" | "off" => Ok(Self::Mesh),
            "proj" | "on" => Ok(Self::Proj),
            "proj-checked" | "checked" => Ok(Self::ProjChecked),
            _ => Err(format!(
                "Invalid --impostor-shading '{s}'. Expected one of: mesh, proj-checked, proj"
            )),
        }
    }
}

struct App {
    renderer: HexRenderer,
    mesh3d_renderer: Option<Mesh3dRenderer>,
    impostor_renderer: Option<Mesh3dRenderer>,
    renderer_mode: RendererMode,
    shadow_3d_mode: Shadow3dMode,
    impostor_shading: ImpostorShadingMode,
    cells: Vec<HexCell>,
    debug_world: bool,
    supersample: bool,
    /// Camera pan stored in base (yaw = 0, zoom = 1.0) screen-pixel space.
    camera_offset: [f32; 2],
    zoom: f32,
    view_yaw_index: usize,
    free_yaw: f32,
    yaw_transition: Option<YawTransition>,
    dragging: bool,
    rotating: bool,
    drag_angle: f32,
    last_pointer: Option<int2>,
    sun_dir: [f32; 3],
    lighting_mode: LightingMode,
}

fn rotate_iso(v: [f32; 2], angle: f32, sin_pitch: f32) -> [f32; 2] {
    let sin_p = sin_pitch.max(1e-4);
    let (sin_a, cos_a) = angle.sin_cos();
    let uy = v[1] / sin_p;
    [
        v[0] * cos_a - uy * sin_a,
        (v[0] * sin_a + uy * cos_a) * sin_p,
    ]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn parse_yaw_degrees(s: &str) -> std::result::Result<f32, String> {
    let deg: f32 = s
        .trim()
        .parse()
        .map_err(|_| format!("Invalid --yaw '{s}'. Expected a finite angle in degrees"))?;
    if !deg.is_finite() {
        return Err(format!("Invalid --yaw '{s}'. Expected a finite angle in degrees"));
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
        return Err(format!("Invalid --resolution '{s}'. Width and height must be > 0"));
    }
    Ok([w, h])
}

impl App {
    fn new(
        context: &Context,
        commands: &mut Commands,
        lighting_mode: LightingMode,
        renderer_mode: RendererMode,
        shadow_3d_mode: Shadow3dMode,
        impostor_shading: ImpostorShadingMode,
        initial_yaw_deg: f32,
        debug_world: bool,
        supersample: bool,
    ) -> Result<Self> {
        let props = context.device.physical_device().properties();
        println!("Using GPU: {} ({:?})", props.device_name, props.device_type);
        let renderer = HexRenderer::new(context, commands, Path::new("assets/baked"))?;
        let mesh3d_renderer = if renderer_mode == RendererMode::Mesh3d {
            Some(Mesh3dRenderer::new(context, commands, Path::new("assets"))?)
        } else {
            None
        };
        let impostor_renderer = if matches!(
            renderer_mode,
            RendererMode::Impostor3d | RendererMode::Scatter
        ) {
            Some(Mesh3dRenderer::new_impostors(
                context,
                commands,
                Path::new("assets"),
            )?)
        } else {
            None
        };
        let cells = if debug_world {
            build_debug_grid(1)
        } else {
            build_river_grid(DEFAULT_WORLD_RADIUS)
        };
        // Sun at 13 deg zenith angle (77 deg elevation) for natural world, 45 deg for debug_tile
        let expected_elev = (90.0f32 - 13.0f32).to_radians();
        assert!(
            (renderer.sun_elev - expected_elev).abs() < 1e-3,
            "Baked sun_elev ({:.2} deg) does not match runtime sun elevation ({:.2} deg)",
            renderer.sun_elev.to_degrees(),
            expected_elev.to_degrees()
        );
        let elev = if debug_world {
            renderer.debug_sun_elev
        } else {
            renderer.sun_elev
        };
        let sun_dir = normalize3([0.0, elev.sin(), elev.cos()]);

        let nearest_step = (initial_yaw_deg / 60.0).round() as isize;
        let snapped_deg = (nearest_step as f32) * 60.0;
        let is_exact_step = (initial_yaw_deg - snapped_deg).abs() < 1e-3;
        let view_yaw_index = nearest_step.rem_euclid(6) as usize;
        let drag_angle = initial_yaw_deg.to_radians();

        Ok(Self {
            renderer,
            mesh3d_renderer,
            impostor_renderer,
            renderer_mode,
            shadow_3d_mode,
            impostor_shading,
            cells,
            debug_world,
            supersample,
            camera_offset: [0.0, 0.0],
            // Initial camera zoom must stay 1.0; frame the grid by adjusting BASE_TILE_PX instead.
            zoom: 1.0,
            view_yaw_index,
            free_yaw: drag_angle,
            yaw_transition: None,
            dragging: false,
            rotating: !is_exact_step && !renderer_mode.has_free_yaw(),
            drag_angle,
            last_pointer: None,
            sun_dir,
            lighting_mode,
        })
    }

    fn build_proj_mesh_cells(
        renderer: &mut HexRenderer,
        cells: &[HexCell],
        context: &Context,
        commands: &mut Commands,
        yaw_a_idx: usize,
        yaw_b_idx: usize,
        use_proj: bool,
    ) -> Result<Vec<Mesh3dCell>> {
        let sqrt3 = 3.0f32.sqrt();
        let mut mesh_cells = Vec::with_capacity(cells.len());
        for c in cells {
            let (
                tex_a_albedo,
                tex_a_height,
                tex_a_shadow,
                rect_a,
                tex_b_albedo,
                tex_b_height,
                tex_b_shadow,
                rect_b,
            ) = if use_proj {
                let sun_rel = c.yaw_index % 6;
                let a = renderer.ensure_sprite_textures(
                    context,
                    commands,
                    c.variant_index,
                    (c.yaw_index + yaw_a_idx) % 6,
                    sun_rel,
                )?;
                let b = renderer.ensure_sprite_textures(
                    context,
                    commands,
                    c.variant_index,
                    (c.yaw_index + yaw_b_idx) % 6,
                    sun_rel,
                )?;
                let ppw_a = a.meta.base_resolution.max(1) as f32 / sqrt3;
                let ppw_b = b.meta.base_resolution.max(1) as f32 / sqrt3;
                (
                    a.albedo_id,
                    a.height_id,
                    a.shadow_id,
                    [
                        a.meta.width as f32 / ppw_a,
                        a.meta.height as f32 / ppw_a,
                        a.meta.center_offset_px[0] / ppw_a,
                        a.meta.center_offset_px[1] / ppw_a,
                    ],
                    b.albedo_id,
                    b.height_id,
                    b.shadow_id,
                    [
                        b.meta.width as f32 / ppw_b,
                        b.meta.height as f32 / ppw_b,
                        b.meta.center_offset_px[0] / ppw_b,
                        b.meta.center_offset_px[1] / ppw_b,
                    ],
                )
            } else {
                (0, 0, 0, [1.0, 1.0, 0.0, 0.0], 0, 0, 0, [1.0, 1.0, 0.0, 0.0])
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
            });
        }
        Ok(mesh_cells)
    }

    fn make_shadow_caster(
        caster_pos: [f32; 3],
        caster_height: f32,
        sdf_tex_id: u32,
        sun_meta: &TileMeta,
        yaw_radians: f32,
        sin_sun_elev: f32,
    ) -> ShadowCasterInstance {
        let sun_base_res = sun_meta.base_resolution.max(1) as f32;
        let sun_world_scale = 3.0f32.sqrt() / sun_base_res;
        // Sun-view vertical axis is foreshortened by sin(sun_elev); unscale to world Z on Y=0.
        let sun_z_scale = sun_world_scale / sin_sun_elev.max(1e-4);
        ShadowCasterInstance {
            caster_pos,
            caster_height,
            quad_size: [
                (sun_meta.width + 40) as f32 * sun_world_scale,
                (sun_meta.height + 40) as f32 * sun_z_scale,
            ],
            center_offset: [
                sun_meta.center_offset_px[0] * sun_world_scale,
                sun_meta.center_offset_px[1] * sun_z_scale,
            ],
            sdf_tex_id,
            receiver_h_tex_id: u32::MAX,
            yaw_radians,
        }
    }

    fn build_shadow_casters(
        renderer: &mut HexRenderer,
        cells: &[HexCell],
        context: &Context,
        commands: &mut Commands,
        view_angle: f32,
        sin_sun_elev: f32,
    ) -> Result<Vec<ShadowCasterInstance>> {
        let sqrt3 = 3.0f32.sqrt();
        let (sin_v, cos_v) = view_angle.sin_cos();
        let mut casters = Vec::with_capacity(cells.len());
        for cell in cells {
            let wx0 = sqrt3 * (cell.q as f32 + cell.r as f32 * 0.5);
            let wz0 = -1.5 * cell.r as f32;
            let wx = wx0 * cos_v - wz0 * sin_v;
            let wz = wx0 * sin_v + wz0 * cos_v;
            let sun_rel = cell.yaw_index % 6;
            let (sdf_tex_id, sun_meta) =
                renderer.ensure_sdf(context, commands, cell.variant_index, sun_rel)?;
            casters.push(Self::make_shadow_caster(
                [wx, cell.world_pos[1], wz],
                cell.caster_height,
                sdf_tex_id,
                &sun_meta,
                view_angle,
                sin_sun_elev,
            ));
        }
        Ok(casters)
    }

    fn current_view_angle(&self, now: Instant) -> f32 {
        if self.rotating {
            self.drag_angle
        } else {
            match &self.yaw_transition {
                Some(tr) => tr.current_angle(now),
                None if self.renderer_mode.has_free_yaw() => self.free_yaw,
                None => (self.view_yaw_index as f32) * FRAC_PI_3,
            }
        }
    }

    fn rotate_view_yaw(&mut self, delta_steps: isize) {
        if delta_steps == 0 {
            return;
        }
        let now = Instant::now();
        let from_angle = self.current_view_angle(now);
        self.rotating = false;
        if self.renderer_mode.has_free_yaw() {
            let base_target = match &self.yaw_transition {
                Some(tr) => tr.to_angle,
                None => self.free_yaw,
            };
            let to_angle = base_target + (delta_steps as f32) * FRAC_PI_3;
            self.free_yaw = to_angle;
            self.yaw_transition = Some(YawTransition {
                from_angle,
                to_angle,
                start_time: now,
                duration: Duration::from_millis(240),
            });
            return;
        }
        let base_target = match &self.yaw_transition {
            Some(tr) => tr.to_angle,
            None => (self.view_yaw_index as f32) * FRAC_PI_3,
        };
        let to_angle = base_target + (delta_steps as f32) * FRAC_PI_3;
        self.view_yaw_index = (self.view_yaw_index as isize + delta_steps).rem_euclid(6) as usize;
        self.yaw_transition = Some(YawTransition {
            from_angle,
            to_angle,
            start_time: now,
            duration: Duration::from_millis(240),
        });
    }
}

impl Widget for App {
    fn paint(
        &mut self,
        context: &Context,
        commands: &mut Commands,
        target: Arc<ImageView>,
        size: size,
        _offset: int2,
    ) -> Result {
        let width = (size.x as f32).max(1.0);
        let height = (size.y as f32).max(1.0);
        let viewport_scale = height / REF_HEIGHT;
        let tile_px = REF_TILE_PX * viewport_scale * self.zoom;
        let hex_w = tile_px;
        let pitch = self.renderer.pitch;
        let sin = pitch.sin();
        let cos = pitch.cos();
        let now = Instant::now();
        let view_angle = self.current_view_angle(now);
        let screen_camera_offset = rotate_iso(self.camera_offset, view_angle, sin);

        let is_rotating = self.rotating || self.yaw_transition.is_some();
        let (yaw_a_idx, yaw_b_idx, transition_blend, delta_a, delta_b) =
            if is_rotating || self.renderer_mode == RendererMode::Scatter {
            let step_pos = view_angle / FRAC_PI_3;
            let k = step_pos.floor();
            let blend = (step_pos - k).clamp(0.0, 1.0);
            let a = (k as i32).rem_euclid(6) as usize;
            let b = (a + 1) % 6;
            (a, b, blend, view_angle - k * FRAC_PI_3, view_angle - (k + 1.0) * FRAC_PI_3)
        } else {
            (self.view_yaw_index, self.view_yaw_index, 0.0, 0.0, 0.0)
        };

        let (sin_v, cos_v) = view_angle.sin_cos();
        let sun_view = [
            self.sun_dir[0] * cos_v - self.sun_dir[2] * sin_v,
            self.sun_dir[1],
            self.sun_dir[0] * sin_v + self.sun_dir[2] * cos_v,
        ];

        let y_scale = tile_px * cos;
        let cam_off_px = [
            screen_camera_offset[0] * viewport_scale * self.zoom,
            screen_camera_offset[1] * viewport_scale * self.zoom,
        ];

        // World bounds -> [0, 1] shadow buffer UV, centered on the camera
        let px_per_world = tile_px / 3.0f32.sqrt();
        let (world_to_shadow_uv, sdf_shadow_size) =
            build_sdf_shadow_uv(width, height, px_per_world, sin, cos, cam_off_px);

        let shadow_uniforms = ShadowUniforms {
            world_to_shadow_uv,
            sun_dir: sun_view,
            penumbra_scale: 0.08,
        };

        if self.renderer_mode.is_3d() {
            match self.renderer_mode {
                RendererMode::Mesh3d if self.mesh3d_renderer.is_none() => {
                    self.mesh3d_renderer = Some(Mesh3dRenderer::new(
                        context,
                        commands,
                        Path::new("assets"),
                    )?);
                }
                RendererMode::Impostor3d if self.impostor_renderer.is_none() => {
                    self.impostor_renderer = Some(Mesh3dRenderer::new_impostors(
                        context,
                        commands,
                        Path::new("assets"),
                    )?);
                }
                _ => {}
            }
            let sun_dir_3d = self.sun_dir;
            let view_proj = build_iso_ortho_view_proj(
                width,
                height,
                tile_px,
                pitch,
                view_angle,
                cam_off_px,
            );
            let (shadow_view_proj, shadow_size) =
                build_sun_shadow_view_proj(sun_dir_3d, view_proj, [width, height]);
            let use_proj_shadow = self.shadow_3d_mode == Shadow3dMode::Proj;
            let use_sdf = (self.shadow_3d_mode == Shadow3dMode::Sdf || use_proj_shadow)
                && self.lighting_mode.has_shadows();
            let sdf_shadow_buf = if use_sdf {
                let casters = Self::build_shadow_casters(
                    &mut self.renderer,
                    &self.cells,
                    context,
                    commands,
                    view_angle,
                    self.sun_dir[1],
                )?;
                Some(self.renderer.render_sdf_shadows(
                    context,
                    commands,
                    &shadow_uniforms,
                    &casters,
                    sdf_shadow_size,
                )?)
            } else {
                None
            };
            let (proj_a, proj_b, proj_blend, use_proj_sprites) = if use_proj_shadow {
                let step_pos = view_angle / FRAC_PI_3;
                let k = step_pos.floor();
                let blend = (step_pos - k).clamp(0.0, 1.0);
                let a = (k as i32).rem_euclid(6) as usize;
                let b = (a + 1) % 6;
                let mode = if self.renderer_mode == RendererMode::Impostor3d
                    && self.impostor_shading != ImpostorShadingMode::Mesh
                {
                    self.impostor_shading as u32
                } else {
                    3
                };
                (a, b, blend, mode)
            } else {
                (0, 0, 0.0, 0)
            };
            let proj_angle_a = -(proj_a as f32) * FRAC_PI_3;
            let proj_angle_b = -(proj_b as f32) * FRAC_PI_3;
            let uniforms = Mesh3dUniforms {
                view_proj,
                shadow_view_proj,
                sun_dir: sun_dir_3d,
                ambient_strength: 0.45,
                sun_color: [1.0, 0.96, 0.88],
                lighting_mode: self.lighting_mode as u32,
                sky_ambient: [0.55, 0.72, 0.95],
                glb_to_world: GLB_TO_WORLD_SCALE,
                ground_ambient: [0.28, 0.24, 0.18],
                _pad: 0.0,
                world_to_shadow_uv,
                sun_view,
                use_sdf_shadow: u32::from(use_sdf),
                sdf_rot_sin_cos: [sin_v, cos_v],
                _pad2: [0.0, 0.0],
                proj_sin_cos_a: [proj_angle_a.sin(), proj_angle_a.cos()],
                proj_sin_cos_b: [proj_angle_b.sin(), proj_angle_b.cos()],
                proj_pitch_sc: [sin, cos],
                proj_blend,
                use_proj_sprites,
            };
            let mesh_cells = Self::build_proj_mesh_cells(
                &mut self.renderer,
                &self.cells,
                context,
                commands,
                proj_a,
                proj_b,
                use_proj_sprites != 0,
            )?;
            let proj_tex_descs = (use_proj_sprites != 0).then(|| self.renderer.texture_descriptors());
            let mesh3d = match self.renderer_mode {
                RendererMode::Mesh3d => self.mesh3d_renderer.as_ref().unwrap(),
                RendererMode::Impostor3d => self.impostor_renderer.as_ref().unwrap(),
                _ => unreachable!(),
            };
            return mesh3d.render(
                context,
                commands,
                target,
                &uniforms,
                shadow_size,
                &mesh_cells,
                u64::from(self.debug_world),
                sdf_shadow_buf.as_ref(),
                proj_tex_descs.as_deref(),
            );
        }

        let mut shadow_casters = Vec::with_capacity(self.cells.len());
        let sqrt3 = 3.0f32.sqrt();
        let mut view_cells: Vec<(f32, f32, &HexCell)> = self
            .cells
            .iter()
            .map(|cell| {
                let wx0 = sqrt3 * (cell.q as f32 + cell.r as f32 * 0.5);
                let wz0 = -1.5 * cell.r as f32;
                let wx = wx0 * cos_v - wz0 * sin_v;
                let wz = wx0 * sin_v + wz0 * cos_v;
                (wx, wz, cell)
            })
            .collect();
        // Painter's order in view space: top-to-bottom on screen (-wz is North/up, so draw lowest wz first)
        view_cells.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.total_cmp(&b.0)));

        let row_dy = hex_w * (sqrt3 * 0.5) * sin;

        if self.renderer_mode == RendererMode::Scatter || is_rotating {
            if self.impostor_renderer.is_none() {
                self.impostor_renderer = Some(Mesh3dRenderer::new_impostors(
                    context,
                    commands,
                    Path::new("assets"),
                )?);
            }
            let sun_dir_3d = self.sun_dir;
            let view_proj = build_iso_ortho_view_proj(
                width,
                height,
                tile_px,
                pitch,
                view_angle,
                cam_off_px,
            );
            let (shadow_view_proj, shadow_size) =
                build_sun_shadow_view_proj(sun_dir_3d, view_proj, [width, height]);
            let sdf_shadow_buf = if self.lighting_mode.has_shadows() {
                let impostor_casters = Self::build_shadow_casters(
                    &mut self.renderer,
                    &self.cells,
                    context,
                    commands,
                    view_angle,
                    self.sun_dir[1],
                )?;
                Some(self.renderer.render_sdf_shadows(
                    context,
                    commands,
                    &shadow_uniforms,
                    &impostor_casters,
                    sdf_shadow_size,
                )?)
            } else {
                None
            };
            let proj_angle_a = -(yaw_a_idx as f32) * FRAC_PI_3;
            let proj_angle_b = -(yaw_b_idx as f32) * FRAC_PI_3;
            let imp_uniforms = Mesh3dUniforms {
                view_proj,
                shadow_view_proj,
                sun_dir: sun_dir_3d,
                ambient_strength: 0.45,
                sun_color: [1.0, 0.96, 0.88],
                lighting_mode: self.lighting_mode as u32,
                sky_ambient: [0.55, 0.72, 0.95],
                glb_to_world: GLB_TO_WORLD_SCALE,
                ground_ambient: [0.28, 0.24, 0.18],
                _pad: 0.0,
                world_to_shadow_uv,
                sun_view,
                use_sdf_shadow: u32::from(sdf_shadow_buf.is_some()),
                sdf_rot_sin_cos: [sin_v, cos_v],
                _pad2: [0.0, 0.0],
                proj_sin_cos_a: [proj_angle_a.sin(), proj_angle_a.cos()],
                proj_sin_cos_b: [proj_angle_b.sin(), proj_angle_b.cos()],
                proj_pitch_sc: [sin, cos],
                proj_blend: transition_blend,
                use_proj_sprites: self.impostor_shading as u32,
            };
            let use_proj = self.impostor_shading != ImpostorShadingMode::Mesh;
            let mesh_cells = Self::build_proj_mesh_cells(
                &mut self.renderer,
                &self.cells,
                context,
                commands,
                yaw_a_idx,
                yaw_b_idx,
                use_proj,
            )?;
            let impostor = self.impostor_renderer.as_ref().unwrap();
            let proj_tex_descs = use_proj.then(|| self.renderer.texture_descriptors());
            impostor.render(
                context,
                commands,
                target.clone(),
                &imp_uniforms,
                shadow_size,
                &mesh_cells,
                u64::from(self.debug_world),
                sdf_shadow_buf.as_ref(),
                proj_tex_descs.as_deref(),
            )?;
            let impostor_depth = impostor.depth_view();

            // Supersample scatter at >= 256px/tile (up to 3840x2400) to avoid max-pooling dilation on thin foliage,
            // and cap at 512px/tile (1:1 with baked sprites) when zoomed in.
            let desired_scale = if tile_px < 256.0 {
                256.0 / tile_px
            } else if tile_px > 512.0 {
                512.0 / tile_px
            } else {
                1.0
            };
            let max_dim_scale = (3840.0 / width).min(2400.0 / height);
            let scatter_scale = desired_scale.min(max_dim_scale);
            let scatter_w = ((size.x as f32 * scatter_scale).round() as u32).max(1);
            let scatter_h = ((size.y as f32 * scatter_scale).round() as u32).max(1);
            let sx_scale = scatter_w as f32 / width;
            let sy_scale = scatter_h as f32 / height;
            let scatter_tile_px = tile_px * sx_scale;
            let scatter_y_scale = y_scale * sy_scale;
            let scatter_cam_off = [
                (cam_off_px[0] * sx_scale).round(),
                (cam_off_px[1] * sy_scale).round(),
            ];

            let mut tiles_a = Vec::with_capacity(self.cells.len());
            let mut tiles_b = Vec::with_capacity(self.cells.len());
            let use_a = transition_blend < 0.98;
            let use_b = transition_blend > 0.02;

            let need_scatter_casters = sdf_shadow_buf.is_none();
            for (wx, wz, cell) in view_cells {
                let wy = cell.world_pos[1];
                let view_world_pos = [wx, wy, wz];
                let sx = (hex_w / sqrt3) * wx * sx_scale;
                let sy = ((row_dy / 1.5) * wz + wy * y_scale) * sy_scale;
                let yaw_a = (cell.yaw_index + yaw_a_idx) % 6;
                let yaw_b = (cell.yaw_index + yaw_b_idx) % 6;
                let sun_rel = cell.yaw_index % 6;
                let yaw_radians = (cell.yaw_index as f32) * FRAC_PI_3 + view_angle;

                if need_scatter_casters {
                    let (sdf_tex_id, sun_meta) =
                        self.renderer
                            .ensure_sdf(context, commands, cell.variant_index, sun_rel)?;
                    shadow_casters.push(Self::make_shadow_caster(
                        view_world_pos,
                        cell.caster_height,
                        sdf_tex_id,
                        &sun_meta,
                        view_angle,
                        self.sun_dir[1],
                    ));
                }

                if use_a {
                    let meta_a = self.renderer.ensure_yaw_meta(cell.variant_index, yaw_a);
                    let meta_scale_a = scatter_tile_px / meta_a.base_resolution.max(1) as f32;
                    let sprite_size_a = [
                        meta_a.width as f32 * meta_scale_a,
                        meta_a.height as f32 * meta_scale_a,
                    ];
                    let center_offset_a = [
                        meta_a.center_offset_px[0] * meta_scale_a,
                        meta_a.center_offset_px[1] * meta_scale_a,
                    ];
                    if scatter_tile_visible(
                        [sx, sy],
                        sprite_size_a,
                        center_offset_a,
                        cell.caster_height,
                        scatter_y_scale,
                        sin,
                        delta_a,
                        scatter_cam_off,
                        scatter_w as f32,
                        scatter_h as f32,
                    ) {
                        let tex_a = self.renderer.ensure_sprite_textures(
                            context,
                            commands,
                            cell.variant_index,
                            yaw_a,
                            sun_rel,
                        )?;
                        tiles_a.push(ScatterTile {
                            screen_pos: [sx, sy],
                            sprite_size: sprite_size_a,
                            world_pos: view_world_pos,
                            yaw_radians,
                            center_offset: center_offset_a,
                            tex_size: [tex_a.meta.width, tex_a.meta.height],
                            tex_ids: [
                                tex_a.albedo_id,
                                tex_a.normal_id,
                                tex_a.height_id,
                                tex_a.shadow_id,
                            ],
                            foliage_tex_id: tex_a.foliage_id,
                            _pad: [0; 3],
                        });
                    }
                }

                if use_b {
                    let meta_b = self.renderer.ensure_yaw_meta(cell.variant_index, yaw_b);
                    let meta_scale_b = scatter_tile_px / meta_b.base_resolution.max(1) as f32;
                    let sprite_size_b = [
                        meta_b.width as f32 * meta_scale_b,
                        meta_b.height as f32 * meta_scale_b,
                    ];
                    let center_offset_b = [
                        meta_b.center_offset_px[0] * meta_scale_b,
                        meta_b.center_offset_px[1] * meta_scale_b,
                    ];
                    if scatter_tile_visible(
                        [sx, sy],
                        sprite_size_b,
                        center_offset_b,
                        cell.caster_height,
                        scatter_y_scale,
                        sin,
                        delta_b,
                        scatter_cam_off,
                        scatter_w as f32,
                        scatter_h as f32,
                    ) {
                        let tex_b = self.renderer.ensure_sprite_textures(
                            context,
                            commands,
                            cell.variant_index,
                            yaw_b,
                            sun_rel,
                        )?;
                        tiles_b.push(ScatterTile {
                            screen_pos: [sx, sy],
                            sprite_size: sprite_size_b,
                            world_pos: view_world_pos,
                            yaw_radians,
                            center_offset: center_offset_b,
                            tex_size: [tex_b.meta.width, tex_b.meta.height],
                            tex_ids: [
                                tex_b.albedo_id,
                                tex_b.normal_id,
                                tex_b.height_id,
                                tex_b.shadow_id,
                            ],
                            foliage_tex_id: tex_b.foliage_id,
                            _pad: [0; 3],
                        });
                    }
                }
            }

            let make_uniforms = |delta: f32, view_tie: u32, tile_count: u32| ScatterUniforms {
                viewport_size: [scatter_w, scatter_h],
                camera_offset: scatter_cam_off,
                world_to_shadow_uv,
                sun_dir: sun_view,
                ambient_strength: 0.45,
                sun_color: [1.0, 0.96, 0.88],
                y_scale: scatter_y_scale,
                sky_ambient: [0.55, 0.72, 0.95],
                lighting_mode: self.lighting_mode as u32,
                ground_ambient: [0.28, 0.24, 0.18],
                sin_pitch: sin,
                rot_sin_cos: [delta.sin(), delta.cos()],
                tile_count,
                view_tie,
                px_per_world: scatter_tile_px / sqrt3,
                cos_pitch: cos,
                has_impostor_depth: u32::from(impostor_depth.is_some()),
                _pad: 0,
            };

            let tie_a = if transition_blend < 0.5 { 0 } else { 1 };
            let tie_b = 1 - tie_a;
            let uniforms_a = make_uniforms(delta_a, tie_a, tiles_a.len() as u32);
            let uniforms_b = make_uniforms(delta_b, tie_b, tiles_b.len() as u32);

            let yaw_misalignment = 1.0 - (2.0 * transition_blend - 1.0).abs();
            let pinhole_radius = if yaw_misalignment < 0.02 {
                0
            } else if yaw_misalignment < 0.6 {
                1
            } else {
                2
            };

            self.renderer.render_scatter(
                context,
                commands,
                target,
                &shadow_uniforms,
                &shadow_casters,
                sdf_shadow_size,
                &uniforms_a,
                &tiles_a,
                &uniforms_b,
                &tiles_b,
                impostor_depth.as_ref(),
                sdf_shadow_buf.is_some(),
                pinhole_radius,
            )
        } else {
            let tile_uniforms = HexTileUniforms {
                view_proj_scale: [2.0 / width, 2.0 / height],
                camera_offset: cam_off_px,
                world_to_shadow_uv,
                sun_dir: sun_view,
                ambient_strength: 0.45,
                sun_color: [1.0, 0.96, 0.88],
                y_scale,
                sky_ambient: [0.55, 0.72, 0.95],
                lighting_mode: self.lighting_mode as u32,
                ground_ambient: [0.28, 0.24, 0.18],
                supersample: u32::from(self.supersample),
                px_per_world,
                sin_pitch: sin,
                _pad: [0.0; 2],
            };

            let mut tiles = Vec::with_capacity(self.cells.len());
            for (wx, wz, cell) in view_cells {
                let wy = cell.world_pos[1];
                let view_world_pos = [wx, wy, wz];
                let sx = (hex_w / sqrt3) * wx;
                let sy = (row_dy / 1.5) * wz + wy * y_scale;
                let sun_rel = cell.yaw_index % 6;
                let (sdf_tex_id, sun_meta) =
                    self.renderer
                        .ensure_sdf(context, commands, cell.variant_index, sun_rel)?;
                let tex = self.renderer.ensure_sprite_textures(
                    context,
                    commands,
                    cell.variant_index,
                    (cell.yaw_index + yaw_a_idx) % 6,
                    sun_rel,
                )?;

                let yaw_radians = (cell.yaw_index as f32) * FRAC_PI_3 + view_angle;
                shadow_casters.push(Self::make_shadow_caster(
                    view_world_pos,
                    cell.caster_height,
                    sdf_tex_id,
                    &sun_meta,
                    view_angle,
                    self.sun_dir[1],
                ));

                let meta_scale = tile_px / tex.meta.base_resolution.max(1) as f32;
                let sprite_w = tex.meta.width as f32 * meta_scale;
                let sprite_h = tex.meta.height as f32 * meta_scale;
                let offset_x = tex.meta.center_offset_px[0] * meta_scale;
                let offset_y = tex.meta.center_offset_px[1] * meta_scale;

                tiles.push(HexTileInstance {
                    screen_pos: [sx + offset_x, sy + offset_y],
                    world_pos: view_world_pos,
                    sprite_size: [sprite_w, sprite_h],
                    yaw_radians,
                    albedo_tex_id: tex.albedo_id,
                    normal_tex_id: tex.normal_id,
                    height_tex_id: tex.height_id,
                    shadow_tex_id: tex.shadow_id,
                });
            }

            self.renderer.render(
                context,
                commands,
                target,
                &shadow_uniforms,
                &shadow_casters,
                sdf_shadow_size,
                &tile_uniforms,
                &tiles,
            )
        }
    }

    fn event(
        &mut self,
        _context: &Context,
        _commands: &mut Commands,
        size: size,
        _event_context: &mut EventContext,
        event: &Event,
    ) -> Result<bool> {
        let viewport_scale = (size.y as f32 / REF_HEIGHT).max(1e-3);
        let sin_pitch = self.renderer.pitch.sin();
        let view_angle = self.current_view_angle(Instant::now());
        match *event {
            Event::Idle => {
                if let Some(tr) = &self.yaw_transition {
                    if tr.progress(Instant::now()) >= 1.0 {
                        self.yaw_transition = None;
                    }
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            Event::Button { position, button: 0, state } => {
                self.dragging = state != 0;
                self.last_pointer = if self.dragging || self.rotating {
                    Some(position)
                } else {
                    None
                };
                Ok(false)
            }
            Event::Button { position, button: 1, state } => {
                let now = Instant::now();
                if state != 0 {
                    self.drag_angle = self.current_view_angle(now);
                    self.yaw_transition = None;
                    self.rotating = true;
                    self.last_pointer = Some(position);
                    Ok(false)
                } else if self.rotating {
                    self.rotating = false;
                    self.last_pointer = if self.dragging { Some(position) } else { None };
                    if self.renderer_mode.has_free_yaw() {
                        self.free_yaw = self.drag_angle;
                        self.yaw_transition = None;
                    } else {
                        let nearest_step = (self.drag_angle / FRAC_PI_3).round() as isize;
                        self.view_yaw_index = nearest_step.rem_euclid(6) as usize;
                        let to_angle = (nearest_step as f32) * FRAC_PI_3;
                        self.yaw_transition = Some(YawTransition {
                            from_angle: self.drag_angle,
                            to_angle,
                            start_time: now,
                            duration: Duration::from_millis(180),
                        });
                    }
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            Event::Motion { position, .. } if self.dragging || self.rotating => {
                if let Some(prev) = self.last_pointer {
                    if self.dragging {
                        let delta = [
                            -(position.x - prev.x) as f32 / (viewport_scale * self.zoom),
                            -(position.y - prev.y) as f32 / (viewport_scale * self.zoom),
                        ];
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
            }
            Event::Scroll(delta) => {
                let factor = if delta < 0 { 1.1 } else { 1.0 / 1.1 };
                self.zoom = (self.zoom * factor).clamp(0.25, 4.0);
                Ok(true)
            }
            Event::Key(ch) => {
                let step = 4.0 * (REF_HEIGHT / 720.0) / self.zoom;
                let mut pan_screen = None;
                match ch {
                    'w' => pan_screen = Some([0.0, step]),
                    's' => pan_screen = Some([0.0, -step]),
                    'a' => pan_screen = Some([-step, 0.0]),
                    'd' => pan_screen = Some([step, 0.0]),
                    '=' | '+' => self.zoom = (self.zoom * 1.05).clamp(0.25, 4.0),
                    '-' => self.zoom = (self.zoom / 1.05).clamp(0.25, 4.0),
                    'q' | 'Q' => self.rotate_view_yaw(-1),
                    'e' | 'E' => self.rotate_view_yaw(1),
                    'm' => {
                        self.lighting_mode = self.lighting_mode.next();
                    }
                    'g' => {
                        self.shadow_3d_mode = self.shadow_3d_mode.toggle();
                        println!("3D shadow mode: {}", self.shadow_3d_mode.as_str());
                    }
                    'p' => {
                        self.impostor_shading = self.impostor_shading.next();
                        println!("Impostor shading: {}", self.impostor_shading.as_str());
                    }
                    'r' => {
                        let now = Instant::now();
                        let cur_angle = self.current_view_angle(now);
                        let next_mode = self.renderer_mode.next();
                        if next_mode.has_free_yaw() {
                            self.free_yaw = cur_angle;
                        } else if self.renderer_mode.has_free_yaw() {
                            let nearest_step = (cur_angle / FRAC_PI_3).round() as isize;
                            self.view_yaw_index = nearest_step.rem_euclid(6) as usize;
                        }
                        self.rotating = false;
                        self.yaw_transition = None;
                        self.renderer_mode = next_mode;
                        println!("Renderer: {}", self.renderer_mode.as_str());
                    }
                    'f' => {
                        self.supersample = !self.supersample;
                        println!("2x2 supersampling: {}", if self.supersample { "on" } else { "off" });
                    }
                    't' => {
                        self.debug_world = !self.debug_world;
                        self.cells = if self.debug_world {
                            build_debug_grid(1)
                        } else {
                            build_river_grid(DEFAULT_WORLD_RADIUS)
                        };
                        let elev = if self.debug_world {
                            self.renderer.debug_sun_elev
                        } else {
                            self.renderer.sun_elev
                        };
                        self.sun_dir = normalize3([0.0, elev.sin(), elev.cos()]);
                    }
                    _ => return Ok(false),
                }
                if let Some(delta) = pan_screen {
                    let base_delta = rotate_iso(delta, -view_angle, sin_pitch);
                    self.camera_offset[0] += base_delta[0];
                    self.camera_offset[1] += base_delta[1];
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

fn run_headless(
    lighting_mode: LightingMode,
    renderer_mode: RendererMode,
    shadow_3d_mode: Shadow3dMode,
    impostor_shading: ImpostorShadingMode,
    initial_yaw_deg: f32,
    debug_world: bool,
    supersample: bool,
    [width, height]: [u32; 2],
    zoom: f32,
    pan: [f32; 2],
    profile_frames: Option<usize>,
    out_path: &Path,
) -> Result {

    let vulkan = unsafe { VulkanLibrary::new() }?;
    let instance = Instance::new(
        &vulkan,
        &InstanceCreateInfo {
            enabled_layers: &["VK_LAYER_KHRONOS_validation"],
            ..default()
        },
    )?;

    let preferred_gpu = renderer_mode.preferred_gpu();
    let mut candidates: Vec<_> = instance
        .enumerate_physical_devices()?
        .into_iter()
        .filter_map(|p| {
            let priority = preferred_gpu.priority(p.properties().device_type)?;
            let (i, _) = p
                .queue_family_properties()
                .iter()
                .enumerate()
                .find(|&(_, q)| q.queue_flags.intersects(QueueFlags::GRAPHICS))?;
            Some((priority, p, i as u32))
        })
        .collect();
    candidates.sort_by_key(|(priority, _, _)| *priority);
    let (_, physical_device, queue_family_index) = candidates
        .into_iter()
        .next()
        .ok_or("No suitable Vulkan graphics device found")?;

    let (device, queues) = Device::new(
        &physical_device,
        &DeviceCreateInfo {
            queue_create_infos: &[QueueCreateInfo {
                queue_family_index,
                ..default()
            }],
            enabled_features: &DeviceFeatures {
                dynamic_rendering: true,
                ..default()
            },
            ..default()
        },
    )?;
    let [queue] = queues.try_into().unwrap();

    let format = Format::B8G8R8A8_SRGB;
    let context = Context {
        memory_allocator: Arc::new(StandardMemoryAllocator::new(&device, &default())),
        command_buffer_allocator: Arc::new(StandardCommandBufferAllocator::new(&device, &default())),
        descriptor_set_allocator: Arc::new(StandardDescriptorSetAllocator::new(&device, &default())),
        device: device.clone(),
        queue: queue.clone(),
        format,
    };

    let mut commands = AutoCommandBufferBuilder::primary(
        context.command_buffer_allocator.clone(),
        queue.queue_family_index(),
        CommandBufferUsage::OneTimeSubmit,
    )?;

    let mut app = App::new(&context, &mut commands, lighting_mode, renderer_mode, shadow_3d_mode, impostor_shading, initial_yaw_deg, debug_world, supersample)?;
    app.zoom = zoom;
    app.camera_offset = pan;

    let target_image = Image::new(
        &context.memory_allocator,
        &ImageCreateInfo {
            image_type: ImageType::Dim2d,
            format,
            extent: [width, height, 1],
            usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_SRC,
            ..default()
        },
        &default(),
    )?;
    let target_view = ImageView::new_default(&target_image)?;

    if let Some(profile_frames) = profile_frames {
        let init_cmd = commands.build()?;
        sync::now(device.clone())
            .then_execute(queue.clone(), init_cmd)?
            .then_signal_fence_and_flush()?
            .wait(None)?;

        let total_iters = 5 + profile_frames;
        let mut cpu_ms = Vec::with_capacity(profile_frames);
        let mut gpu_ms = Vec::with_capacity(profile_frames);
        let mut total_ms = Vec::with_capacity(profile_frames);

        for i in 0..total_iters {
            let phase = (i as f32) * 0.25;
            app.camera_offset = [phase.sin() * 40.0, phase.cos() * 40.0];

            let t0 = Instant::now();
            let mut frame_cmds = AutoCommandBufferBuilder::primary(
                context.command_buffer_allocator.clone(),
                queue.queue_family_index(),
                CommandBufferUsage::OneTimeSubmit,
            )?;
            app.paint(
                &context,
                &mut frame_cmds,
                target_view.clone(),
                size { x: width, y: height },
                int2 { x: 0, y: 0 },
            )?;
            let cmd_buf = frame_cmds.build()?;
            let t1 = Instant::now();
            sync::now(device.clone())
                .then_execute(queue.clone(), cmd_buf)?
                .then_signal_fence_and_flush()?
                .wait(None)?;
            let t2 = Instant::now();

            if i >= 5 {
                let c = (t1 - t0).as_secs_f64() * 1000.0;
                let g = (t2 - t1).as_secs_f64() * 1000.0;
                cpu_ms.push(c);
                gpu_ms.push(g);
                total_ms.push(c + g);
            }
        }

        let stats = |mut v: Vec<f64>| -> (f64, f64, f64, f64) {
            v.sort_by(|a, b| a.total_cmp(b));
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            let p50 = v[v.len() / 2];
            let p95 = v[((v.len() as f64 * 0.95) as usize).min(v.len() - 1)];
            let min = v[0];
            (mean, p50, p95, min)
        };
        let (cm, cp50, cp95, cmin) = stats(cpu_ms);
        let (gm, gp50, gp95, gmin) = stats(gpu_ms);
        let (tm, tp50, tp95, tmin) = stats(total_ms);
        println!(
            "PROFILE renderer={} {}x{} zoom={:.2} frames={}:",
            renderer_mode.as_str(),
            width,
            height,
            zoom,
            profile_frames
        );
        println!("  CPU:   mean={cm:.2}ms  p50={cp50:.2}ms  p95={cp95:.2}ms  min={cmin:.2}ms");
        println!("  GPU:   mean={gm:.2}ms  p50={gp50:.2}ms  p95={gp95:.2}ms  min={gmin:.2}ms");
        println!(
            "  Total: mean={tm:.2}ms ({:.1} fps)  p50={tp50:.2}ms  p95={tp95:.2}ms  min={tmin:.2}ms",
            1000.0 / tm
        );
        return Ok(());
    }

    app.paint(
        &context,
        &mut commands,
        target_view,
        size { x: width, y: height },
        int2 { x: 0, y: 0 },
    )?;

    let readback = Buffer::new_slice::<u8>(
        &context.memory_allocator,
        &BufferCreateInfo {
            usage: BufferUsage::TRANSFER_DST,
            ..default()
        },
        &AllocationCreateInfo {
            memory_type_filter: MemoryTypeFilter::PREFER_HOST | MemoryTypeFilter::HOST_RANDOM_ACCESS,
            ..default()
        },
        (width * height * 4) as u64,
    )?;

    commands.copy_image_to_buffer(CopyImageToBufferInfo::new(
        target_image,
        readback.clone(),
    ))?;

    let cmd_buf = commands.build()?;
    sync::now(device)
        .then_execute(queue, cmd_buf)?
        .then_signal_fence_and_flush()?
        .wait(None)?;

    let bgra = readback.read()?;
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for px in bgra.chunks_exact(4) {
        rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
    }

    image::save_buffer(out_path, &rgba, width, height, image::ColorType::Rgba8)?;
    println!("Rendered {width}x{height} headless frame to {}", out_path.display());
    Ok(())
}

fn main() -> Result {
    let mut interactive = false;
    let mut list_tiles = false;
    let mut lighting_mode = LightingMode::Shadowed;
    let mut renderer_mode = RendererMode::Sprite;
    let mut shadow_3d_mode = Shadow3dMode::Map;
    let mut impostor_shading = ImpostorShadingMode::ProjChecked;
    let mut initial_yaw_deg = 0.0f32;
    let mut debug_world = false;
    let mut supersample = true;
    let mut resolution = [1280u32, 720u32];
    let mut zoom = 1.0f32;
    let mut pan = [0.0f32, 0.0f32];
    let mut profile_frames: Option<usize> = None;
    let mut out_path = std::path::PathBuf::from("output.png");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "Usage: iso-hex-renderer [OPTIONS]\n\n\
                     Options:\n  \
                       -i, --interactive                 Launch interactive window (default: headless output.png)\n  \
                       -l, --list-tiles                  List used tile variants after resolving the grid and exit\n  \
                           --mode <MODE>                 Lighting mode: albedo, diffuse-only, shadowed, shadow-debug (default: shadowed)\n  \
                           --renderer <MODE>             Renderer: sprite, scatter, 3d, impostor (default: sprite)\n  \
                           --3d-shadow <MODE>            3D renderer shadow mode: map, sdf, proj (default: map)\n  \
                           --impostor-shading <MODE>     Impostor shading: mesh, proj-checked, proj (default: proj-checked)\n  \
                           --yaw <DEG>                   Initial view yaw in degrees (default: 0)\n  \
                           --debug-world                 Load the debug colored primitive world instead of mangroves\n  \
                           --no-supersample              Disable 2x2 supersampling in the standard renderer\n  \
                           --resolution <WxH>            Headless output resolution (default: 1280x720)\n  \
                           --zoom <FACTOR>               Initial camera zoom factor (default: 1.0)\n  \
                           --pan <X,Y>                   Initial camera pan offset (default: 0,0)\n  \
                       -o, --output <PATH>               Headless output PNG path (default: output.png)\n  \
                       -h, --help                        Show this help message\n\n\
                     Interactive controls:\n  \
                       WASD / Left-drag                  Pan camera\n  \
                       q / e / Right-drag                Rotate view yaw\n  \
                       + / - / Scroll                    Zoom\n  \
                       m                                 Cycle lighting mode\n  \
                       g                                 Cycle 3D shadow mode (map / sdf / proj)\n  \
                       p                                 Cycle impostor shading (mesh / proj-checked / proj)\n  \
                       r                                 Cycle renderer (sprite / scatter / 3d / impostor)\n  \
                       f                                 Toggle 2x2 supersampling\n  \
                       t                                 Toggle debug primitive world"
                );
                return Ok(());
            }
            "--interactive" | "-i" => interactive = true,
            "--list-tiles" | "-l" => list_tiles = true,
            "--debug-world" => debug_world = true,
            "--no-supersample" => supersample = false,
            "--mode" => {
                let val = args
                    .next()
                    .ok_or("Missing value for --mode (expected: albedo, diffuse-only, shadowed)")?;
                lighting_mode = LightingMode::parse(&val)?;
            }
            _ if arg.starts_with("--mode=") => {
                let val = &arg["--mode=".len()..];
                lighting_mode = LightingMode::parse(val)?;
            }
            "--renderer" => {
                let val = args
                    .next()
                    .ok_or("Missing value for --renderer (expected: sprite, scatter, 3d, impostor)")?;
                renderer_mode = RendererMode::parse(&val)?;
            }
            _ if arg.starts_with("--renderer=") => {
                let val = &arg["--renderer=".len()..];
                renderer_mode = RendererMode::parse(val)?;
            }
            "--3d-shadow" => {
                let val = args
                    .next()
                    .ok_or("Missing value for --3d-shadow (expected: map, sdf, proj)")?;
                shadow_3d_mode = Shadow3dMode::parse(&val)?;
            }
            _ if arg.starts_with("--3d-shadow=") => {
                let val = &arg["--3d-shadow=".len()..];
                shadow_3d_mode = Shadow3dMode::parse(val)?;
            }
            "--impostor-shading" => {
                let val = args
                    .next()
                    .ok_or("Missing value for --impostor-shading (expected: mesh, proj-checked, proj)")?;
                impostor_shading = ImpostorShadingMode::parse(&val)?;
            }
            _ if arg.starts_with("--impostor-shading=") => {
                let val = &arg["--impostor-shading=".len()..];
                impostor_shading = ImpostorShadingMode::parse(val)?;
            }
            "--yaw" => {
                let val = args
                    .next()
                    .ok_or("Missing value for --yaw (expected angle in degrees)")?;
                initial_yaw_deg = parse_yaw_degrees(&val)?;
            }
            _ if arg.starts_with("--yaw=") => {
                let val = &arg["--yaw=".len()..];
                initial_yaw_deg = parse_yaw_degrees(val)?;
            }
            "--output" | "-o" => {
                let val = args
                    .next()
                    .ok_or("Missing value for --output (expected file path)")?;
                out_path = std::path::PathBuf::from(val);
            }
            _ if arg.starts_with("--output=") => {
                let val = &arg["--output=".len()..];
                out_path = std::path::PathBuf::from(val);
            }
            "--resolution" | "-r" => {
                let val = args
                    .next()
                    .ok_or("Missing value for --resolution (expected WxH, e.g. 1920x1080)")?;
                resolution = parse_resolution(&val)?;
            }
            _ if arg.starts_with("--resolution=") => {
                let val = &arg["--resolution=".len()..];
                resolution = parse_resolution(val)?;
            }
            "--zoom" => {
                let val = args.next().ok_or("Missing value for --zoom")?;
                zoom = val.parse::<f32>().map_err(|e| format!("Invalid --zoom: {e}"))?;
                if !zoom.is_finite() || zoom <= 0.0 {
                    return Err(format!("Invalid --zoom '{val}': must be > 0").into());
                }
            }
            _ if arg.starts_with("--zoom=") => {
                let val = &arg["--zoom=".len()..];
                zoom = val.parse::<f32>().map_err(|e| format!("Invalid --zoom: {e}"))?;
                if !zoom.is_finite() || zoom <= 0.0 {
                    return Err(format!("Invalid --zoom '{val}': must be > 0").into());
                }
            }
            "--pan" => {
                let val = args.next().ok_or("Missing value for --pan (expected X,Y)")?;
                pan = parse_pan(&val)?;
            }
            _ if arg.starts_with("--pan=") => {
                let val = &arg["--pan=".len()..];
                pan = parse_pan(val)?;
            }
            "--profile" => {
                let val = args.next().ok_or("Missing value for --profile")?;
                profile_frames = Some(val.parse::<usize>().map_err(|e| format!("Invalid --profile: {e}"))?.max(1));
            }
            _ if arg.starts_with("--profile=") => {
                let val = &arg["--profile=".len()..];
                profile_frames = Some(val.parse::<usize>().map_err(|e| format!("Invalid --profile: {e}"))?.max(1));
            }
            other => return Err(format!("Unknown argument: {other}").into()),
        }
    }

    if list_tiles {
        let cells = build_river_grid(DEFAULT_WORLD_RADIUS);
        print_used_tiles(&cells);
        return Ok(());
    }

    if interactive {
        run_with_gpu(
            "iso-hex-renderer",
            renderer_mode.preferred_gpu(),
            Box::new(move |context, commands| {
                let mut app = App::new(context, commands, lighting_mode, renderer_mode, shadow_3d_mode, impostor_shading, initial_yaw_deg, debug_world, supersample)?;
                app.zoom = zoom;
                app.camera_offset = pan;
                Ok(Box::new(app))
            }),
        )
    } else {
        run_headless(
            lighting_mode,
            renderer_mode,
            shadow_3d_mode,
            impostor_shading,
            initial_yaw_deg,
            debug_world,
            supersample,
            resolution,
            zoom,
            pan,
            profile_frames,
            &out_path,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yaw_transition_interpolates_and_clamps() {
        let start = Instant::now();
        let tr = YawTransition {
            from_angle: 0.0,
            to_angle: FRAC_PI_3,
            start_time: start,
            duration: Duration::from_millis(200),
        };
        assert!((tr.current_angle(start) - 0.0).abs() < 1e-6);
        assert!((tr.current_angle(start + Duration::from_millis(100)) - FRAC_PI_3 * 0.5).abs() < 1e-5);
        assert!((tr.current_angle(start + Duration::from_millis(200)) - FRAC_PI_3).abs() < 1e-6);
        assert!((tr.current_angle(start + Duration::from_millis(500)) - FRAC_PI_3).abs() < 1e-6);
    }

    #[test]
    fn rotate_iso_roundtrips_and_matches_60_deg() {
        let sin_pitch = std::f32::consts::FRAC_PI_4.sin();
        let v = [10.0, -5.0];
        let r = rotate_iso(v, FRAC_PI_3, sin_pitch);
        let back = rotate_iso(r, -FRAC_PI_3, sin_pitch);
        assert!((back[0] - v[0]).abs() < 1e-4);
        assert!((back[1] - v[1]).abs() < 1e-4);
    }

    #[test]
    fn ortho_view_proj_matches_25d_screen_mapping() {
        let width = 1280.0;
        let height = 720.0;
        let tile_px = 512.0 * (height / REF_HEIGHT);
        let pitch = std::f32::consts::FRAC_PI_4;
        let view_angle = 0.42f32;
        let cam_off = [15.0f32, -8.0f32];
        let vp = build_iso_ortho_view_proj(width, height, tile_px, pitch, view_angle, cam_off);

        let world = [2.3f32, 0.7f32, -1.5f32];
        let world_3d = [world[0], world[1], -world[2]];
        let (sin_v, cos_v) = view_angle.sin_cos();
        let vx = world[0] * cos_v + world[2] * sin_v;
        let vz = -world[0] * sin_v + world[2] * cos_v;
        let sqrt3 = 3.0f32.sqrt();
        let sx = (tile_px / sqrt3) * vx;
        let sy = (tile_px * sqrt3 * 0.5 * pitch.sin() / 1.5) * vz
            + world[1] * (tile_px / sqrt3) * pitch.cos();
        let expected_ndc_x = (sx - cam_off[0]) * (2.0 / width);
        let expected_clip_y = (sy + cam_off[1]) * (2.0 / height);

        let clip_x = vp[0][0] * world_3d[0] + vp[1][0] * world_3d[1] + vp[2][0] * world_3d[2] + vp[3][0];
        let clip_y = vp[0][1] * world_3d[0] + vp[1][1] * world_3d[1] + vp[2][1] * world_3d[2] + vp[3][1];
        assert!((clip_x - expected_ndc_x).abs() < 1e-5);
        assert!((clip_y - expected_clip_y).abs() < 1e-5);
    }

    #[test]
    fn renderer_mode_parse_and_cycle() {
        assert_eq!(RendererMode::parse("sprite").unwrap(), RendererMode::Sprite);
        assert_eq!(RendererMode::parse("scatter").unwrap(), RendererMode::Scatter);
        assert_eq!(RendererMode::parse("3d").unwrap(), RendererMode::Mesh3d);
        assert_eq!(RendererMode::parse("impostor").unwrap(), RendererMode::Impostor3d);
        assert_eq!(RendererMode::Sprite.next(), RendererMode::Scatter);
        assert_eq!(RendererMode::Scatter.next(), RendererMode::Mesh3d);
        assert_eq!(RendererMode::Mesh3d.next(), RendererMode::Impostor3d);
        assert_eq!(RendererMode::Impostor3d.next(), RendererMode::Sprite);
    }

    #[test]
    fn scatter_culls_offscreen_tiles_and_keeps_overlapping() {
        let vp_w = 800.0;
        let vp_h = 600.0;
        let size = [100.0, 100.0];
        let off = [0.0, 0.0];
        let sin_p = std::f32::consts::FRAC_1_SQRT_2;
        assert!(scatter_tile_visible([0.0, 0.0], size, off, 2.0, 40.0, sin_p, 0.0, [0.0, 0.0], vp_w, vp_h));
        assert!(scatter_tile_visible([440.0, 0.0], size, off, 2.0, 40.0, sin_p, 0.0, [0.0, 0.0], vp_w, vp_h));
        assert!(!scatter_tile_visible([460.0, 0.0], size, off, 2.0, 40.0, sin_p, 0.0, [0.0, 0.0], vp_w, vp_h));
        assert!(!scatter_tile_visible([0.0, 400.0], size, off, 2.0, 40.0, sin_p, 0.0, [0.0, 0.0], vp_w, vp_h));
    }

    #[test]
    fn renderer_preferred_gpu_routing() {
        use vulkano::device::physical::PhysicalDeviceType;
        assert_eq!(RendererMode::Mesh3d.preferred_gpu(), GpuPreference::Discrete);
        assert_eq!(RendererMode::Sprite.preferred_gpu(), GpuPreference::Integrated);
        assert_eq!(RendererMode::Scatter.preferred_gpu(), GpuPreference::Integrated);
        assert_eq!(RendererMode::Impostor3d.preferred_gpu(), GpuPreference::Integrated);

        assert!(
            GpuPreference::Discrete.priority(PhysicalDeviceType::DiscreteGpu)
                < GpuPreference::Discrete.priority(PhysicalDeviceType::IntegratedGpu)
        );
        assert!(
            GpuPreference::Integrated.priority(PhysicalDeviceType::IntegratedGpu)
                < GpuPreference::Integrated.priority(PhysicalDeviceType::DiscreteGpu)
        );
        assert!(GpuPreference::Discrete.priority(PhysicalDeviceType::Cpu).is_none());
        assert!(GpuPreference::Integrated.priority(PhysicalDeviceType::VirtualGpu).is_none());
    }
}

#[allow(clippy::too_many_arguments)]
fn scatter_tile_visible(
    screen_pos: [f32; 2],
    sprite_size: [f32; 2],
    center_offset: [f32; 2],
    max_local_y: f32,
    y_scale: f32,
    sin_pitch: f32,
    delta: f32,
    cam_off: [f32; 2],
    vp_w: f32,
    vp_h: f32,
) -> bool {
    let half_w = 0.5 * sprite_size[0];
    let half_h = 0.5 * sprite_size[1];
    let (sin_d, cos_d) = delta.sin_cos();
    let vp_half_x = 0.5 * vp_w;
    let vp_half_y = 0.5 * vp_h;
    let inv_sin_p = 1.0 / sin_pitch.max(1e-4);

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for sx_sign in [-1.0f32, 1.0] {
        let gx0 = center_offset[0] + sx_sign * half_w;
        for sy_sign in [-1.0f32, 1.0] {
            let local_y_base = center_offset[1] + sy_sign * half_h;
            for local_y in [0.0f32, max_local_y.max(0.0)] {
                let y_lift = local_y * y_scale;
                let gy0 = local_y_base + y_lift;
                let uy = gy0 * inv_sin_p;
                let rx0 = gx0 * cos_d - uy * sin_d;
                let ry0 = (gx0 * sin_d + uy * cos_d) * sin_pitch - y_lift;
                let dst_x = screen_pos[0] + rx0 - cam_off[0] + vp_half_x;
                let dst_y = screen_pos[1] + ry0 - cam_off[1] + vp_half_y;
                min_x = min_x.min(dst_x);
                max_x = max_x.max(dst_x);
                min_y = min_y.min(dst_y);
                max_y = max_y.max(dst_y);
            }
        }
    }

    max_x >= 0.0 && min_x < vp_w && max_y >= 0.0 && min_y < vp_h
}
