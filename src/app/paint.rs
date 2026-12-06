use std::{f32::consts::FRAC_PI_3, path::Path, sync::Arc, time::Instant};
use ui::{
    size,
    vulkan::{Commands, Context, ImageView},
    Result,
};

use super::{rotate_iso, App, REF_HEIGHT, REF_TILE_PX};
use crate::{
    modes::{ImpostorShadingMode, RendererMode, Shadow3dMode},
    renderer::{
        mesh3d::{
            build_iso_ortho_view_proj, build_sun_shadow_view_proj, Mesh3dRenderer, Mesh3dUniforms,
            GLB_TO_WORLD_SCALE,
        },
        build_caster_shadow_uv, HexTileInstance, HexTileUniforms, ScatterTile, ScatterUniforms,
        ShadowUniforms, FEATURE_VARIANT_START,
    },
    world::{build_terrain_decals, HexCell, ProceduralWorld},
};

struct FrameParams {
    size: size,
    width: f32,
    height: f32,
    tile_px: f32,
    pitch: f32,
    sin: f32,
    cos: f32,
    view_angle: f32,
    sin_v: f32,
    cos_v: f32,
    sun_view: [f32; 3],
    y_scale: f32,
    cam_off_px: [f32; 2],
    px_per_world: f32,
    world_to_shadow_uv: [f32; 4],
    caster_shadow_size: [u32; 2],
    shadow_uniforms: ShadowUniforms,
    yaw_a_idx: usize,
    yaw_b_idx: usize,
    transition_blend: f32,
    delta_a: f32,
    delta_b: f32,
}

impl App {
    pub(super) fn paint_frame(
        &mut self,
        context: &Context,
        commands: &mut Commands,
        target: Arc<ImageView>,
        size: size,
    ) -> Result {
        let width = (size.x as f32).max(1.0);
        let height = (size.y as f32).max(1.0);
        let viewport_scale = height / REF_HEIGHT;
        let tile_px = REF_TILE_PX * viewport_scale * self.zoom;
        let effective_mode = self.effective_renderer_mode(tile_px);
        let pitch = self.renderer.pitch;
        let sin = pitch.sin();
        let cos = pitch.cos();
        let now = Instant::now();
        let view_angle = self.current_view_angle(now, effective_mode.has_free_yaw());
        let screen_camera_offset = rotate_iso(self.camera_offset, view_angle, sin);

        let is_rotating = self.rotating || self.yaw_transition.is_some();
        let (yaw_a_idx, yaw_b_idx, transition_blend, delta_a, delta_b) =
            if is_rotating || self.renderer_mode == RendererMode::Scatter {
                let step_pos = view_angle / FRAC_PI_3;
                let k = step_pos.floor();
                let blend = (step_pos - k).clamp(0.0, 1.0);
                let a = (k as i32).rem_euclid(6) as usize;
                let b = (a + 1) % 6;
                (
                    a,
                    b,
                    blend,
                    view_angle - k * FRAC_PI_3,
                    view_angle - (k + 1.0) * FRAC_PI_3,
                )
            } else {
                (self.view_yaw_index, self.view_yaw_index, 0.0, 0.0, 0.0)
            };

        let (sin_v, cos_v) = view_angle.sin_cos();
        let sun_view = [
            self.sun_dir[0] * cos_v - self.sun_dir[2] * sin_v,
            self.sun_dir[1],
            self.sun_dir[0] * sin_v + self.sun_dir[2] * cos_v,
        ];

        let px_per_world = tile_px / 3.0f32.sqrt();
        let y_scale = px_per_world * cos;
        let cam_off_px = [
            screen_camera_offset[0] * viewport_scale * self.zoom,
            screen_camera_offset[1] * viewport_scale * self.zoom,
        ];

        self.ensure_mangrove_coverage(width, height, px_per_world, sin, view_angle, cam_off_px);
        if self.biome_map_epoch != Some(self.world_epoch) {
            let proc_world = (!self.debug_world && !self.water_world && !self.shrub_world)
                .then_some(&self.mangrove_world);
            let (data, uv) = ProceduralWorld::build_biome_map(
                &self.cells,
                proc_world,
                256,
                self.shrub_world,
            );
            self.renderer
                .set_biome_map(context, commands, 256, 256, &data, uv)?;
            let (decals, decal_indices, slices) =
                if !self.debug_world && !self.water_world && !self.shrub_world {
                    build_terrain_decals(
                        &self.cells,
                        &self.mangrove_world,
                        self.renderer.limestone_decal_tex_ids(),
                        self.renderer.swale_decal_tex_ids(),
                        self.mangrove_world.params().seed,
                    )
                } else {
                    (Vec::new(), Vec::new(), vec![0u32; self.cells.len()])
                };
            for (cell, slice) in self.cells.iter_mut().zip(slices) {
                cell.decal_slice = slice;
            }
            self.renderer.set_decals(context, &decals, &decal_indices)?;
            self.biome_map_epoch = Some(self.world_epoch);
        }

        // World bounds -> [0, 1] shadow buffer UV, centered on the camera
        let (world_to_shadow_uv, caster_shadow_size) =
            build_caster_shadow_uv(width, height, px_per_world, sin, cos, cam_off_px);

        let shadow_uniforms = ShadowUniforms {
            world_to_shadow_uv,
            sun_dir: sun_view,
            penumbra_scale: 0.08,
            height_scale: self.renderer.height_scale,
            _pad: [0.0; 3],
        };

        let frame = FrameParams {
            size,
            width,
            height,
            tile_px,
            pitch,
            sin,
            cos,
            view_angle,
            sin_v,
            cos_v,
            sun_view,
            y_scale,
            cam_off_px,
            px_per_world,
            world_to_shadow_uv,
            caster_shadow_size,
            shadow_uniforms,
            yaw_a_idx,
            yaw_b_idx,
            transition_blend,
            delta_a,
            delta_b,
        };

        if effective_mode.is_3d() {
            return self.paint_3d(context, commands, target, &frame, effective_mode);
        }

        if effective_mode == RendererMode::Scatter || is_rotating {
            self.paint_scatter(context, commands, target, &frame)
        } else {
            self.paint_sprites(context, commands, target, &frame)
        }
    }

    fn paint_3d(
        &mut self,
        context: &Context,
        commands: &mut Commands,
        target: Arc<ImageView>,
        frame: &FrameParams,
        effective_mode: RendererMode,
    ) -> Result {
        let use_source_3d = self.use_source_3d();
        match effective_mode {
            RendererMode::Mesh3d if use_source_3d && self.source_3d_renderer.is_none() => {
                self.source_3d_renderer = Some(Mesh3dRenderer::new_source(
                    context,
                    commands,
                    Path::new("assets"),
                )?);
            }
            RendererMode::Mesh3d if !use_source_3d && self.mesh3d_renderer.is_none() => {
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
            frame.width,
            frame.height,
            frame.tile_px,
            frame.pitch,
            frame.view_angle,
            frame.cam_off_px,
        );
        let (shadow_view_proj, shadow_size) =
            build_sun_shadow_view_proj(sun_dir_3d, view_proj, [frame.width, frame.height]);
        let use_proj_shadow = matches!(
            self.shadow_3d_mode,
            Shadow3dMode::Proj | Shadow3dMode::Both
        );
        let use_caster = matches!(
            self.shadow_3d_mode,
            Shadow3dMode::Caster | Shadow3dMode::Both
        ) && self.lighting_mode.has_shadows();
        let shadow_ref_angle = ((frame.view_angle / FRAC_PI_3).floor() + 0.5) * FRAC_PI_3;
        let (sin_sr, cos_sr) = shadow_ref_angle.sin_cos();
        let sun_shadow_view = [
            self.sun_dir[0] * cos_sr - self.sun_dir[2] * sin_sr,
            self.sun_dir[1],
            self.sun_dir[0] * sin_sr + self.sun_dir[2] * cos_sr,
        ];
        let shadow_cam_scale = frame.tile_px / REF_TILE_PX;
        let shadow_screen_cam = rotate_iso(self.camera_offset, shadow_ref_angle, frame.sin);
        let shadow_cam_off_px = [
            shadow_screen_cam[0] * shadow_cam_scale,
            shadow_screen_cam[1] * shadow_cam_scale,
        ];

        let (world_to_shadow_uv, _caster_shadow_size, caster_shadow_buf) =
            if use_caster {
                let scene_key = self.scene_key();
                if let Some((uv, sz, view)) = self.renderer.cached_caster_shadow(
                    frame.width,
                    frame.height,
                    frame.px_per_world,
                    frame.sin,
                    frame.cos,
                    shadow_cam_off_px,
                    shadow_ref_angle,
                    self.sun_dir,
                    scene_key,
                ) {
                    (uv, sz, Some(view))
                } else {
                    let (uv, sz) = self.renderer.prepare_caster_shadow_bounds(
                        frame.width,
                        frame.height,
                        frame.px_per_world,
                        frame.sin,
                        frame.cos,
                        shadow_cam_off_px,
                        shadow_ref_angle,
                        self.sun_dir,
                        scene_key,
                    );
                    let mut local_shadow_uniforms = frame.shadow_uniforms;
                    local_shadow_uniforms.world_to_shadow_uv = uv;
                    local_shadow_uniforms.sun_dir = sun_shadow_view;
                    let casters = Self::build_shadow_casters(
                        &mut self.renderer,
                        &self.cells,
                        context,
                        commands,
                        shadow_ref_angle,
                        self.sun_dir[1],
                    )?;
                    let view = self.renderer.render_caster_shadows(
                        context,
                        commands,
                        &local_shadow_uniforms,
                        &casters,
                        sz,
                    )?;
                    (uv, sz, Some(view))
                }
            } else {
                (frame.world_to_shadow_uv, frame.caster_shadow_size, None)
            };
        let (proj_a, proj_b, proj_blend, use_proj_sprites) = if use_proj_shadow {
            let step_pos = frame.view_angle / FRAC_PI_3;
            let k = step_pos.floor();
            let blend = (step_pos - k).clamp(0.0, 1.0);
            let a = (k as i32).rem_euclid(6) as usize;
            let b = (a + 1) % 6;
            let mode = if effective_mode == RendererMode::Impostor3d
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
            height_scale: self.renderer.height_scale,
            world_to_shadow_uv,
            sun_view: sun_shadow_view,
            use_caster_shadow: match self.shadow_3d_mode {
                Shadow3dMode::Map => 0,
                Shadow3dMode::Caster | Shadow3dMode::Both => 1,
                Shadow3dMode::Proj => 2,
            },
            caster_rot_sin_cos: [sin_sr, cos_sr],
            _pad2: [0.0, 0.0],
            proj_sin_cos_a: [proj_angle_a.sin(), proj_angle_a.cos()],
            proj_sin_cos_b: [proj_angle_b.sin(), proj_angle_b.cos()],
            proj_pitch_sc: [frame.sin, frame.cos],
            proj_blend,
            use_proj_sprites,
            world_to_biome_uv: self.renderer.world_to_biome_uv(),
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
        let biome_view = self.renderer.biome_map_view().clone();
        let proj_tex_descs = Some((self.renderer.textures(), self.renderer.textures_gen()));
        let (decal_buf, decal_idx_buf) = self.renderer.decal_buffers();
        let scene_key = self.scene_key();
        let mesh3d = match effective_mode {
            RendererMode::Mesh3d if use_source_3d => self.source_3d_renderer.as_mut().unwrap(),
            RendererMode::Mesh3d => self.mesh3d_renderer.as_mut().unwrap(),
            RendererMode::Impostor3d => self.impostor_renderer.as_mut().unwrap(),
            _ => unreachable!(),
        };
        mesh3d.render(
            context,
            commands,
            target,
            &uniforms,
            shadow_size,
            &mesh_cells,
            scene_key,
            caster_shadow_buf.as_ref(),
            proj_tex_descs,
            Some(&biome_view),
            decal_buf,
            decal_idx_buf,
        )
    }

    fn paint_scatter(
        &mut self,
        context: &Context,
        commands: &mut Commands,
        target: Arc<ImageView>,
        frame: &FrameParams,
    ) -> Result {
        if self.impostor_renderer.is_none() {
            self.impostor_renderer = Some(Mesh3dRenderer::new_impostors(
                context,
                commands,
                Path::new("assets"),
            )?);
        }
        let sqrt3 = 3.0f32.sqrt();
        let row_dy = frame.tile_px * (sqrt3 * 0.5) * frame.sin;
        let sun_dir_3d = self.sun_dir;
        let view_proj = build_iso_ortho_view_proj(
            frame.width,
            frame.height,
            frame.tile_px,
            frame.pitch,
            frame.view_angle,
            frame.cam_off_px,
        );
        let (shadow_view_proj, shadow_size) =
            build_sun_shadow_view_proj(sun_dir_3d, view_proj, [frame.width, frame.height]);
        let use_caster = !matches!(self.shadow_3d_mode, Shadow3dMode::Proj);
        let use_intra = !matches!(self.shadow_3d_mode, Shadow3dMode::Caster);
        let shadow_ref_angle = ((frame.view_angle / FRAC_PI_3).floor() + 0.5) * FRAC_PI_3;
        let (sin_sr, cos_sr) = shadow_ref_angle.sin_cos();
        let sun_shadow_view = [
            self.sun_dir[0] * cos_sr - self.sun_dir[2] * sin_sr,
            self.sun_dir[1],
            self.sun_dir[0] * sin_sr + self.sun_dir[2] * cos_sr,
        ];
        let shadow_cam_scale = frame.tile_px / REF_TILE_PX;
        let shadow_screen_cam = rotate_iso(self.camera_offset, shadow_ref_angle, frame.sin);
        let shadow_cam_off_px = [
            shadow_screen_cam[0] * shadow_cam_scale,
            shadow_screen_cam[1] * shadow_cam_scale,
        ];

        let (world_to_shadow_uv, caster_shadow_size, caster_shadow_buf) =
            if use_caster && self.lighting_mode.has_shadows() {
                let scene_key = self.scene_key();
                if let Some((uv, sz, view)) = self.renderer.cached_caster_shadow(
                    frame.width,
                    frame.height,
                    frame.px_per_world,
                    frame.sin,
                    frame.cos,
                    shadow_cam_off_px,
                    shadow_ref_angle,
                    self.sun_dir,
                    scene_key,
                ) {
                    (uv, sz, Some(view))
                } else {
                    let (uv, sz) = self.renderer.prepare_caster_shadow_bounds(
                        frame.width,
                        frame.height,
                        frame.px_per_world,
                        frame.sin,
                        frame.cos,
                        shadow_cam_off_px,
                        shadow_ref_angle,
                        self.sun_dir,
                        scene_key,
                    );
                    let mut local_shadow_uniforms = frame.shadow_uniforms;
                    local_shadow_uniforms.world_to_shadow_uv = uv;
                    local_shadow_uniforms.sun_dir = sun_shadow_view;
                    let impostor_casters = Self::build_shadow_casters(
                        &mut self.renderer,
                        &self.cells,
                        context,
                        commands,
                        shadow_ref_angle,
                        self.sun_dir[1],
                    )?;
                    let view = self.renderer.render_caster_shadows(
                        context,
                        commands,
                        &local_shadow_uniforms,
                        &impostor_casters,
                        sz,
                    )?;
                    (uv, sz, Some(view))
                }
            } else {
                (frame.world_to_shadow_uv, frame.caster_shadow_size, None)
            };
        let is_rotating = self.rotating || self.yaw_transition.is_some();
        let proj_angle_a = -(frame.yaw_a_idx as f32) * FRAC_PI_3;
        let proj_angle_b = -(frame.yaw_b_idx as f32) * FRAC_PI_3;
        let use_proj = (!is_rotating || self.impostor_shading == ImpostorShadingMode::ProjCheckDebug)
            && use_intra
            && self.impostor_shading != ImpostorShadingMode::Mesh;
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
            height_scale: self.renderer.height_scale,
            world_to_shadow_uv,
            sun_view: sun_shadow_view,
            use_caster_shadow: if use_caster { 1 } else { 2 },
            caster_rot_sin_cos: [sin_sr, cos_sr],
            _pad2: [0.0, 0.0],
            proj_sin_cos_a: [proj_angle_a.sin(), proj_angle_a.cos()],
            proj_sin_cos_b: [proj_angle_b.sin(), proj_angle_b.cos()],
            proj_pitch_sc: [frame.sin, frame.cos],
            proj_blend: frame.transition_blend,
            use_proj_sprites: if use_proj {
                self.impostor_shading as u32
            } else {
                0
            },
            world_to_biome_uv: self.renderer.world_to_biome_uv(),
        };
        let mesh_cells = Self::build_proj_mesh_cells(
            &mut self.renderer,
            &self.cells,
            context,
            commands,
            frame.yaw_a_idx,
            frame.yaw_b_idx,
            use_proj,
        )?;
        let scene_key = self.scene_key();
        let biome_view = self.renderer.biome_map_view().clone();
        let proj_tex_descs = Some((self.renderer.textures(), self.renderer.textures_gen()));
        let (decal_buf, decal_idx_buf) = self.renderer.decal_buffers();
        let impostor = self.impostor_renderer.as_mut().unwrap();
        impostor.render(
            context,
            commands,
            target.clone(),
            &imp_uniforms,
            shadow_size,
            &mesh_cells,
            scene_key,
            caster_shadow_buf.as_ref(),
            proj_tex_descs,
            Some(&biome_view),
            decal_buf,
            decal_idx_buf,
        )?;
        let impostor_depth = impostor.depth_view();

        // Select scatter mip level from screen tile size (cap at 512px/tile when zoomed in).
        // Bump mip by +1 while rotating to cut foliage point count by ~4x during transitions.
        let base_mip = if frame.tile_px >= 256.0 {
            0u32
        } else if frame.tile_px >= 128.0 {
            1
        } else if frame.tile_px >= 64.0 {
            2
        } else if frame.tile_px >= 32.0 {
            3
        } else if frame.tile_px >= 16.0 {
            4
        } else if frame.tile_px >= 8.0 {
            5
        } else {
            6
        };
        let mip_level = if is_rotating && self.rotate_half_res {
            (base_mip + 1).min(6)
        } else {
            base_mip
        };
        let cap_scale = if frame.tile_px > 512.0 {
            512.0 / frame.tile_px
        } else {
            1.0
        };
        let desired_scale = if is_rotating && self.rotate_half_res {
            cap_scale * 0.5
        } else {
            cap_scale
        };
        let max_dim_scale = (3840.0 / frame.width).min(2400.0 / frame.height);
        let scatter_scale = desired_scale.min(max_dim_scale);
        let scatter_w = ((frame.size.x as f32 * scatter_scale).round() as u32).max(1);
        let scatter_h = ((frame.size.y as f32 * scatter_scale).round() as u32).max(1);
        let sx_scale = scatter_w as f32 / frame.width;
        let sy_scale = scatter_h as f32 / frame.height;
        let scatter_tile_px = frame.tile_px * sx_scale;
        let scatter_y_scale = frame.y_scale * sy_scale;
        let scatter_cam_off = [
            frame.cam_off_px[0] * sx_scale,
            frame.cam_off_px[1] * sy_scale,
        ];

        let mut shadow_casters = Vec::with_capacity(self.cells.len());
        let mut tiles_a = Vec::with_capacity(self.cells.len());
        let mut tiles_b = Vec::with_capacity(self.cells.len());
        let use_a = frame.transition_blend < 0.98;
        let use_b = frame.transition_blend > 0.02;

        let need_scatter_casters = false;
        for cell in &self.cells {
            let wx0 = cell.world_pos[0];
            let wz0 = cell.world_pos[2];
            let wx = wx0 * frame.cos_v - wz0 * frame.sin_v;
            let wz = wx0 * frame.sin_v + wz0 * frame.cos_v;
            let wy = cell.world_pos[1];
            let view_world_pos = [wx, wy, wz];
            let sx = (frame.tile_px / sqrt3) * wx * sx_scale;
            let sy = ((row_dy / 1.5) * wz - wy * frame.y_scale) * sy_scale;
            let yaw_a = (cell.yaw_index + frame.yaw_a_idx) % 6;
            let yaw_b = (cell.yaw_index + frame.yaw_b_idx) % 6;
            let sun_rel = cell.yaw_index % 6;
            let yaw_radians = (cell.yaw_index as f32) * FRAC_PI_3 + frame.view_angle;

            if need_scatter_casters {
                let (caster_tex_id, sun_meta) =
                    self.renderer
                        .ensure_sun_caster(context, commands, cell.variant_index, sun_rel)?;
                shadow_casters.push(Self::make_shadow_caster(
                    view_world_pos,
                    cell.caster_height,
                    caster_tex_id,
                    &sun_meta,
                    frame.view_angle,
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
                    frame.sin,
                    frame.delta_a,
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
                        point_offset: 0,
                        point_count: 0,
                        prefix_end: 0,
                        variant_yaw: ((cell.variant_index as u32) << 8) | (yaw_a as u32),
                        biome_mask_id: tex_a.biome_mask_id,
                        _pad_biome: [0, 0, 0],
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
                    frame.sin,
                    frame.delta_b,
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
                        point_offset: 0,
                        point_count: 0,
                        prefix_end: 0,
                        variant_yaw: ((cell.variant_index as u32) << 8) | (yaw_b as u32),
                        biome_mask_id: tex_b.biome_mask_id,
                        _pad_biome: [0, 0, 0],
                    });
                }
            }
        }

        let use_accum = scatter_tile_px < self.scatter_accum_tile_px;
        let shadow_flags = (u32::from(use_caster) & 1)
            | ((u32::from(use_intra) & 1) << 1)
            | ((u32::from(use_accum) & 1) << 2)
            | (mip_level << 8);
        let (sin_srel, cos_srel) = (shadow_ref_angle - frame.view_angle).sin_cos();
        let make_uniforms = |delta: f32, view_tie: u32, tile_count: u32| ScatterUniforms {
            viewport_size: [scatter_w, scatter_h],
            camera_offset: scatter_cam_off,
            world_to_shadow_uv,
            sun_dir: frame.sun_view,
            ambient_strength: 0.45,
            sun_color: [1.0, 0.96, 0.88],
            y_scale: scatter_y_scale,
            sky_ambient: [0.55, 0.72, 0.95],
            lighting_mode: self.lighting_mode as u32,
            ground_ambient: [0.28, 0.24, 0.18],
            sin_pitch: frame.sin,
            rot_sin_cos: [delta.sin(), delta.cos()],
            tile_count,
            view_tie,
            px_per_world: scatter_tile_px / sqrt3,
            cos_pitch: frame.cos,
            has_impostor_depth: u32::from(impostor_depth.is_some()),
            shadow_flags,
            caster_rot_sin_cos: [sin_srel, cos_srel],
            height_scale: self.renderer.height_scale,
            tex_lod: (512.0 / scatter_tile_px.max(1.0)).log2().clamp(0.0, 6.0),
            view_sin_cos: [frame.sin_v, frame.cos_v],
            biome_map_tex_id: self.renderer.biome_map_tex_id(),
            _pad_view: 0,
            world_to_biome_uv: self.renderer.world_to_biome_uv(),
        };

        let tie_a = if frame.transition_blend < 0.5 { 0 } else { 1 };
        let tie_b = 1 - tie_a;
        let uniforms_a = make_uniforms(frame.delta_a, tie_a, tiles_a.len() as u32);
        let uniforms_b = make_uniforms(frame.delta_b, tie_b, tiles_b.len() as u32);

        let mut scatter_shadow_uniforms = frame.shadow_uniforms;
        scatter_shadow_uniforms.world_to_shadow_uv = world_to_shadow_uv;
        self.renderer.render_scatter(
            context,
            commands,
            target,
            &scatter_shadow_uniforms,
            &shadow_casters,
            caster_shadow_size,
            &uniforms_a,
            &tiles_a,
            &uniforms_b,
            &tiles_b,
            impostor_depth.as_ref(),
            !use_caster || caster_shadow_buf.is_some(),
        )
    }

    fn paint_sprites(
        &mut self,
        context: &Context,
        commands: &mut Commands,
        target: Arc<ImageView>,
        frame: &FrameParams,
    ) -> Result {
        let sqrt3 = 3.0f32.sqrt();
        let row_dy = frame.tile_px * (sqrt3 * 0.5) * frame.sin;
        let tile_uniforms = HexTileUniforms {
            view_proj_scale: [2.0 / frame.width, 2.0 / frame.height],
            camera_offset: frame.cam_off_px,
            world_to_shadow_uv: frame.world_to_shadow_uv,
            sun_dir: frame.sun_view,
            ambient_strength: 0.45,
            sun_color: [1.0, 0.96, 0.88],
            y_scale: frame.y_scale,
            sky_ambient: [0.55, 0.72, 0.95],
            lighting_mode: self.lighting_mode as u32,
            ground_ambient: [0.28, 0.24, 0.18],
            _pad0: 0,
            px_per_world: frame.px_per_world,
            sin_pitch: frame.sin,
            height_scale: self.renderer.height_scale,
            cos_pitch: frame.cos,
            view_sin_cos: [frame.sin_v, frame.cos_v],
            biome_map_tex_id: self.renderer.biome_map_tex_id(),
            _pad1: 0,
            world_to_biome_uv: self.renderer.world_to_biome_uv(),
        };

        let mut shadow_casters = Vec::with_capacity(self.cells.len());
        let mut tiles = Vec::with_capacity(self.cells.len());
        let view_cells = sorted_view_cells(&self.cells, frame.sin_v, frame.cos_v);
        for &(wx, wz, cell) in &view_cells {
            let wy = cell.world_pos[1];
            let view_world_pos = [wx, wy, wz];
            let sx = (frame.tile_px / sqrt3) * wx;
            let sy = (row_dy / 1.5) * wz - wy * frame.y_scale;
            let sun_rel = cell.yaw_index % 6;
            let (caster_tex_id, sun_meta) =
                self.renderer
                    .ensure_sun_caster(context, commands, cell.variant_index, sun_rel)?;
            let tex = self.renderer.ensure_sprite_textures(
                context,
                commands,
                cell.variant_index,
                (cell.yaw_index + frame.yaw_a_idx) % 6,
                sun_rel,
            )?;

            let yaw_radians = (cell.yaw_index as f32) * FRAC_PI_3 + frame.view_angle;
            shadow_casters.push(Self::make_shadow_caster(
                view_world_pos,
                cell.caster_height,
                caster_tex_id,
                &sun_meta,
                frame.view_angle,
                self.sun_dir[1],
            ));

            let meta_scale = frame.tile_px / tex.meta.base_resolution.max(1) as f32;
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
                biome_mask_tex_id: tex.biome_mask_id,
                decal_slice: cell.decal_slice
                    | if cell.variant_index >= FEATURE_VARIANT_START {
                        0x8000_0000
                    } else {
                        0
                    },
            });
        }

        self.renderer.render(
            context,
            commands,
            target,
            &frame.shadow_uniforms,
            &shadow_casters,
            frame.caster_shadow_size,
            &tile_uniforms,
            &tiles,
        )
    }
}

fn sorted_view_cells(cells: &[HexCell], sin_v: f32, cos_v: f32) -> Vec<(f32, f32, &HexCell)> {
    let mut view_cells: Vec<(f32, f32, &HexCell)> = cells
        .iter()
        .map(|cell| {
            let wx0 = cell.world_pos[0];
            let wz0 = cell.world_pos[2];
            let wx = wx0 * cos_v - wz0 * sin_v;
            let wz = wx0 * sin_v + wz0 * cos_v;
            (wx, wz, cell)
        })
        .collect();
    // Painter's order in view space: terrain tiles first, then feature overlays, top-to-bottom (-wz is North/up).
    view_cells.sort_by(|a, b| {
        let a_feat = a.2.variant_index >= FEATURE_VARIANT_START;
        let b_feat = b.2.variant_index >= FEATURE_VARIANT_START;
        a_feat
            .cmp(&b_feat)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.0.total_cmp(&b.0))
    });
    view_cells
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

#[cfg(test)]
mod tests {
    use super::scatter_tile_visible;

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
}
