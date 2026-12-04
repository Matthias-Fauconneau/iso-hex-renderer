pub mod ktx2_loader;

use std::{cell::RefCell, path::Path, sync::Arc};
use ui::{
    shader,
    vulkan::{
        default, from_iter, BufferContents, BufferUsage, Commands, Context,
        DescriptorBufferInfo, DescriptorImageInfo, Format, Image, ImageCreateInfo, ImageType,
        ImageUsage, ImageView, Result, Shader as _, Subbuffer, Vertex, WriteDescriptorSet,
    },
};
use vulkano::{
    buffer::IndexBuffer,
    command_buffer::{
        CopyBufferToImageInfo, RenderingAttachmentInfo, RenderingInfo,
    },
    descriptor_set::{
        layout::{DescriptorSetLayout, DescriptorSetLayoutBinding, DescriptorSetLayoutCreateInfo, DescriptorType},
        DescriptorSet,
    },
    device::Device,
    image::sampler::{Filter, Sampler, SamplerAddressMode, SamplerCreateInfo, SamplerMipmapMode},
    pipeline::{
        graphics::{
            color_blend::{AttachmentBlend, BlendFactor, BlendOp, ColorBlendAttachmentState, ColorBlendState},
            depth_stencil::{CompareOp, DepthState, DepthStencilState},
            input_assembly::{InputAssemblyState, PrimitiveTopology},
            multisample::MultisampleState,
            rasterization::{CullMode, RasterizationState},
            subpass::PipelineRenderingCreateInfo,
            vertex_input::VertexDefinition,
            viewport::Viewport,
            GraphicsPipelineCreateInfo,
        },
        layout::{PipelineLayoutCreateInfo, PushConstantRange},
        DynamicState, GraphicsPipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo,
    },
    render_pass::{AttachmentLoadOp, AttachmentStoreOp},
    shader::ShaderStages,
};

pub const SHADOW_BUFFER_SIZE: u32 = 1024;
pub const SHADOW_FORMAT: Format = Format::R16_UNORM;
pub const MAX_BINDLESS_TEXTURES: u32 = 1024;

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
    #[format(R32_UINT)]
    pub sdf_tex_id: u32,
    #[format(R32_UINT)]
    pub receiver_h_tex_id: u32,
    #[format(R32_SFLOAT)]
    pub yaw_radians: f32,
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents, Vertex)]
pub struct HexTileInstance {
    #[format(R32G32_SFLOAT)]
    pub screen_pos: [f32; 2],
    #[format(R32G32B32_SFLOAT)]
    pub world_pos: [f32; 3],
    #[format(R32_SFLOAT)]
    pub yaw_radians: f32,
    #[format(R32G32B32A32_SFLOAT)]
    pub sprite_sizes: [f32; 4],
    #[format(R32G32B32A32_SFLOAT)]
    pub center_offsets: [f32; 4],
    #[format(R32G32B32A32_UINT)]
    pub tex_ids_a: [u32; 4],
    #[format(R32G32B32A32_UINT)]
    pub tex_ids_b: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents)]
pub struct ShadowUniforms {
    pub world_to_shadow_uv: [f32; 4],
    pub sun_dir: [f32; 3],
    pub penumbra_scale: f32,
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
    pub sin_pitch: f32,
    pub rot_a_sin_cos: [f32; 2],
    pub rot_b_sin_cos: [f32; 2],
    pub transition_blend: f32,
    pub _pad: [f32; 3],
}

pub struct TileTextureSet {
    pub albedo_id: u32,
    pub normal_id: u32,
    pub height_id: u32,
    pub shadow_id: u32,
    pub width: u32,
    pub height: u32,
    pub base_resolution: u32,
    pub center_offset_px: [f32; 2],
}

pub struct TileVariant {
    pub sdf_tex_id: u32,
    pub yaw_textures: [TileTextureSet; 6],
}

pub const DENSE_VARIANT_OFFSET: usize = 14;

pub const TILE_VARIANT_DIRS: [&str; 28] = [
    "tile_00_none",
    "tile_01_single",
    "tile_02_bend60",
    "tile_03_bend120",
    "tile_04_straight",
    "tile_05_tri_adj",
    "tile_06_tri_asym_a",
    "tile_07_tri_asym_b",
    "tile_08_tri_sym",
    "tile_09_quad_adj",
    "tile_10_quad_skew",
    "tile_11_quad_opp",
    "tile_12_five",
    "tile_13_six",
    "dense_00_none",
    "dense_trans_01_single",
    "dense_trans_02_bend60",
    "dense_trans_03_bend120",
    "dense_trans_04_straight",
    "dense_trans_05_tri_adj",
    "dense_trans_06_tri_asym_a",
    "dense_trans_07_tri_asym_b",
    "dense_trans_08_tri_sym",
    "dense_trans_09_quad_adj",
    "dense_trans_10_quad_skew",
    "dense_trans_11_quad_opp",
    "dense_trans_12_five",
    "dense_trans_13_six",
];

pub struct HexRenderer {
    shadow_pipeline: Arc<GraphicsPipeline>,
    hex_pipeline: Arc<GraphicsPipeline>,
    quad_vb: Subbuffer<[QuadCornerVertex]>,
    quad_ib: Subbuffer<[u16]>,
    linear_sampler: Arc<Sampler>,
    shadow_buffer: Arc<ImageView>,
    depth_buffer: RefCell<Option<Arc<ImageView>>>,
    textures: Vec<Arc<ImageView>>,
    pub variants: Vec<TileVariant>,
    pub pitch: f32,
}

#[derive(Debug, Clone, Copy)]
struct TileMeta {
    width: u32,
    height: u32,
    base_resolution: u32,
    center_offset_px: [f32; 2],
}

impl Default for TileMeta {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            base_resolution: 512,
            center_offset_px: [0.0, 0.0],
        }
    }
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
            let nums: Vec<f32> = inner
                .split(',')
                .filter_map(|s| s.trim().parse::<f32>().ok())
                .collect();
            if nums.len() == 2 {
                meta.center_offset_px = [nums[0], nums[1]];
            }
        }
    }
    meta
}

shader!(shadow_pass);
shader!(hex_tile);

fn create_solid_texture(
    context: &Context,
    commands: &mut Commands,
    format: Format,
    bytes: &[u8],
) -> Result<Arc<ImageView>> {
    let image = Image::new(
        &context.memory_allocator,
        &ImageCreateInfo {
            image_type: ImageType::Dim2d,
            format,
            extent: [1, 1, 1],
            usage: ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED,
            ..default()
        },
        &default(),
    )?;
    let staging = from_iter(context, BufferUsage::TRANSFER_SRC, bytes.iter().copied())?;
    commands.copy_buffer_to_image(CopyBufferToImageInfo::new(staging, image.clone()))?;
    Ok(ImageView::new_default(&image)?)
}

fn load_texture_or_fallback(
    context: &Context,
    commands: &mut Commands,
    path: &Path,
    fallback_format: Format,
    fallback_bytes: &[u8],
) -> Result<Arc<ImageView>> {
    if path.exists() {
        ktx2_loader::load_ktx2(context, commands, path)
    } else {
        create_solid_texture(context, commands, fallback_format, fallback_bytes)
    }
}

fn create_set_layouts(
    device: &Arc<Device>,
    include_shadow_buffer: bool,
) -> Result<[Arc<DescriptorSetLayout>; 2]> {
    let set0 = DescriptorSetLayout::new(
        device,
        &DescriptorSetLayoutCreateInfo {
            bindings: &[DescriptorSetLayoutBinding {
                stages: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                ..DescriptorSetLayoutBinding::new(DescriptorType::UniformBuffer)
            }],
            ..default()
        },
    )?;

    let mut set1_bindings = vec![
        DescriptorSetLayoutBinding {
            binding: 0,
            descriptor_count: MAX_BINDLESS_TEXTURES,
            stages: ShaderStages::FRAGMENT,
            ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage)
        },
        DescriptorSetLayoutBinding {
            binding: 1,
            stages: ShaderStages::FRAGMENT,
            ..DescriptorSetLayoutBinding::new(DescriptorType::Sampler)
        },
    ];

    if include_shadow_buffer {
        set1_bindings.push(DescriptorSetLayoutBinding {
            binding: 2,
            stages: ShaderStages::FRAGMENT,
            ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage)
        });
    }

    let set1 = DescriptorSetLayout::new(
        device,
        &DescriptorSetLayoutCreateInfo {
            bindings: &set1_bindings,
            ..default()
        },
    )?;

    Ok([set0, set1])
}

impl HexRenderer {
    pub fn new(context: &Context, commands: &mut Commands, asset_root: &Path) -> Result<Self> {
        let device = &context.device;

        let shadow_module = shadow_pass::Shader::load(device)?;
        let hex_module = hex_tile::Shader::load(device)?;

        let shadow_vs = shadow_module.entry_point("vertex").unwrap();
        let shadow_fs = shadow_module.entry_point("fragment").unwrap();
        let shadow_stages = [
            PipelineShaderStageCreateInfo::new(&shadow_vs),
            PipelineShaderStageCreateInfo::new(&shadow_fs),
        ];
        let shadow_set_layouts = create_set_layouts(device, false)?;
        let shadow_layout = PipelineLayout::new(
            device,
            &PipelineLayoutCreateInfo {
                set_layouts: &[&shadow_set_layouts[0], &shadow_set_layouts[1]],
                push_constant_ranges: &[] as &[PushConstantRange],
                ..default()
            },
        )?;
        let shadow_vertex_input = [
            QuadCornerVertex::per_vertex(),
            ShadowCasterInstance::per_instance(),
        ]
        .definition(&shadow_vs)?;

        let shadow_pipeline = GraphicsPipeline::new(
            device,
            None,
            &GraphicsPipelineCreateInfo {
                stages: &shadow_stages,
                vertex_input_state: Some(&shadow_vertex_input),
                input_assembly_state: Some(&InputAssemblyState {
                    topology: PrimitiveTopology::TriangleList,
                    ..default()
                }),
                viewport_state: Some(&default()),
                rasterization_state: Some(&RasterizationState {
                    cull_mode: CullMode::None,
                    ..default()
                }),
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
                subpass: Some(
                    (&PipelineRenderingCreateInfo {
                        color_attachment_formats: &[Some(SHADOW_FORMAT)],
                        ..default()
                    })
                        .into(),
                ),
                ..GraphicsPipelineCreateInfo::new(&shadow_layout)
            },
        )?;

        let hex_vs = hex_module.entry_point("vertex").unwrap();
        let hex_fs = hex_module.entry_point("fragment").unwrap();
        let hex_stages = [
            PipelineShaderStageCreateInfo::new(&hex_vs),
            PipelineShaderStageCreateInfo::new(&hex_fs),
        ];
        let hex_set_layouts = create_set_layouts(device, true)?;
        let hex_layout = PipelineLayout::new(
            device,
            &PipelineLayoutCreateInfo {
                set_layouts: &[&hex_set_layouts[0], &hex_set_layouts[1]],
                push_constant_ranges: &[] as &[PushConstantRange],
                ..default()
            },
        )?;
        let hex_vertex_input = [
            QuadCornerVertex::per_vertex(),
            HexTileInstance::per_instance(),
        ]
        .definition(&hex_vs)?;

        let hex_pipeline = GraphicsPipeline::new(
            device,
            None,
            &GraphicsPipelineCreateInfo {
                stages: &hex_stages,
                vertex_input_state: Some(&hex_vertex_input),
                input_assembly_state: Some(&InputAssemblyState {
                    topology: PrimitiveTopology::TriangleList,
                    ..default()
                }),
                viewport_state: Some(&default()),
                rasterization_state: Some(&RasterizationState {
                    cull_mode: CullMode::None,
                    ..default()
                }),
                multisample_state: Some(&MultisampleState::default()),
                depth_stencil_state: Some(&DepthStencilState {
                    depth: Some(DepthState {
                        write_enable: true,
                        compare_op: CompareOp::LessOrEqual,
                    }),
                    ..default()
                }),
                color_blend_state: Some(&ColorBlendState {
                    attachments: &[ColorBlendAttachmentState {
                        blend: Some(AttachmentBlend::alpha()),
                        ..default()
                    }],
                    ..default()
                }),
                dynamic_state: &[DynamicState::Viewport],
                subpass: Some(
                    (&PipelineRenderingCreateInfo {
                        color_attachment_formats: &[Some(context.format)],
                        depth_attachment_format: Some(Format::D32_SFLOAT),
                        ..default()
                    })
                        .into(),
                ),
                ..GraphicsPipelineCreateInfo::new(&hex_layout)
            },
        )?;

        let quad_vb = from_iter(
            context,
            BufferUsage::VERTEX_BUFFER,
            [
                QuadCornerVertex { corner: [-0.5, -0.5] },
                QuadCornerVertex { corner: [0.5, -0.5] },
                QuadCornerVertex { corner: [-0.5, 0.5] },
                QuadCornerVertex { corner: [0.5, 0.5] },
            ],
        )?;
        let quad_ib = from_iter(
            context,
            BufferUsage::INDEX_BUFFER,
            [0u16, 1, 2, 2, 1, 3],
        )?;

        let linear_sampler = Sampler::new(
            device,
            &SamplerCreateInfo {
                mag_filter: Filter::Nearest,
                min_filter: Filter::Nearest,
                mipmap_mode: SamplerMipmapMode::Nearest,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                min_lod: 0.0,
                max_lod: None,
                ..default()
            },
        )?;

        let shadow_image = Image::new(
            &context.memory_allocator,
            &ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: SHADOW_FORMAT,
                extent: [SHADOW_BUFFER_SIZE, SHADOW_BUFFER_SIZE, 1],
                usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::SAMPLED,
                ..default()
            },
            &default(),
        )?;
        let shadow_buffer = ImageView::new_default(&shadow_image)?;

        let mut textures = Vec::new();
        let mut variants = Vec::with_capacity(TILE_VARIANT_DIRS.len());
        let mut pitch = None;

        for dir_name in TILE_VARIANT_DIRS {
            let asset_dir = asset_root.join(dir_name);
            let sdf_tex_id = textures.len() as u32;
            let sun_caster_path = asset_dir.join("sun_caster.ktx2");
            let sun_tex_path = if sun_caster_path.exists() {
                sun_caster_path
            } else {
                asset_dir.join("sun_sdf_16bit.ktx2")
            };
            textures.push(load_texture_or_fallback(
                context,
                commands,
                &sun_tex_path,
                Format::R8G8_UNORM,
                &[0, 0],
            )?);

            let mut yaw_textures = Vec::with_capacity(6);
            for yaw in (0..360).step_by(60) {
                let albedo_id = textures.len() as u32;
                textures.push(load_texture_or_fallback(
                    context,
                    commands,
                    &asset_dir.join(format!("{yaw}_albedo.ktx2")),
                    Format::R8G8B8A8_SRGB,
                    &[76, 130, 88, 255],
                )?);

                let normal_id = textures.len() as u32;
                textures.push(load_texture_or_fallback(
                    context,
                    commands,
                    &asset_dir.join(format!("{yaw}_normal.ktx2")),
                    Format::R8G8_UNORM,
                    &[128, 128],
                )?);

                let height_id = textures.len() as u32;
                textures.push(load_texture_or_fallback(
                    context,
                    commands,
                    &asset_dir.join(format!("{yaw}_height.ktx2")),
                    Format::R8_UNORM,
                    &[0],
                )?);

                let shadow_id = textures.len() as u32;
                textures.push(load_texture_or_fallback(
                    context,
                    commands,
                    &asset_dir.join(format!("{yaw}_shadow.ktx2")),
                    Format::R8_UNORM,
                    &[255],
                )?);

                let meta = load_tile_meta_or_default(&asset_dir.join(format!("{yaw}_meta.json")));

                yaw_textures.push(TileTextureSet {
                    albedo_id,
                    normal_id,
                    height_id,
                    shadow_id,
                    width: meta.width,
                    height: meta.height,
                    base_resolution: meta.base_resolution,
                    center_offset_px: meta.center_offset_px,
                });
            }

            let yaw_textures: [TileTextureSet; 6] = yaw_textures
                .try_into()
                .map_err(|_| "Expected 6 yaw texture sets")?;
            variants.push(TileVariant {
                sdf_tex_id,
                yaw_textures,
            });

            if pitch.is_none() {
                let pitch_path = asset_dir.join("pitch");
                let pitch_str = std::fs::read_to_string(&pitch_path)
                    .map_err(|e| format!("Failed to read {}: {e}", pitch_path.display()))?;
                pitch = Some(
                    pitch_str
                        .trim()
                        .parse::<f32>()
                        .map_err(|e| format!("Failed to parse {}: {e}", pitch_path.display()))?
                        .to_radians(),
                );
            }
        }

        assert!(textures.len() <= MAX_BINDLESS_TEXTURES as usize);
        let pitch = pitch.ok_or("No tile variants configured")?;

        Ok(Self {
            shadow_pipeline,
            hex_pipeline,
            quad_vb,
            quad_ib,
            linear_sampler,
            shadow_buffer,
            depth_buffer: RefCell::new(None),
            textures,
            variants,
            pitch,
        })
    }

    fn texture_descriptors(&self) -> Vec<DescriptorImageInfo<'_>> {
        let fallback = &self.textures[0];
        (0..MAX_BINDLESS_TEXTURES as usize)
            .map(|i| {
                let view = self.textures.get(i).unwrap_or(fallback);
                DescriptorImageInfo {
                    image_view: Some(view),
                    ..default()
                }
            })
            .collect()
    }

    pub fn render(
        &self,
        context: &Context,
        commands: &mut Commands,
        target: Arc<ImageView>,
        shadow_uniforms: &ShadowUniforms,
        shadow_casters: &[ShadowCasterInstance],
        tile_uniforms: &HexTileUniforms,
        tiles: &[HexTileInstance],
    ) -> Result {
        let tex_infos = self.texture_descriptors();
        let sampler_info = DescriptorImageInfo {
            sampler: Some(&self.linear_sampler),
            ..default()
        };

        // Pass 1: Shadow Pass -> offscreen shadow buffer
        let shadow_u_buf = from_iter(context, BufferUsage::UNIFORM_BUFFER, [*shadow_uniforms])?;
        let shadow_u_info = DescriptorBufferInfo {
            buffer: Some(shadow_u_buf.buffer()),
            offset: shadow_u_buf.offset(),
            range: None,
        };
        let shadow_layouts = self.shadow_pipeline.layout().set_layouts();
        let shadow_set0 = DescriptorSet::new(
            &context.descriptor_set_allocator,
            &shadow_layouts[0],
            &[WriteDescriptorSet::buffer(0, &shadow_u_info)],
            &[],
        )?;
        let shadow_set1 = DescriptorSet::new(
            &context.descriptor_set_allocator,
            &shadow_layouts[1],
            &[
                WriteDescriptorSet::image_array(0, 0, &tex_infos),
                WriteDescriptorSet::image(1, &sampler_info),
            ],
            &[],
        )?;

        commands
            .begin_rendering(RenderingInfo {
                color_attachments: vec![Some(RenderingAttachmentInfo {
                    load_op: AttachmentLoadOp::Clear,
                    store_op: AttachmentStoreOp::Store,
                    clear_value: Some([0.0f32, 0.0, 0.0, 0.0].into()),
                    ..RenderingAttachmentInfo::new(self.shadow_buffer.clone())
                })],
                ..default()
            })?
            .set_viewport(
                0,
                [Viewport {
                    extent: [SHADOW_BUFFER_SIZE as f32, SHADOW_BUFFER_SIZE as f32],
                    ..default()
                }]
                .into_iter()
                .collect(),
            )?
            .bind_pipeline_graphics(self.shadow_pipeline.clone())?
            .bind_descriptor_sets(
                PipelineBindPoint::Graphics,
                self.shadow_pipeline.layout().clone(),
                0,
                (shadow_set0, shadow_set1),
            )?;

        if !shadow_casters.is_empty() {
            let caster_ib = from_iter(
                context,
                BufferUsage::VERTEX_BUFFER,
                shadow_casters.iter().copied(),
            )?;
            commands
                .bind_vertex_buffers(0, (self.quad_vb.clone(), caster_ib))?
                .bind_index_buffer(IndexBuffer::U16(self.quad_ib.clone()))?;
            unsafe {
                commands.draw_indexed(6, shadow_casters.len() as u32, 0, 0, 0)?;
            }
        }
        commands.end_rendering()?;

        // Pass 2: Hex Tile Pass -> target swapchain/dmabuf image
        let extent = target.image().extent();
        let [w, h, _] = extent.map(|v| v as f32);
        let depth_view = {
            let mut slot = self.depth_buffer.borrow_mut();
            let needs_new = slot
                .as_ref()
                .is_none_or(|v| v.image().extent() != extent);
            if needs_new {
                let depth_img = Image::new(
                    &context.memory_allocator,
                    &ImageCreateInfo {
                        image_type: ImageType::Dim2d,
                        format: Format::D32_SFLOAT,
                        extent,
                        usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT,
                        ..default()
                    },
                    &default(),
                )?;
                *slot = Some(ImageView::new_default(&depth_img)?);
            }
            slot.as_ref().unwrap().clone()
        };
        let hex_u_buf = from_iter(context, BufferUsage::UNIFORM_BUFFER, [*tile_uniforms])?;
        let hex_u_info = DescriptorBufferInfo {
            buffer: Some(hex_u_buf.buffer()),
            offset: hex_u_buf.offset(),
            range: None,
        };
        let shadow_view_info = DescriptorImageInfo {
            image_view: Some(&self.shadow_buffer),
            ..default()
        };
        let hex_layouts = self.hex_pipeline.layout().set_layouts();
        let hex_set0 = DescriptorSet::new(
            &context.descriptor_set_allocator,
            &hex_layouts[0],
            &[WriteDescriptorSet::buffer(0, &hex_u_info)],
            &[],
        )?;
        let hex_set1 = DescriptorSet::new(
            &context.descriptor_set_allocator,
            &hex_layouts[1],
            &[
                WriteDescriptorSet::image_array(0, 0, &tex_infos),
                WriteDescriptorSet::image(1, &sampler_info),
                WriteDescriptorSet::image(2, &shadow_view_info),
            ],
            &[],
        )?;

        commands
            .begin_rendering(RenderingInfo {
                color_attachments: vec![Some(RenderingAttachmentInfo {
                    load_op: AttachmentLoadOp::Clear,
                    store_op: AttachmentStoreOp::Store,
                    clear_value: Some([0.04f32, 0.06, 0.08, 1.0].into()),
                    ..RenderingAttachmentInfo::new(target)
                })],
                depth_attachment: Some(RenderingAttachmentInfo {
                    load_op: AttachmentLoadOp::Clear,
                    store_op: AttachmentStoreOp::DontCare,
                    clear_value: Some(1.0f32.into()),
                    ..RenderingAttachmentInfo::new(depth_view)
                }),
                ..default()
            })?
            .set_viewport(
                0,
                [Viewport {
                    extent: [w, h],
                    ..default()
                }]
                .into_iter()
                .collect(),
            )?
            .bind_pipeline_graphics(self.hex_pipeline.clone())?
            .bind_descriptor_sets(
                PipelineBindPoint::Graphics,
                self.hex_pipeline.layout().clone(),
                0,
                (hex_set0, hex_set1),
            )?;

        if !tiles.is_empty() {
            let tile_ib = from_iter(context, BufferUsage::VERTEX_BUFFER, tiles.iter().copied())?;
            commands
                .bind_vertex_buffers(0, (self.quad_vb.clone(), tile_ib))?
                .bind_index_buffer(IndexBuffer::U16(self.quad_ib.clone()))?;
            unsafe {
                commands.draw_indexed(6, tiles.len() as u32, 0, 0, 0)?;
            }
        }
        commands.end_rendering()?;

        Ok(())
    }
}
