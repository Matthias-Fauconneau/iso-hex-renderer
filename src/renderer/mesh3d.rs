use crate::world::GroundDecal;
use std::{
    cell::RefCell,
    f32::consts::FRAC_PI_3,
    path::{Path, PathBuf},
    sync::Arc,
};
use gltf::material::AlphaMode as GltfAlphaMode;
use ui::{
    shader,
    vulkan::{
        default, from_iter, from_slice, BufferContents, BufferUsage, Commands, Context,
        DescriptorBufferInfo, DescriptorImageInfo, Format, Image, ImageCreateInfo, ImageType,
        ImageUsage, ImageView, Result, Shader as _, Subbuffer, Vertex, WriteDescriptorSet,
    },
};
use vulkano::{
    buffer::{Buffer, BufferCreateInfo, IndexBuffer},
    command_buffer::{
        CopyBufferToImageInfo, DrawIndexedIndirectCommand, RenderingAttachmentInfo, RenderingInfo,
    },
    descriptor_set::{
        layout::{
            DescriptorSetLayout, DescriptorSetLayoutBinding, DescriptorSetLayoutCreateInfo,
            DescriptorType,
        },
        DescriptorSet,
    },
    device::Device,
    image::sampler::{Filter, Sampler, SamplerAddressMode, SamplerCreateInfo, SamplerMipmapMode},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter},
    pipeline::{
        graphics::{
            color_blend::{ColorBlendAttachmentState, ColorBlendState},
            depth_stencil::{CompareOp, DepthState, DepthStencilState},
            input_assembly::{InputAssemblyState, PrimitiveTopology},
            multisample::MultisampleState,
            rasterization::{CullMode, FrontFace, RasterizationState},
            subpass::PipelineRenderingCreateInfo,
            vertex_input::{VertexDefinition, VertexInputState},
            viewport::Viewport,
            GraphicsPipelineCreateInfo,
        },
        layout::{PipelineLayoutCreateInfo},
        DynamicState, GraphicsPipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo,
    },
    render_pass::{AttachmentLoadOp, AttachmentStoreOp},
    shader::ShaderStages,
};

use super::{snap_shadow_bounds, MAX_SHADOW_MAP_SIZE, MIN_SHADOW_MAP_SIZE, TILE_VARIANT_DIRS};

shader!(mesh3d);
/// `.glb` tiles have center-to-side = 6.0 (width = 12.0), while world hex width is sqrt(3).
pub const GLB_TO_WORLD_SCALE: f32 = 1.7320508075688772 / 12.0;

/// Conservative GLB-space AABB used to test visibility before a variant's `.glb` is loaded.
const UNLOADED_VARIANT_BOUNDS_MIN: [f32; 3] = [-8.0, -4.0, -8.0];
const UNLOADED_VARIANT_BOUNDS_MAX: [f32; 3] = [8.0, 24.0, 8.0];

#[repr(C)]
#[derive(Clone, Copy, BufferContents, Vertex)]
pub struct Mesh3dVertex {
    #[format(R32G32B32_SFLOAT)]
    pub position: [f32; 3],
    #[format(R32G32B32_SFLOAT)]
    pub normal: [f32; 3],
    #[format(R32G32_SFLOAT)]
    pub uv: [f32; 2],
    #[format(R32G32B32A32_SFLOAT)]
    pub color: [f32; 4],
    #[format(R32_UINT)]
    pub mat_id: u32,
    #[format(R32_SFLOAT)]
    pub biome_weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents, Vertex)]
pub struct Mesh3dInstance {
    #[format(R32G32B32_SFLOAT)]
    pub inst_world_pos: [f32; 3],
    #[format(R32_SFLOAT)]
    pub inst_yaw_radians: f32,
    #[format(R32G32_UINT)]
    pub proj_tex_ids: [u32; 2],
    #[format(R32G32B32A32_SFLOAT)]
    pub proj_rect_a: [f32; 4],
    #[format(R32G32B32A32_SFLOAT)]
    pub proj_rect_b: [f32; 4],
    #[format(R32G32_UINT)]
    pub proj_height_ids: [u32; 2],
    #[format(R32G32_UINT)]
    pub proj_shadow_ids: [u32; 2],
    #[format(R32_UINT)]
    pub decal_slice: u32,
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents)]
pub struct Mesh3dUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub shadow_view_proj: [[f32; 4]; 4],
    pub sun_dir: [f32; 3],
    pub ambient_strength: f32,
    pub sun_color: [f32; 3],
    pub lighting_mode: u32,
    pub sky_ambient: [f32; 3],
    pub glb_to_world: f32,
    pub ground_ambient: [f32; 3],
    pub height_scale: f32,
    pub world_to_shadow_uv: [f32; 4],
    pub sun_view: [f32; 3],
    pub use_caster_shadow: u32,
    pub caster_rot_sin_cos: [f32; 2],
    pub _pad2: [f32; 2],
    pub proj_sin_cos_a: [f32; 2],
    pub proj_sin_cos_b: [f32; 2],
    pub proj_pitch_sc: [f32; 2],
    pub proj_blend: f32,
    pub use_proj_sprites: u32,
    pub world_to_biome_uv: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents)]
struct Mesh3dMaterial {
    base_color: [f32; 4],
    alpha_cutoff: f32,
    is_masked: u32,
    tex_id: u32,
    biome_mask_tex_id: u32,
}

struct MeshPrimitive {
    first_index: u32,
    index_count: u32,
    vertex_offset: u32,
    double_sided: bool,
}

pub struct Mesh3dVariant {
    primitives: Vec<MeshPrimitive>,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
}

pub struct Mesh3dCell {
    pub variant_index: usize,
    pub world_pos: [f32; 3],
    pub yaw_index: usize,
    pub proj_tex_ids: [u32; 2],
    pub proj_rect_a: [f32; 4],
    pub proj_rect_b: [f32; 4],
    pub proj_height_ids: [u32; 2],
    pub proj_shadow_ids: [u32; 2],
    pub decal_slice: u32,
}

struct CachedSet1 {
    shadow_view_ptr: usize,
    caster_view_ptr: usize,
    biome_view_ptr: usize,
    proj_tex_gen: Option<u64>,
    decal_buf_ptr: usize,
    decal_idx_ptr: usize,
    ds: Arc<DescriptorSet>,
}

pub struct Mesh3dRenderer {
    shadow_cull_none: Arc<GraphicsPipeline>,
    main_cull_back: Arc<GraphicsPipeline>,
    main_cull_none: Arc<GraphicsPipeline>,
    pipeline_layout: Arc<PipelineLayout>,
    shadow_map_view: RefCell<Arc<ImageView>>,
    shadow_sampler: Arc<Sampler>,
    dummy_caster_shadow: Arc<ImageView>,
    caster_shadow_sampler: Arc<Sampler>,
    proj_sampler: Arc<Sampler>,
    proj_linear_sampler: Arc<Sampler>,
    white_view: Arc<ImageView>,
    depth_buffer: RefCell<Option<Arc<ImageView>>>,
    cached_shadow_key: RefCell<Option<([[f32; 4]; 4], [u32; 2], u64)>>,
    cached_set1: RefCell<Option<CachedSet1>>,
    glb_root: PathBuf,
    set2_mat_layout: Arc<DescriptorSetLayout>,
    tex_sampler: Arc<Sampler>,
    merged_vertices: Vec<Mesh3dVertex>,
    merged_indices: Vec<u32>,
    materials: Vec<Mesh3dMaterial>,
    base_textures: Vec<Arc<ImageView>>,
    merged_vb: Option<Subbuffer<[Mesh3dVertex]>>,
    merged_ib: Option<Subbuffer<[u32]>>,
    mat_ds: Option<Arc<DescriptorSet>>,
    variants: Vec<Option<Mesh3dVariant>>,
}

#[derive(Clone, Copy)]
struct Quat([f32; 4]);

impl Quat {
    fn from_rotation_y(angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self([0.0, s, 0.0, c])
    }

    fn from_rotation_x(angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self([s, 0.0, 0.0, c])
    }

    fn mul(self, rhs: Self) -> Self {
        let [ax, ay, az, aw] = self.0;
        let [bx, by, bz, bw] = rhs.0;
        Self([
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ])
    }

    fn rotate_vec3(self, v: [f32; 3]) -> [f32; 3] {
        let [qx, qy, qz, qw] = self.0;
        let tx = 2.0 * (qy * v[2] - qz * v[1]);
        let ty = 2.0 * (qz * v[0] - qx * v[2]);
        let tz = 2.0 * (qx * v[1] - qy * v[0]);
        [
            v[0] + qw * tx + (qy * tz - qz * ty),
            v[1] + qw * ty + (qz * tx - qx * tz),
            v[2] + qw * tz + (qx * ty - qy * tx),
        ]
    }
}

/// Build an orthographic view-projection matrix matching `baker.rs::ortho_view_proj`.
pub fn build_iso_ortho_view_proj(
    width: f32,
    height: f32,
    tile_px: f32,
    pitch: f32,
    view_angle: f32,
    camera_offset_px: [f32; 2],
) -> [[f32; 4]; 4] {
    let sqrt3 = 3.0f32.sqrt();
    let px_per_world = tile_px / sqrt3;
    let rot = Quat::from_rotation_y(view_angle).mul(Quat::from_rotation_x(-pitch));
    let cx = rot.rotate_vec3([1.0, 0.0, 0.0]);
    let cy = rot.rotate_vec3([0.0, 1.0, 0.0]);
    let cz = rot.rotate_vec3([0.0, 0.0, 1.0]);

    let sx = (2.0 * px_per_world) / width.max(1.0);
    let sy = (2.0 * px_per_world) / height.max(1.0);
    let near = -50.0f32;
    let far = 50.0f32;
    let sz = -1.0 / (far - near);
    let tz = -near / (far - near);

    let view = [
        [cx[0], cy[0], cz[0], 0.0],
        [cx[1], cy[1], cz[1], 0.0],
        [cx[2], cy[2], cz[2], 0.0],
        [
            -camera_offset_px[0] / px_per_world,
            camera_offset_px[1] / px_per_world,
            0.0,
            1.0,
        ],
    ];
    let proj = [
        [sx, 0.0, 0.0, 0.0],
        [0.0, sy, 0.0, 0.0],
        [0.0, 0.0, sz, 0.0],
        [0.0, 0.0, tz, 1.0],
    ];
    mat4_mul(proj, view)
}

/// Build a tight orthographic view-projection matrix for the directional sun shadow map
/// framed to the visible camera frustum over world tile heights `y in [0.0, 1.5]`,
/// and compute the ideal 1:1 viewport-matched shadow map resolution `[width, height]`.
pub fn build_sun_shadow_view_proj(
    sun_dir: [f32; 3],
    view_proj: [[f32; 4]; 4],
    viewport_size: [f32; 2],
) -> ([[f32; 4]; 4], [u32; 2]) {
    let len = (sun_dir[0] * sun_dir[0] + sun_dir[1] * sun_dir[1] + sun_dir[2] * sun_dir[2])
        .sqrt()
        .max(1e-6);
    let to_sun = [sun_dir[0] / len, sun_dir[1] / len, sun_dir[2] / len];
    let forward = [-to_sun[0], -to_sun[1], -to_sun[2]];

    let up_ref = if forward[1].abs() > 0.99 {
        [0.0f32, 0.0, 1.0]
    } else {
        [0.0f32, 1.0, 0.0]
    };
    let rx = up_ref[1] * forward[2] - up_ref[2] * forward[1];
    let ry = up_ref[2] * forward[0] - up_ref[0] * forward[2];
    let rz = up_ref[0] * forward[1] - up_ref[1] * forward[0];
    let rlen = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-6);
    let right = [rx / rlen, ry / rlen, rz / rlen];

    let up = [
        forward[1] * right[2] - forward[2] * right[1],
        forward[2] * right[0] - forward[0] * right[2],
        forward[0] * right[1] - forward[1] * right[0],
    ];

    // Solve 2x2: ndc.x = a*x + b*z + tx, ndc.y = c*x + d*z + ty (for y = 0.0 and y = 1.5)
    let a = view_proj[0][0];
    let b = view_proj[2][0];
    let c = view_proj[0][1];
    let d = view_proj[2][1];
    let det = a * d - b * c;

    let mut min_sx = f32::INFINITY;
    let mut max_sx = f32::NEG_INFINITY;
    let mut min_sy = f32::INFINITY;
    let mut max_sy = f32::NEG_INFINITY;
    let mut min_sz = f32::INFINITY;
    let mut max_sz = f32::NEG_INFINITY;

    if det.abs() > 1e-8 {
        let inv_det = 1.0 / det;
        for &y_world in &[0.0f32, 1.5f32] {
            let tx = view_proj[1][0] * y_world + view_proj[3][0];
            let ty = view_proj[1][1] * y_world + view_proj[3][1];
            for &(ndc_x, ndc_y) in &[(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let rx_ndc = ndc_x - tx;
                let ry_ndc = ndc_y - ty;
                let x = (d * rx_ndc - b * ry_ndc) * inv_det;
                let z = (-c * rx_ndc + a * ry_ndc) * inv_det;
                let sx_p = right[0] * x + right[1] * y_world + right[2] * z;
                let sy_p = up[0] * x + up[1] * y_world + up[2] * z;
                let sz_p = forward[0] * x + forward[1] * y_world + forward[2] * z;
                min_sx = min_sx.min(sx_p);
                max_sx = max_sx.max(sx_p);
                min_sy = min_sy.min(sy_p);
                max_sy = max_sy.max(sy_p);
                min_sz = min_sz.min(sz_p);
                max_sz = max_sz.max(sz_p);
            }
        }
    } else {
        min_sx = -15.0;
        max_sx = 15.0;
        min_sy = -15.0;
        max_sy = 15.0;
        min_sz = -15.0;
        max_sz = 15.0;
    }

    // Pad slightly for foliage/casters near frustum edges and snap to shadow texels.
    let pad_xy = 1.0f32;
    min_sx -= pad_xy;
    max_sx += pad_xy;
    min_sy -= pad_xy;
    max_sy += pad_xy;
    min_sz -= 4.0;
    max_sz += 2.0;

    let d_right_x =
        (view_proj[0][0] * right[0] + view_proj[1][0] * right[1] + view_proj[2][0] * right[2])
            * 0.5
            * viewport_size[0];
    let d_right_y =
        (view_proj[0][1] * right[0] + view_proj[1][1] * right[1] + view_proj[2][1] * right[2])
            * 0.5
            * viewport_size[1];
    let px_per_unit_x = (d_right_x * d_right_x + d_right_y * d_right_y).sqrt().max(1.0);

    let d_up_x = (view_proj[0][0] * up[0] + view_proj[1][0] * up[1] + view_proj[2][0] * up[2])
        * 0.5
        * viewport_size[0];
    let d_up_y = (view_proj[0][1] * up[0] + view_proj[1][1] * up[1] + view_proj[2][1] * up[2])
        * 0.5
        * viewport_size[1];
    let px_per_unit_y = (d_up_x * d_up_x + d_up_y * d_up_y).sqrt().max(1.0);

    let ([cx, cy], [span_x, span_y], [shadow_w, shadow_h]) = snap_shadow_bounds(
        [min_sx, min_sy],
        [max_sx, max_sy],
        [px_per_unit_x, px_per_unit_y],
    );

    let inv_x = 2.0 / span_x;
    let inv_y = 2.0 / span_y;
    let inv_z = 1.0 / (max_sz - min_sz).max(1e-3);

    let mat = [
        [right[0] * inv_x, up[0] * inv_y, forward[0] * inv_z, 0.0],
        [right[1] * inv_x, up[1] * inv_y, forward[1] * inv_z, 0.0],
        [right[2] * inv_x, up[2] * inv_y, forward[2] * inv_z, 0.0],
        [-cx * inv_x, -cy * inv_y, -min_sz * inv_z, 1.0],
    ];
    (mat, [shadow_w, shadow_h])
}

fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = a[0][r] * b[c][0]
                + a[1][r] * b[c][1]
                + a[2][r] * b[c][2]
                + a[3][r] * b[c][3];
        }
    }
    out
}

fn mat4_identity() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn upload_rgba_image(
    context: &Context,
    commands: &mut Commands,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<Arc<ImageView>> {
    upload_rgba_image_fmt(context, commands, width, height, rgba, Format::R8G8B8A8_SRGB)
}

fn upload_rgba_image_fmt(
    context: &Context,
    commands: &mut Commands,
    width: u32,
    height: u32,
    rgba: &[u8],
    format: Format,
) -> Result<Arc<ImageView>> {
    let staging = from_slice(context, BufferUsage::TRANSFER_SRC, rgba)?;
    let image = Image::new(
        &context.memory_allocator,
        &ImageCreateInfo {
            image_type: ImageType::Dim2d,
            format,
            extent: [width.max(1), height.max(1), 1],
            usage: ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED,
            ..default()
        },
        &default(),
    )?;
    commands.copy_buffer_to_image(CopyBufferToImageInfo::new(staging, image.clone()))?;
    Ok(ImageView::new_default(&image)?)
}

fn gltf_image_to_rgba8(img: &gltf::image::Data) -> Vec<u8> {
    use gltf::image::Format as F;
    let count = (img.width * img.height) as usize;
    match img.format {
        F::R8G8B8A8 => img.pixels.clone(),
        F::R8G8B8 => {
            let mut out = Vec::with_capacity(count * 4);
            for c in img.pixels.chunks_exact(3) {
                out.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
            out
        }
        F::R8G8 => {
            let mut out = Vec::with_capacity(count * 4);
            for c in img.pixels.chunks_exact(2) {
                out.extend_from_slice(&[c[0], c[1], 0, 255]);
            }
            out
        }
        F::R8 => {
            let mut out = Vec::with_capacity(count * 4);
            for &g in &img.pixels {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        F::R16G16B16A16 => {
            let mut out = Vec::with_capacity(count * 4);
            for c in img.pixels.chunks_exact(8) {
                out.push(c[1]);
                out.push(c[3]);
                out.push(c[5]);
                out.push(c[7]);
            }
            out
        }
        F::R16G16B16 => {
            let mut out = Vec::with_capacity(count * 4);
            for c in img.pixels.chunks_exact(6) {
                out.push(c[1]);
                out.push(c[3]);
                out.push(c[5]);
                out.push(255);
            }
            out
        }
        _ => vec![255u8; count * 4],
    }
}

fn create_set_layouts(device: &Arc<Device>) -> Result<[Arc<DescriptorSetLayout>; 3]> {
    let set0 = DescriptorSetLayout::new(
        device,
        &DescriptorSetLayoutCreateInfo {
            bindings: &[DescriptorSetLayoutBinding {
                binding: 0,
                stages: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                ..DescriptorSetLayoutBinding::new(DescriptorType::UniformBuffer)
            }],
            ..default()
        },
    )?;

    let set1_shadow = DescriptorSetLayout::new(
        device,
        &DescriptorSetLayoutCreateInfo {
            bindings: &[
                DescriptorSetLayoutBinding {
                    binding: 0,
                    stages: ShaderStages::FRAGMENT,
                    ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage)
                },
                DescriptorSetLayoutBinding {
                    binding: 1,
                    stages: ShaderStages::FRAGMENT,
                    ..DescriptorSetLayoutBinding::new(DescriptorType::Sampler)
                },
                DescriptorSetLayoutBinding {
                    binding: 2,
                    stages: ShaderStages::FRAGMENT,
                    ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage)
                },
                DescriptorSetLayoutBinding {
                    binding: 3,
                    stages: ShaderStages::FRAGMENT,
                    ..DescriptorSetLayoutBinding::new(DescriptorType::Sampler)
                },
                DescriptorSetLayoutBinding {
                    binding: 4,
                    descriptor_count: 2048,
                    stages: ShaderStages::FRAGMENT,
                    ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage)
                },
                DescriptorSetLayoutBinding {
                    binding: 5,
                    stages: ShaderStages::FRAGMENT,
                    ..DescriptorSetLayoutBinding::new(DescriptorType::Sampler)
                },
                DescriptorSetLayoutBinding {
                    binding: 6,
                    stages: ShaderStages::FRAGMENT,
                    ..DescriptorSetLayoutBinding::new(DescriptorType::Sampler)
                },
                DescriptorSetLayoutBinding {
                    binding: 7,
                    stages: ShaderStages::FRAGMENT,
                    ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage)
                },
                DescriptorSetLayoutBinding {
                    binding: 8,
                    stages: ShaderStages::FRAGMENT,
                    ..DescriptorSetLayoutBinding::new(DescriptorType::StorageBuffer)
                },
                DescriptorSetLayoutBinding {
                    binding: 9,
                    stages: ShaderStages::FRAGMENT,
                    ..DescriptorSetLayoutBinding::new(DescriptorType::StorageBuffer)
                },
            ],
            ..default()
        },
    )?;

    let set2_mat = DescriptorSetLayout::new(
        device,
        &DescriptorSetLayoutCreateInfo {
            bindings: &[
                DescriptorSetLayoutBinding {
                    binding: 0,
                    descriptor_count: 256,
                    stages: ShaderStages::FRAGMENT,
                    ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage)
                },
                DescriptorSetLayoutBinding {
                    binding: 1,
                    stages: ShaderStages::FRAGMENT,
                    ..DescriptorSetLayoutBinding::new(DescriptorType::Sampler)
                },
                DescriptorSetLayoutBinding {
                    binding: 2,
                    stages: ShaderStages::FRAGMENT,
                    ..DescriptorSetLayoutBinding::new(DescriptorType::StorageBuffer)
                },
            ],
            ..default()
        },
    )?;

    Ok([set0, set1_shadow, set2_mat])
}

fn build_pipeline(
    device: &Arc<Device>,
    layout: &Arc<PipelineLayout>,
    stages: &[PipelineShaderStageCreateInfo<'_>],
    vertex_input: &VertexInputState,
    cull_mode: CullMode,
    color_format: Option<Format>,
) -> Result<Arc<GraphicsPipeline>> {
    let color_formats = [color_format];
    let color_attachments = [ColorBlendAttachmentState::default()];
    let color_blend_state = color_format.map(|_| ColorBlendState {
        attachments: &color_attachments,
        ..default()
    });
    let subpass = PipelineRenderingCreateInfo {
        color_attachment_formats: if color_format.is_some() {
            &color_formats
        } else {
            &[]
        },
        depth_attachment_format: Some(Format::D32_SFLOAT),
        ..default()
    };

    Ok(GraphicsPipeline::new(
        device,
        None,
        &GraphicsPipelineCreateInfo {
            stages,
            vertex_input_state: Some(vertex_input),
            input_assembly_state: Some(&InputAssemblyState {
                topology: PrimitiveTopology::TriangleList,
                ..default()
            }),
            viewport_state: Some(&default()),
            rasterization_state: Some(&RasterizationState {
                cull_mode,
                front_face: FrontFace::CounterClockwise,
                ..default()
            }),
            multisample_state: Some(&MultisampleState::default()),
            depth_stencil_state: Some(&DepthStencilState {
                depth: Some(DepthState {
                    write_enable: true,
                    compare_op: CompareOp::Less,
                }),
                ..default()
            }),
            color_blend_state: color_blend_state.as_ref(),
            dynamic_state: &[DynamicState::Viewport],
            subpass: Some((&subpass).into()),
            ..GraphicsPipelineCreateInfo::new(layout)
        },
    )?)
}

fn load_glb_variant(
    context: &Context,
    commands: &mut Commands,
    glb_path: &Path,
    white_view: &Arc<ImageView>,
    merged_vertices: &mut Vec<Mesh3dVertex>,
    merged_indices: &mut Vec<u32>,
    materials: &mut Vec<Mesh3dMaterial>,
    base_textures: &mut Vec<Arc<ImageView>>,
) -> Result<Mesh3dVariant> {
    let (doc, buffers, images) = gltf::import(glb_path)?;

    let linear_img_indices: std::collections::HashSet<usize> = doc
        .materials()
        .filter_map(|m| m.occlusion_texture().map(|t| t.texture().source().index()))
        .collect();
    let mut tex_views: Vec<Arc<ImageView>> = Vec::with_capacity(images.len());
    for (idx, img) in images.iter().enumerate() {
        let rgba = gltf_image_to_rgba8(img);
        let fmt = if linear_img_indices.contains(&idx) {
            Format::R8G8B8A8_UNORM
        } else {
            Format::R8G8B8A8_SRGB
        };
        tex_views.push(upload_rgba_image_fmt(context, commands, img.width, img.height, &rgba, fmt)?);
    }

    let mut primitives = Vec::new();
    let mut bounds_min = [f32::INFINITY; 3];
    let mut bounds_max = [f32::NEG_INFINITY; 3];

    #[allow(clippy::too_many_arguments)]
    fn visit_node(
        node: gltf::Node<'_>,
        parent: [[f32; 4]; 4],
        buffers: &[gltf::buffer::Data],
        tex_views: &[Arc<ImageView>],
        white_view: &Arc<ImageView>,
        primitives: &mut Vec<MeshPrimitive>,
        bounds_min: &mut [f32; 3],
        bounds_max: &mut [f32; 3],
        merged_vertices: &mut Vec<Mesh3dVertex>,
        merged_indices: &mut Vec<u32>,
        materials: &mut Vec<Mesh3dMaterial>,
        base_textures: &mut Vec<Arc<ImageView>>,
    ) -> Result<()> {
        let world = mat4_mul(parent, node.transform().matrix());

        if let Some(mesh) = node.mesh() {
            for prim in mesh.primitives() {
                let reader = prim.reader(|b| Some(&buffers[b.index()]));
                let Some(pos_iter) = reader.read_positions() else {
                    continue;
                };
                let positions: Vec<[f32; 3]> = pos_iter.collect();
                for &p in &positions {
                    let wp = mat4_mul_point(world, p);
                    for k in 0..3 {
                        bounds_min[k] = bounds_min[k].min(wp[k]);
                        bounds_max[k] = bounds_max[k].max(wp[k]);
                    }
                }
                let normals: Vec<[f32; 3]> = reader
                    .read_normals()
                    .map(|it| it.collect())
                    .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
                let uvs: Vec<[f32; 2]> = reader
                    .read_tex_coords(0)
                    .map(|tc| tc.into_f32().collect())
                    .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
                let colors: Vec<[f32; 4]> = reader
                    .read_colors(0)
                    .map(|c| c.into_rgba_f32().collect())
                    .unwrap_or_else(|| vec![[1.0, 1.0, 1.0, 1.0]; positions.len()]);
                let biome_weights: Vec<f32> = reader
                    .read_tex_coords(1)
                    .map(|tc| tc.into_f32().map(|uv| uv[0]).collect())
                    .unwrap_or_else(|| vec![0.0; positions.len()]);
                let indices: Vec<u32> = reader
                    .read_indices()
                    .map(|ind| ind.into_u32().collect())
                    .unwrap_or_else(|| (0..positions.len() as u32).collect());

                let mat = prim.material();
                let pbr = mat.pbr_metallic_roughness();
                let tex_view = pbr
                    .base_color_texture()
                    .and_then(|t| tex_views.get(t.texture().source().index()))
                    .unwrap_or(white_view);
                let mut register_tex = |view: &Arc<ImageView>| -> Result<u32> {
                    if let Some(idx) = base_textures.iter().position(|v| Arc::ptr_eq(v, view)) {
                        Ok(idx as u32)
                    } else {
                        let idx = base_textures.len();
                        if idx >= 256 {
                            return Err("Exceeded 256 base color textures in Mesh3dRenderer".into());
                        }
                        base_textures.push(view.clone());
                        Ok(idx as u32)
                    }
                };
                let tex_id = register_tex(tex_view)?;
                let biome_mask_tex_id = match mat
                    .occlusion_texture()
                    .and_then(|t| tex_views.get(t.texture().source().index()))
                {
                    Some(view) => register_tex(view)?,
                    None => u32::MAX,
                };
                let is_masked = mat.alpha_mode() == GltfAlphaMode::Mask;
                let alpha_cutoff = mat.alpha_cutoff().unwrap_or(0.5);
                let mat_id = materials.len() as u32;
                materials.push(Mesh3dMaterial {
                    base_color: pbr.base_color_factor(),
                    alpha_cutoff,
                    is_masked: u32::from(is_masked),
                    tex_id,
                    biome_mask_tex_id,
                });

                let vertex_offset = u32::try_from(merged_vertices.len())?;
                let first_index = u32::try_from(merged_indices.len())?;
                merged_vertices.extend(
                    positions
                        .into_iter()
                        .zip(normals)
                        .zip(uvs)
                        .zip(colors)
                        .zip(biome_weights)
                        .map(|((((position, normal), uv), color), biome_weight)| Mesh3dVertex {
                            position: mat4_mul_point(world, position),
                            normal: mat4_mul_dir(world, normal),
                            uv,
                            color,
                            mat_id,
                            biome_weight,
                        }),
                );
                let index_count = indices.len() as u32;
                merged_indices.extend(indices);

                primitives.push(MeshPrimitive {
                    first_index,
                    index_count,
                    vertex_offset,
                    double_sided: mat.double_sided(),
                });
            }
        }

        for child in node.children() {
            visit_node(
                child,
                world,
                buffers,
                tex_views,
                white_view,
                primitives,
                bounds_min,
                bounds_max,
                merged_vertices,
                merged_indices,
                materials,
                base_textures,
            )?;
        }
        Ok(())
    }

    for scene in doc.scenes() {
        for node in scene.nodes() {
            visit_node(
                node,
                mat4_identity(),
                &buffers,
                &tex_views,
                white_view,
                &mut primitives,
                &mut bounds_min,
                &mut bounds_max,
                merged_vertices,
                merged_indices,
                materials,
                base_textures,
            )?;
        }
    }

    Ok(Mesh3dVariant {
        primitives,
        bounds_min,
        bounds_max,
    })
}

impl Mesh3dRenderer {
    pub fn new(context: &Context, commands: &mut Commands, asset_root: &Path) -> Result<Self> {
        Self::new_from_subdir(context, commands, asset_root, "3d")
    }

    pub fn new_source(context: &Context, commands: &mut Commands, asset_root: &Path) -> Result<Self> {
        Self::new_from_subdir(context, commands, asset_root, "source")
    }

    pub fn new_impostors(
        context: &Context,
        commands: &mut Commands,
        asset_root: &Path,
    ) -> Result<Self> {
        Self::new_from_subdir(context, commands, asset_root, "impostors")
    }

    pub fn new_from_subdir(
        context: &Context,
        commands: &mut Commands,
        asset_root: &Path,
        subdir: &str,
    ) -> Result<Self> {
        let device = &context.device;
        let module = mesh3d::Shader::load(device)?;

        let vs_main = module.entry_point("vs_main").unwrap();
        let fs_main = module.entry_point("fs_main").unwrap();
        let vs_shadow = module.entry_point("vs_shadow").unwrap();
        let fs_shadow = module.entry_point("fs_shadow_depth").unwrap();

        let [set0_layout, set1_shadow_layout, set2_mat_layout] = create_set_layouts(device)?;
        let pipeline_layout = PipelineLayout::new(
            device,
            &PipelineLayoutCreateInfo {
                set_layouts: &[&set0_layout, &set1_shadow_layout, &set2_mat_layout],
                ..default()
            },
        )?;

        let shadow_vi = [
            Mesh3dVertex::per_vertex(),
            Mesh3dInstance::per_instance(),
        ]
        .definition(&vs_shadow)?;
        let main_vi = [
            Mesh3dVertex::per_vertex(),
            Mesh3dInstance::per_instance(),
        ]
        .definition(&vs_main)?;

        let shadow_stages = [
            PipelineShaderStageCreateInfo::new(&vs_shadow),
            PipelineShaderStageCreateInfo::new(&fs_shadow),
        ];
        let main_stages = [
            PipelineShaderStageCreateInfo::new(&vs_main),
            PipelineShaderStageCreateInfo::new(&fs_main),
        ];

        let shadow_cull_none = build_pipeline(
            device,
            &pipeline_layout,
            &shadow_stages,
            &shadow_vi,
            CullMode::None,
            None,
        )?;
        let main_cull_back = build_pipeline(
            device,
            &pipeline_layout,
            &main_stages,
            &main_vi,
            CullMode::Back,
            Some(context.format),
        )?;
        let main_cull_none = build_pipeline(
            device,
            &pipeline_layout,
            &main_stages,
            &main_vi,
            CullMode::None,
            Some(context.format),
        )?;

        let shadow_img = Image::new(
            &context.memory_allocator,
            &ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: Format::D32_SFLOAT,
                extent: [MIN_SHADOW_MAP_SIZE, MIN_SHADOW_MAP_SIZE, 1],
                usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                ..default()
            },
            &default(),
        )?;
        let shadow_map_view = RefCell::new(ImageView::new_default(&shadow_img)?);

        let shadow_sampler = Sampler::new(
            device,
            &SamplerCreateInfo {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                compare: Some(CompareOp::LessOrEqual),
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..default()
            },
        )?;

        let tex_sampler = Sampler::new(
            device,
            &SamplerCreateInfo {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                mipmap_mode: SamplerMipmapMode::Linear,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..default()
            },
        )?;

        let white_view = upload_rgba_image(context, commands, 1, 1, &[255, 255, 255, 255])?;
        let dummy_caster_shadow = upload_rgba_image(context, commands, 1, 1, &[0, 0, 0, 0])?;
        let caster_shadow_sampler = Sampler::new(
            device,
            &SamplerCreateInfo {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..default()
            },
        )?;
        let proj_sampler = Sampler::new(
            device,
            &SamplerCreateInfo {
                mag_filter: Filter::Nearest,
                min_filter: Filter::Nearest,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..default()
            },
        )?;
        let proj_linear_sampler = Sampler::new(
            device,
            &SamplerCreateInfo {
                mag_filter: Filter::Linear,
                min_filter: Filter::Linear,
                mipmap_mode: SamplerMipmapMode::Linear,
                address_mode: [SamplerAddressMode::ClampToEdge; 3],
                ..default()
            },
        )?;

        let glb_root = asset_root.join(subdir);
        let variants = (0..TILE_VARIANT_DIRS.len()).map(|_| None).collect();

        Ok(Self {
            shadow_cull_none,
            main_cull_back,
            main_cull_none,
            pipeline_layout,
            shadow_map_view,
            shadow_sampler,
            dummy_caster_shadow,
            caster_shadow_sampler,
            proj_sampler,
            proj_linear_sampler,
            white_view: white_view.clone(),
            depth_buffer: RefCell::new(None),
            cached_shadow_key: RefCell::new(None),
            cached_set1: RefCell::new(None),
            glb_root,
            set2_mat_layout,
            tex_sampler,
            merged_vertices: Vec::new(),
            merged_indices: Vec::new(),
            materials: Vec::new(),
            base_textures: vec![white_view],
            merged_vb: None,
            merged_ib: None,
            mat_ds: None,
            variants,
        })
    }

    fn rebuild_gpu_mesh_state(&mut self, context: &Context) -> Result {
        if self.merged_vertices.is_empty() || self.merged_indices.is_empty() {
            self.merged_vb = None;
            self.merged_ib = None;
            self.mat_ds = None;
            return Ok(());
        }
        self.merged_vb = Some(Buffer::from_iter(
            &context.memory_allocator,
            &BufferCreateInfo {
                usage: BufferUsage::VERTEX_BUFFER,
                ..default()
            },
            &AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..default()
            },
            self.merged_vertices.iter().copied(),
        )?);
        self.merged_ib = Some(Buffer::from_iter(
            &context.memory_allocator,
            &BufferCreateInfo {
                usage: BufferUsage::INDEX_BUFFER,
                ..default()
            },
            &AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..default()
            },
            self.merged_indices.iter().copied(),
        )?);
        if self.materials.is_empty() {
            self.materials.push(Mesh3dMaterial {
                base_color: [1.0; 4],
                alpha_cutoff: 0.5,
                is_masked: 0,
                tex_id: 0,
                biome_mask_tex_id: u32::MAX,
            });
        }
        let mat_buf = from_iter(
            context,
            BufferUsage::STORAGE_BUFFER,
            self.materials.iter().copied(),
        )?;
        let base_tex_infos: Vec<DescriptorImageInfo<'_>> = (0..256usize)
            .map(|i| DescriptorImageInfo {
                image_view: Some(self.base_textures.get(i).unwrap_or(&self.white_view)),
                ..default()
            })
            .collect();
        self.mat_ds = Some(DescriptorSet::new(
            &context.descriptor_set_allocator,
            &self.set2_mat_layout,
            &[
                WriteDescriptorSet::image_array(0, 0, &base_tex_infos),
                WriteDescriptorSet::image(
                    1,
                    &DescriptorImageInfo {
                        sampler: Some(&self.tex_sampler),
                        ..default()
                    },
                ),
                WriteDescriptorSet::buffer(
                    2,
                    &DescriptorBufferInfo {
                        buffer: Some(mat_buf.buffer()),
                        offset: mat_buf.offset(),
                        range: None,
                    },
                ),
            ],
            &[],
        )?);
        Ok(())
    }

    fn ensure_visible_variants(
        &mut self,
        context: &Context,
        commands: &mut Commands,
        cells: &[Mesh3dCell],
        glb_to_world: f32,
        view_proj: [[f32; 4]; 4],
        shadow_view_proj: Option<[[f32; 4]; 4]>,
    ) -> Result {
        let loaded: Vec<bool> = self.variants.iter().map(Option::is_some).collect();
        let needed = collect_unloaded_visible_variants(
            &loaded,
            cells,
            glb_to_world,
            view_proj,
            shadow_view_proj,
        );
        if needed.is_empty() {
            return Ok(());
        }
        for variant_idx in needed {
            let name = TILE_VARIANT_DIRS[variant_idx];
            let glb_path = self.glb_root.join(format!("{name}.glb"));
            let variant = load_glb_variant(
                context,
                commands,
                &glb_path,
                &self.white_view,
                &mut self.merged_vertices,
                &mut self.merged_indices,
                &mut self.materials,
                &mut self.base_textures,
            )?;
            self.variants[variant_idx] = Some(variant);
        }
        self.rebuild_gpu_mesh_state(context)
    }

    pub fn depth_view(&self) -> Option<Arc<ImageView>> {
        self.depth_buffer.borrow().clone()
    }

    fn build_culled_instances(
        &self,
        context: &Context,
        cells: &[Mesh3dCell],
        glb_to_world: f32,
        view_proj: [[f32; 4]; 4],
    ) -> Result<(Option<Subbuffer<[Mesh3dInstance]>>, Vec<(usize, u32, u32)>)> {
        let mut buckets: Vec<Vec<(f32, Mesh3dInstance)>> = vec![Vec::new(); self.variants.len()];
        let mut total = 0usize;
        for cell in cells {
            let Some(Some(variant)) = self.variants.get(cell.variant_index) else {
                continue;
            };
            let yaw_radians = -(cell.yaw_index as f32) * FRAC_PI_3;
            if !aabb_intersects_clip_xy(
                variant.bounds_min,
                variant.bounds_max,
                cell.world_pos,
                yaw_radians,
                glb_to_world,
                view_proj,
            ) {
                continue;
            }
            let p = cell.world_pos;
            let depth_z = view_proj[0][2] * p[0] + view_proj[1][2] * p[1] + view_proj[2][2] * p[2];
            buckets[cell.variant_index].push((
                depth_z,
                Mesh3dInstance {
                    inst_world_pos: cell.world_pos,
                    inst_yaw_radians: yaw_radians,
                    proj_tex_ids: cell.proj_tex_ids,
                    proj_rect_a: cell.proj_rect_a,
                    proj_rect_b: cell.proj_rect_b,
                    proj_height_ids: cell.proj_height_ids,
                    proj_shadow_ids: cell.proj_shadow_ids,
                    decal_slice: cell.decal_slice,
                },
            ));
            total += 1;
        }

        let mut non_empty: Vec<(f32, usize, Vec<(f32, Mesh3dInstance)>)> = buckets
            .into_iter()
            .enumerate()
            .filter_map(|(variant_idx, mut bucket)| {
                if bucket.is_empty() {
                    return None;
                }
                bucket.sort_by(|a, b| a.0.total_cmp(&b.0));
                Some((bucket[0].0, variant_idx, bucket))
            })
            .collect();
        non_empty.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut flat_instances = Vec::with_capacity(total);
        let mut ranges: Vec<(usize, u32, u32)> = Vec::with_capacity(non_empty.len());
        for (_, variant_idx, bucket) in non_empty {
            let first = flat_instances.len() as u32;
            let count = bucket.len() as u32;
            flat_instances.extend(bucket.into_iter().map(|(_, inst)| inst));
            ranges.push((variant_idx, first, count));
        }

        let instance_vb = if !flat_instances.is_empty() {
            Some(from_iter(context, BufferUsage::VERTEX_BUFFER, flat_instances)?)
        } else {
            None
        };
        Ok((instance_vb, ranges))
    }

    pub fn render(
        &mut self,
        context: &Context,
        commands: &mut Commands,
        target: Arc<ImageView>,
        uniforms: &Mesh3dUniforms,
        shadow_size: [u32; 2],
        cells: &[Mesh3dCell],
        scene_key: u64,
        caster_shadow_buf: Option<&Arc<ImageView>>,
        proj_textures: Option<(&[Arc<ImageView>], u64)>,
        biome_map_view: Option<&Arc<ImageView>>,
        decal_buf: &Subbuffer<[GroundDecal]>,
        decal_index_buf: &Subbuffer<[u32]>,
    ) -> Result {
        let shadow_extent = [
            shadow_size[0].clamp(MIN_SHADOW_MAP_SIZE, MAX_SHADOW_MAP_SIZE),
            shadow_size[1].clamp(MIN_SHADOW_MAP_SIZE, MAX_SHADOW_MAP_SIZE),
        ];
        let shadow_view = {
            let mut slot = self.shadow_map_view.borrow_mut();
            if slot.image().extent() != [shadow_extent[0], shadow_extent[1], 1] {
                let shadow_img = Image::new(
                    &context.memory_allocator,
                    &ImageCreateInfo {
                        image_type: ImageType::Dim2d,
                        format: Format::D32_SFLOAT,
                        extent: [shadow_extent[0], shadow_extent[1], 1],
                        usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                        ..default()
                    },
                    &default(),
                )?;
                *slot = ImageView::new_default(&shadow_img)?;
                *self.cached_shadow_key.borrow_mut() = None;
            }
            slot.clone()
        };

        let shadow_key = (uniforms.shadow_view_proj, shadow_extent, scene_key);
        let shadow_stale = *self.cached_shadow_key.borrow() != Some(shadow_key);
        let run_shadow_pass =
            uniforms.lighting_mode >= 2 && uniforms.use_caster_shadow == 0 && shadow_stale;

        self.ensure_visible_variants(
            context,
            commands,
            cells,
            uniforms.glb_to_world,
            uniforms.view_proj,
            run_shadow_pass.then_some(uniforms.shadow_view_proj),
        )?;

        let (main_instance_vb, main_ranges) =
            self.build_culled_instances(context, cells, uniforms.glb_to_world, uniforms.view_proj)?;

        let u_buf = from_iter(context, BufferUsage::UNIFORM_BUFFER, [*uniforms])?;
        let u_info = DescriptorBufferInfo {
            buffer: Some(u_buf.buffer()),
            offset: u_buf.offset(),
            range: None,
        };
        let set0 = DescriptorSet::new(
            &context.descriptor_set_allocator,
            &self.pipeline_layout.set_layouts()[0],
            &[WriteDescriptorSet::buffer(0, &u_info)],
            &[],
        )?;

        // Pass 1: Directional Shadow Map Pass (only when shadowed lighting is active, caster shadows are off, and cache is stale)
        if run_shadow_pass {
            *self.cached_shadow_key.borrow_mut() = Some(shadow_key);
            commands
                .begin_rendering(RenderingInfo {
                    render_area_extent: shadow_extent,
                    depth_attachment: Some(RenderingAttachmentInfo {
                        load_op: AttachmentLoadOp::Clear,
                        store_op: AttachmentStoreOp::Store,
                        clear_value: Some(1.0f32.into()),
                        ..RenderingAttachmentInfo::new(shadow_view.clone())
                    }),
                    ..default()
                })?
                .set_viewport(
                    0,
                    [Viewport {
                        offset: [0.0, shadow_extent[1] as f32],
                        extent: [shadow_extent[0] as f32, -(shadow_extent[1] as f32)],
                        ..default()
                    }]
                    .into_iter()
                    .collect(),
                )?;

            let (shadow_instance_vb, shadow_ranges) = self.build_culled_instances(
                context,
                cells,
                uniforms.glb_to_world,
                uniforms.shadow_view_proj,
            )?;
            if let (Some(inst_vb), Some(merged_vb), Some(merged_ib), Some(mat_ds)) = (
                &shadow_instance_vb,
                &self.merged_vb,
                &self.merged_ib,
                &self.mat_ds,
            ) {
                let mut indirect_cmds = Vec::new();
                for &(variant_idx, first_inst, inst_count) in &shadow_ranges {
                    let Some(variant) = &self.variants[variant_idx] else {
                        continue;
                    };
                    for prim in &variant.primitives {
                        indirect_cmds.push(DrawIndexedIndirectCommand {
                            index_count: prim.index_count,
                            instance_count: inst_count,
                            first_index: prim.first_index,
                            vertex_offset: prim.vertex_offset,
                            first_instance: first_inst,
                        });
                    }
                }
                if !indirect_cmds.is_empty() {
                    let indirect_buf =
                        from_iter(context, BufferUsage::INDIRECT_BUFFER, indirect_cmds)?;
                    commands
                        .bind_pipeline_graphics(self.shadow_cull_none.clone())?
                        .bind_descriptor_sets(
                            PipelineBindPoint::Graphics,
                            self.pipeline_layout.clone(),
                            0,
                            set0.clone(),
                        )?
                        .bind_descriptor_sets(
                            PipelineBindPoint::Graphics,
                            self.pipeline_layout.clone(),
                            2,
                            mat_ds.clone(),
                        )?
                        .bind_vertex_buffers(0, (merged_vb.clone(), inst_vb.clone()))?
                        .bind_index_buffer(IndexBuffer::U32(merged_ib.clone()))?;
                    unsafe {
                        commands.draw_indexed_indirect(indirect_buf)?;
                    }
                }
            }
            commands.end_rendering()?;
        }

        // Pass 2: Main 3D Pass
        let extent = target.image().extent();
        let [w, h, _] = extent.map(|v| v as f32);
        let depth_view = {
            let mut slot = self.depth_buffer.borrow_mut();
            if slot.as_ref().is_none_or(|v| v.image().extent() != extent) {
                let depth_img = Image::new(
                    &context.memory_allocator,
                    &ImageCreateInfo {
                        image_type: ImageType::Dim2d,
                        format: Format::D32_SFLOAT,
                        extent,
                        usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                        ..default()
                    },
                    &default(),
                )?;
                *slot = Some(ImageView::new_default(&depth_img)?);
            }
            slot.as_ref().unwrap().clone()
        };

        let caster_buf_view = caster_shadow_buf.unwrap_or(&self.dummy_caster_shadow);
        let biome_buf_view = biome_map_view.unwrap_or(&self.white_view);
        let shadow_view_ptr = Arc::as_ptr(&shadow_view) as usize;
        let caster_view_ptr = Arc::as_ptr(caster_buf_view) as usize;
        let biome_view_ptr = Arc::as_ptr(biome_buf_view) as usize;
        let proj_tex_gen = proj_textures.map(|(_, g)| g);
        let decal_buf_ptr = Arc::as_ptr(decal_buf.buffer()) as usize;
        let decal_idx_ptr = Arc::as_ptr(decal_index_buf.buffer()) as usize;

        let shadow_set1 = {
            let mut slot = self.cached_set1.borrow_mut();
            let cache_hit = slot.as_ref().is_some_and(|c| {
                c.shadow_view_ptr == shadow_view_ptr
                    && c.caster_view_ptr == caster_view_ptr
                    && c.biome_view_ptr == biome_view_ptr
                    && c.proj_tex_gen == proj_tex_gen
                    && c.decal_buf_ptr == decal_buf_ptr
                    && c.decal_idx_ptr == decal_idx_ptr
            });
            if cache_hit {
                slot.as_ref().unwrap().ds.clone()
            } else {
                let proj_infos: Vec<DescriptorImageInfo<'_>> = match proj_textures {
                    Some((textures, _)) => {
                        let fallback = &textures[0];
                        (0..2048usize)
                            .map(|i| DescriptorImageInfo {
                                image_view: Some(textures.get(i).unwrap_or(fallback)),
                                ..default()
                            })
                            .collect()
                    }
                    None => vec![
                        DescriptorImageInfo {
                            image_view: Some(&self.white_view),
                            ..default()
                        };
                        2048
                    ],
                };
                let ds = DescriptorSet::new(
                    &context.descriptor_set_allocator,
                    &self.pipeline_layout.set_layouts()[1],
                    &[
                        WriteDescriptorSet::image(
                            0,
                            &DescriptorImageInfo {
                                image_view: Some(&shadow_view),
                                ..default()
                            },
                        ),
                        WriteDescriptorSet::image(
                            1,
                            &DescriptorImageInfo {
                                sampler: Some(&self.shadow_sampler),
                                ..default()
                            },
                        ),
                        WriteDescriptorSet::image(
                            2,
                            &DescriptorImageInfo {
                                image_view: Some(caster_buf_view),
                                ..default()
                            },
                        ),
                        WriteDescriptorSet::image(
                            3,
                            &DescriptorImageInfo {
                                sampler: Some(&self.caster_shadow_sampler),
                                ..default()
                            },
                        ),
                        WriteDescriptorSet::image_array(4, 0, &proj_infos),
                        WriteDescriptorSet::image(
                            5,
                            &DescriptorImageInfo {
                                sampler: Some(&self.proj_sampler),
                                ..default()
                            },
                        ),
                        WriteDescriptorSet::image(
                            6,
                            &DescriptorImageInfo {
                                sampler: Some(&self.proj_linear_sampler),
                                ..default()
                            },
                        ),
                        WriteDescriptorSet::image(
                            7,
                            &DescriptorImageInfo {
                                image_view: Some(biome_buf_view),
                                ..default()
                            },
                        ),
                        WriteDescriptorSet::buffer(
                            8,
                            &DescriptorBufferInfo {
                                buffer: Some(decal_buf.buffer()),
                                offset: decal_buf.offset(),
                                range: None,
                            },
                        ),
                        WriteDescriptorSet::buffer(
                            9,
                            &DescriptorBufferInfo {
                                buffer: Some(decal_index_buf.buffer()),
                                offset: decal_index_buf.offset(),
                                range: None,
                            },
                        ),
                    ],
                    &[],
                )?;
                *slot = Some(CachedSet1 {
                    shadow_view_ptr,
                    caster_view_ptr,
                    biome_view_ptr,
                    proj_tex_gen,
                    decal_buf_ptr,
                    decal_idx_ptr,
                    ds: ds.clone(),
                });
                ds
            }
        };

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
                    store_op: AttachmentStoreOp::Store,
                    clear_value: Some(1.0f32.into()),
                    ..RenderingAttachmentInfo::new(depth_view)
                }),
                ..default()
            })?
            .set_viewport(
                0,
                [Viewport {
                    offset: [0.0, h],
                    extent: [w, -h],
                    ..default()
                }]
                .into_iter()
                .collect(),
            )?;

        if let (Some(inst_vb), Some(merged_vb), Some(merged_ib), Some(mat_ds)) = (
            &main_instance_vb,
            &self.merged_vb,
            &self.merged_ib,
            &self.mat_ds,
        ) {
            let mut cmds_back = Vec::new();
            let mut cmds_none = Vec::new();
            for &(variant_idx, first_inst, inst_count) in &main_ranges {
                let Some(variant) = &self.variants[variant_idx] else {
                    continue;
                };
                for prim in &variant.primitives {
                    let cmd = DrawIndexedIndirectCommand {
                        index_count: prim.index_count,
                        instance_count: inst_count,
                        first_index: prim.first_index,
                        vertex_offset: prim.vertex_offset,
                        first_instance: first_inst,
                    };
                    if prim.double_sided {
                        cmds_none.push(cmd);
                    } else {
                        cmds_back.push(cmd);
                    }
                }
            }
            commands
                .bind_descriptor_sets(
                    PipelineBindPoint::Graphics,
                    self.pipeline_layout.clone(),
                    0,
                    (set0.clone(), shadow_set1.clone(), mat_ds.clone()),
                )?
                .bind_vertex_buffers(0, (merged_vb.clone(), inst_vb.clone()))?
                .bind_index_buffer(IndexBuffer::U32(merged_ib.clone()))?;
            if !cmds_back.is_empty() {
                let indirect_buf = from_iter(context, BufferUsage::INDIRECT_BUFFER, cmds_back)?;
                commands.bind_pipeline_graphics(self.main_cull_back.clone())?;
                unsafe {
                    commands.draw_indexed_indirect(indirect_buf)?;
                }
            }
            if !cmds_none.is_empty() {
                let indirect_buf = from_iter(context, BufferUsage::INDIRECT_BUFFER, cmds_none)?;
                commands.bind_pipeline_graphics(self.main_cull_none.clone())?;
                unsafe {
                    commands.draw_indexed_indirect(indirect_buf)?;
                }
            }
        }

        commands.end_rendering()?;
        Ok(())
    }
}

fn mat4_mul_point(m: [[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

fn mat4_mul_dir(m: [[f32; 4]; 4], d: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * d[0] + m[1][0] * d[1] + m[2][0] * d[2],
        m[0][1] * d[0] + m[1][1] * d[1] + m[2][1] * d[2],
        m[0][2] * d[0] + m[1][2] * d[1] + m[2][2] * d[2],
    ]
}

fn aabb_intersects_clip_xy(
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    world_pos: [f32; 3],
    yaw_radians: f32,
    glb_to_world: f32,
    view_proj: [[f32; 4]; 4],
) -> bool {
    if bounds_min[0] > bounds_max[0] {
        return false;
    }
    let (sin_y, cos_y) = yaw_radians.sin_cos();
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for ix in 0..2 {
        let lx = if ix == 0 { bounds_min[0] } else { bounds_max[0] };
        for iy in 0..2 {
            let ly = if iy == 0 { bounds_min[1] } else { bounds_max[1] };
            for iz in 0..2 {
                let lz = if iz == 0 { bounds_min[2] } else { bounds_max[2] };
                let wx = (lx * cos_y + lz * sin_y) * glb_to_world + world_pos[0];
                let wy = ly * glb_to_world + world_pos[1];
                let wz = (-lx * sin_y + lz * cos_y) * glb_to_world + world_pos[2];
                let cx = view_proj[0][0] * wx
                    + view_proj[1][0] * wy
                    + view_proj[2][0] * wz
                    + view_proj[3][0];
                let cy = view_proj[0][1] * wx
                    + view_proj[1][1] * wy
                    + view_proj[2][1] * wz
                    + view_proj[3][1];
                let cw = view_proj[0][3] * wx
                    + view_proj[1][3] * wy
                    + view_proj[2][3] * wz
                    + view_proj[3][3];
                if cw <= 0.0 {
                    return true;
                }
                let nx = cx / cw;
                let ny = cy / cw;
                min_x = min_x.min(nx);
                max_x = max_x.max(nx);
                min_y = min_y.min(ny);
                max_y = max_y.max(ny);
            }
        }
    }
    max_x >= -1.0 && min_x <= 1.0 && max_y >= -1.0 && min_y <= 1.0
}

fn collect_unloaded_visible_variants(
    loaded: &[bool],
    cells: &[Mesh3dCell],
    glb_to_world: f32,
    view_proj: [[f32; 4]; 4],
    shadow_view_proj: Option<[[f32; 4]; 4]>,
) -> Vec<usize> {
    let mut needed = vec![false; loaded.len()];
    for cell in cells {
        let idx = cell.variant_index;
        if idx >= loaded.len() || loaded[idx] || needed[idx] {
            continue;
        }
        let yaw_radians = -(cell.yaw_index as f32) * FRAC_PI_3;
        let visible_main = aabb_intersects_clip_xy(
            UNLOADED_VARIANT_BOUNDS_MIN,
            UNLOADED_VARIANT_BOUNDS_MAX,
            cell.world_pos,
            yaw_radians,
            glb_to_world,
            view_proj,
        );
        let visible_shadow = shadow_view_proj.is_some_and(|svp| {
            aabb_intersects_clip_xy(
                UNLOADED_VARIANT_BOUNDS_MIN,
                UNLOADED_VARIANT_BOUNDS_MAX,
                cell.world_pos,
                yaw_radians,
                glb_to_world,
                svp,
            )
        });
        if visible_main || visible_shadow {
            needed[idx] = true;
        }
    }
    needed
        .into_iter()
        .enumerate()
        .filter_map(|(idx, flag)| flag.then_some(idx))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aabb_culls_offscreen_tiles_and_keeps_overlapping() {
        let vp = mat4_identity();
        let bmin = [-1.0, 0.0, -1.0];
        let bmax = [1.0, 2.0, 1.0];
        assert!(aabb_intersects_clip_xy(bmin, bmax, [0.0, 0.0, 0.0], 0.0, 0.5, vp));
        assert!(aabb_intersects_clip_xy(bmin, bmax, [1.4, 0.0, 0.0], 0.0, 0.5, vp));
        assert!(!aabb_intersects_clip_xy(bmin, bmax, [2.0, 0.0, 0.0], 0.0, 0.5, vp));
        assert!(!aabb_intersects_clip_xy(bmin, bmax, [0.0, -3.0, 0.0], 0.0, 0.5, vp));
    }

    #[test]
    fn unloaded_visible_variants_filters_offscreen_and_loaded() {
        let make_cell = |variant_index: usize, world_pos: [f32; 3]| Mesh3dCell {
            variant_index,
            world_pos,
            yaw_index: 0,
            proj_tex_ids: [0, 0],
            proj_rect_a: [0.0; 4],
            proj_rect_b: [0.0; 4],
            proj_height_ids: [0, 0],
            proj_shadow_ids: [0, 0],
            decal_slice: 0,
        };
        let loaded = [false, true, false, false];
        let cells = [
            make_cell(0, [0.0, 0.0, 0.0]),   // visible in main
            make_cell(1, [0.0, 0.0, 0.0]),   // already loaded
            make_cell(2, [10.0, 0.0, 0.0]),  // offscreen in main, visible in shadow
            make_cell(3, [-20.0, 0.0, 0.0]), // offscreen in both
        ];
        let main_vp = mat4_identity();
        let mut shadow_vp = mat4_identity();
        shadow_vp[3][0] = -10.0; // shifts x=10.0 to 0.0

        assert_eq!(
            collect_unloaded_visible_variants(&loaded, &cells, GLB_TO_WORLD_SCALE, main_vp, None),
            vec![0]
        );
        assert_eq!(
            collect_unloaded_visible_variants(
                &loaded,
                &cells,
                GLB_TO_WORLD_SCALE,
                main_vp,
                Some(shadow_vp),
            ),
            vec![0, 2]
        );
    }
}
