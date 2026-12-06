//! Fast headless Vulkano + ctt baker for modular 3D hex tiles.

use std::{
    collections::{HashMap, HashSet},
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
};

use clap::{CommandFactory, Parser, ValueEnum, error::ErrorKind};
use gltf::material::AlphaMode as GltfAlphaMode;
use serde_json::json;
use vulkano::{
    VulkanLibrary,
    buffer::{Buffer, BufferContents, BufferCreateInfo, BufferUsage, IndexBuffer, Subbuffer},
    command_buffer::{
        AutoCommandBufferBuilder, CommandBufferUsage, CopyBufferToImageInfo, CopyImageToBufferInfo,
        PrimaryCommandBufferAbstract, RenderingAttachmentInfo, RenderingInfo,
        allocator::StandardCommandBufferAllocator,
    },
    descriptor_set::{
        DescriptorBufferInfo, DescriptorImageInfo, DescriptorSet, WriteDescriptorSet,
        allocator::StandardDescriptorSetAllocator,
        layout::{
            DescriptorSetLayout, DescriptorSetLayoutBinding, DescriptorSetLayoutCreateInfo,
            DescriptorType,
        },
    },
    device::{Device, DeviceCreateInfo, DeviceFeatures, Queue, QueueCreateInfo, QueueFlags},
    format::Format,
    image::{
        Image, ImageCreateInfo, ImageType, ImageUsage,
        sampler::{Filter, Sampler, SamplerAddressMode, SamplerCreateInfo},
        view::ImageView,
    },
    instance::{Instance, InstanceCreateInfo},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    pipeline::{
        DynamicState, GraphicsPipeline, PipelineBindPoint, PipelineLayout,
        PipelineShaderStageCreateInfo,
        graphics::{
            GraphicsPipelineCreateInfo,
            color_blend::{
                AttachmentBlend, BlendFactor, BlendOp, ColorBlendAttachmentState, ColorBlendState,
            },
            depth_stencil::{CompareOp, DepthState, DepthStencilState},
            input_assembly::InputAssemblyState,
            multisample::MultisampleState,
            rasterization::{CullMode, FrontFace, RasterizationState},
            subpass::PipelineRenderingCreateInfo,
            vertex_input::{Vertex, VertexDefinition},
            viewport::Viewport,
        },
        layout::PipelineLayoutCreateInfo,
    },
    render_pass::{AttachmentLoadOp, AttachmentStoreOp},
    shader::{ShaderModule, ShaderModuleCreateInfo, ShaderStages, spirv::bytes_to_words},
    sync::GpuFuture,
};

const BAKER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/baker.spv"));

const SHADOW_MAP_SIZE: u32 = 2048;

// ---------------------------------------------------------------------------
// Math helpers (column-major 4x4, matching glTF/Bevy Y-up & Vulkan clip space)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Quat([f32; 4]); // [x, y, z, w]

impl Quat {
    fn from_rotation_y(rad: f32) -> Self {
        let (s, c) = (rad * 0.5).sin_cos();
        Self([0.0, s, 0.0, c])
    }

    fn from_rotation_x(rad: f32) -> Self {
        let (s, c) = (rad * 0.5).sin_cos();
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

    fn inverse(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2], self.0[3]])
    }

    fn rotate_vec3(self, v: [f32; 3]) -> [f32; 3] {
        let [qx, qy, qz, qw] = self.0;
        let u = [qx, qy, qz];
        let uv = cross(u, v);
        let uuv = cross(u, uv);
        [
            v[0] + 2.0 * (qw * uv[0] + uuv[0]),
            v[1] + 2.0 * (qw * uv[1] + uuv[1]),
            v[2] + 2.0 * (qw * uv[2] + uuv[2]),
        ]
    }
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn mul3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = len3(a);
    if l > 1e-12 {
        mul3(a, 1.0 / l)
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn mat4_identity() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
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

fn mat4_mul_point(m: [[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

fn mat3_inv_transpose(m: [[f32; 4]; 4]) -> [[f32; 4]; 3] {
    let c0 = [m[0][0], m[0][1], m[0][2]];
    let c1 = [m[1][0], m[1][1], m[1][2]];
    let c2 = [m[2][0], m[2][1], m[2][2]];
    let r0 = cross(c1, c2);
    let r1 = cross(c2, c0);
    let r2 = cross(c0, c1);
    let det = dot3(c0, r0);
    let inv_det = if det.abs() > 1e-12 { 1.0 / det } else { 1.0 };
    [
        [r0[0] * inv_det, r0[1] * inv_det, r0[2] * inv_det, 0.0],
        [r1[0] * inv_det, r1[1] * inv_det, r1[2] * inv_det, 0.0],
        [r2[0] * inv_det, r2[1] * inv_det, r2[2] * inv_det, 0.0],
    ]
}

/// Orthographic view-projection matrix (camera looking along -Z in rotated space, Cartesian +Y-up clip, Z in [0, 1] for negative viewport height).
fn ortho_view_proj(
    eye: [f32; 3],
    rot: Quat,
    width: f32,
    height: f32,
    near: f32,
    far: f32,
) -> [[f32; 4]; 4] {
    let cx = rot.rotate_vec3([1.0, 0.0, 0.0]);
    let cy = rot.rotate_vec3([0.0, 1.0, 0.0]);
    let cz = rot.rotate_vec3([0.0, 0.0, 1.0]);
    // View matrix: world -> camera space (rows are cx, cy, cz)
    let view = [
        [cx[0], cy[0], cz[0], 0.0],
        [cx[1], cy[1], cz[1], 0.0],
        [cx[2], cy[2], cz[2], 0.0],
        [-dot3(cx, eye), -dot3(cy, eye), -dot3(cz, eye), 1.0],
    ];
    // Ortho: x in [-1, 1], y in [-1, 1] (+Y up for negative viewport height), z in [0, 1] for camera looking down -Z.
    let sx = 2.0 / width;
    let sy = 2.0 / height;
    let sz = -1.0 / (far - near);
    let tz = -near / (far - near);
    let proj = [
        [sx, 0.0, 0.0, 0.0],
        [0.0, sy, 0.0, 0.0],
        [0.0, 0.0, sz, 0.0],
        [0.0, 0.0, tz, 1.0],
    ];
    mat4_mul(proj, view)
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum RenderMode {
    Albedo,
    Normals,
    WorldY,
    Shadow,
    Foliage,
    BiomeMask,
}

impl RenderMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Albedo => "albedo",
            Self::Normals => "normals",
            Self::WorldY => "world-y",
            Self::Shadow => "shadow",
            Self::Foliage => "foliage",
            Self::BiomeMask => "biome-mask",
        }
    }

    fn uses_light(self) -> bool {
        matches!(self, Self::Shadow)
    }
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Ktx2MipmapFilter {
    Nearest,
    #[default]
    Triangle,
    CatmullRom,
    Gaussian,
    Lanczos3,
}

#[derive(Debug, Clone, Copy)]
struct Angle {
    yaw_deg: f32,
    pitch_deg: f32,
}

impl Angle {
    fn rotation(self) -> Quat {
        Quat::from_rotation_y(self.yaw_deg.to_radians())
            .mul(Quat::from_rotation_x(-self.pitch_deg.to_radians()))
    }
}

#[derive(Debug, Clone)]
struct ViewSpec {
    name: String,
    angle: Angle,
}

#[derive(Debug, Clone)]
struct LightSpec {
    name: String,
    angle: Angle,
}

#[derive(Parser, Debug)]
#[command(name = "baker", about = "Headless Vulkano + ctt tile baker")]
struct CliArgs {
    #[arg(value_name = "MODEL")]
    model: PathBuf,

    #[arg(long, value_name = "FILE.PNG|FILE.KTX2", value_parser = parse_output_path, required_unless_present = "sun_out")]
    output: Option<PathBuf>,

    /// Render sun-view world-y and write sun_meta.json, sun_sdf_16bit.ktx2, and sun_caster.ktx2 into DIR.
    #[arg(long, value_name = "DIR", requires = "ortho")]
    sun_out: Option<PathBuf>,

    /// Sun camera view angle as YAW,PITCH for --sun-out (defaults to first --view).
    #[arg(long, value_name = "YAW,PITCH", allow_hyphen_values = true, requires = "sun_out", value_parser = parse_view_spec)]
    sun_view: Option<ViewSpec>,

    /// Resolution for --sun-out passes (defaults to --resolution).
    #[arg(long, value_name = "SIZE", requires = "sun_out")]
    sun_resolution: Option<u32>,

    #[arg(long, value_name = "SIZE", requires = "ortho")]
    resolution: u32,

    #[arg(long = "view", allow_hyphen_values = true, value_parser = parse_view_spec)]
    view: Vec<ViewSpec>,

    #[arg(long = "light", value_name = "YAW,PITCH", allow_hyphen_values = true, value_parser = parse_light)]
    light: Vec<LightAngleArg>,

    #[arg(long = "mode", value_enum, ignore_case = true)]
    mode: Vec<RenderMode>,

    /// Optional impostor .glb for --mode foliage (marks texels in front of or absent from the impostor).
    #[arg(long, value_name = "IMPOSTOR.GLB")]
    impostor: Option<PathBuf>,

    #[arg(long)]
    ortho: bool,

    /// Tightly fit ortho bounds to the model's projected AABB while preserving --scale texel density.
    #[arg(long, requires = "ortho")]
    tight_fit: bool,

    #[arg(long, allow_hyphen_values = true, value_parser = parse_scale)]
    scale: Option<f32>,

    #[arg(long = "world-y-scale", allow_hyphen_values = true, value_parser = parse_scale)]
    world_y_scale: Option<f32>,

    #[arg(long, value_name = "FORMAT", value_parser = parse_ktx2_format)]
    ktx2_format: Option<String>,

    #[arg(long)]
    zstd: bool,

    #[arg(long)]
    mipmap: bool,

    #[arg(long = "mipmap-mode", value_enum, ignore_case = true)]
    mipmap_mode: Vec<RenderMode>,

    #[arg(long, value_name = "COUNT")]
    mipmap_count: Option<usize>,

    #[arg(long, value_enum, ignore_case = true, default_value_t = Ktx2MipmapFilter::Triangle)]
    mipmap_filter: Ktx2MipmapFilter,
}

#[derive(Debug, Clone, Copy)]
struct LightAngleArg(Angle);

fn parse_output_path(value: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(value);
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png") || e.eq_ignore_ascii_case("ktx2"))
    {
        Ok(path)
    } else {
        Err(format!("output path must end with .png or .ktx2: {value}"))
    }
}

fn parse_pair(value: &str) -> Result<Angle, String> {
    let (a, b) = value
        .split_once(',')
        .ok_or_else(|| format!("expected YAW,PITCH, got '{value}'"))?;
    let yaw_deg: f32 = a.trim().parse().map_err(|_| format!("invalid yaw '{a}'"))?;
    let pitch_deg: f32 = b
        .trim()
        .parse()
        .map_err(|_| format!("invalid pitch '{b}'"))?;
    Ok(Angle { yaw_deg, pitch_deg })
}

fn parse_view_spec(value: &str) -> Result<ViewSpec, String> {
    let angle = parse_pair(value)?;
    Ok(ViewSpec {
        name: value.trim().to_string(),
        angle,
    })
}

fn parse_light(value: &str) -> Result<LightAngleArg, String> {
    Ok(LightAngleArg(parse_pair(value)?))
}

fn parse_scale(value: &str) -> Result<f32, String> {
    let s = fasteval::ez_eval(value, &mut fasteval::EmptyNamespace).map_err(|e| format!("invalid --scale '{value}': {e}"))? as f32;
    if !s.is_finite() || s <= 0.0 {
        return Err(format!("--scale must be positive, got {s}"));
    }
    Ok(s)
}

fn parse_ktx2_format(value: &str) -> Result<String, String> {
    ctt::parse_format(value)
        .map(|_| value.to_string())
        .map_err(|e| format!("invalid --ktx2-format '{value}': {e}"))
}

#[derive(Clone)]
struct RenderPassSpec {
    view: Angle,
    light: Angle,
    mode: RenderMode,
    output: PathBuf,
    sun_rel: Option<usize>,
}

#[derive(Clone)]
struct Ktx2Options {
    format: Option<String>,
    zstd: bool,
    mipmap: bool,
    mipmap_modes: Vec<RenderMode>,
    mipmap_count: Option<usize>,
    mipmap_filter: Ktx2MipmapFilter,
}

fn resolve_output_path(
    template: &Path,
    view_name: &str,
    light_name: &str,
    mode_name: &str,
    multi_pass: bool,
    include_light_in_suffix: bool,
) -> PathBuf {
    let raw = template.to_string_lossy();
    if raw.contains("{view}") || raw.contains("{light}") || raw.contains("{mode}") {
        return PathBuf::from(
            raw.replace("{view}", view_name)
                .replace("{light}", light_name)
                .replace("{mode}", mode_name),
        );
    }
    if !multi_pass {
        return template.to_path_buf();
    }
    let ext = template
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("ktx2");
    let stem = template
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("render");
    let file_name = if include_light_in_suffix {
        format!("{stem}-{view_name}-{light_name}-{mode_name}.{ext}")
    } else {
        format!("{stem}-{view_name}-{mode_name}.{ext}")
    };
    match template.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(file_name),
        _ => PathBuf::from(file_name),
    }
}

fn resolve_passes(
    template: &Path,
    views: &[ViewSpec],
    lights: &[LightSpec],
    modes: &[RenderMode],
) -> Vec<RenderPassSpec> {
    let total: usize = views.len()
        * modes
            .iter()
            .map(|m| if m.uses_light() { lights.len() } else { 1 })
            .sum::<usize>();
    let multi_pass = total > 1;
    let mut passes = Vec::with_capacity(total);
    let mut seen = HashSet::new();

    for view in views {
        for &mode in modes {
            let mode_lights = if mode.uses_light() {
                lights
            } else {
                &lights[..1]
            };
            let include_light = mode.uses_light() && lights.len() > 1;
            for light in mode_lights {
                let output = resolve_output_path(
                    template,
                    &view.name,
                    &light.name,
                    mode.as_str(),
                    multi_pass,
                    include_light,
                );
                if !seen.insert(output.clone()) {
                    CliArgs::command()
                        .error(
                            ErrorKind::ValueValidation,
                            format!("duplicate output path: {}", output.display()),
                        )
                        .exit();
                }
                passes.push(RenderPassSpec {
                    view: view.angle,
                    light: light.angle,
                    mode,
                    output,
                    sun_rel: None,
                });
            }
        }
    }
    passes
}

// ---------------------------------------------------------------------------
// Ortho framing (exact match to glbviewer/src/camera.rs)
// ---------------------------------------------------------------------------

struct OrthoFit {
    width: u32,
    height: u32,
    base_resolution: u32,
    center_offset_px: [f32; 2],
    exact_world_width: f32,
    exact_world_height: f32,
    center_vx: f32,
    center_vy: f32,
}

fn compute_ortho_fit(
    points: &[[f32; 3]],
    rotation: Quat,
    base_resolution: u32,
    scale: Option<f32>,
    tight_fit: bool,
) -> OrthoFit {
    let inv_rot = rotation.inverse();
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &p in points {
        let v = inv_rot.rotate_vec3(p);
        min_x = min_x.min(v[0]);
        max_x = max_x.max(v[0]);
        min_y = min_y.min(v[1]);
        max_y = max_y.max(v[1]);
    }
    if !min_x.is_finite() {
        min_x = -0.5;
        max_x = 0.5;
        min_y = -0.5;
        max_y = 0.5;
    }

    let (fit_min_x, fit_max_x, fit_min_y, fit_max_y, ppu) = if let Some(s) = scale {
        if tight_fit {
            (
                min_x,
                max_x,
                min_y,
                max_y,
                (base_resolution as f32) * s,
            )
        } else {
            let nom_half = 0.5 / s;
            (
                (-nom_half).min(min_x),
                nom_half.max(max_x),
                (-nom_half).min(min_y),
                nom_half.max(max_y),
                (base_resolution as f32) * s,
            )
        }
    } else {
        let fit_w = (max_x - min_x).max(1e-3);
        let fit_h = (max_y - min_y).max(1e-3);
        (
            min_x,
            max_x,
            min_y,
            max_y,
            (base_resolution as f32) / fit_w.min(fit_h),
        )
    };

    let min_px_x = (fit_min_x * ppu).floor();
    let mut max_px_x = (fit_max_x * ppu).ceil().max(min_px_x + 1.0);
    if ((max_px_x - min_px_x) as i32) & 1 != 0 {
        max_px_x += 1.0;
    }
    let min_px_y = (fit_min_y * ppu).floor();
    let mut max_px_y = (fit_max_y * ppu).ceil().max(min_px_y + 1.0);
    if ((max_px_y - min_px_y) as i32) & 1 != 0 {
        max_px_y += 1.0;
    }

    let width = (max_px_x - min_px_x) as u32;
    let height = (max_px_y - min_px_y) as u32;
    let exact_world_width = (width as f32) / ppu;
    let exact_world_height = (height as f32) / ppu;
    let center_px_x = 0.5 * (min_px_x + max_px_x);
    let center_px_y = 0.5 * (min_px_y + max_px_y);
    let center_vx = center_px_x / ppu;
    let center_vy = center_px_y / ppu;

    OrthoFit {
        width,
        height,
        base_resolution,
        center_offset_px: [center_px_x, -center_px_y],
        exact_world_width,
        exact_world_height,
        center_vx,
        center_vy,
    }
}

// ---------------------------------------------------------------------------
// GPU data structures
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, BufferContents, Vertex)]
struct MeshVertex {
    #[format(R32G32B32_SFLOAT)]
    position: [f32; 3],
    #[format(R32G32B32_SFLOAT)]
    normal: [f32; 3],
    #[format(R32G32_SFLOAT)]
    uv: [f32; 2],
    #[format(R32G32B32A32_SFLOAT)]
    color: [f32; 4],
    #[format(R32_SFLOAT)]
    biome_weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents)]
struct PassUniforms {
    view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    light_dir: [f32; 4],
    view_right: [f32; 4],
    view_up: [f32; 4],
    view_fwd: [f32; 4],
    world_y_scale: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, BufferContents)]
struct DrawPush {
    model: [[f32; 4]; 4],
    normal_mat_0: [f32; 4],
    normal_mat_1: [f32; 4],
    normal_mat_2: [f32; 4],
    base_color: [f32; 4],
    alpha_cutoff: f32,
    is_masked: u32,
    is_receiver: u32,
    has_biome_mask_tex: u32,
}

struct GpuPrimitive {
    vb: Subbuffer<[MeshVertex]>,
    ib: Subbuffer<[u32]>,
    index_count: u32,
    double_sided: bool,
    casts_shadow: bool,
    mat_ds: Arc<DescriptorSet>,
}

struct LoadedModel {
    primitives: Vec<GpuPrimitive>,
    points: Vec<[f32; 3]>,
    center: [f32; 3],
    radius: f32,
}

// ---------------------------------------------------------------------------
// Background SavePool (ctt KTX2 / PNG + JSON)
// ---------------------------------------------------------------------------

enum SaveKind {
    Pass {
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        is_rgba16f: bool,
        output: PathBuf,
        mode: RenderMode,
        ktx2: Ktx2Options,
        meta: (u32, u32, u32, [f32; 2]),
        receiver_mask: Option<Arc<Vec<bool>>>,
    },
    SunCaster {
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        out_dir: PathBuf,
        zstd: bool,
        meta: (u32, u32, u32, [f32; 2]),
        sun_rel: usize,
    },
}

struct SavePool {
    tx: Option<mpsc::Sender<SaveKind>>,
    in_flight: Arc<AtomicUsize>,
    errors: Arc<Mutex<Vec<String>>>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl SavePool {
    fn new() -> Self {
        let (tx, rx) = mpsc::channel::<SaveKind>();
        let rx = Arc::new(Mutex::new(rx));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let errors = Arc::new(Mutex::new(Vec::new()));
        let count = thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8));
        let mut workers = Vec::with_capacity(count);
        for _ in 0..count {
            let rx = Arc::clone(&rx);
            let in_flight = Arc::clone(&in_flight);
            let errors = Arc::clone(&errors);
            workers.push(thread::spawn(move || {
                loop {
                    let job = {
                        let Ok(guard) = rx.lock() else { break };
                        guard.recv()
                    };
                    let Ok(job) = job else { break };
                    let res = match &job {
                        SaveKind::Pass { .. } => save_pass_kind(&job),
                        SaveKind::SunCaster { .. } => save_sun_caster(&job),
                    };
                    if let Err(err) = res {
                        if let Ok(mut errs) = errors.lock() {
                            errs.push(format!("error saving output: {err}"));
                        }
                    }
                    in_flight.fetch_sub(1, Ordering::Release);
                }
            }));
        }
        Self {
            tx: Some(tx),
            in_flight,
            errors,
            workers,
        }
    }

    fn submit(&self, job: SaveKind) {
        self.in_flight.fetch_add(1, Ordering::Release);
        if let Some(tx) = &self.tx
            && tx.send(job).is_err()
        {
            self.in_flight.fetch_sub(1, Ordering::Release);
        }
    }

    fn finish(mut self) -> Result<(), String> {
        self.tx.take();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
        let errs = self.errors.lock().unwrap();
        if errs.is_empty() {
            Ok(())
        } else {
            Err(errs.join("\n"))
        }
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign << 31)
        } else {
            let val = (frac as f32) * (1.0 / 16_777_216.0);
            if sign == 1 { -val } else { val }
        }
    } else if exp == 31 {
        let bits = (sign << 31) | (0xff << 23) | (frac << 13);
        f32::from_bits(bits)
    } else {
        let exp = exp + (127 - 15);
        let bits = (sign << 31) | (exp << 23) | (frac << 13);
        f32::from_bits(bits)
    }
}

fn f16_bytes_to_u16(chunk: &[u8]) -> u16 {
    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
    let v = f16_to_f32(bits);
    let norm = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    (norm * 65535.0).round() as u16
}

fn save_pass_kind(job: &SaveKind) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let SaveKind::Pass {
        bytes,
        width,
        height,
        is_rgba16f,
        output,
        mode,
        ktx2,
        meta,
        receiver_mask,
    } = job
    else {
        unreachable!()
    };
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }

    let mut dilated;
    let src_bytes: &[u8] = if let Some(mask) = receiver_mask {
        dilated = bytes.clone();
        let (stride, alpha_off, opaque_alpha): (usize, usize, &[u8]) = if *is_rgba16f {
            (8, 6, &0x3C00u16.to_le_bytes())
        } else {
            (4, 3, &[255u8])
        };
        let passes = if *mode == RenderMode::WorldY { 2 } else { 6 };
        dilate_receiver_edges(
            *width as usize,
            *height as usize,
            &mut dilated,
            stride,
            alpha_off,
            mask,
            opaque_alpha,
            passes,
        );
        &dilated
    } else {
        bytes
    };

    let is_ktx2 = output
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("ktx2"));

    if is_ktx2 {
        save_ktx2(src_bytes, *width, *height, *is_rgba16f, output, *mode, ktx2)?;
    } else {
        save_png(src_bytes, *width, *height, *is_rgba16f, output, *mode)?;
    }

    write_meta_json(&output.with_extension("json"), *meta)?;
    Ok(())
}

fn write_meta_json(
    path: &Path,
    meta: (u32, u32, u32, [f32; 2]),
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let (w, h, base_res, offset) = meta;
    let obj = json!({
        "width": w,
        "height": h,
        "base_resolution": base_res,
        "center_offset_px": offset,
    });
    let mut f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    serde_json::to_writer_pretty(&mut f, &obj)?;
    writeln!(f)?;
    Ok(())
}

/// Dilate a u16 image by a Euclidean disk of `radius` pixels (`dx^2 + dy^2 <= radius^2`).
fn dilate_disk_max(w: usize, h: usize, src: &[u16], radius: usize) -> Vec<u16> {
    let mut dst = vec![0u16; w * h];
    let r2 = radius * radius;
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius).min(h - 1);
        for x in 0..w {
            let mut best = 0u16;
            for ny in y0..=y1 {
                let dy = ny.abs_diff(y);
                let max_dx = ((r2 - dy * dy) as f64).sqrt().floor() as usize;
                let x0 = x.saturating_sub(max_dx);
                let x1 = (x + max_dx).min(w - 1);
                let row = &src[ny * w..];
                for nx in x0..=x1 {
                    best = best.max(row[nx]);
                }
            }
            dst[y * w + x] = best;
        }
    }
    dst
}

/// Dilate color/data AND full alpha from `receiver_*` (`mask == true`) pixels into adjacent
/// transparent (`alpha == 0`) pixels over `passes` iterations. Ensures full coverage at
/// ground/water tile boundaries without fattening non-receiver (foliage/trunk) silhouettes.
fn dilate_receiver_edges(
    w: usize,
    h: usize,
    bytes: &mut [u8],
    stride: usize,
    alpha_off: usize,
    receiver_mask: &[bool],
    opaque_alpha: &[u8],
    passes: usize,
) {
    let n = w * h;
    if n == 0 || bytes.len() < n * stride || receiver_mask.len() < n {
        return;
    }
    let mut mask = receiver_mask.to_vec();
    let mut next_bytes = bytes.to_vec();
    let mut next_mask = mask.clone();
    const DIRS_4: [(isize, isize); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
    const DIRS_8: [(isize, isize); 4] = [(-1, -1), (1, -1), (-1, 1), (1, 1)];

    for _ in 0..passes {
        let mut changed = false;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let a_slice = &bytes[idx * stride + alpha_off..(idx + 1) * stride];
                if a_slice.iter().any(|&b| b != 0) {
                    continue;
                }
                let mut src_idx = None;
                for (dx, dy) in DIRS_4.into_iter().chain(DIRS_8) {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                        let nidx = ny as usize * w + nx as usize;
                        if mask[nidx] {
                            src_idx = Some(nidx);
                            break;
                        }
                    }
                }
                if let Some(nidx) = src_idx {
                    next_bytes[idx * stride..idx * stride + alpha_off]
                        .copy_from_slice(&bytes[nidx * stride..nidx * stride + alpha_off]);
                    next_bytes[idx * stride + alpha_off..(idx + 1) * stride]
                        .copy_from_slice(opaque_alpha);
                    next_mask[idx] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
        bytes.copy_from_slice(&next_bytes);
        mask.copy_from_slice(&next_mask);
    }
}

/// Dilate RGB from opaque/non-transparent (`alpha > 0`) pixels into transparent (`alpha == 0`)
/// pixels over `passes` 8-connected iterations, leaving `alpha` and non-transparent pixels intact.
fn dilate_masked_u32(
    w: usize,
    h: usize,
    data: &mut [u32],
    channels: usize,
    filled: &mut [bool],
    passes: usize,
) {
    let n = w * h;
    if n == 0 || channels == 0 || data.len() < n * channels || filled.len() < n {
        return;
    }
    let mut next_data = data.to_vec();
    let mut next_filled = filled.to_vec();

    for _ in 0..passes {
        let mut changed = false;
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let idx = y * w + x;
                if filled[idx] {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut sums = [0u64; 4];
                let mut count = 0u64;
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let nidx = ny * w + nx;
                        if filled[nidx] {
                            for c in 0..channels {
                                sums[c] += data[nidx * channels + c] as u64;
                            }
                            count += 1;
                        }
                    }
                }
                if count > 0 {
                    for c in 0..channels {
                        next_data[idx * channels + c] = (sums[c] / count) as u32;
                    }
                    next_filled[idx] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
        data.copy_from_slice(&next_data);
        filled.copy_from_slice(&next_filled);
    }
}

/// Prevents BC7/BC4 4x4 block compression, mipmaps, and bilinear filtering from bleeding clear-color RGB.
fn dilate_rgba_rgb(w: usize, h: usize, rgba: &mut [u8], passes: usize) {
    let n = w * h;
    if n == 0 || rgba.len() < n * 4 {
        return;
    }
    let mut filled: Vec<bool> = (0..n).map(|i| rgba[i * 4 + 3] > 0).collect();
    let mut rgb = Vec::with_capacity(n * 3);
    for px in rgba.chunks_exact(4) {
        rgb.extend_from_slice(&[px[0] as u32, px[1] as u32, px[2] as u32]);
    }
    dilate_masked_u32(w, h, &mut rgb, 3, &mut filled, passes);
    for (px, c) in rgba.chunks_exact_mut(4).zip(rgb.chunks_exact(3)) {
        px[0] = c[0] as u8;
        px[1] = c[1] as u8;
        px[2] = c[2] as u8;
    }
}

/// Dilates R16G16B16A16_UNORM RGB channels into transparent (`a == 0`) pixels without modifying alpha.
fn dilate_rgba16_rgb(w: usize, h: usize, rgba16_bytes: &mut [u8], passes: usize) {
    let n = w * h;
    if n == 0 || rgba16_bytes.len() < n * 8 {
        return;
    }
    let mut filled = Vec::with_capacity(n);
    let mut rgb = Vec::with_capacity(n * 3);
    for px in rgba16_bytes.chunks_exact(8) {
        let a = u16::from_le_bytes([px[6], px[7]]);
        filled.push(a > 0);
        rgb.push(u16::from_le_bytes([px[0], px[1]]) as u32);
        rgb.push(u16::from_le_bytes([px[2], px[3]]) as u32);
        rgb.push(u16::from_le_bytes([px[4], px[5]]) as u32);
    }
    dilate_masked_u32(w, h, &mut rgb, 3, &mut filled, passes);
    for (px, c) in rgba16_bytes.chunks_exact_mut(8).zip(rgb.chunks_exact(3)) {
        px[0..2].copy_from_slice(&(c[0] as u16).to_le_bytes());
        px[2..4].copy_from_slice(&(c[1] as u16).to_le_bytes());
        px[4..6].copy_from_slice(&(c[2] as u16).to_le_bytes());
    }
}

fn encode_ktx2_mips(
    mips: &[(Vec<u8>, u32, u32)],
    bytes_per_pixel: u32,
    in_format: ctt::Format,
    target_str: &str,
    zstd: bool,
) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
    use ctt::FormatExt as _;
    let target_format = match ctt::parse_format(target_str)? {
        ctt::TargetFormat::Compressed { format: f, encoder } => ctt::TargetFormat::Compressed {
            format: f.with_color_space(ctt::ColorSpace::Linear),
            encoder,
        },
        ctt::TargetFormat::Uncompressed(f) => {
            ctt::TargetFormat::Uncompressed(f.with_color_space(ctt::ColorSpace::Linear))
        }
    };
    let container = if zstd {
        ctt::Container::ktx2_zstd(0)
    } else {
        ctt::Container::ktx2()
    };
    let surfaces: Vec<ctt::SurfaceRef<'_>> = mips
        .iter()
        .map(|(data, width, height)| ctt::SurfaceRef {
            data,
            width: *width,
            height: *height,
            depth: 1,
            stride: (*width) * bytes_per_pixel,
            slice_stride: 0,
        })
        .collect();
    let img = ctt::ImageRef {
        surfaces: vec![surfaces],
        kind: ctt::TextureKind::Texture2D,
        desc: ctt::FormatDesc {
            format: in_format,
            color_space: ctt::ColorSpace::Linear,
            alpha: ctt::AlphaMode::Opaque,
        },
    };
    let output = ctt::convert(
        img,
        ctt::ConvertSettings {
            format: Some(target_format),
            container,
            allow_discarding_alpha: true,
            ..Default::default()
        },
    )?;
    let ctt::PipelineOutput::Encoded(bytes) = output else {
        return Err("ctt did not produce encoded KTX2 bytes".into());
    };
    Ok(bytes)
}

/// Pack `R16G16_UNORM` sun-caster `(coverage, world_y)` mip levels from level 0 down to 1x1,
/// using a 2x2 box filter for coverage (R) and conservative 2x2 max for `world_y` (G).
fn build_sun_caster_mips(
    w: usize,
    h: usize,
    mut cov: Vec<f32>,
    mut wy: Vec<u16>,
) -> Vec<(Vec<u8>, u32, u32)> {
    let pack_level = |c: &[f32], y: &[u16]| -> Vec<u8> {
        let mut bytes = Vec::with_capacity(c.len() * 4);
        for (&cf, &yi) in c.iter().zip(y.iter()) {
            let cu16 = (cf.clamp(0.0, 1.0) * 65535.0).round() as u16;
            bytes.extend_from_slice(&cu16.to_le_bytes());
            bytes.extend_from_slice(&yi.to_le_bytes());
        }
        bytes
    };

    let mut mips = Vec::new();
    let mut mw = w;
    let mut mh = h;
    mips.push((pack_level(&cov, &wy), mw as u32, mh as u32));

    while mw > 1 || mh > 1 {
        let nw = (mw / 2).max(1);
        let nh = (mh / 2).max(1);
        let mut next_cov = Vec::with_capacity(nw * nh);
        let mut next_wy = Vec::with_capacity(nw * nh);
        for y in 0..nh {
            for x in 0..nw {
                let mut cov_sum = 0.0f32;
                let mut wy_max = 0u16;
                let mut count = 0u32;
                for dy in 0..2 {
                    let sy = y * 2 + dy;
                    if sy >= mh {
                        continue;
                    }
                    for dx in 0..2 {
                        let sx = x * 2 + dx;
                        if sx >= mw {
                            continue;
                        }
                        let idx = sy * mw + sx;
                        cov_sum += cov[idx];
                        wy_max = wy_max.max(wy[idx]);
                        count += 1;
                    }
                }
                next_cov.push(cov_sum / count as f32);
                next_wy.push(wy_max);
            }
        }
        mips.push((pack_level(&next_cov, &next_wy), nw as u32, nh as u32));
        cov = next_cov;
        wy = next_wy;
        mw = nw;
        mh = nh;
    }

    mips
}

/// Build `max_levels` (or full chain if `None`) of 2x2 mipmaps for an `R16_UNORM` image using 2x2 `max`.
fn build_r16_max_mips(
    w: usize,
    h: usize,
    mut src: Vec<u16>,
    max_levels: Option<usize>,
) -> Vec<(Vec<u8>, u32, u32)> {
    let pack = |buf: &[u16]| -> Vec<u8> {
        let mut bytes = Vec::with_capacity(buf.len() * 2);
        for &v in buf {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    };
    let limit = max_levels.unwrap_or(usize::MAX).max(1);
    let mut mips = vec![(pack(&src), w as u32, h as u32)];
    let (mut mw, mut mh) = (w, h);
    while mips.len() < limit && (mw > 1 || mh > 1) {
        let (nw, nh) = ((mw / 2).max(1), (mh / 2).max(1));
        let mut next = Vec::with_capacity(nw * nh);
        for y in 0..nh {
            for x in 0..nw {
                let mut best = 0u16;
                for dy in 0..2 {
                    let sy = y * 2 + dy;
                    if sy >= mh {
                        continue;
                    }
                    for dx in 0..2 {
                        let sx = x * 2 + dx;
                        if sx < mw {
                            best = best.max(src[sy * mw + sx]);
                        }
                    }
                }
                next.push(best);
            }
        }
        mips.push((pack(&next), nw as u32, nh as u32));
        src = next;
        mw = nw;
        mh = nh;
    }
    mips
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(l: f32) -> u8 {
    let c = l.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

const ALPHA_COVERAGE_REF: f32 = 0.5;

fn coverage_at_scale(alphas: &[f32], scale: f32, alpha_ref: f32) -> f32 {
    if alphas.is_empty() {
        return 0.0;
    }
    let covered = alphas
        .iter()
        .filter(|&&a| (a * scale).min(1.0) >= alpha_ref)
        .count();
    covered as f32 / alphas.len() as f32
}

/// Binary-search the smallest alpha scale in `[1.0, 16.0]` that preserves mip-0 coverage.
fn find_alpha_coverage_scale(alphas: &[f32], target_coverage: f32, alpha_ref: f32) -> f32 {
    if coverage_at_scale(alphas, 1.0, alpha_ref) >= target_coverage {
        return 1.0;
    }
    let mut lo = 1.0f32;
    let mut hi = 16.0f32;
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        if coverage_at_scale(alphas, mid, alpha_ref) >= target_coverage {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// Build `max_levels` of 2x2 mipmaps for an `R8G8B8A8` image:
/// `take_max == true` takes 2x2 `max` (for binary foliage mask);
/// `take_max == false` takes alpha-weighted 2x2 box average (in linear space when `is_srgb == true`),
/// and when `preserve_alpha_coverage == true` scales each mip's alpha to preserve mip-0 coverage.
fn build_rgba8_mips(
    w: usize,
    h: usize,
    mut src: Vec<u8>,
    take_max: bool,
    is_srgb: bool,
    preserve_alpha_coverage: bool,
    max_levels: Option<usize>,
) -> Vec<(Vec<u8>, u32, u32)> {
    let limit = max_levels.unwrap_or(usize::MAX).max(1);
    let (mut mw, mut mh) = (w, h);
    let preserve_cov = preserve_alpha_coverage && !take_max;
    let mut unscaled_alphas: Vec<f32> = if preserve_cov {
        src.chunks_exact(4).map(|px| px[3] as f32 / 255.0).collect()
    } else {
        Vec::new()
    };
    let base_coverage = if preserve_cov {
        coverage_at_scale(&unscaled_alphas, 1.0, ALPHA_COVERAGE_REF)
    } else {
        0.0
    };
    let mut mips = vec![(src.clone(), mw as u32, mh as u32)];
    while mips.len() < limit && (mw > 1 || mh > 1) {
        let (nw, nh) = ((mw / 2).max(1), (mh / 2).max(1));
        let mut next = Vec::with_capacity(nw * nh * 4);
        let mut next_alphas = if preserve_cov {
            Vec::with_capacity(nw * nh)
        } else {
            Vec::new()
        };
        for y in 0..nh {
            for x in 0..nw {
                if take_max {
                    let mut best = [0u8; 4];
                    for dy in 0..2 {
                        let sy = y * 2 + dy;
                        if sy >= mh {
                            continue;
                        }
                        for dx in 0..2 {
                            let sx = x * 2 + dx;
                            if sx >= mw {
                                continue;
                            }
                            let i = (sy * mw + sx) * 4;
                            for c in 0..4 {
                                best[c] = best[c].max(src[i + c]);
                            }
                        }
                    }
                    next.extend_from_slice(&best);
                } else {
                    let mut rgb_sum = [0.0f32; 3];
                    let mut a_sum = 0.0f32;
                    let mut count = 0.0f32;
                    for dy in 0..2 {
                        let sy = y * 2 + dy;
                        if sy >= mh {
                            continue;
                        }
                        for dx in 0..2 {
                            let sx = x * 2 + dx;
                            if sx >= mw {
                                continue;
                            }
                            let idx = sy * mw + sx;
                            let i = idx * 4;
                            let a = if preserve_cov {
                                unscaled_alphas[idx]
                            } else {
                                src[i + 3] as f32 / 255.0
                            };
                            if a > 0.0 {
                                for c in 0..3 {
                                    let val = if is_srgb {
                                        srgb_u8_to_linear(src[i + c])
                                    } else {
                                        src[i + c] as f32
                                    };
                                    rgb_sum[c] += val * a;
                                }
                                a_sum += a;
                            }
                            count += 1.0;
                        }
                    }
                    if a_sum > 0.0 {
                        for c in 0..3 {
                            let avg = rgb_sum[c] / a_sum;
                            next.push(if is_srgb {
                                linear_to_srgb_u8(avg)
                            } else {
                                avg.round().clamp(0.0, 255.0) as u8
                            });
                        }
                        let avg_a = a_sum / count;
                        if preserve_cov {
                            next_alphas.push(avg_a);
                        }
                        next.push((avg_a * 255.0).round().clamp(0.0, 255.0) as u8);
                    } else {
                        if preserve_cov {
                            next_alphas.push(0.0);
                        }
                        next.extend_from_slice(&[0, 0, 0, 0]);
                    }
                }
            }
        }
        if preserve_cov && base_coverage > 0.0 {
            let scale = find_alpha_coverage_scale(&next_alphas, base_coverage, ALPHA_COVERAGE_REF);
            if scale > 1.0 {
                for (px, &a) in next.chunks_exact_mut(4).zip(next_alphas.iter()) {
                    px[3] = ((a * scale).min(1.0) * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        mips.push((next.clone(), nw as u32, nh as u32));
        src = next;
        unscaled_alphas = next_alphas;
        mw = nw;
        mh = nh;
    }
    mips
}

/// Build `max_levels` of 2x2 alpha-weighted box mipmaps for `R16G16B16A16_UNORM` (normals).
fn build_rgba16_mips(
    w: usize,
    h: usize,
    mut src: Vec<u16>,
    max_levels: Option<usize>,
) -> Vec<(Vec<u8>, u32, u32)> {
    let pack = |buf: &[u16]| -> Vec<u8> {
        let mut bytes = Vec::with_capacity(buf.len() * 2);
        for &v in buf {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    };
    let limit = max_levels.unwrap_or(usize::MAX).max(1);
    let (mut mw, mut mh) = (w, h);
    let mut mips = vec![(pack(&src), mw as u32, mh as u32)];
    while mips.len() < limit && (mw > 1 || mh > 1) {
        let (nw, nh) = ((mw / 2).max(1), (mh / 2).max(1));
        let mut next = Vec::with_capacity(nw * nh * 4);
        for y in 0..nh {
            for x in 0..nw {
                let mut rgb_sum = [0.0f32; 3];
                let mut a_sum = 0.0f32;
                let mut count = 0.0f32;
                for dy in 0..2 {
                    let sy = y * 2 + dy;
                    if sy >= mh {
                        continue;
                    }
                    for dx in 0..2 {
                        let sx = x * 2 + dx;
                        if sx >= mw {
                            continue;
                        }
                        let i = (sy * mw + sx) * 4;
                        let a = src[i + 3] as f32 / 65535.0;
                        if a > 0.0 {
                            for c in 0..3 {
                                rgb_sum[c] += (src[i + c] as f32) * a;
                            }
                            a_sum += a;
                        }
                        count += 1.0;
                    }
                }
                if a_sum > 0.0 {
                    for c in 0..3 {
                        next.push((rgb_sum[c] / a_sum).round().clamp(0.0, 65535.0) as u16);
                    }
                    next.push(((a_sum / count) * 65535.0).round().clamp(0.0, 65535.0) as u16);
                } else {
                    next.extend_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
        mips.push((pack(&next), nw as u32, nh as u32));
        src = next;
        mw = nw;
        mh = nh;
    }
    mips
}

/// Encode packed `FOL1` binary foliage point list across mip levels.
/// Layout: `b"FOL1"`, `mip_count: u32`, `(offset: u32, count: u32)` per mip, then `points: [u32]` (`x | (y << 16)`).
fn encode_foliage_bin(mips: &[(Vec<u8>, u32, u32)]) -> Vec<u8> {
    let mut header = Vec::with_capacity(8 + mips.len() * 8);
    header.extend_from_slice(b"FOL1");
    header.extend_from_slice(&(mips.len() as u32).to_le_bytes());
    let mut points: Vec<u32> = Vec::new();
    for (rgba, w, h) in mips {
        let offset = points.len() as u32;
        let w_us = *w as usize;
        let h_us = *h as usize;
        for y in 0..h_us {
            for x in 0..w_us {
                if rgba[(y * w_us + x) * 4] >= 128 {
                    points.push((x as u32) | ((y as u32) << 16));
                }
            }
        }
        let count = points.len() as u32 - offset;
        header.extend_from_slice(&offset.to_le_bytes());
        header.extend_from_slice(&count.to_le_bytes());
    }
    let mut out = Vec::with_capacity(header.len() + points.len() * 4);
    out.extend_from_slice(&header);
    for p in points {
        out.extend_from_slice(&p.to_le_bytes());
    }
    out
}

fn save_sun_caster(job: &SaveKind) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let SaveKind::SunCaster {
        bytes,
        width,
        height,
        out_dir,
        zstd,
        meta,
        sun_rel,
    } = job
    else {
        unreachable!()
    };
    fs::create_dir_all(out_dir)?;
    write_meta_json(&out_dir.join(format!("sun_meta_{sun_rel}.json")), *meta)?;
    if *sun_rel == 0 {
        write_meta_json(&out_dir.join("sun_meta.json"), *meta)?;
    }

    let w = *width as usize;
    let h = *height as usize;
    let src_w = w * 2;
    let pad = 4usize;
    let pw = w + pad * 2;
    let ph = h + pad * 2;

    let mut raw_cov = vec![0.0f32; w * h];
    let mut world_y = vec![0u16; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut cov_sum = 0.0f32;
            let mut max_wy = 0u16;
            for sy in 0..2 {
                for sx in 0..2 {
                    let idx = ((y * 2 + sy) * src_w + (x * 2 + sx)) * 8;
                    let a = f16_bytes_to_u16(&bytes[idx + 6..idx + 8]);
                    let wy = f16_bytes_to_u16(&bytes[idx..idx + 2]);
                    let af = (a as f32 / 65535.0).clamp(0.0, 1.0);
                    cov_sum += af;
                    if a > 32767 && wy > max_wy {
                        max_wy = wy;
                    }
                }
            }
            raw_cov[y * w + x] = cov_sum * 0.25;
            world_y[y * w + x] = max_wy;
        }
    }

    let dilated_y = dilate_disk_max(w, h, &world_y, 2);

    let mut base_cov = vec![0.0f32; pw * ph];
    let mut base_wy = vec![0u16; pw * ph];
    for py in 0..h {
        let dst_row = (py + pad) * pw + pad;
        let src_row = py * w;
        base_cov[dst_row..dst_row + w].copy_from_slice(&raw_cov[src_row..src_row + w]);
        base_wy[dst_row..dst_row + w].copy_from_slice(&dilated_y[src_row..src_row + w]);
    }

    let mips = build_sun_caster_mips(pw, ph, base_cov, base_wy);
    let caster_ktx2 = encode_ktx2_mips(
        &mips,
        4,
        ctt::Format::R16G16_UNORM,
        "bc5",
        *zstd,
    )?;
    fs::write(out_dir.join(format!("sun_caster_{sun_rel}.ktx2")), &caster_ktx2)?;
    if *sun_rel == 0 {
        fs::write(out_dir.join("sun_caster.ktx2"), caster_ktx2)?;
    }
    Ok(())
}

fn save_ktx2(
    raw_bytes: &[u8],
    width: u32,
    height: u32,
    is_rgba16f: bool,
    output_path: &Path,
    mode: RenderMode,
    ktx2: &Ktx2Options,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let (owned_bytes, format, color_space, alpha, stride) = if is_rgba16f {
        if mode == RenderMode::WorldY {
            let mut bytes = Vec::with_capacity((width as usize) * (height as usize) * 2);
            for px in raw_bytes.chunks_exact(8) {
                let a = f16_bytes_to_u16(&px[6..8]);
                let luma = if a == 0 { 0 } else { f16_bytes_to_u16(&px[0..2]) };
                bytes.extend_from_slice(&luma.to_le_bytes());
            }
            (
                bytes,
                ctt::Format::R16_UNORM,
                ctt::ColorSpace::Linear,
                ctt::AlphaMode::Opaque,
                width * 2,
            )
        } else {
            let mut bytes = Vec::with_capacity((width as usize) * (height as usize) * 8);
            for chunk in raw_bytes.chunks_exact(2) {
                bytes.extend_from_slice(&f16_bytes_to_u16(chunk).to_le_bytes());
            }
            if mode == RenderMode::Normals {
                dilate_rgba16_rgb(width as usize, height as usize, &mut bytes, 8);
            }
            (
                bytes,
                ctt::Format::R16G16B16A16_UNORM,
                ctt::ColorSpace::Linear,
                ctt::AlphaMode::Straight,
                width * 8,
            )
        }
    } else {
        let is_srgb = mode == RenderMode::Albedo;
        let mut bytes = raw_bytes.to_vec();
        if matches!(mode, RenderMode::Albedo | RenderMode::Shadow) {
            dilate_rgba_rgb(width as usize, height as usize, &mut bytes, 8);
        }
        (
            bytes,
            if is_srgb {
                ctt::Format::R8G8B8A8_SRGB
            } else {
                ctt::Format::R8G8B8A8_UNORM
            },
            if is_srgb {
                ctt::ColorSpace::Srgb
            } else {
                ctt::ColorSpace::Linear
            },
            ctt::AlphaMode::Straight,
            width * 4,
        )
    };

    let format_str = ktx2.format.as_deref().unwrap_or(match mode {
        RenderMode::Albedo => "intel_bc7",
        RenderMode::Normals => "bc5",
        RenderMode::WorldY | RenderMode::Shadow | RenderMode::Foliage | RenderMode::BiomeMask => "bc4",
    });
    let parsed_format = ctt::parse_format(format_str)?;
    let target_format = {
        use ctt::FormatExt as _;
        match parsed_format {
            ctt::TargetFormat::Compressed { format: f, encoder } => {
                ctt::TargetFormat::Compressed {
                    format: f.with_color_space(color_space),
                    encoder,
                }
            }
            ctt::TargetFormat::Uncompressed(f) => {
                ctt::TargetFormat::Uncompressed(f.with_color_space(color_space))
            }
        }
    };
    let container = if ktx2.zstd {
        ctt::Container::ktx2_zstd(0)
    } else {
        ctt::Container::ktx2()
    };
    let mipmap_filter = match ktx2.mipmap_filter {
        Ktx2MipmapFilter::Nearest => ctt::MipmapFilter::Nearest,
        Ktx2MipmapFilter::Triangle => ctt::MipmapFilter::Triangle,
        Ktx2MipmapFilter::CatmullRom => ctt::MipmapFilter::CatmullRom,
        Ktx2MipmapFilter::Gaussian => ctt::MipmapFilter::Gaussian,
        Ktx2MipmapFilter::Lanczos3 => ctt::MipmapFilter::Lanczos3,
    };
    let generate_mips = ktx2.mipmap
        && (ktx2.mipmap_modes.is_empty() || ktx2.mipmap_modes.contains(&mode));

    if mode == RenderMode::Foliage {
        let mips = if generate_mips {
            build_rgba8_mips(
                width as usize,
                height as usize,
                owned_bytes,
                true,
                false,
                false,
                ktx2.mipmap_count,
            )
        } else {
            vec![(owned_bytes, width, height)]
        };
        let bin_bytes = encode_foliage_bin(&mips);
        let bin_path = output_path.with_extension("bin");
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(bin_path)?;
        f.write_all(&bin_bytes)?;
        return Ok(());
    }

    let bytes = if generate_mips {
        let mips = match mode {
            RenderMode::Albedo => build_rgba8_mips(
                width as usize,
                height as usize,
                owned_bytes,
                false,
                true,
                true,
                ktx2.mipmap_count,
            ),
            RenderMode::WorldY => {
                let u16s: Vec<u16> = owned_bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                build_r16_max_mips(width as usize, height as usize, u16s, ktx2.mipmap_count)
            }
            RenderMode::Normals => {
                let u16s: Vec<u16> = owned_bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                build_rgba16_mips(width as usize, height as usize, u16s, ktx2.mipmap_count)
            }
            RenderMode::Foliage => build_rgba8_mips(
                width as usize,
                height as usize,
                owned_bytes,
                true,
                false,
                false,
                ktx2.mipmap_count,
            ),
            RenderMode::Shadow | RenderMode::BiomeMask => build_rgba8_mips(
                width as usize,
                height as usize,
                owned_bytes,
                false,
                false,
                false,
                ktx2.mipmap_count,
            ),
        };
        let surfaces: Vec<ctt::SurfaceRef<'_>> = mips
            .iter()
            .map(|(data, w, h)| ctt::SurfaceRef {
                data,
                width: *w,
                height: *h,
                depth: 1,
                stride: (*w) * (stride / width),
                slice_stride: 0,
            })
            .collect();
        let ctt_image = ctt::ImageRef {
            surfaces: vec![surfaces],
            kind: ctt::TextureKind::Texture2D,
            desc: ctt::FormatDesc {
                format,
                color_space,
                alpha,
            },
        };
        let output = ctt::convert(
            ctt_image,
            ctt::ConvertSettings {
                format: Some(target_format),
                container,
                allow_discarding_alpha: true,
                ..Default::default()
            },
        )?;
        let ctt::PipelineOutput::Encoded(bytes) = output else {
            return Err("ctt did not produce encoded KTX2 bytes".into());
        };
        bytes
    } else {
        let surface = ctt::SurfaceRef {
            data: &owned_bytes,
            width,
            height,
            depth: 1,
            stride,
            slice_stride: 0,
        };
        let ctt_image = ctt::ImageRef {
            surfaces: vec![vec![surface]],
            kind: ctt::TextureKind::Texture2D,
            desc: ctt::FormatDesc {
                format,
                color_space,
                alpha,
            },
        };
        let output = ctt::convert(
            ctt_image,
            ctt::ConvertSettings {
                format: Some(target_format),
                container,
                allow_discarding_alpha: true,
                mipmap: generate_mips,
                mipmap_count: generate_mips.then_some(ktx2.mipmap_count).flatten(),
                mipmap_filter,
                ..Default::default()
            },
        )?;
        let ctt::PipelineOutput::Encoded(bytes) = output else {
            return Err("ctt did not produce encoded KTX2 bytes".into());
        };
        bytes
    };

    let mut f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(output_path)?;
    f.write_all(&bytes)?;
    Ok(())
}

fn save_png(
    raw_bytes: &[u8],
    width: u32,
    height: u32,
    is_rgba16f: bool,
    output_path: &Path,
    mode: RenderMode,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let dynamic = if is_rgba16f {
        if mode == RenderMode::WorldY {
            let mut pixels = Vec::with_capacity((width as usize) * (height as usize));
            for px in raw_bytes.chunks_exact(8) {
                let a = f16_bytes_to_u16(&px[6..8]);
                pixels.push(if a == 0 { 0 } else { f16_bytes_to_u16(&px[0..2]) });
            }
            let buf = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_raw(
                width, height, pixels,
            )
            .ok_or("failed to build Luma16 buffer")?;
            image::DynamicImage::ImageLuma16(buf)
        } else {
            let mut pixels = Vec::with_capacity((width as usize) * (height as usize) * 4);
            for chunk in raw_bytes.chunks_exact(2) {
                pixels.push(f16_bytes_to_u16(chunk));
            }
            let buf = image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::from_raw(
                width, height, pixels,
            )
            .ok_or("failed to build Rgba16 buffer")?;
            image::DynamicImage::ImageRgba16(buf)
        }
    } else {
        let buf = image::ImageBuffer::<image::Rgba<u8>, Vec<u8>>::from_raw(
            width,
            height,
            raw_bytes.to_vec(),
        )
        .ok_or("failed to build Rgba8 buffer")?;
        image::DynamicImage::ImageRgba8(buf)
    };

    let mut f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(output_path)?;
    dynamic.write_to(&mut f, image::ImageFormat::Png)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Vulkano helpers
// ---------------------------------------------------------------------------

fn create_headless_device() -> (Arc<Device>, Arc<Queue>) {
    let library = unsafe { VulkanLibrary::new() }.expect("Vulkan library not found");
    let instance = Instance::new(&library, &InstanceCreateInfo::default())
        .expect("Failed to create Vulkan instance");

    let physical_device = instance
        .enumerate_physical_devices()
        .expect("Failed to enumerate Vulkan devices")
        .into_iter()
        .next()
        .expect("No Vulkan physical device found");

    let queue_family_index = physical_device
        .queue_family_properties()
        .iter()
        .position(|q| q.queue_flags.contains(QueueFlags::GRAPHICS))
        .expect("No graphics queue family") as u32;

    let features = DeviceFeatures {
        dynamic_rendering: true,
        ..Default::default()
    };
    let (device, queues) = Device::new(
        &physical_device,
        &DeviceCreateInfo {
            queue_create_infos: &[QueueCreateInfo {
                queue_family_index,
                ..Default::default()
            }],
            enabled_features: &features,
            ..Default::default()
        },
    )
    .expect("Failed to create Vulkan device");

    (device, queues.into_iter().next().unwrap())
}

fn upload_rgba_texture(
    queue: &Arc<Queue>,
    mem: &Arc<StandardMemoryAllocator>,
    cmd_alloc: &Arc<StandardCommandBufferAllocator>,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Arc<ImageView> {
    upload_rgba_texture_fmt(
        queue,
        mem,
        cmd_alloc,
        width,
        height,
        rgba,
        Format::R8G8B8A8_SRGB,
    )
}

fn upload_rgba_texture_fmt(
    queue: &Arc<Queue>,
    mem: &Arc<StandardMemoryAllocator>,
    cmd_alloc: &Arc<StandardCommandBufferAllocator>,
    width: u32,
    height: u32,
    rgba: &[u8],
    format: Format,
) -> Arc<ImageView> {
    let img = Image::new(
        mem,
        &ImageCreateInfo {
            image_type: ImageType::Dim2d,
            format,
            extent: [width, height, 1],
            usage: ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED,
            ..Default::default()
        },
        &AllocationCreateInfo::default(),
    )
    .unwrap();

    let staging = Buffer::from_iter(
        mem,
        &BufferCreateInfo {
            usage: BufferUsage::TRANSFER_SRC,
            ..Default::default()
        },
        &AllocationCreateInfo {
            memory_type_filter: MemoryTypeFilter::PREFER_HOST
                | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
            ..Default::default()
        },
        rgba.iter().copied(),
    )
    .unwrap();

    let mut builder = AutoCommandBufferBuilder::primary(
        cmd_alloc.clone(),
        queue.queue_family_index(),
        CommandBufferUsage::OneTimeSubmit,
    )
    .unwrap();
    builder
        .copy_buffer_to_image(CopyBufferToImageInfo::new(staging, img.clone()))
        .unwrap();
    let cb = builder.build().unwrap();
    cb.execute(queue.clone())
        .unwrap()
        .then_signal_fence_and_flush()
        .unwrap()
        .wait(None)
        .unwrap();

    ImageView::new_default(&img).unwrap()
}

fn gltf_image_to_rgba(img: &gltf::image::Data) -> (u32, u32, Vec<u8>) {
    let (w, h) = (img.width, img.height);
    let rgba = match img.format {
        gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
        gltf::image::Format::R8G8B8 => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for rgb in img.pixels.chunks_exact(3) {
                out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
            out
        }
        gltf::image::Format::R8G8 => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for rg in img.pixels.chunks_exact(2) {
                out.extend_from_slice(&[rg[0], rg[0], rg[0], rg[1]]);
            }
            out
        }
        gltf::image::Format::R8 => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for &r in &img.pixels {
                out.extend_from_slice(&[r, r, r, 255]);
            }
            out
        }
        _ => vec![255u8; (w * h * 4) as usize],
    };
    (w, h, rgba)
}

fn load_glb(
    path: &Path,
    queue: &Arc<Queue>,
    mem: &Arc<StandardMemoryAllocator>,
    cmd_alloc: &Arc<StandardCommandBufferAllocator>,
    ds_alloc: &Arc<StandardDescriptorSetAllocator>,
    mat_layout: &Arc<DescriptorSetLayout>,
    sampler: &Arc<Sampler>,
) -> LoadedModel {
    let (doc, buffers, images) = gltf::import(path).expect("Failed to load GLB");

    let white_view = upload_rgba_texture(queue, mem, cmd_alloc, 1, 1, &[255, 255, 255, 255]);
    let black_unorm_view = upload_rgba_texture_fmt(
        queue,
        mem,
        cmd_alloc,
        1,
        1,
        &[0, 0, 0, 255],
        Format::R8G8B8A8_UNORM,
    );
    let linear_img_indices: std::collections::HashSet<usize> = doc
        .materials()
        .filter_map(|m| m.occlusion_texture().map(|t| t.texture().source().index()))
        .collect();
    let tex_views: Vec<Arc<ImageView>> = images
        .iter()
        .enumerate()
        .map(|(idx, img)| {
            let (w, h, rgba) = gltf_image_to_rgba(img);
            let fmt = if linear_img_indices.contains(&idx) {
                Format::R8G8B8A8_UNORM
            } else {
                Format::R8G8B8A8_SRGB
            };
            upload_rgba_texture_fmt(queue, mem, cmd_alloc, w, h, &rgba, fmt)
        })
        .collect();

    let mut get_mat_ds =
        |tex_idx: Option<usize>, occ_idx: Option<usize>, push: DrawPush| -> Arc<DescriptorSet> {
            let view = tex_idx
                .and_then(|i| tex_views.get(i))
                .cloned()
                .unwrap_or_else(|| white_view.clone());
            let occ_view = occ_idx
                .and_then(|i| tex_views.get(i))
                .cloned()
                .unwrap_or_else(|| black_unorm_view.clone());
            let u_buf = Buffer::from_data(
                mem,
                &BufferCreateInfo {
                    usage: BufferUsage::UNIFORM_BUFFER,
                    ..Default::default()
                },
                &AllocationCreateInfo {
                    memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                        | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                    ..Default::default()
                },
                push,
            )
            .unwrap();
            let img_info = DescriptorImageInfo {
                image_view: Some(&view),
                ..Default::default()
            };
            let samp_info = DescriptorImageInfo {
                sampler: Some(sampler),
                ..Default::default()
            };
            let buf_info = DescriptorBufferInfo {
                buffer: Some(u_buf.buffer()),
                offset: u_buf.offset(),
                range: Some(u_buf.size()),
                ..Default::default()
            };
            let occ_info = DescriptorImageInfo {
                image_view: Some(&occ_view),
                ..Default::default()
            };
            DescriptorSet::new(
                ds_alloc,
                mat_layout,
                &[
                    WriteDescriptorSet::image(0, &img_info),
                    WriteDescriptorSet::image(1, &samp_info),
                    WriteDescriptorSet::buffer(2, &buf_info),
                    WriteDescriptorSet::image(3, &occ_info),
                ],
                &[],
            )
            .unwrap()
        };

    let mut primitives = Vec::new();
    let mut points = Vec::new();
    let mut min_pt = [f32::INFINITY; 3];
    let mut max_pt = [f32::NEG_INFINITY; 3];

    fn visit_node(
        node: gltf::Node,
        parent: [[f32; 4]; 4],
        buffers: &[gltf::buffer::Data],
        mem: &Arc<StandardMemoryAllocator>,
        get_mat_ds: &mut impl FnMut(Option<usize>, Option<usize>, DrawPush) -> Arc<DescriptorSet>,
        primitives: &mut Vec<GpuPrimitive>,
        points: &mut Vec<[f32; 3]>,
        min_pt: &mut [f32; 3],
        max_pt: &mut [f32; 3],
    ) {
        let local = node.transform().matrix();
        let world = mat4_mul(parent, local);
        let normal_mat = mat3_inv_transpose(world);

        if let Some(mesh) = node.mesh() {
            for prim in mesh.primitives() {
                let reader = prim.reader(|b| Some(&buffers[b.index()]));
                let Some(pos_iter) = reader.read_positions() else {
                    continue;
                };
                let positions: Vec<[f32; 3]> = pos_iter.collect();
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

                for &p in &positions {
                    let wp = mat4_mul_point(world, p);
                    points.push(wp);
                    for i in 0..3 {
                        min_pt[i] = min_pt[i].min(wp[i]);
                        max_pt[i] = max_pt[i].max(wp[i]);
                    }
                }

                let vertices: Vec<MeshVertex> = positions
                    .into_iter()
                    .zip(normals)
                    .zip(uvs)
                    .zip(colors)
                    .zip(biome_weights)
                    .map(|((((position, normal), uv), color), biome_weight)| MeshVertex {
                        position,
                        normal,
                        uv,
                        color,
                        biome_weight,
                    })
                    .collect();

                let vb = Buffer::from_iter(
                    mem,
                    &BufferCreateInfo {
                        usage: BufferUsage::VERTEX_BUFFER,
                        ..Default::default()
                    },
                    &AllocationCreateInfo {
                        memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                            | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                        ..Default::default()
                    },
                    vertices,
                )
                .unwrap();

                let index_count = indices.len() as u32;
                let ib = Buffer::from_iter(
                    mem,
                    &BufferCreateInfo {
                        usage: BufferUsage::INDEX_BUFFER,
                        ..Default::default()
                    },
                    &AllocationCreateInfo {
                        memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                            | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                        ..Default::default()
                    },
                    indices,
                )
                .unwrap();

                let mat = prim.material();
                let casts_shadow = !mat.name().is_some_and(|n| n.starts_with("receiver"));
                let pbr = mat.pbr_metallic_roughness();
                let tex_idx = pbr.base_color_texture().map(|t| t.texture().source().index());
                let occ_idx = mat
                    .occlusion_texture()
                    .map(|t| t.texture().source().index());
                let is_masked = mat.alpha_mode() == GltfAlphaMode::Mask;
                let alpha_cutoff = mat.alpha_cutoff().unwrap_or(0.5);
                let mat_ds = get_mat_ds(
                    tex_idx,
                    occ_idx,
                    DrawPush {
                        model: world,
                        normal_mat_0: normal_mat[0],
                        normal_mat_1: normal_mat[1],
                        normal_mat_2: normal_mat[2],
                        base_color: pbr.base_color_factor(),
                        alpha_cutoff,
                        is_masked: u32::from(is_masked),
                        is_receiver: u32::from(!casts_shadow),
                        has_biome_mask_tex: u32::from(occ_idx.is_some()),
                    },
                );

                primitives.push(GpuPrimitive {
                    vb,
                    ib,
                    index_count,
                    double_sided: mat.double_sided(),
                    casts_shadow,
                    mat_ds,
                });
            }
        }

        for child in node.children() {
            visit_node(
                child, world, buffers, mem, get_mat_ds, primitives, points, min_pt, max_pt,
            );
        }
    }

    for scene in doc.scenes() {
        for node in scene.nodes() {
            visit_node(
                node,
                mat4_identity(),
                &buffers,
                mem,
                &mut get_mat_ds,
                &mut primitives,
                &mut points,
                &mut min_pt,
                &mut max_pt,
            );
        }
    }

    let center = if min_pt[0].is_finite() {
        mul3(add3(min_pt, max_pt), 0.5)
    } else {
        [0.0; 3]
    };
    let radius = if min_pt[0].is_finite() {
        len3(sub3(max_pt, center)).max(0.5)
    } else {
        1.0
    };

    LoadedModel {
        primitives,
        points,
        center,
        radius,
    }
}

fn create_pipeline(
    device: &Arc<Device>,
    layout: &Arc<PipelineLayout>,
    shader_mod: &Arc<ShaderModule>,
    vs_entry: &str,
    fs_entry: &str,
    color_format: Option<Format>,
    cull_mode: CullMode,
    blend: Option<ColorBlendAttachmentState>,
) -> Arc<GraphicsPipeline> {
    let vs = shader_mod.entry_point(vs_entry).unwrap();
    let fs = shader_mod.entry_point(fs_entry).unwrap();
    let vertex_input_state = MeshVertex::per_vertex().definition(&vs).unwrap();

    let stages = [
        PipelineShaderStageCreateInfo::new(&vs),
        PipelineShaderStageCreateInfo::new(&fs),
    ];

    let color_formats: Vec<Option<Format>> = color_format.into_iter().map(Some).collect();
    let subpass = PipelineRenderingCreateInfo {
        color_attachment_formats: &color_formats,
        depth_attachment_format: Some(Format::D32_SFLOAT),
        ..Default::default()
    };

    let attachments = [blend.unwrap_or_default()];
    let color_blend_state = color_format.map(|_| ColorBlendState {
        attachments: &attachments,
        ..Default::default()
    });

    GraphicsPipeline::new(
        device,
        None,
        &GraphicsPipelineCreateInfo {
            stages: &stages,
            vertex_input_state: Some(&vertex_input_state),
            input_assembly_state: Some(&InputAssemblyState::default()),
            viewport_state: Some(&Default::default()),
            rasterization_state: Some(&RasterizationState {
                cull_mode,
                front_face: FrontFace::CounterClockwise,
                ..Default::default()
            }),
            multisample_state: Some(&MultisampleState::default()),
            depth_stencil_state: Some(&DepthStencilState {
                depth: Some(DepthState::simple()),
                ..Default::default()
            }),
            color_blend_state: color_blend_state.as_ref(),
            dynamic_state: &[DynamicState::Viewport],
            subpass: Some((&subpass).into()),
            ..GraphicsPipelineCreateInfo::new(layout)
        },
    )
    .unwrap()
}

fn main() {
    run_baker(CliArgs::parse());
}

fn run_baker(args: CliArgs) {
    let views = if args.view.is_empty() {
        vec![ViewSpec {
            name: "front".to_string(),
            angle: Angle {
                yaw_deg: 0.0,
                pitch_deg: 0.0,
            },
        }]
    } else {
        args.view
    };
    let lights = if args.light.is_empty() {
        vec![LightSpec {
            name: "default".to_string(),
            angle: Angle {
                yaw_deg: 33.69,
                pitch_deg: 48.19,
            },
        }]
    } else {
        args.light
            .into_iter()
            .map(|l| LightSpec {
                name: format!("{},{}", l.0.yaw_deg, l.0.pitch_deg),
                angle: l.0,
            })
            .collect()
    };
    let modes = if args.mode.is_empty() {
        vec![RenderMode::Albedo]
    } else {
        args.mode
    };
    if modes.contains(&RenderMode::Foliage) && args.impostor.is_none() {
        CliArgs::command()
            .error(
                ErrorKind::MissingRequiredArgument,
                "--mode foliage requires --impostor <IMPOSTOR.GLB>",
            )
            .exit();
    }
    let mut passes = if let Some(out) = &args.output {
        resolve_passes(out, &views, &lights, &modes)
    } else {
        Vec::new()
    };
    if args.sun_out.is_some() {
        let sun_angle = args
            .sun_view
            .as_ref()
            .map(|v| v.angle)
            .unwrap_or(views[0].angle);
        for sun_rel in 0..6 {
            passes.push(RenderPassSpec {
                view: sun_angle,
                light: lights[0].angle,
                mode: RenderMode::WorldY,
                output: PathBuf::new(),
                sun_rel: Some(sun_rel),
            });
        }
    }
    let ktx2_opts = Ktx2Options {
        format: args.ktx2_format,
        zstd: args.zstd,
        mipmap: args.mipmap || args.mipmap_count.is_some() || !args.mipmap_mode.is_empty(),
        mipmap_modes: args.mipmap_mode,
        mipmap_count: args.mipmap_count,
        mipmap_filter: args.mipmap_filter,
    };

    let (device, queue) = create_headless_device();
    let mem = Arc::new(StandardMemoryAllocator::new(&device, &Default::default()));
    let cmd_alloc = Arc::new(StandardCommandBufferAllocator::new(
        &device,
        &Default::default(),
    ));
    let ds_alloc = Arc::new(StandardDescriptorSetAllocator::new(
        &device,
        &Default::default(),
    ));

    let tex_sampler = Sampler::new(
        &device,
        &SamplerCreateInfo {
            mag_filter: Filter::Linear,
            min_filter: Filter::Linear,
            address_mode: [SamplerAddressMode::Repeat; 3],
            ..Default::default()
        },
    )
    .unwrap();

    let shadow_sampler = Sampler::new(
        &device,
        &SamplerCreateInfo {
            mag_filter: Filter::Linear,
            min_filter: Filter::Linear,
            compare: Some(CompareOp::LessOrEqual),
            address_mode: [SamplerAddressMode::ClampToEdge; 3],
            ..Default::default()
        },
    )
    .unwrap();

    // Descriptor set 0: PassUniforms + shadow_map + shadow_sampler
    let pass_bindings = [
        DescriptorSetLayoutBinding {
            binding: 0,
            stages: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
            ..DescriptorSetLayoutBinding::new(DescriptorType::UniformBuffer)
        },
        DescriptorSetLayoutBinding {
            binding: 1,
            stages: ShaderStages::FRAGMENT,
            ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage)
        },
        DescriptorSetLayoutBinding {
            binding: 2,
            stages: ShaderStages::FRAGMENT,
            ..DescriptorSetLayoutBinding::new(DescriptorType::Sampler)
        },
    ];
    let pass_layout = DescriptorSetLayout::new(
        &device,
        &DescriptorSetLayoutCreateInfo {
            bindings: &pass_bindings,
            ..Default::default()
        },
    )
    .unwrap();

    // Descriptor set 1: base_color_tex + base_color_sampler + DrawPush uniform
    let mat_bindings = [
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
            stages: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
            ..DescriptorSetLayoutBinding::new(DescriptorType::UniformBuffer)
        },
        DescriptorSetLayoutBinding {
            binding: 3,
            stages: ShaderStages::FRAGMENT,
            ..DescriptorSetLayoutBinding::new(DescriptorType::SampledImage)
        },
    ];
    let mat_layout = DescriptorSetLayout::new(
        &device,
        &DescriptorSetLayoutCreateInfo {
            bindings: &mat_bindings,
            ..Default::default()
        },
    )
    .unwrap();

    let pipeline_layout = PipelineLayout::new(
        &device,
        &PipelineLayoutCreateInfo {
            set_layouts: &[&pass_layout, &mat_layout],
            ..Default::default()
        },
    )
    .unwrap();

    let spv_words = bytes_to_words(BAKER_SPV).unwrap();
    let shader_mod =
        unsafe { ShaderModule::new(&device, &ShaderModuleCreateInfo::new(&spv_words)) }.unwrap();

    let alpha_blend = ColorBlendAttachmentState {
        blend: Some(AttachmentBlend {
            src_color_blend_factor: BlendFactor::SrcAlpha,
            dst_color_blend_factor: BlendFactor::OneMinusSrcAlpha,
            color_blend_op: BlendOp::Add,
            src_alpha_blend_factor: BlendFactor::One,
            dst_alpha_blend_factor: BlendFactor::OneMinusSrcAlpha,
            alpha_blend_op: BlendOp::Add,
        }),
        ..Default::default()
    };

    // Pipelines: [back_cull, no_cull]
    let pipe_albedo = [
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_albedo",
            Some(Format::R8G8B8A8_SRGB),
            CullMode::Back,
            Some(alpha_blend.clone()),
        ),
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_albedo",
            Some(Format::R8G8B8A8_SRGB),
            CullMode::None,
            Some(alpha_blend.clone()),
        ),
    ];
    let pipe_normals = [
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_normals",
            Some(Format::R16G16B16A16_SFLOAT),
            CullMode::Back,
            None,
        ),
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_normals",
            Some(Format::R16G16B16A16_SFLOAT),
            CullMode::None,
            None,
        ),
    ];
    let pipe_world_y = [
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_world_y",
            Some(Format::R16G16B16A16_SFLOAT),
            CullMode::Back,
            None,
        ),
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_world_y",
            Some(Format::R16G16B16A16_SFLOAT),
            CullMode::None,
            None,
        ),
    ];
    let pipe_shadow = [
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_shadow",
            Some(Format::R8G8B8A8_UNORM),
            CullMode::Back,
            None,
        ),
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_shadow",
            Some(Format::R8G8B8A8_UNORM),
            CullMode::None,
            None,
        ),
    ];
    let pipe_shadow_depth = [
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_shadow_depth",
            None,
            CullMode::Back,
            None,
        ),
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_shadow_depth",
            None,
            CullMode::None,
            None,
        ),
    ];
    let pipe_receiver_mask = [
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_receiver_mask",
            Some(Format::R8_UNORM),
            CullMode::Back,
            None,
        ),
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_receiver_mask",
            Some(Format::R8_UNORM),
            CullMode::None,
            None,
        ),
    ];
    let pipe_biome_mask = [
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_biome_mask",
            Some(Format::R8G8B8A8_UNORM),
            CullMode::Back,
            None,
        ),
        create_pipeline(
            &device,
            &pipeline_layout,
            &shader_mod,
            "vs_main",
            "fs_biome_mask",
            Some(Format::R8G8B8A8_UNORM),
            CullMode::None,
            None,
        ),
    ];

    let model = load_glb(
        &args.model,
        &queue,
        &mem,
        &cmd_alloc,
        &ds_alloc,
        &mat_layout,
        &tex_sampler,
    );
    let impostor_model = if modes.contains(&RenderMode::Foliage) {
        args.impostor.as_ref().map(|path| {
            load_glb(
                path,
                &queue,
                &mem,
                &cmd_alloc,
                &ds_alloc,
                &mat_layout,
                &tex_sampler,
            )
        })
    } else {
        None
    };

    // Pre-render shadow map per unique light angle
    let mut shadow_maps: HashMap<(u32, u32), (Arc<ImageView>, [[f32; 4]; 4])> = HashMap::new();
    let dummy_shadow_img = Image::new(
        &mem,
        &ImageCreateInfo {
            image_type: ImageType::Dim2d,
            format: Format::D32_SFLOAT,
            extent: [1, 1, 1],
            usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
            ..Default::default()
        },
        &AllocationCreateInfo::default(),
    )
    .unwrap();
    let dummy_shadow_view = ImageView::new_default(&dummy_shadow_img).unwrap();

    for pass in &passes {
        if pass.mode != RenderMode::Shadow {
            continue;
        }
        let key = (pass.light.yaw_deg.to_bits(), pass.light.pitch_deg.to_bits());
        if shadow_maps.contains_key(&key) {
            continue;
        }

        let light_rot = pass.light.rotation();
        let light_dist = model.radius * 3.0;
        let light_eye = add3(model.center, light_rot.rotate_vec3([0.0, 0.0, light_dist]));
        let light_extent = model.radius * 2.4;
        let light_vp = ortho_view_proj(
            light_eye,
            light_rot,
            light_extent,
            light_extent,
            0.05,
            model.radius * 6.0,
        );

        let depth_img = Image::new(
            &mem,
            &ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: Format::D32_SFLOAT,
                extent: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1],
                usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::SAMPLED,
                ..Default::default()
            },
            &AllocationCreateInfo::default(),
        )
        .unwrap();
        let depth_view = ImageView::new_default(&depth_img).unwrap();

        let u_buf = Buffer::from_data(
            &mem,
            &BufferCreateInfo {
                usage: BufferUsage::UNIFORM_BUFFER,
                ..Default::default()
            },
            &AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            PassUniforms {
                view_proj: light_vp,
                light_view_proj: light_vp,
                light_dir: [0.0, 1.0, 0.0, 0.0],
                view_right: [1.0, 0.0, 0.0, 0.0],
                view_up: [0.0, 1.0, 0.0, 0.0],
                view_fwd: [0.0, 0.0, 1.0, 0.0],
                world_y_scale: args.world_y_scale.or(args.scale).unwrap_or(1.0),
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            },
        )
        .unwrap();
        let u_info = DescriptorBufferInfo {
            buffer: Some(u_buf.buffer()),
            offset: u_buf.offset(),
            range: Some(u_buf.size()),
            ..Default::default()
        };
        let shadow_img_info = DescriptorImageInfo {
            image_view: Some(&dummy_shadow_view),
            ..Default::default()
        };
        let shadow_samp_info = DescriptorImageInfo {
            sampler: Some(&shadow_sampler),
            ..Default::default()
        };
        let pass_ds = DescriptorSet::new(
            &ds_alloc,
            &pass_layout,
            &[
                WriteDescriptorSet::buffer(0, &u_info),
                WriteDescriptorSet::image(1, &shadow_img_info),
                WriteDescriptorSet::image(2, &shadow_samp_info),
            ],
            &[],
        )
        .unwrap();

        let mut builder = AutoCommandBufferBuilder::primary(
            cmd_alloc.clone(),
            queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();
        builder
            .begin_rendering(RenderingInfo {
                depth_attachment: Some(RenderingAttachmentInfo {
                    load_op: AttachmentLoadOp::Clear,
                    store_op: AttachmentStoreOp::Store,
                    clear_value: Some(1.0f32.into()),
                    ..RenderingAttachmentInfo::new(depth_view.clone())
                }),
                ..Default::default()
            })
            .unwrap()
            .set_viewport(
                0,
                [Viewport {
                    offset: [0.0, SHADOW_MAP_SIZE as f32],
                    extent: [SHADOW_MAP_SIZE as f32, -(SHADOW_MAP_SIZE as f32)],
                    min_depth: 0.0,
                    max_depth: 1.0,
                }]
                .into_iter()
                .collect(),
            )
            .unwrap();

        for prim in &model.primitives {
            let pipe = &pipe_shadow_depth[usize::from(prim.double_sided)];
            builder
                .bind_pipeline_graphics(pipe.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Graphics,
                    pipeline_layout.clone(),
                    0,
                    vec![pass_ds.clone(), prim.mat_ds.clone()],
                )
                .unwrap()
                .bind_vertex_buffers(0, prim.vb.clone())
                .unwrap()
                .bind_index_buffer(IndexBuffer::U32(prim.ib.clone()))
                .unwrap();
            unsafe {
                builder.draw_indexed(prim.index_count, 1, 0, 0, 0).unwrap();
            }
        }
        builder.end_rendering().unwrap();
        let cb = builder.build().unwrap();
        cb.execute(queue.clone())
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap()
            .wait(None)
            .unwrap();

        shadow_maps.insert(key, (depth_view, light_vp));
    }

    let pool = SavePool::new();

    // Render every pass
    let mut receiver_masks: HashMap<(u32, u32), Arc<Vec<bool>>> = HashMap::new();
    for pass in &passes {
        let view_rot = if let Some(sun_rel) = pass.sun_rel {
            let theta = (sun_rel as f32) * std::f32::consts::FRAC_PI_3;
            Quat::from_rotation_y(theta).mul(pass.view.rotation())
        } else {
            pass.view.rotation()
        };
        let pass_res = if pass.sun_rel.is_some() {
            args.sun_resolution.unwrap_or(args.resolution)
        } else {
            args.resolution
        };
        let fit = compute_ortho_fit(&model.points, view_rot, pass_res, args.scale, args.tight_fit);

        let distance = model.radius * 4.0 + 10.0;
        let center_vz = view_rot.inverse().rotate_vec3(model.center)[2];
        let target = view_rot.rotate_vec3([fit.center_vx, fit.center_vy, center_vz]);
        let eye = add3(target, view_rot.rotate_vec3([0.0, 0.0, distance]));
        let far = (distance + model.radius * 2.0).max(1000.0);
        let view_proj = ortho_view_proj(
            eye,
            view_rot,
            fit.exact_world_width,
            fit.exact_world_height,
            0.05,
            far,
        );

        let (shadow_view, light_vp) = if pass.mode == RenderMode::Shadow {
            let key = (pass.light.yaw_deg.to_bits(), pass.light.pitch_deg.to_bits());
            let (v, m) = &shadow_maps[&key];
            (v.clone(), *m)
        } else {
            (dummy_shadow_view.clone(), mat4_identity())
        };

        let view_right = view_rot.rotate_vec3([1.0, 0.0, 0.0]);
        let view_up = view_rot.rotate_vec3([0.0, 1.0, 0.0]);
        let view_fwd = view_rot.rotate_vec3([0.0, 0.0, 1.0]);
        let light_dir = norm3(pass.light.rotation().rotate_vec3([0.0, 0.0, 1.0]));
        let u_buf = Buffer::from_data(
            &mem,
            &BufferCreateInfo {
                usage: BufferUsage::UNIFORM_BUFFER,
                ..Default::default()
            },
            &AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
                    | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            PassUniforms {
                view_proj,
                light_view_proj: light_vp,
                light_dir: [light_dir[0], light_dir[1], light_dir[2], 0.0],
                view_right: [view_right[0], view_right[1], view_right[2], 0.0],
                view_up: [view_up[0], view_up[1], view_up[2], 0.0],
                view_fwd: [view_fwd[0], view_fwd[1], view_fwd[2], 0.0],
                world_y_scale: args.world_y_scale.or(args.scale).unwrap_or(1.0),
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            },
        )
        .unwrap();
        let u_info = DescriptorBufferInfo {
            buffer: Some(u_buf.buffer()),
            offset: u_buf.offset(),
            range: Some(u_buf.size()),
            ..Default::default()
        };
        let shadow_img_info = DescriptorImageInfo {
            image_view: Some(&shadow_view),
            ..Default::default()
        };
        let shadow_samp_info = DescriptorImageInfo {
            sampler: Some(&shadow_sampler),
            ..Default::default()
        };
        let pass_ds = DescriptorSet::new(
            &ds_alloc,
            &pass_layout,
            &[
                WriteDescriptorSet::buffer(0, &u_info),
                WriteDescriptorSet::image(1, &shadow_img_info),
                WriteDescriptorSet::image(2, &shadow_samp_info),
            ],
            &[],
        )
        .unwrap();

        if pass.mode == RenderMode::Foliage {
            let imp = impostor_model
                .as_ref()
                .expect("impostor model required for foliage mode");
            let depth_bytes_len = (fit.width as usize) * (fit.height as usize) * 4;
            let render_depth = |m: &LoadedModel| -> Vec<u8> {
                let d_img = Image::new(
                    &mem,
                    &ImageCreateInfo {
                        image_type: ImageType::Dim2d,
                        format: Format::D32_SFLOAT,
                        extent: [fit.width, fit.height, 1],
                        usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::TRANSFER_SRC,
                        ..Default::default()
                    },
                    &AllocationCreateInfo::default(),
                )
                .unwrap();
                let d_view = ImageView::new_default(&d_img).unwrap();
                let d_buf = Buffer::new_slice::<u8>(
                    &mem,
                    &BufferCreateInfo {
                        usage: BufferUsage::TRANSFER_DST,
                        ..Default::default()
                    },
                    &AllocationCreateInfo {
                        memory_type_filter: MemoryTypeFilter::PREFER_HOST
                            | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                        ..Default::default()
                    },
                    depth_bytes_len as u64,
                )
                .unwrap();

                let mut builder = AutoCommandBufferBuilder::primary(
                    cmd_alloc.clone(),
                    queue.queue_family_index(),
                    CommandBufferUsage::OneTimeSubmit,
                )
                .unwrap();
                builder
                    .begin_rendering(RenderingInfo {
                        depth_attachment: Some(RenderingAttachmentInfo {
                            load_op: AttachmentLoadOp::Clear,
                            store_op: AttachmentStoreOp::Store,
                            clear_value: Some(1.0f32.into()),
                            ..RenderingAttachmentInfo::new(d_view)
                        }),
                        ..Default::default()
                    })
                    .unwrap()
                    .set_viewport(
                        0,
                        [Viewport {
                            offset: [0.0, fit.height as f32],
                            extent: [fit.width as f32, -(fit.height as f32)],
                            min_depth: 0.0,
                            max_depth: 1.0,
                        }]
                        .into_iter()
                        .collect(),
                    )
                    .unwrap();

                for prim in &m.primitives {
                    if pass.sun_rel.is_some() && !prim.casts_shadow {
                        continue;
                    }
                    let pipe = &pipe_shadow_depth[usize::from(prim.double_sided)];
                    builder
                        .bind_pipeline_graphics(pipe.clone())
                        .unwrap()
                        .bind_descriptor_sets(
                            PipelineBindPoint::Graphics,
                            pipeline_layout.clone(),
                            0,
                            vec![pass_ds.clone(), prim.mat_ds.clone()],
                        )
                        .unwrap()
                        .bind_vertex_buffers(0, prim.vb.clone())
                        .unwrap()
                        .bind_index_buffer(IndexBuffer::U32(prim.ib.clone()))
                        .unwrap();
                    unsafe {
                        builder.draw_indexed(prim.index_count, 1, 0, 0, 0).unwrap();
                    }
                }
                builder
                    .end_rendering()
                    .unwrap()
                    .copy_image_to_buffer(CopyImageToBufferInfo::new(d_img, d_buf.clone()))
                    .unwrap();

                let cb = builder.build().unwrap();
                cb.execute(queue.clone())
                    .unwrap()
                    .then_signal_fence_and_flush()
                    .unwrap()
                    .wait(None)
                    .unwrap();
                d_buf.read().unwrap().to_vec()
            };

            let full_depth = render_depth(&model);
            let imp_depth = render_depth(imp);
            let mut bytes = Vec::with_capacity(depth_bytes_len);
            for (f_chunk, i_chunk) in full_depth.chunks_exact(4).zip(imp_depth.chunks_exact(4)) {
                let fz = f32::from_le_bytes(f_chunk.try_into().unwrap());
                let iz = f32::from_le_bytes(i_chunk.try_into().unwrap());
                let is_foliage = fz < 0.99999 && (iz >= 0.99999 || fz < iz - 5e-6);
                let v = if is_foliage { 255u8 } else { 0u8 };
                bytes.extend_from_slice(&[v, v, v, 255]);
            }
            pool.submit(SaveKind::Pass {
                bytes,
                width: fit.width,
                height: fit.height,
                is_rgba16f: false,
                output: pass.output.clone(),
                mode: pass.mode,
                ktx2: ktx2_opts.clone(),
                meta: (
                    fit.width,
                    fit.height,
                    fit.base_resolution,
                    fit.center_offset_px,
                ),
                receiver_mask: None,
            });
            continue;
        }

        let view_key = (pass.view.yaw_deg.to_bits(), pass.view.pitch_deg.to_bits());
        let receiver_mask = if pass.sun_rel.is_none() {
            Some(
                if let Some(existing) = receiver_masks.get(&view_key) {
                    existing.clone()
                } else {
                    let mask_img = Image::new(
                        &mem,
                        &ImageCreateInfo {
                            image_type: ImageType::Dim2d,
                            format: Format::R8_UNORM,
                            extent: [fit.width, fit.height, 1],
                            usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_SRC,
                            ..Default::default()
                        },
                        &AllocationCreateInfo::default(),
                    )
                    .unwrap();
                    let mask_view = ImageView::new_default(&mask_img).unwrap();
                    let mask_depth_img = Image::new(
                        &mem,
                        &ImageCreateInfo {
                            image_type: ImageType::Dim2d,
                            format: Format::D32_SFLOAT,
                            extent: [fit.width, fit.height, 1],
                            usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT,
                            ..Default::default()
                        },
                        &AllocationCreateInfo::default(),
                    )
                    .unwrap();
                    let mask_depth_view = ImageView::new_default(&mask_depth_img).unwrap();
                    let mask_readback = Buffer::new_slice::<u8>(
                        &mem,
                        &BufferCreateInfo {
                            usage: BufferUsage::TRANSFER_DST,
                            ..Default::default()
                        },
                        &AllocationCreateInfo {
                            memory_type_filter: MemoryTypeFilter::PREFER_HOST
                                | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                            ..Default::default()
                        },
                        (fit.width as u64) * (fit.height as u64),
                    )
                    .unwrap();

                    let mut mb = AutoCommandBufferBuilder::primary(
                        cmd_alloc.clone(),
                        queue.queue_family_index(),
                        CommandBufferUsage::OneTimeSubmit,
                    )
                    .unwrap();
                    mb.begin_rendering(RenderingInfo {
                        color_attachments: vec![Some(RenderingAttachmentInfo {
                            load_op: AttachmentLoadOp::Clear,
                            store_op: AttachmentStoreOp::Store,
                            clear_value: Some([0.0f32, 0.0, 0.0, 0.0].into()),
                            ..RenderingAttachmentInfo::new(mask_view)
                        })],
                        depth_attachment: Some(RenderingAttachmentInfo {
                            load_op: AttachmentLoadOp::Clear,
                            store_op: AttachmentStoreOp::DontCare,
                            clear_value: Some(1.0f32.into()),
                            ..RenderingAttachmentInfo::new(mask_depth_view)
                        }),
                        ..Default::default()
                    })
                    .unwrap()
                    .set_viewport(
                        0,
                        [Viewport {
                            offset: [0.0, fit.height as f32],
                            extent: [fit.width as f32, -(fit.height as f32)],
                            min_depth: 0.0,
                            max_depth: 1.0,
                        }]
                        .into_iter()
                        .collect(),
                    )
                    .unwrap();
                    for prim in &model.primitives {
                        let pipe = &pipe_receiver_mask[usize::from(prim.double_sided)];
                        mb.bind_pipeline_graphics(pipe.clone())
                            .unwrap()
                            .bind_descriptor_sets(
                                PipelineBindPoint::Graphics,
                                pipeline_layout.clone(),
                                0,
                                vec![pass_ds.clone(), prim.mat_ds.clone()],
                            )
                            .unwrap()
                            .bind_vertex_buffers(0, prim.vb.clone())
                            .unwrap()
                            .bind_index_buffer(IndexBuffer::U32(prim.ib.clone()))
                            .unwrap();
                        unsafe {
                            mb.draw_indexed(prim.index_count, 1, 0, 0, 0).unwrap();
                        }
                    }
                    mb.end_rendering()
                        .unwrap()
                        .copy_image_to_buffer(CopyImageToBufferInfo::new(
                            mask_img,
                            mask_readback.clone(),
                        ))
                        .unwrap();
                    mb.build()
                        .unwrap()
                        .execute(queue.clone())
                        .unwrap()
                        .then_signal_fence_and_flush()
                        .unwrap()
                        .wait(None)
                        .unwrap();

                    let mask_vec: Arc<Vec<bool>> = Arc::new(
                        mask_readback
                            .read()
                            .unwrap()
                            .iter()
                            .map(|&v| v > 127)
                            .collect(),
                    );
                    receiver_masks.insert(view_key, mask_vec.clone());
                    mask_vec
                },
            )
        } else {
            None
        };

        let (color_fmt, is_rgba16f, pipes, clear_rgba) = match pass.mode {
            RenderMode::Albedo => (
                Format::R8G8B8A8_SRGB,
                false,
                &pipe_albedo,
                [0.01938f32, 0.01938, 0.02732, 0.0],
            ),
            RenderMode::Normals => (
                Format::R16G16B16A16_SFLOAT,
                true,
                &pipe_normals,
                [0.15f32, 0.15, 0.18, 0.0],
            ),
            RenderMode::WorldY => (
                Format::R16G16B16A16_SFLOAT,
                true,
                &pipe_world_y,
                [0.0f32, 0.0, 0.0, 0.0],
            ),
            RenderMode::Shadow => (
                Format::R8G8B8A8_UNORM,
                false,
                &pipe_shadow,
                [0.15f32, 0.15, 0.18, 0.0],
            ),
            RenderMode::BiomeMask => (
                Format::R8G8B8A8_UNORM,
                false,
                &pipe_biome_mask,
                [0.0f32, 0.0, 0.0, 0.0],
            ),
            RenderMode::Foliage => unreachable!(),
        };

        let ss = if pass.sun_rel.is_some() { 2u32 } else { 1u32 };
        let render_w = fit.width * ss;
        let render_h = fit.height * ss;

        let color_img = Image::new(
            &mem,
            &ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: color_fmt,
                extent: [render_w, render_h, 1],
                usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_SRC,
                ..Default::default()
            },
            &AllocationCreateInfo::default(),
        )
        .unwrap();
        let color_view = ImageView::new_default(&color_img).unwrap();

        let depth_img = Image::new(
            &mem,
            &ImageCreateInfo {
                image_type: ImageType::Dim2d,
                format: Format::D32_SFLOAT,
                extent: [render_w, render_h, 1],
                usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT,
                ..Default::default()
            },
            &AllocationCreateInfo::default(),
        )
        .unwrap();
        let depth_view = ImageView::new_default(&depth_img).unwrap();

        let pixel_bytes = if is_rgba16f { 8usize } else { 4usize };
        let readback_len = (render_w as usize) * (render_h as usize) * pixel_bytes;
        let readback_buf = Buffer::new_slice::<u8>(
            &mem,
            &BufferCreateInfo {
                usage: BufferUsage::TRANSFER_DST,
                ..Default::default()
            },
            &AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_HOST
                    | MemoryTypeFilter::HOST_RANDOM_ACCESS,
                ..Default::default()
            },
            readback_len as u64,
        )
        .unwrap();

        let mut builder = AutoCommandBufferBuilder::primary(
            cmd_alloc.clone(),
            queue.queue_family_index(),
            CommandBufferUsage::OneTimeSubmit,
        )
        .unwrap();
        builder
            .begin_rendering(RenderingInfo {
                color_attachments: vec![Some(RenderingAttachmentInfo {
                    load_op: AttachmentLoadOp::Clear,
                    store_op: AttachmentStoreOp::Store,
                    clear_value: Some(clear_rgba.into()),
                    ..RenderingAttachmentInfo::new(color_view)
                })],
                depth_attachment: Some(RenderingAttachmentInfo {
                    load_op: AttachmentLoadOp::Clear,
                    store_op: AttachmentStoreOp::DontCare,
                    clear_value: Some(1.0f32.into()),
                    ..RenderingAttachmentInfo::new(depth_view)
                }),
                ..Default::default()
            })
            .unwrap()
            .set_viewport(
                0,
                [Viewport {
                    offset: [0.0, render_h as f32],
                    extent: [render_w as f32, -(render_h as f32)],
                    min_depth: 0.0,
                    max_depth: 1.0,
                }]
                .into_iter()
                .collect(),
            )
            .unwrap();

        for prim in &model.primitives {
            if pass.sun_rel.is_some() && !prim.casts_shadow {
                continue;
            }
            let pipe = &pipes[usize::from(prim.double_sided)];
            builder
                .bind_pipeline_graphics(pipe.clone())
                .unwrap()
                .bind_descriptor_sets(
                    PipelineBindPoint::Graphics,
                    pipeline_layout.clone(),
                    0,
                    vec![pass_ds.clone(), prim.mat_ds.clone()],
                )
                .unwrap()
                .bind_vertex_buffers(0, prim.vb.clone())
                .unwrap()
                .bind_index_buffer(IndexBuffer::U32(prim.ib.clone()))
                .unwrap();
            unsafe {
                builder.draw_indexed(prim.index_count, 1, 0, 0, 0).unwrap();
            }
        }
        builder
            .end_rendering()
            .unwrap()
            .copy_image_to_buffer(CopyImageToBufferInfo::new(
                color_img,
                readback_buf.clone(),
            ))
            .unwrap();

        let cb = builder.build().unwrap();
        cb.execute(queue.clone())
            .unwrap()
            .then_signal_fence_and_flush()
            .unwrap()
            .wait(None)
            .unwrap();

        let bytes = readback_buf.read().unwrap().to_vec();
        if let Some(sun_rel) = pass.sun_rel {
            let out_dir = args.sun_out.as_ref().expect("sun_out set");
            pool.submit(SaveKind::SunCaster {
                bytes,
                width: fit.width,
                height: fit.height,
                out_dir: out_dir.clone(),
                zstd: ktx2_opts.zstd,
                meta: (
                    fit.width,
                    fit.height,
                    fit.base_resolution,
                    fit.center_offset_px,
                ),
                sun_rel,
            });
        } else {
            pool.submit(SaveKind::Pass {
                bytes,
                width: fit.width,
                height: fit.height,
                is_rgba16f,
                output: pass.output.clone(),
                mode: pass.mode,
                ktx2: ktx2_opts.clone(),
                meta: (
                    fit.width,
                    fit.height,
                    fit.base_resolution,
                    fit.center_offset_px,
                ),
                receiver_mask,
            });
        }
    }

    if let Err(err) = pool.finish() {
        eprintln!("{err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ortho_view_proj_maps_up_to_positive_y() {
        let rot = Angle {
            yaw_deg: 0.0,
            pitch_deg: 0.0,
        }
        .rotation();
        let vp = ortho_view_proj([0.0, 0.0, 10.0], rot, 10.0, 10.0, 0.1, 100.0);
        // World +Y = +2.5 should map to positive clip.y (+0.5) for negative viewport height.
        let p = mat4_mul_point(vp, [0.0, 2.5, 0.0]);
        assert!((p[1] - 0.5).abs() < 1e-5, "expected +0.5, got {}", p[1]);
        assert!(p[2] > 0.0 && p[2] < 1.0, "depth out of [0,1]: {}", p[2]);
    }

    #[test]
    fn dilate_disk_max_matches_expected_geometry() {
        let mut src = vec![0u16; 9 * 9];
        src[4 * 9 + 4] = 50000;
        let dil = dilate_disk_max(9, 9, &src, 2);
        assert_eq!(dil[4 * 9 + 6], 50000); // dx = 2, dy = 0 (2^2 + 0^2 <= 4)
        assert_eq!(dil[5 * 9 + 5], 50000); // dx = 1, dy = 1 (1 + 1 <= 4)
        assert_eq!(dil[6 * 9 + 6], 0);     // dx = 2, dy = 2 (4 + 4 > 4)
        assert_eq!(dil[4 * 9 + 7], 0);     // dx = 3, dy = 0 (9 > 4)
    }

    #[test]
    fn dilate_receiver_edges_expands_only_receiver_alpha() {
        // 5x3 image: (0,1) is non-receiver opaque, (4,1) is receiver opaque.
        let mut rgba = vec![0u8; 5 * 3 * 4];
        rgba[5 * 4..5 * 4 + 4].copy_from_slice(&[10, 20, 30, 255]);
        rgba[9 * 4..9 * 4 + 4].copy_from_slice(&[40, 80, 120, 255]);
        let mut mask = vec![false; 15];
        mask[9] = true;

        dilate_receiver_edges(5, 3, &mut rgba, 4, 3, &mask, &[255], 1);

        // Non-receiver neighbor (1,1) = idx 6 remains transparent.
        assert_eq!(rgba[6 * 4 + 3], 0);
        // Receiver neighbor (3,1) = idx 8 becomes opaque with receiver color.
        assert_eq!(&rgba[8 * 4..8 * 4 + 4], &[40, 80, 120, 255]);
    }

    #[test]
    fn dilate_rgba_rgb_pads_transparent_without_touching_opaque() {
        let mut rgba = vec![
            0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 0,
            0, 0, 0, 0,  80, 120, 40, 255, 0, 0, 0, 0,
            0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 0,
        ];
        dilate_rgba_rgb(3, 3, &mut rgba, 1);
        for i in 0..9 {
            assert_eq!(&rgba[i * 4..i * 4 + 3], &[80, 120, 40]);
            assert_eq!(rgba[i * 4 + 3], if i == 4 { 255 } else { 0 });
        }
    }

    #[test]
    fn tile_00_none_renders_non_empty_correctly_oriented_passes() {
        let model_path = Path::new("assets/3d/tile_00_none.glb");
        if !model_path.exists() {
            return;
        }
        let tmp_dir = std::env::temp_dir().join(format!("baker_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        run_baker(CliArgs::parse_from([
            "baker",
            model_path.to_str().unwrap(),
            "--ortho",
            "--view",
            "0,45",
            "--light",
            "180,77",
            "--mode",
            "albedo",
            "--mode",
            "normals",
            "--mode",
            "world-y",
            "--mode",
            "shadow",
            "--output",
            tmp_dir.join("tile.png").to_str().unwrap(),
            "--scale",
            "1/2/6",
            "--resolution",
            "512",
        ]));

        let albedo = image::open(tmp_dir.join("tile-0,45-albedo.png"))
            .unwrap()
            .to_rgba8();
        assert_eq!(albedo.dimensions(), (560, 518));
        let opaque_count = albedo.pixels().filter(|p| p[3] > 0).count();
        assert!(opaque_count > 100_000, "albedo too empty: {opaque_count}");

        let normals = image::open(tmp_dir.join("tile-0,45-normals.png"))
            .unwrap()
            .to_rgba8();
        let (sum_b, cnt) = normals
            .pixels()
            .filter(|p| p[3] > 0)
            .fold((0u64, 0u64), |(s, c), p| (s + p[2] as u64, c + 1));
        assert!(sum_b / cnt > 128, "normals should point up on average");

        let wy = image::open(tmp_dir.join("tile-0,45-world-y.png"))
            .unwrap()
            .to_luma16();
        let max_y = wy.pixels().map(|p| p[0]).max().unwrap_or(0);
        assert!(
            max_y > 20_000 && max_y < 30_000,
            "world-y max should be ~24672 (4.53m / 12m), got {max_y}"
        );
        let (mut sum_low_y, mut cnt_low) = (0u64, 0u64);
        let (mut sum_high_y, mut cnt_high) = (0u64, 0u64);
        for (px, py, p) in wy.enumerate_pixels() {
            let _ = px;
            if p[0] > 0 && p[0] <= 2000 {
                sum_low_y += py as u64;
                cnt_low += 1;
            } else if p[0] > 10_000 {
                sum_high_y += py as u64;
                cnt_high += 1;
            }
        }
        assert!(
            cnt_low > 1000 && cnt_high > 1000,
            "expected both ground and canopy pixels: low={cnt_low}, high={cnt_high}"
        );
        let mean_low_y = sum_low_y as f64 / cnt_low as f64;
        let mean_high_y = sum_high_y as f64 / cnt_high as f64;
        assert!(
            mean_high_y < mean_low_y - 20.0,
            "baked tile is vertically flipped: canopy mean_y={mean_high_y:.1} should be above ground mean_y={mean_low_y:.1}"
        );

        let shadow = image::open(tmp_dir.join("tile-0,45-shadow.png"))
            .unwrap()
            .to_rgba8();
        let lit = shadow.pixels().filter(|p| p[3] > 0 && p[0] > 200).count();
        let dark = shadow.pixels().filter(|p| p[3] > 0 && p[0] < 50).count();
        assert!(lit > 10_000 && dark > 10_000, "shadow missing lit/dark contrast: {lit}/{dark}");

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn compute_ortho_fit_rounds_down_min_and_uses_integer_offset() {
        let points = [
            [-1.37f32, 0.13, -1.19],
            [1.41, 2.83, 1.27],
            [-0.42, 1.07, 0.93],
            [0.88, 0.31, -0.77],
        ];
        let base_resolution = 512u32;
        let ortho_scale = 1.0f32 / 12.0;
        let rotation =
            Quat::from_rotation_y(15.0f32.to_radians()).mul(Quat::from_rotation_x(-45.0f32.to_radians()));

        let fit = compute_ortho_fit(&points, rotation, base_resolution, Some(ortho_scale), false);

        assert_eq!(fit.width % 2, 0, "width must be even: {}", fit.width);
        assert_eq!(fit.height % 2, 0, "height must be even: {}", fit.height);
        assert_eq!(
            fit.center_offset_px[0].fract(),
            0.0,
            "center_offset_px[0] must be integer: {}",
            fit.center_offset_px[0]
        );
        assert_eq!(
            fit.center_offset_px[1].fract(),
            0.0,
            "center_offset_px[1] must be integer: {}",
            fit.center_offset_px[1]
        );

        let inv_rot = rotation.inverse();
        let ppu = (base_resolution as f32) * ortho_scale;
        let nom_half = 0.5 / ortho_scale;
        let mut fit_min_x = -nom_half;
        let mut fit_min_y = -nom_half;
        for &p in &points {
            let v = inv_rot.rotate_vec3(p);
            fit_min_x = fit_min_x.min(v[0]);
            fit_min_y = fit_min_y.min(v[1]);
        }
        let expected_min_px_x = (fit_min_x * ppu).floor();
        let expected_min_px_y = (fit_min_y * ppu).floor();
        let actual_min_px_x = fit.center_vx * ppu - 0.5 * fit.width as f32;
        let actual_min_px_y = fit.center_vy * ppu - 0.5 * fit.height as f32;
        assert!((actual_min_px_x - expected_min_px_x).abs() < 1e-4);
        assert!((actual_min_px_y - expected_min_px_y).abs() < 1e-4);
    }

    #[test]
    fn compute_ortho_fit_tight_fit_preserves_ppu_and_crops_to_bounds() {
        let points = [
            [-1.2f32, 0.0, -0.8],
            [1.4, 3.0, 1.1],
            [-0.3, 1.2, 0.6],
            [0.7, 2.1, -0.5],
        ];
        let base_resolution = 512u32;
        let ortho_scale = 1.0f32 / 12.0;
        let rotation =
            Quat::from_rotation_y(60.0f32.to_radians()).mul(Quat::from_rotation_x(-45.0f32.to_radians()));

        let padded = compute_ortho_fit(&points, rotation, base_resolution, Some(ortho_scale), false);
        let tight = compute_ortho_fit(&points, rotation, base_resolution, Some(ortho_scale), true);

        assert!(tight.width < padded.width, "tight width {} should be < padded {}", tight.width, padded.width);
        assert!(tight.height < padded.height, "tight height {} should be < padded {}", tight.height, padded.height);
        assert_eq!(tight.width % 2, 0, "width must be even: {}", tight.width);
        assert_eq!(tight.height % 2, 0, "height must be even: {}", tight.height);
        assert_eq!(tight.center_offset_px[0].fract(), 0.0);
        assert_eq!(tight.center_offset_px[1].fract(), 0.0);

        let inv_rot = rotation.inverse();
        let ppu = (base_resolution as f32) * ortho_scale;
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &p in &points {
            let v = inv_rot.rotate_vec3(p);
            min_x = min_x.min(v[0]);
            max_x = max_x.max(v[0]);
            min_y = min_y.min(v[1]);
            max_y = max_y.max(v[1]);
        }
        let expected_min_px_x = (min_x * ppu).floor();
        let expected_min_px_y = (min_y * ppu).floor();
        let actual_min_px_x = tight.center_vx * ppu - 0.5 * tight.width as f32;
        let actual_min_px_y = tight.center_vy * ppu - 0.5 * tight.height as f32;
        assert!((actual_min_px_x - expected_min_px_x).abs() < 1e-4);
        assert!((actual_min_px_y - expected_min_px_y).abs() < 1e-4);
        assert!((tight.exact_world_width * ppu - tight.width as f32).abs() < 1e-3);
        assert!((tight.exact_world_height * ppu - tight.height as f32).abs() < 1e-3);
        assert!(tight.exact_world_width >= max_x - min_x);
        assert!(tight.exact_world_height >= max_y - min_y);
    }

    #[test]
    fn sun_caster_mips_box_filter_coverage_and_encode_ktx2() {
        // 8x4 test grid: top-left 2x2 has 1 covered texel (cov=1.0, wy=50000) and 3 empty.
        let w = 8usize;
        let h = 4usize;
        let mut cov = vec![0.0f32; w * h];
        let mut wy = vec![0u16; w * h];
        cov[0] = 1.0;
        wy[0] = 50000;
        // Top-right 2x2 (x in 2..4, y in 0..2) has all 4 texels at 0.5 coverage, wy=30000/40000.
        for y in 0..2 {
            for x in 2..4 {
                cov[y * w + x] = 0.5;
                wy[y * w + x] = 30000;
            }
        }
        wy[3] = 40000;

        let mips = build_sun_caster_mips(w, h, cov, wy);
        assert_eq!(mips.len(), 4); // 8x4, 4x2, 2x1, 1x1
        assert_eq!((mips[0].1, mips[0].2), (8, 4));
        assert_eq!((mips[1].1, mips[1].2), (4, 2));
        assert_eq!((mips[2].1, mips[2].2), (2, 1));
        assert_eq!((mips[3].1, mips[3].2), (1, 1));

        let read_rg = |bytes: &[u8], idx: usize| -> (u16, u16) {
            let off = idx * 4;
            (
                u16::from_le_bytes([bytes[off], bytes[off + 1]]),
                u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]),
            )
        };
        // Mip 1 (4x2): (0,0) has box avg 0.25 and max wy 50000; (1,0) has box avg 0.5 and max wy 40000.
        let (c0, y0) = read_rg(&mips[1].0, 0);
        assert!((c0 as f32 / 65535.0 - 0.25).abs() < 1e-4);
        assert_eq!(y0, 50000);
        let (c1, y1) = read_rg(&mips[1].0, 1);
        assert!((c1 as f32 / 65535.0 - 0.5).abs() < 1e-4);
        assert_eq!(y1, 40000);

        // Encode into BC5 KTX2 and verify all mip levels round-trip in the KTX2 header.
        let ktx2_bytes = encode_ktx2_mips(&mips, 4, ctt::Format::R16G16_UNORM, "bc5", true)
            .expect("encode_ktx2_mips failed");
        let reader = ktx2::Reader::new(&ktx2_bytes).expect("ktx2::Reader failed");
        assert_eq!(reader.header().level_count, 4);
        assert_eq!(reader.levels().count(), 4);
    }

    #[test]
    fn albedo_mips_preserve_sparse_foliage_alpha_coverage() {
        // 4x4 image with 1 opaque pixel per 2x2 block (25% coverage).
        // Plain box averaging would drop mip 1 to 0.25 everywhere (0% >= 0.5).
        let mut rgba = vec![0u8; 4 * 4 * 4];
        for by in 0..2 {
            for bx in 0..2 {
                let idx = ((by * 2) * 4 + (bx * 2)) * 4;
                rgba[idx] = 80;
                rgba[idx + 1] = 160;
                rgba[idx + 2] = 40;
                rgba[idx + 3] = 255;
            }
        }
        let mips = build_rgba8_mips(4, 4, rgba, false, true, true, Some(3));
        assert_eq!(mips.len(), 3);
        // Mip 1 (2x2): all 4 texels should be scaled to >= 128 (~0.5 alpha) to preserve 25%+ coverage.
        assert!(mips[1].0.chunks_exact(4).all(|px| px[3] >= 128));
        // Mip 2 (1x1): scaled to >= 128 as well.
        assert!(mips[2].0[3] >= 128);
    }

    #[test]
    fn dilate_rgba16_rgb_pads_transparent_without_touching_alpha() {
        // 3x3 RGBA16_UNORM with center pixel opaque (normal = 32768, 49152, 65535, a = 65535).
        let mut bytes = vec![0u8; 3 * 3 * 8];
        let c = (1 * 3 + 1) * 8;
        bytes[c..c + 2].copy_from_slice(&32768u16.to_le_bytes());
        bytes[c + 2..c + 4].copy_from_slice(&49152u16.to_le_bytes());
        bytes[c + 4..c + 6].copy_from_slice(&65535u16.to_le_bytes());
        bytes[c + 6..c + 8].copy_from_slice(&65535u16.to_le_bytes());

        dilate_rgba16_rgb(3, 3, &mut bytes, 1);
        // Corner (0,0) gets center RGB while alpha stays 0.
        assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), 32768);
        assert_eq!(u16::from_le_bytes([bytes[2], bytes[3]]), 49152);
        assert_eq!(u16::from_le_bytes([bytes[4], bytes[5]]), 65535);
        assert_eq!(u16::from_le_bytes([bytes[6], bytes[7]]), 0);
    }
}
