#![feature(slice_from_ptr_range)]

mod renderer;
mod world;

use std::{path::Path, sync::Arc};
use renderer::{
    HexRenderer, HexTileInstance, HexTileUniforms, ShadowCasterInstance, ShadowUniforms,
};
use ui::{
    int2, run, size,
    vulkan::{default, BufferUsage, Commands, Context, Format, Image, ImageCreateInfo, ImageType, ImageUsage, ImageView},
    Event, EventContext, Result, Widget,
};
use vulkano::{
    buffer::{Buffer, BufferCreateInfo},
    command_buffer::{allocator::StandardCommandBufferAllocator, AutoCommandBufferBuilder, CommandBufferUsage, CopyImageToBufferInfo},
    descriptor_set::allocator::StandardDescriptorSetAllocator,
    device::{physical::PhysicalDeviceType, Device, DeviceCreateInfo, DeviceFeatures, QueueCreateInfo, QueueFlags},
    instance::{Instance, InstanceCreateInfo},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    sync::{self, GpuFuture},
    VulkanLibrary,
};

use world::{build_river_grid, print_used_tiles, rotate_axial_cw, HexCell};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum LightingMode {
    Albedo = 0,
    DiffuseOnly = 1,
    Shadowed = 2,
}

impl LightingMode {
    fn next(self) -> Self {
        match self {
            Self::Albedo => Self::DiffuseOnly,
            Self::DiffuseOnly => Self::Shadowed,
            Self::Shadowed => Self::Albedo,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Albedo => "albedo",
            Self::DiffuseOnly => "diffuse-only",
            Self::Shadowed => "shadowed",
        }
    }

    fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "albedo" => Ok(Self::Albedo),
            "diffuse-only" | "diffuse" => Ok(Self::DiffuseOnly),
            "shadowed" | "shadow" => Ok(Self::Shadowed),
            _ => Err(format!(
                "Invalid --mode '{s}'. Expected one of: albedo, diffuse-only, shadowed"
            )),
        }
    }
}

struct App {
    renderer: HexRenderer,
    cells: Vec<HexCell>,
    camera_offset: [f32; 2],
    zoom: f32,
    view_yaw_index: usize,
    dragging: bool,
    last_pointer: Option<int2>,
    sun_dir: [f32; 3],
    lighting_mode: LightingMode,
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn parse_yaw_degrees(s: &str) -> std::result::Result<usize, String> {
    let deg: i32 = s
        .trim()
        .parse()
        .map_err(|_| format!("Invalid --yaw '{s}'. Expected a multiple of 60 degrees (0, 60, 120, 180, 240, 300)"))?;
    if deg.rem_euclid(60) != 0 {
        return Err(format!(
            "Invalid --yaw '{s}'. Expected a multiple of 60 degrees (0, 60, 120, 180, 240, 300)"
        ));
    }
    Ok((deg.rem_euclid(360) / 60) as usize)
}

impl App {
    fn new(
        context: &Context,
        commands: &mut Commands,
        lighting_mode: LightingMode,
        view_yaw_index: usize,
    ) -> Result<Self> {
        let renderer = HexRenderer::new(context, commands, Path::new("assets/baked"))?;
        let cells = build_river_grid(4);
        // Sun at 13 deg zenith angle (77 deg elevation), matching bake.fish --light (180 + yaw, 90 - 13)
        let elev = (90.0f32 - 13.0f32).to_radians();
        let sun_dir = normalize3([0.0, elev.sin(), elev.cos()]);

        Ok(Self {
            renderer,
            cells,
            camera_offset: [0.0, 0.0],
            // Initial camera zoom must stay 1.0; frame the grid by adjusting BASE_TILE_PX instead.
            zoom: 1.0,
            view_yaw_index: view_yaw_index % 6,
            dragging: false,
            last_pointer: None,
            sun_dir,
            lighting_mode,
        })
    }

    fn rotate_view_yaw(&mut self, delta_steps: isize) {
        let step = delta_steps.rem_euclid(6) as usize;
        if step == 0 {
            return;
        }
        self.view_yaw_index = (self.view_yaw_index + step) % 6;

        // Rotate camera_offset around the ground plane so view rotation orbits the screen center.
        let sin_pitch = self.renderer.pitch.sin().max(1e-4);
        let angle = (step as f32) * std::f32::consts::FRAC_PI_3;
        let (sin_a, cos_a) = angle.sin_cos();
        let ox = self.camera_offset[0];
        let uy = self.camera_offset[1] / sin_pitch;
        self.camera_offset = [
            ox * cos_a - uy * sin_a,
            (ox * sin_a + uy * cos_a) * sin_pitch,
        ];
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
        let viewport_scale = height / 720.0;

        // Base tile width in pixels at 720p reference height (adjust this, not initial zoom, to frame the grid).
        const BASE_TILE_PX: f32 = 128.0;
        let tile_px = BASE_TILE_PX * viewport_scale * self.zoom;
        let hex_w = tile_px;
        let pitch = self.renderer.pitch;
        let sin = pitch.sin();
        let cos = pitch.cos();

        // World bounds -> [0, 1] shadow buffer UV
        let shadow_world_span = 24.0f32;
        let world_to_shadow_uv = [
            1.0 / shadow_world_span,
            1.0 / shadow_world_span,
            0.5,
            0.5,
        ];

        let shadow_uniforms = ShadowUniforms {
            world_to_shadow_uv,
            sun_dir: self.sun_dir,
            penumbra_scale: 0.08,
        };

        let tile_uniforms = HexTileUniforms {
            view_proj_scale: [2.0 / width, 2.0 / height],
            camera_offset: [
                self.camera_offset[0] * viewport_scale,
                self.camera_offset[1] * viewport_scale,
            ],
            world_to_shadow_uv,
            sun_dir: self.sun_dir,
            ambient_strength: 0.45,
            sun_color: [1.0, 0.96, 0.88],
            y_scale: tile_px * cos,
            sky_ambient: [0.55, 0.72, 0.95],
            lighting_mode: self.lighting_mode as u32,
            ground_ambient: [0.28, 0.24, 0.18],
            _pad1: 0.0,
        };

        let mut shadow_casters = Vec::with_capacity(self.cells.len());
        let mut tiles = Vec::with_capacity(self.cells.len());

        let mut view_cells: Vec<(i32, i32, &HexCell)> = self
            .cells
            .iter()
            .map(|cell| {
                let (vq, vr) = rotate_axial_cw(cell.q, cell.r, self.view_yaw_index);
                (vq, vr, cell)
            })
            .collect();
        // Painter's order in view space: top-to-bottom on screen (+vr is up, so draw highest vr first)
        view_cells.sort_by_key(|&(vq, vr, _)| (-vr, vq));

        let sqrt3 = 3.0f32.sqrt();
        let row_dy = hex_w * (sqrt3 * 0.5) * sin;
        for (vq, vr, cell) in view_cells {
            let wy = cell.world_pos[1];
            let view_world_pos = [
                sqrt3 * (vq as f32 + vr as f32 * 0.5),
                wy,
                1.5 * vr as f32,
            ];
            let sx = hex_w * (vq as f32 + vr as f32 * 0.5);
            let sy = -row_dy * (vr as f32) + wy * tile_uniforms.y_scale;
            let variant = &self.renderer.variants[cell.variant_index];
            let display_yaw_index = (cell.yaw_index + self.view_yaw_index) % 6;
            let tex = &variant.yaw_textures[display_yaw_index % variant.yaw_textures.len()];

            let yaw_radians = (display_yaw_index as f32) * std::f32::consts::FRAC_PI_3;
            shadow_casters.push(ShadowCasterInstance {
                caster_pos: view_world_pos,
                caster_height: cell.caster_height,
                quad_size: [1.6, 1.6],
                sdf_tex_id: variant.sdf_tex_id,
                receiver_h_tex_id: u32::MAX,
                yaw_radians,
            });

            let meta_scale = tile_px / tex.base_resolution.max(1) as f32;
            let sprite_w = tex.width as f32 * meta_scale;
            let sprite_h = tex.height as f32 * meta_scale;
            let offset_x = tex.center_offset_px[0] * meta_scale;
            let offset_y = tex.center_offset_px[1] * meta_scale;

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
            &tile_uniforms,
            &tiles,
        )
    }

    fn event(
        &mut self,
        _context: &Context,
        _commands: &mut Commands,
        size: size,
        _event_context: &mut EventContext,
        event: &Event,
    ) -> Result<bool> {
        let viewport_scale = (size.y as f32 / 720.0).max(1e-3);
        match *event {
            Event::Button { position, button: 0, state } => {
                self.dragging = state != 0;
                self.last_pointer = if self.dragging { Some(position) } else { None };
                Ok(false)
            }
            Event::Motion { position, .. } if self.dragging => {
                if let Some(prev) = self.last_pointer {
                    self.camera_offset[0] -= (position.x - prev.x) as f32 / viewport_scale;
                    self.camera_offset[1] -= (position.y - prev.y) as f32 / viewport_scale;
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
                let step = 4.0;
                match ch {
                    'w' => self.camera_offset[1] += step,
                    's' => self.camera_offset[1] -= step,
                    'a' => self.camera_offset[0] -= step,
                    'd' => self.camera_offset[0] += step,
                    '=' | '+' => self.zoom = (self.zoom * 1.05).clamp(0.25, 4.0),
                    '-' => self.zoom = (self.zoom / 1.05).clamp(0.25, 4.0),
                    'q' | 'Q' => self.rotate_view_yaw(-1),
                    'e' | 'E' => self.rotate_view_yaw(1),
                    'm' => {
                        self.lighting_mode = self.lighting_mode.next();
                    }
                    _ => return Ok(false),
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

fn run_headless(lighting_mode: LightingMode, view_yaw_index: usize) -> Result {
    let width = 1280u32;
    let height = 720u32;

    let vulkan = unsafe { VulkanLibrary::new() }?;
    let instance = Instance::new(
        &vulkan,
        &InstanceCreateInfo {
            enabled_layers: &["VK_LAYER_KHRONOS_validation"],
            ..default()
        },
    )?;

    let (physical_device, queue_family_index) = instance
        .enumerate_physical_devices()?
        .into_iter()
        .filter(|p| {
            [PhysicalDeviceType::DiscreteGpu, PhysicalDeviceType::IntegratedGpu]
                .contains(&p.properties().device_type)
        })
        .find_map(|p| {
            let (i, _) = p
                .queue_family_properties()
                .iter()
                .enumerate()
                .find(|&(_, q)| q.queue_flags.intersects(QueueFlags::GRAPHICS))?;
            Some((p, i as u32))
        })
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

    let mut app = App::new(&context, &mut commands, lighting_mode, view_yaw_index)?;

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

    let out_path = "output.png";
    image::save_buffer(out_path, &rgba, width, height, image::ColorType::Rgba8)?;
    println!("Rendered {width}x{height} headless frame to {out_path}");
    Ok(())
}

fn main() -> Result {
    let mut interactive = false;
    let mut list_tiles = false;
    let mut lighting_mode = LightingMode::Shadowed;
    let mut view_yaw_index = 0usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "Usage: iso-hex-renderer [OPTIONS]\n\n\
                     Options:\n  \
                       -i, --interactive                 Launch interactive window (default: headless output.png)\n  \
                       -l, --list-tiles                  List used tile variants after resolving the grid and exit\n  \
                           --mode <MODE>                 Lighting mode: albedo, diffuse-only, shadowed (default: shadowed)\n  \
                           --yaw <DEG>                   Initial view yaw in degrees, multiple of 60 (default: 0)\n  \
                       -h, --help                        Show this help message\n\n\
                     Interactive controls:\n  \
                       WASD / Left-drag                  Pan camera\n  \
                       q / e                             Rotate view yaw (-60° / +60°)\n  \
                       + / - / Scroll                    Zoom\n  \
                       m                                 Cycle lighting mode"
                );
                return Ok(());
            }
            "--interactive" | "-i" => interactive = true,
            "--list-tiles" | "-l" => list_tiles = true,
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
            "--yaw" => {
                let val = args
                    .next()
                    .ok_or("Missing value for --yaw (expected multiple of 60 degrees)")?;
                view_yaw_index = parse_yaw_degrees(&val)?;
            }
            _ if arg.starts_with("--yaw=") => {
                let val = &arg["--yaw=".len()..];
                view_yaw_index = parse_yaw_degrees(val)?;
            }
            other => return Err(format!("Unknown argument: {other}").into()),
        }
    }

    if list_tiles {
        let cells = build_river_grid(4);
        print_used_tiles(&cells);
        return Ok(());
    }

    if interactive {
        run(
            "iso-hex-renderer",
            Box::new(move |context, commands| {
                Ok(Box::new(App::new(context, commands, lighting_mode, view_yaw_index)?))
            }),
        )
    } else {
        run_headless(lighting_mode, view_yaw_index)
    }
}
