#![feature(slice_from_ptr_range)]

mod renderer;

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

struct HexCell {
    q: i32,
    r: i32,
    world_pos: [f32; 3],
    yaw_index: usize,
    caster_height: f32,
}

struct App {
    renderer: HexRenderer,
    cells: Vec<HexCell>,
    camera_offset: [f32; 2],
    zoom: f32,
    dragging: bool,
    last_pointer: Option<int2>,
    sun_dir: [f32; 3],
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn build_sample_grid(radius: i32) -> Vec<HexCell> {
    let sqrt3 = 3.0f32.sqrt();
    let mut cells = Vec::new();
    for q in -radius..=radius {
        let r1 = (-radius).max(-q - radius);
        let r2 = radius.min(-q + radius);
        for r in r1..=r2 {
            // Pointy-top hex axial -> world XZ
            let x = sqrt3 * (q as f32 + r as f32 * 0.5);
            let z = 1.5 * r as f32;
            let yaw_index = ((q * 7 + r * 13).rem_euclid(6)) as usize;
            cells.push(HexCell {
                q,
                r,
                world_pos: [x, 0.0, z],
                yaw_index,
                caster_height: 0.0,
            });
        }
    }
    // Painter's order: top-to-bottom (-r? or +r)
    cells.sort_by_key(|c| (-c.r, c.q));
    cells
}

impl App {
    fn new(context: &Context, commands: &mut Commands) -> Result<Self> {
        let renderer = HexRenderer::new(context, commands, Path::new("assets/baked/mangrove"))?;
        let cells = build_sample_grid(3);
        // Sun at 13 deg zenith angle (77 deg elevation), matching bake.fish (90 - 13)
        let elev = (90.0f32 - 13.0f32).to_radians();
        let sun_dir = normalize3([0.0, elev.sin(), -elev.cos()]);

        Ok(Self {
            renderer,
            cells,
            camera_offset: [0.0, 0.0],
            zoom: 1.0,
            dragging: false,
            last_pointer: None,
            sun_dir,
        })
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

        let tile_px = 160.0 * viewport_scale * self.zoom;
        let hex_w = tile_px;
        let iso_pitch = self.renderer.iso_pitch;
        let iso_sin = iso_pitch.sin();
        let iso_cos = iso_pitch.cos();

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
            iso_y_scale: tile_px * iso_cos,
            sky_ambient: [0.55, 0.72, 0.95],
            _pad0: 0.0,
            ground_ambient: [0.28, 0.24, 0.18],
            _pad1: 0.0,
        };

        let mut shadow_casters = Vec::with_capacity(self.cells.len());
        let mut tiles = Vec::with_capacity(self.cells.len());

        let row_dy = hex_w * (3.0f32.sqrt() * 0.5) * iso_sin;
        for cell in &self.cells {
            let [_wx, wy, _wz] = cell.world_pos;
            let sx = hex_w * (cell.q as f32 + cell.r as f32 * 0.5);
            let sy = -row_dy * (cell.r as f32) + wy * tile_uniforms.iso_y_scale;
            let tex = &self.renderer.yaw_textures[cell.yaw_index % self.renderer.yaw_textures.len()];

            shadow_casters.push(ShadowCasterInstance {
                caster_pos: cell.world_pos,
                caster_height: cell.caster_height,
                quad_size: [1.6, 1.6],
                sdf_tex_id: self.renderer.sdf_tex_id,
                receiver_h_tex_id: u32::MAX,
            });

            tiles.push(HexTileInstance {
                screen_pos: [sx, sy],
                world_pos: cell.world_pos,
                sprite_size: [tile_px, tile_px],
                yaw_radians: (cell.yaw_index as f32) * std::f32::consts::FRAC_PI_3,
                albedo_tex_id: tex.albedo_id,
                normal_tex_id: tex.normal_id,
                height_tex_id: tex.height_id,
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
                    _ => return Ok(false),
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

fn run_headless() -> Result {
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

    let mut app = App::new(&context, &mut commands)?;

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
    let interactive = std::env::args().any(|a| a == "--interactive" || a == "-i");
    if interactive {
        run(
            "iso-hex-renderer",
            Box::new(|context, commands| Ok(Box::new(App::new(context, commands)?))),
        )
    } else {
        run_headless()
    }
}
