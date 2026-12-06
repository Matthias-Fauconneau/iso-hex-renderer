use std::{path::Path, sync::Arc, time::Instant};
use ui::{
    int2, size,
    vulkan::{default, BufferUsage, Context, Format, Image, ImageCreateInfo, ImageType, ImageUsage, ImageView},
    Result, Widget,
};
use vulkano::{
    buffer::{Buffer, BufferCreateInfo},
    command_buffer::{
        allocator::StandardCommandBufferAllocator, AutoCommandBufferBuilder, CommandBufferUsage,
        CopyImageToBufferInfo,
    },
    descriptor_set::allocator::StandardDescriptorSetAllocator,
    device::{Device, DeviceCreateInfo, DeviceFeatures, QueueCreateInfo, QueueFlags},
    instance::{Instance, InstanceCreateInfo},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    sync::{self, GpuFuture},
    VulkanLibrary,
};

use crate::{app::App, cli::CliConfig};

pub fn run_headless(cfg: &CliConfig) -> Result {
    let [width, height] = cfg.resolution;
    let vulkan = unsafe { VulkanLibrary::new() }?;
    let instance = Instance::new(
        &vulkan,
        &InstanceCreateInfo {
            enabled_layers: &["VK_LAYER_KHRONOS_validation"],
            ..default()
        },
    )?;

    let preferred_gpu = cfg.renderer_mode.preferred_gpu();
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
                multi_draw_indirect: true,
                draw_indirect_first_instance: true,
                shader_int64: true,
                shader_buffer_int64_atomics: true,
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

    let mut app = App::new(
        &context,
        &mut commands,
        cfg.lighting_mode,
        cfg.renderer_mode,
        cfg.shadow_3d_mode,
        cfg.impostor_shading,
        cfg.initial_yaw_deg,
        cfg.debug_world,
    )?;
    app.zoom = cfg.zoom;
    app.camera_offset = cfg.pan;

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

    if let Some(profile_frames) = cfg.profile_frames {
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
            cfg.renderer_mode.as_str(),
            width,
            height,
            cfg.zoom,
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

    let out_path: &Path = &cfg.out_path;
    image::save_buffer(out_path, &rgba, width, height, image::ColorType::Rgba8)?;
    println!(
        "Rendered {width}x{height} headless frame to {}",
        out_path.display()
    );
    Ok(())
}
