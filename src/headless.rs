use std::{sync::Arc, time::Instant};

use ui::{Commands, GpuPreference, Result, Widget, int2, size, vulkan::{Context, Format, Image, ImageCreateInfo, ImageType, ImageUsage, ImageView, default}};
use vulkano::{
	VulkanLibrary, command_buffer::{AutoCommandBufferBuilder, CommandBufferUsage, allocator::StandardCommandBufferAllocator}, descriptor_set::allocator::StandardDescriptorSetAllocator,
	device::{Device, DeviceCreateInfo, DeviceFeatures, QueueCreateInfo, QueueFlags}, instance::{Instance, InstanceCreateInfo}, memory::allocator::StandardMemoryAllocator, sync::{self, GpuFuture},
};

use crate::{app::App, cli::CliConfig};

/// Create the headless Vulkan device, context, and an open command buffer for
/// initial uploads. Shared by single-frame and batch rendering.
pub fn create_context(cfg: &CliConfig) -> Result<(Context, Commands)> { create_context_with_preference(cfg, cfg.app.renderer_mode.preferred_gpu()) }

/// [`create_context`] with an explicit GPU preference (a batch may mix
/// renderer modes and must pick one device for all jobs).
pub fn create_context_with_preference(cfg: &CliConfig, preferred_gpu: GpuPreference) -> Result<(Context, Commands)> {
	let vulkan = unsafe { VulkanLibrary::new() }?;
	let instance = Instance::new(&vulkan, &InstanceCreateInfo { enabled_layers: if cfg.validation || cfg!(debug_assertions) { &["VK_LAYER_KHRONOS_validation"] } else { &[] }, ..default() })?;

	let mut candidates: Vec<_> = instance
		.enumerate_physical_devices()?
		.into_iter()
		.filter_map(|p| {
			let priority = preferred_gpu.priority(p.properties().device_type)?;
			let (i, _) = p.queue_family_properties().iter().enumerate().find(|&(_, q)| q.queue_flags.intersects(QueueFlags::GRAPHICS))?;
			Some((priority, p, i as u32))
		})
		.collect();
	candidates.sort_by_key(|(priority, _, _)| *priority);
	let (_, physical_device, queue_family_index) = candidates.into_iter().next().ok_or("No suitable Vulkan graphics device found")?;

	let (device, queues) = Device::new(&physical_device, &DeviceCreateInfo {
		queue_create_infos: &[QueueCreateInfo { queue_family_index, ..default() }],
		enabled_features: &DeviceFeatures { dynamic_rendering: true, multi_draw_indirect: true, draw_indirect_first_instance: true, shader_int64: true, shader_buffer_int64_atomics: true, ..default() },
		..default()
	})?;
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

	let commands = AutoCommandBufferBuilder::primary(context.command_buffer_allocator.clone(), queue.queue_family_index(), CommandBufferUsage::OneTimeSubmit)?;
	Ok((context, commands))
}

pub fn run_headless(cfg: &CliConfig) -> Result {
	let [width, height] = cfg.resolution;
	let (context, mut commands) = create_context(cfg)?;
	let device = context.device.clone();
	let queue = context.queue.clone();
	let format = context.format;

	let load_start = Instant::now();
	let mut app = App::new(&context, &mut commands, &cfg.app)?;
	let app_new_ms = load_start.elapsed().as_secs_f64() * 1000.;

	if let Some(profile_frames) = cfg.profile_frames {
		let make_target_view = || -> Result<Arc<ImageView>> {
			let target_image = Image::new(
				&context.memory_allocator,
				&ImageCreateInfo { image_type: ImageType::Dim2d, format, extent: [width, height, 1], usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_SRC, ..default() },
				&default(),
			)?;
			Ok(ImageView::new_default(&target_image)?)
		};
		let target_views = [make_target_view()?, make_target_view()?];
		let init_cmd = commands.build()?;
		sync::now(device.clone()).then_execute(queue.clone(), init_cmd)?.then_signal_fence_and_flush()?.wait(None)?;
		let load_ms = load_start.elapsed().as_secs_f64() * 1000.;
		let mut first_frame_ms = 0.;

		let total_iters = 5 + profile_frames;
		let mut cpu_ms = Vec::with_capacity(profile_frames);
		let mut gpu_wait_ms = Vec::with_capacity(profile_frames);
		let mut total_ms = Vec::with_capacity(profile_frames);
		let mut in_flight: [Option<vulkano::sync::future::FenceSignalFuture<_>>; 2] = [None, None];
		let mut last_tick = Instant::now();

		let base_yaw = cfg.app.initial_yaw_deg.to_radians();
		for i in 0..total_iters {
			let slot = i % 2;
			if let Some(fut) = in_flight[slot].take() {
				let tw0 = Instant::now();
				fut.wait(None)?;
				if i >= 5 {
					gpu_wait_ms.push((Instant::now() - tw0).as_secs_f64() * 1000.);
				}
			} else if i >= 5 {
				gpu_wait_ms.push(0.);
			}

			if cfg.profile_rotate {
				let t = if i < 5 { 0. } else { (i - 5) as f32 / profile_frames.max(1) as f32 };
				app.set_profile_angle(base_yaw + t * std::f32::consts::FRAC_PI_3);
			} else if cfg.profile_zoom_out {
				let t = if i < 5 { 0. } else { (i - 5) as f32 / profile_frames.max(1) as f32 };
				app.zoom = cfg.app.zoom * 0.125f32.powf(t);
			} else if cfg.profile_pan {
				let d = i as f32;
				app.camera_offset = [d, d];
			} else {
				let phase = (i as f32) * 0.25;
				app.camera_offset = [phase.sin() * 40., phase.cos() * 40.];
			}

			let t0 = Instant::now();
			let mut frame_cmds = AutoCommandBufferBuilder::primary(context.command_buffer_allocator.clone(), queue.queue_family_index(), CommandBufferUsage::OneTimeSubmit)?;
			app.paint(&context, &mut frame_cmds, target_views[slot].clone(), size { x: width, y: height }, int2 { x: 0, y: 0 })?;
			let cmd_buf = frame_cmds.build()?;
			let t1 = Instant::now();
			let future = sync::now(device.clone()).then_execute(queue.clone(), cmd_buf)?.then_signal_fence_and_flush()?;
			in_flight[slot] = Some(future);
			if i == 0 {
				in_flight[slot].take().ok_or("missing first-frame fence")?.wait(None)?;
				first_frame_ms = (Instant::now() - t0).as_secs_f64() * 1000.;
			}
			let t2 = Instant::now();

			if i >= 5 {
				cpu_ms.push((t1 - t0).as_secs_f64() * 1000.);
				total_ms.push((t2 - last_tick).as_secs_f64() * 1000.);
			}
			last_tick = t2;
		}
		for fut in in_flight.into_iter().flatten() {
			fut.wait(None)?;
		}

		let stats = |mut v: Vec<f64>| -> (f64, f64, f64, f64, f64) {
			v.sort_by(|a, b| a.total_cmp(b));
			let mean = v.iter().sum::<f64>() / v.len() as f64;
			let p50 = v[v.len() / 2];
			let p95 = v[((v.len() as f64 * 0.95) as usize).min(v.len() - 1)];
			let min = v[0];
			(mean, p50, p95, min, v[v.len() - 1])
		};
		let (cm, cp50, cp95, cmin, cmax) = stats(cpu_ms);
		let (gm, gp50, gp95, gmin, gmax) = stats(gpu_wait_ms);
		let (tm, tp50, tp95, tmin, tmax) = stats(total_ms);
		println!("PROFILE renderer={} {}x{} zoom={:.2} frames={}:", cfg.app.renderer_mode.as_str(), width, height, cfg.app.zoom, profile_frames);
		println!("  Load:  App::new={app_new_ms:.1}ms  incl. upload={load_ms:.1}ms  first frame={first_frame_ms:.1}ms");
		let ms = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
		let st = &crate::renderer::ktx2_loader::LOAD_STATS;
		println!("  Load breakdown: HexRenderer::new={:.1}ms (ktx2: {} files, {:.1} MiB, read={:.1}ms zstd/staging={:.1}ms image+upload-record={:.1}ms)  world={:.1}ms", app.load_renderer_ms, st.files.load(std::sync::atomic::Ordering::Relaxed), st.bytes.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1048576., ms(&st.read_ns), ms(&st.zstd_ns), ms(&st.upload_ns), app.load_world_ms);
		println!("  GPU upload exec (submit+wait)={:.1}ms", load_ms - app_new_ms);
		println!("  CPU:   mean={cm:.2}ms  p50={cp50:.2}ms  p95={cp95:.2}ms  min={cmin:.2}ms  max={cmax:.2}ms");
		println!("  Wait:  mean={gm:.2}ms  p50={gp50:.2}ms  p95={gp95:.2}ms  min={gmin:.2}ms  max={gmax:.2}ms");
		println!("  Frame: mean={tm:.2}ms ({:.1} fps)  p50={tp50:.2}ms  p95={tp95:.2}ms  min={tmin:.2}ms  max={tmax:.2}ms", 1000. / tm);
		return Ok(());
	}

	let out_path = cfg.output_path();
	app.capture_png(&context, commands, size { x: width, y: height }, &out_path)?;
	for &px in &cfg.pick_px {
		if let Some(pick) = app.view_px_to_tile(width as f32, height as f32, px, 0.) {
			println!("{}", pick.format_pick(px));
		}
	}
	println!("Rendered {width}x{height} headless frame to {}", out_path.display());
	Ok(())
}
