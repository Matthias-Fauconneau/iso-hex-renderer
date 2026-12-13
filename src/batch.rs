//! Headless batch rendering: many views per process.
//!
//! A one-frame process pays Vulkan init, baked-asset upload and procedural
//! world generation every time. E2E parity runs are dozens of such processes,
//! so most of their wall-clock time is loading the same assets. A batch builds
//! the device, `App` and world once and only resets view state between jobs
//! (`App::apply_view_config`); lazy renderers (3D, impostor) still load on
//! first use, exactly as in the interactive app.
//!
//! The batch file is JSON Lines. Each line names an output PNG and the CLI
//! flags for that view (they override the batch invocation's flags):
//!
//! ```json
//! {"output": "/tmp/e2e/x/a.png", "args": ["--renderer", "3d", "--pan", "0,120"]}
//! {"output": "/tmp/e2e/x/b.png", "args": ["--renderer", "sprite"], "resolution": [1280, 720]}
//! ```
//!
//! A job may change any view/lighting/renderer flag, but not the world
//! selection (`--debug-world`, `--water-world`, `--shrub-world`,
//! `--world-layout`, `--world-params`): run those in separate batch processes.

use std::{
	ffi::OsString,
	io::{BufRead, BufReader},
	path::{Path, PathBuf},
	time::Instant,
};

use clap::{CommandFactory, FromArgMatches};
use serde::Deserialize;
use ui::{Result, size};
use vulkano::{
	command_buffer::{AutoCommandBufferBuilder, CommandBufferUsage},
	sync::{self, GpuFuture},
};

use crate::{
	app::App,
	cli::{CliConfig, ExplicitFlags},
	headless::create_context_with_preference,
	modes::RendererMode,
};

#[derive(Deserialize)]
struct Job {
	/// Output PNG for this view.
	output: PathBuf,
	/// Optional per-job `WxH` override of the batch `--resolution`.
	#[serde(default)]
	resolution: Option<[u32; 2]>,
	/// Renderer/camera/lighting flags for this view, merged over the batch
	/// invocation's flags (later flags win).
	#[serde(default)]
	args: Vec<String>,
}

/// This process' arguments with `--batch FILE` removed, used as the common
/// prefix for every job (world selection and defaults).
fn base_args() -> Vec<String> {
	let mut out = Vec::new();
	let mut args = std::env::args().skip(1);
	while let Some(arg) = args.next() {
		if arg == "--batch" {
			let _ = args.next();
		} else if !arg.starts_with("--batch=") {
			out.push(arg);
		}
	}
	out
}

fn read_jobs(path: &Path) -> std::result::Result<Vec<Job>, String> {
	let file = std::fs::File::open(path).map_err(|e| format!("Failed to open batch file {}: {e}", path.display()))?;
	let mut jobs = Vec::new();
	for (index, line) in BufReader::new(file).lines().enumerate() {
		let line = line.map_err(|e| format!("{}:{}: read error: {e}", path.display(), index + 1))?;
		let line = line.trim();
		if line.is_empty() || line.starts_with('#') {
			continue;
		}
		let job: Job = serde_json::from_str(line).map_err(|e| format!("{}:{}: invalid job: {e}", path.display(), index + 1))?;
		if job.output.as_os_str().is_empty() {
			return Err(format!("{}:{}: job has an empty output path", path.display(), index + 1));
		}
		jobs.push(job);
	}
	Ok(jobs)
}

/// Parse one job's flags on top of the batch invocation's flags. `args_override_self`
/// makes a later occurrence of a flag (the job's) win over the batch's.
fn parse_job(base: &[String], job: &Job) -> std::result::Result<CliConfig, String> {
	let mut argv: Vec<OsString> = Vec::with_capacity(base.len() + job.args.len() + 4);
	argv.push(OsString::from("iso-hex-renderer"));
	argv.extend(base.iter().map(OsString::from));
	argv.extend(job.args.iter().map(OsString::from));
	if let Some([width, height]) = job.resolution {
		argv.push(OsString::from("-r"));
		argv.push(OsString::from(format!("{width}x{height}")));
	}
	let command = CliConfig::command().args_override_self(true);
	let matches = command.try_get_matches_from(argv).map_err(|e| e.to_string())?;
	CliConfig::from_arg_matches(&matches).map_err(|e| e.to_string())
}

pub fn run(cfg: &CliConfig, batch_path: &Path) -> Result {
	let jobs = read_jobs(batch_path)?;
	if jobs.is_empty() {
		return Err(format!("batch file {} contains no jobs", batch_path.display()).into());
	}

	let base = base_args();
	let mut parsed = Vec::with_capacity(jobs.len());
	for (index, job) in jobs.iter().enumerate() {
		let job_cfg = parse_job(&base, job).map_err(|e| format!("batch job {} ({}): {e}", index + 1, job.output.display()))?;
		parsed.push((job_cfg, job));
	}

	// Pick the device for the most demanding mode in the batch (3D prefers the
	// discrete GPU) instead of the batch invocation's default renderer.
	let mut preference_mode = cfg.app.renderer_mode;
	if parsed.iter().any(|(job_cfg, _)| job_cfg.app.renderer_mode == RendererMode::Mesh3d) {
		preference_mode = RendererMode::Mesh3d;
	}
	let (context, mut commands) = create_context_with_preference(cfg, preference_mode.preferred_gpu())?;

	let load_start = Instant::now();
	// Batch jobs set their own renderer_mode in apply_view_config; init with Scatter so an unaligned world camera_yaw_deg does not fail before jobs run.
	let mut init_cfg = cfg.app.clone();
	init_cfg.renderer_mode = RendererMode::Scatter;
	let mut app = App::new(&context, &mut commands, &init_cfg)?;
	let app_new_ms = load_start.elapsed().as_secs_f64() * 1000.;
	// Submit the uploads recorded by App::new once; jobs then each record a
	// self-contained capture command buffer.
	let init = commands.build()?;
	sync::now(context.device.clone()).then_execute(context.queue.clone(), init)?.then_signal_fence_and_flush()?.wait(None)?;
	let init_ms = load_start.elapsed().as_secs_f64() * 1000. - app_new_ms;
	println!("Batch: {} jobs, App::new={app_new_ms:.1}ms, initial uploads={init_ms:.1}ms", jobs.len());

	for (index, (job_cfg, job)) in parsed.iter().enumerate() {
		let explicit = ExplicitFlags::from_args(base.iter().cloned()).or(ExplicitFlags::from_args(job.args.iter().cloned()));
		app.apply_view_config(&job_cfg.app, explicit).map_err(|e| format!("batch job {} ({}): {e}", index + 1, job.output.display()))?;

		let [width, height] = job_cfg.resolution;
		if let Some(parent) = job.output.parent().filter(|p| !p.as_os_str().is_empty()) {
			std::fs::create_dir_all(parent)?;
		}
		let frame = Instant::now();
		let frame_commands = AutoCommandBufferBuilder::primary(context.command_buffer_allocator.clone(), context.queue.queue_family_index(), CommandBufferUsage::OneTimeSubmit)?;
		app.capture_png(&context, frame_commands, size { x: width, y: height }, &job.output)?;
		println!(
			"BATCH {}/{} renderer={} {}x{} zoom={:.3} -> {} ({:.0}ms)",
			index + 1,
			parsed.len(),
			job_cfg.app.renderer_mode.as_str(),
			width,
			height,
			job_cfg.app.zoom,
			job.output.display(),
			frame.elapsed().as_secs_f64() * 1000.
		);

		for &px in &cfg.pick_px {
			if let Some(pick) = app.view_px_to_tile(width as f32, height as f32, px, 0.) {
				println!("{}", pick.format_pick(px));
			}
		}
	}

	Ok(())
}
