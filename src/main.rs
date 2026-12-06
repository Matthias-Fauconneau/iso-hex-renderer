#![feature(slice_from_ptr_range)]

mod app;
mod cli;
mod headless;
mod modes;
mod renderer;
mod world;

use clap::Parser;
use ui::{run_with_gpu, Result};

use app::App;
use cli::CliConfig;
use headless::run_headless;
use world::{build_river_grid, print_used_tiles, DEFAULT_WORLD_RADIUS};

fn main() -> Result {
    let cfg = CliConfig::parse();

    if cfg.list_tiles {
        let cells = build_river_grid(DEFAULT_WORLD_RADIUS);
        print_used_tiles(&cells);
        return Ok(());
    }

    if cfg.interactive {
        run_with_gpu(
            "iso-hex-renderer",
            cfg.renderer_mode.preferred_gpu(),
            Box::new(move |context, commands| {
                let mut app = App::new(
                    context,
                    commands,
                    cfg.lighting_mode,
                    cfg.renderer_mode,
                    cfg.shadow_3d_mode,
                    cfg.impostor_shading,
                    cfg.initial_yaw_deg,
                    cfg.debug_world,
                )?;
                app.zoom = cfg.zoom;
                app.camera_offset = cfg.pan;
                app.rotate_half_res = cfg.rotate_half_res;
                app.scatter_accum_tile_px = cfg.scatter_accum_tile_px;
                app.close_3d_tile_px = cfg.close_3d_tile_px;
                Ok(Box::new(app))
            }),
        )
    } else {
        run_headless(&cfg)
    }
}
