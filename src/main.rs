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
            cfg.app.renderer_mode.preferred_gpu(),
            Box::new(move |context, commands| {
                let app = App::new(context, commands, &cfg.app)?;
                Ok(Box::new(app))
            }),
        )
    } else {
        run_headless(&cfg)
    }
}
