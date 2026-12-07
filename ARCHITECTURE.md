# Architecture

## Workspace & Directory Layout
- `Cargo.toml` / `build.rs`: Workspace root (`iso-hex-renderer` + `tools`), compiling WGSL shaders (`shaders/`) to SPIR-V at build time via `naga` with type-safe bindings reflected by `vulkano-spirv`.
- `src/main.rs`: Default binary entry point parsing `CliConfig` (`src/cli.rs`), handling `--list-tiles`, watching `DEFAULT_WORLD_PARAMS_PATH` for live reloads in `--interactive` mode via `ui::run_with_trigger_and_gpu`, or delegating to `src/headless.rs`.
- `src/cli.rs`: Command-line interface definitions (`CliConfig`) and flag parsing.
- `src/modes.rs`: Rendering and shading mode enums (`RendererMode`, `LightingMode`, `Shadow3dMode`, `ImpostorShadingMode`) and GPU preference routing (`Discrete` for `3d`, `Integrated` for `sprite`/`scatter`/`impostor`).
- `src/headless.rs`: Headless Vulkano context initialization, double-buffered frame profiling (`profile_frames`), and offscreen PNG capture (`app.capture_png`).
- `src/app/`: `App` state, input/camera handling, and frame rendering (`App::new`, `App::paint`, `App::capture_png`) over the `ui` Vulkano/Wayland crate.
- `src/renderer/`: Hybrid Vulkano rendering pipelines (`3d`, `impostor`, `scatter`, `sprite`), shadow maps, and SPIR-V shader bindings.
- `src/world/`: Hexagonal coordinate grid, river grid generation (`build_river_grid`), tile instance management, and streaming.
- `src/bin/baker.rs`: Offline asset baker generating view passes, normal maps, and shadow casters encoded into `.ktx2` (BC7 via `ctt`).
- `tools/`: `asset-tools` workspace crate for bounds alignment (`align`), mesh optimization (`optimize-3d`, `optimize-impostors`), and parity testing (`compare`, `e2e`).
- `ulam/`: Declarative procedural mesh scripts (canonical source for tile and feature `.glb` geometry).
- `scripts/`: Build, baking, and inspection automation (`bake.fish`, `gallery.py`).
- `shaders/`: WGSL shader sources compiled to SPIR-V by `build.rs`.
- `specs/`: Formal system contracts (`coordinates.md`, `baking.md`, `rendering.md`).
- `ui/`: Local path-patched `ui` crate providing Vulkano/Wayland windowing and widget/context primitives.

## Entry Points
- `cargo run`: Runs `iso-hex-renderer` (default binary) for `--interactive` windowed rendering, `--list-tiles`, headless PNG capture, or `--profile-frames`.
- `cargo run --bin baker`: Runs the offline texture, normal, and shadow baker.
- `cargo run -p asset-tools -- <subcommand>`: Runs asset alignment, mesh optimization, and E2E/parity comparison suites.

## End-to-End Data Flow
1. **Build Time (`build.rs` + `shaders/`):** Compiles WGSL shaders to SPIR-V via `naga` and generates Rust uniform/vertex interface types via `vulkano-spirv`.
2. **Offline Asset Pipeline (`ulam/` -> `tools/` -> `baker.rs`):** Procedural `.ulam` scripts compile to `.glb` meshes -> `asset-tools` normalizes bounds and builds runtime 3D/impostor variants -> `./scripts/bake.fish` bakes multi-mip view passes, normal maps, and shadow casters into BC7 `.ktx2` textures with embedded bake metadata.
3. **World & Streaming (`src/world/`):** Generates and streams hex grid chunks (with live reload when `DEFAULT_WORLD_PARAMS_PATH` changes), mapping tiles, sparse feature overlays, and `biome_weight` masks into GPU instance buffers.
4. **Hybrid Frame Render (`src/renderer/`):** Selects the preferred Vulkan GPU (`RendererMode::preferred_gpu()`), validates asset bake metadata at load time, and renders passes (`App::paint`) into the interactive `ui` Wayland swapchain or offscreen `B8G8R8A8_SRGB` images (`src/headless.rs`).


