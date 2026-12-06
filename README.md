![mangrove](https://raw.githubusercontent.com/Matthias-Fauconneau/gh-assets/master/iso-hex-renderer/mangrove.png)

# μλ (`ulam`) Isometric Mangrove Demo

A real-time 2.5D isometric hex world built to showcase procedural 3D asset generation with **[μλ (`ulam`)](https://github.com/Matthias-Fauconneau/ulam)**.

Procedural `.glb` mangrove and river tiles are pre-baked into GPU-compressed `.ktx2` sprites and rendered in Rust using bindless **Vulkano**.

## Pipeline Overview

1. **Deterministic Procedural Modeling ([`ulam`](https://github.com/Matthias-Fauconneau/ulam)):** Synthesizes modular, seamless hexagonal tiles for the 24-tile Essential Hexagonal Dual-Blob Set (`db_01_full_water` through `db_22_bend120`, including `db_02b`/`db_02c` full-land variants) directly into binary `.glb` assets at 6m center-to-side metric scale—featuring deep indigo water, pneumatophore carpets, and `Arthrocnemum`/`Suaeda`/`Salicornia` halophyte scrub, paired with standalone `features/` tree overlays for grey mangroves (*Avicennia marina*) on shorelines and *Vachellia tortilis* on full-land tiles.
2. **Offline Isometric Baking (`scripts/bake.fish`):** Renders orthographic multi-pass sprites across 6 rotations (`0°..300°`), encoding them into GPU-compressed `.ktx2` textures via [`ctt`](https://github.com/cwfitzgerald/ctt).
3. **Bindless Vulkano Runtime (`src/` & `shaders/`):** Assembles an infinite procedural estuary via 6-bit edge + 6-bit vertex dual-blob autotiling (configured via `world.json`, live-reloaded on change with `notify`), accumulates height-tested sun-caster shadows in an offscreen pass, and shades each tile with rotated world-space normals.

## Baked Texture Passes

| Asset Suffix | GPU Format | Color Space | Purpose |
| :--- | :--- | :--- | :--- |
| `{yaw}_albedo.ktx2` | `BC7` (mipmapped) | sRGB | Unlit diffuse color with 8px RGB exterior bleed |
| `{yaw}_normal.ktx2` | `BC5` | Linear RG | World-space `(n.x, n.z)` normal (`n.y` reconstructed in shader) |
| `{yaw}_height.ktx2` | `BC4` | Linear R | Unnormalized local `World Y` height `[0.0 .. 1.0]` |
| `sun_caster_{0..5}.ktx2` | `BC5` | Linear RG | Sun-view 2×2 supersampled coverage (`R`) and dilated `World Y` (`G`) |

## Directory Layout

```text
├── assets/
│   ├── source/      # Original unoptimized .glb hex tiles synthesized with ulam
│   ├── 3d/          # Low-error glb-opt meshes used by --renderer 3d & baker
│   ├── impostors/   # Low-poly terrain/trunk impostor meshes
│   └── baked/       # Compressed .ktx2 textures per variant and 60° yaw
├── scripts/
│   ├── bake.fish
│   └── gallery.py   # Contact-sheet tile gallery renderer (--watch for incremental updates)
├── shaders/
│   ├── shadow_pass.wgsl
│   └── hex_tile.wgsl
├── specs/           # Feature specifications
├── src/
│   ├── main.rs
│   └── ktx2_loader.rs
├── build.rs         # Naga WGSL -> static-linked SPIR-V compilation
├── world.json       # Live-reloaded procedural terrain & tree density parameters
└── Cargo.toml
```

## Building & Running

### Prerequisites
- Rust + Wayland environment
- [`ulam`](https://github.com/Matthias-Fauconneau/ulam) (to regenerate `.glb` models from `.ulam` scripts)
- [`ctt-cli`](https://github.com/cwfitzgerald/ctt) (`cargo binstall ctt-cli`) for BC4/BC5/BC7 `.ktx2` encoding
- [`glbviewer`](https://github.com/Matthias-Fauconneau/glbviewer), `imagemagick` (if re-baking `.glb` assets)

### Commands
```fish
# Optional: Re-bake 3D .glb models in assets/3d/ into assets/baked/
./scripts/bake.fish assets/3d/*

# Render a headless 1280x720 frame to output.png
cargo run --release -- --lighting shadowed

# Launch interactive window (modes: albedo, diffuse-only, shadowed)
cargo run --release -- --interactive --lighting shadowed
```

### Controls (Interactive)
- `WASD` / Left-drag: Pan camera
- `q` / `e` / Right-drag: Rotate view yaw (-60° / +60° / drag & snap)
- `+` / `-` / Scroll: Zoom
- `m`: Cycle lighting mode (`albedo` → `diffuse-only` → `shadowed`)

## License

Copyright (c) 2026 Matthias Fauconneau. All rights reserved.

The source code in this repository is published for demonstration, research
evaluation, and portfolio review only. No license is granted to copy,
redistribute, modify, or embed this software into commercial or third-party
projects without prior written permission.

For licensing inquiries or research collaborations, reach out directly at:
**matthias.fauconneau@gmail.com**