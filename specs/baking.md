# Offline Asset & Baking Pipeline

Centralized specification for the asset preparation and offline baking pipeline: `ulam` source meshes → Y-alignment → light 3D optimization → impostor optimization → `baker` multi-pass `.ktx2` & metadata generation. For runtime composition and coordinate math, see [rendering.md](rendering.md) and [coordinates.md](coordinates.md).

## 1. Pipeline Stages & Directory Layout

```text
assets/**/*.ulam
  │  (ulam compiler)
  ▼
assets/source/<tile>.glb          # Original unoptimized full-detail meshes (6m hex apothem)
  │
  ├──► asset-tools align          # Shifts lowest vertex to Y = 0 & asserts source seamlessness
  │
  ├──► asset-tools optimize-3d    # Light low-error glb-opt pass (--ratio 0.1 --error 0.001)
  │      └─► assets/3d/<tile>.glb # Close-up 3D meshes & seamlessness assertion
  │
  ├──► asset-tools optimize-impostors
  │      └─► assets/impostors/<tile>.glb   # Low-poly terrain/trunk impostors & seamlessness assertion
  │
  └──► ./scripts/bake.fish (invokes target/release/baker on assets/3d/<tile>.glb)
         └─► assets/baked/<tile>/          # Compressed .ktx2 sprites, sun casters, & metadata
```

Non-tile feature overlays follow the same layout under a `features/` subdirectory (`assets/3d/features/<name>.glb`, optional `assets/impostors/features/<name>.glb`, baked to `assets/baked/features/<name>/`) and are baked with `--tight-fit` so `baker` crops to the feature's projected AABB while preserving `--scale` texel density (`ppu = resolution * scale`).

## 2. Source Mesh Conventions (`assets/source/*.glb`)

- **Generated with `ulam`**: All `.glb` geometry is synthesized from `.ulam` scripts under `assets/` (never hand-patch `.glb` binaries; `ulam/` is only the compiler checkout).
- **Metric scale**: Regular hexes have center-to-side apothem `6.0` (`--scale "1/2/6"` in `scripts/bake.fish`).
- **Receiver-only materials**: Ground, mud, and water primitives are tagged `material(..., name: "receiver_*")`:
  - `baker` marks them `!prim.casts_shadow` and excludes them from `--sun-out` sun-caster passes.
  - `dilate_receiver_edges` expands color/data and full alpha from `receiver_*` pixels into adjacent transparent pixels so ground/water tile seams stay watertight without fattening foliage/trunk silhouettes.
- **Biome weight (`biome_weight`)**: Ground tiles author `biome_weight` (`0.0` on grass, meadow turf, shoreline fringes, water, and foliage; `1.0` on generic unconstrained ground). `ulam` exports `TEXCOORD_1.x` on vertex-colored primitives and a linear `L8` `occlusionTexture` on textured `gridmesh` primitives (`tex_res > 0`). `baker --mode biome-mask` bakes this into `{yaw}_biome_mask.ktx2` (`BC4`, linear, 6-pass receiver dilation).
- **`Y = 0` floor (`asset-tools align`)**: Always run `cargo run --release -p asset-tools -- align` immediately after generating `.glb` files so the global minimum vertex across all tiles is translated uniformly to `Y = 0` (offset recorded in `asset.extras.align_y_offset`).
  - Why it matters: `shaders/baker.wgsl` (`fs_world_y`) clamps `world_pos.y * world_y_scale` to `[0, 1]`. If `BOT_Y < 0` or `WATER_Y < 0`, water surfaces clamp to `0.0` (`depth = 0.5`), breaking depth rejection of dilated sprite fringes and causing seams between adjacent river tiles.
  - Quick check: Run `cargo run --release -p asset-tools -- align --dry-run assets/3d assets/impostors` to verify all runtime/bake `.glb`s share `min_y = 0` before baking or debugging depth/seam issues. If `assets/3d` and `assets/impostors` already exist out of sync, pass both directories together (`cargo run --release -p asset-tools -- align assets/3d assets/impostors`) so they receive the exact same offset, then re-bake.

## 3. Light 3D Optimization (`asset-tools optimize-3d`)

- **Purpose**: Produces `assets/3d/<tile>.glb` from `assets/source/<tile>.glb` for close-up `--renderer 3d` rendering and consistent downstream impostor/sprite baking.
- **Error-driven simplification**: Runs `glb-opt --ratio 0.1 --error 0.001 --preserve-colors` so `meshoptimizer` simplifies redundant triangles within a tight normalized geometric error (`0.001`) without hitting `glb-opt`'s default `0.5` ratio cap, then prunes any 0-triangle primitives/0-count accessors.
- **Zero-hole open-water boundary**: For `db_01_full_water.glb`, aggressive decimation (`--ratio 0.1`) can asymmetrically collapse hex-edge vertices and create 1-pixel T-junction holes at triple-junctions (`waterworld_closeup_3d`). Compact it with `--ratio 1.0` (`glb-opt --ratio 1.0 --preserve-colors assets/source/db_01_full_water.glb assets/3d/db_01_full_water.glb`) to preserve exact edge tessellation with zero holes.

## 4. Impostor Optimization (`asset-tools optimize-impostors`)

- **Input**: Reads `assets/3d/*.glb` and outputs `assets/impostors/*.glb`.
- **Area trimming**: Trims triangles with area `< --min-area` (`0.01`) rather than uniform `glb-opt --ratio` decimation, preserving coarse terrain/water primitives while removing fine foliage.
- **Connected-border preservation**: Small triangles within `--border-eps` (`0.1`) of the hex apothem (`6.0`) are kept only if their connected component contains at least one `area >= min_area` triangle inside the core (`hex_dist < apothem - border_eps`).
- **Compaction**: Runs `glb-opt --ratio 1.0` for vertex cache/fetch compaction and repacks the glTF 2.0 `BIN` chunk (pruning empty primitives/0-count accessors).

## 5. Baker Invocation (`scripts/bake.fish` & `src/bin/baker.rs`)

Always use `./scripts/bake.fish <assets/3d/tile.glb>` (which uses `target/release/baker` by default; pass `--baker` to override, `--changed` to skip tiles newer than their inputs, or `--all` to rebuild every tile and feature):

- **Views**: 6 orthographic camera yaws `0, 60, 120, 180, 240, 300` at `pitch = 45°`, `--resolution 512`, `--scale "1/2/6"` (plus `--tight-fit` for `features/` inputs).
- **Prefitted render targets (`compute_ortho_fit`)**: Targets are prefitted before rendering (not post-cropped) at `[fit.width * ss, fit.height * ss]` (`ss = 1` for view passes, `ss = 2` for `sun_caster`) with a matching ortho frustum and integer `center_offset_px`. Non-`--tight-fit` passes pad to at least `±nom_half` (`±6.0` world units), expand only for overhanging geometry, and apply a `1e-3` px rounding tolerance before `.floor()` / `.ceil()` so rotation float rounding at `60°/120°/240°/300°` keeps non-overhanging tiles cleanly `512×512`.
- **Lights (intra-tile shadows)**: 6 world-relative sun directions `0..300` at `sun_elev = 77°` (`90 - 13`, or `45°` for `debug_tile`). Each direction renders a `2048×2048` (`SHADOW_MAP_SIZE`) `D32_SFLOAT` light depth map; `{yaw}_shadow_{sun_rel}.ktx2` (`RenderMode::Shadow`) then renders directly at `fit.width × fit.height` (`512×512` nominal, `ss = 1`) sampling that light depth map (not 2K→512 downscaled).
- **Sun-caster pass (`--sun-out`)**: `--sun-view 0,<sun_elev>` at `--sun-resolution 1024` across all 6 `sun_rel` tile rotations (`0..5`).
- **Foliage pass (`--mode foliage`)**: Enabled automatically when `assets/impostors/<tile>.glb` (or `assets/impostors/features/<name>.glb`) exists, passing `--impostor <IMPOSTOR.GLB>`.
- **Per-variant `height_scale` fit**: `--fit-world-y` (paired with `--height-scale-out <file>`) sets `height_scale = max(vertex_y_glb) * sqrt(3) * ortho_scale` plus a `1e-4` clamp margin, converting `.glb` metres to engine world-Y units, and writes it to `assets/baked/<tile>/height_scale`. `height.ktx2` / `sun_caster.ktx2` then encode `world_y_engine / height_scale` so the tallest point maps just below `1.0`. Because the step of an 8-bit channel is `height_scale / 255` engine units (1 engine unit ≈ 6.93 `.glb` m), the quantization step in `.glb` metres drops from ~54 mm at the old fixed `2.0` to ~0.12 mm (water), ~5.4 mm (land), and ~10 mm (slopes). Fitting is per variant, so editing geometry only requires rebaking that variant; `assets/baked/` is generated and git-ignored. `--world-y-scale` remains an explicit manual override and conflicts with `--fit-world-y`.
- **Compression & mipmaps**: `--zstd` (Zstandard supercompression), `--mipmap --mipmap-count 7` for view passes:
  - `Albedo`: alpha-weighted 2×2 box RGB in linear space with coverage-preserving alpha scaling (7 mip levels).
  - `Normals` & `Shadow`: alpha-weighted 2×2 box (7 mip levels).
  - `WorldY`: 2×2 `max` (7 mip levels).
  - `Foliage`: 2×2 `max` (7 mip levels, binary `FOL1`).
  - `sun_caster`: full mip chain down to 1×1 independently.
- `dilate_receiver_edges` dilates `WorldY` by `2` passes and `Albedo`/`Normals`/`Shadow` by `6` passes so `WorldY` drops to `0` strictly inside the opaque/valid border.

## 6. Baked Output Layout (`assets/baked/<tile>/`)

### Metadata Files

| File | Contents | Validation |
| :--- | :--- | :--- |
| `pitch` | Camera pitch in degrees (`45`) | Asserted uniform across all variants at runtime |
| `sun_elev` | Sun elevation in degrees (`77`, or `45` for `debug_tile`) | Asserted uniform across variants and matching runtime sun |
| `height_scale` | World-Y headroom in engine units used to encode/decode `height.ktx2` / `sun_caster.ktx2` (fitted per variant) | Asserted finite and `> 0` per variant; the shared `shadow_buffer` normalizes by the max across variants |
| `{yaw}_meta.json` | `width`, `height`, `base_resolution`, `center_offset_px` | Used for orthographic sprite quad sizing/offsetting |
| `sun_meta_{0..5}.json` | Same fields for each `sun_rel` (`sun_meta.json` is `sun_rel = 0` alias) | Used for sun-caster quad sizing/offsetting |

### Textures & Binaries (All KTX2 Zstd-Compressed)

| File | Format | Color Space | Mipmaps | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `{yaw}_albedo.ktx2` | `BC7` (`intel_bc7`) | sRGB | 7 levels (alpha-box RGB, coverage-preserving alpha) | Unlit diffuse RGBA; `dilate_rgba_rgb` (8px) + `dilate_receiver_edges` (2px) prevent clear-color and alpha bleeding |
| `{yaw}_normal.ktx2` | `BC7` (`intel_bc7`) | Linear | 7 levels (alpha-box) | 3-channel view-space `(vx, vy, vz)` normal; `dilate_rgba16_rgb` (8px) prevents dark border normals and preserves Toksvig length `|n_avg|` across mips |
| `{yaw}_height.ktx2` | `BC4` (`R8_UNORM`) | Linear | 7 levels (2×2 `max`) | Scaled local `world_y` (`0` where `alpha == 0`, undilated so sprite edge depth does not occlude neighboring tiles) |
| `{yaw}_foliage.bin` | `FOL1` binary | — | 7 levels (2×2 `max`) | Packed `u32` `(x \| (y << 16))` foliage coordinates per mip (`8` + `8*mips` byte header) |
| `{yaw}_shadow_{0..5}.ktx2` | `BC4` (`R8_UNORM`) | Linear | 7 levels (alpha-box) | Intra-tile visibility (`intra_vis`) per relative sun direction `sun_rel`; `dilate_rgba_rgb` (8px) prevents dark border shadow halos |
| `{yaw}_biome_mask.ktx2` | `BC4` (`R8_UNORM`) | Linear | 7 levels (alpha-box) | Baked `biome_weight` mask (`0` on features/grass/water, `1` on unconstrained ground; undilated) |
| `sun_caster_{0..5}.ktx2` | `BC5` (`R8G8_UNORM`) | Linear | Full chain (`1x1`) | 2×2 supersampled coverage (`R`) + 2px disk-dilated `world_y` (`G`), 4px border pad; `sun_caster.ktx2` is `sun_rel = 0` alias |

## 7. Sun-Caster Coverage & Mipmap Generation

- **Supersampling**: `save_sun_caster` renders at `2×` resolution (`2048×2048` nominal before ortho-fit) and averages 2×2 subsamples into `raw_cov` (`R`) while taking the max `world_y` of covered (`a > 32767`) subsamples (`G`).
- **Dilation & padding**: `dilate_disk_max` dilates `world_y` (`G`) by a `2px` Euclidean disk (`dx^2 + dy^2 <= 4`), then pads all 4 sides by `4` texels (one 4×4 `BC5` block). A `2px` margin is enough to prevent `0` heights in uncovered texels from pulling down `caster_top_y` across `Filter::Linear` (2×2), `BC5` (4×4 blocks), and `shadow_buffer` bilinear edges, while avoiding excessive canopy height bleed (lower mip levels already preserve `max` via `build_sun_caster_mips`).
- **Mipmaps (`build_sun_caster_mips`)**: Generates every mip level down to `1×1`:
  - **`R` (coverage)**: 2×2 box filter (`cov_sum / count` in `f32`) to conserve shadow density across zoom levels without ringing.
  - **`G` (`world_y`)**: Conservative 2×2 `max` so uncovered child texels (`0`) never pull down `caster_top_y` in the runtime height gate.
- **Runtime sampling**: `shadow_pass.wgsl` samples `sun_caster` with `linear_sampler` (`Filter::Linear` + `SamplerMipmapMode::Linear` trilinear filtering).

- **Receiver-only sun casting**: `--sun-out` skips `!prim.casts_shadow` (non-`receiver_*`) primitives so only trunks/foliage/pillars cast inter-tile shadows — no `world_y` threshold heuristics. Runtime contract: [shadows.md](shadows.md).

## 8. Pipeline Tripping Points (learned the hard way)

- **`asset-tools` is a separate package**: `cargo build --release` (workspace default members) does not produce `target/release/asset-tools`; `hero.fish` now builds it on demand, but standalone `optimize-3d`/`assert-seamless` invocations need `cargo build --release -p asset-tools` first. Missing binary otherwise surfaces as a cryptic `Unknown command` at the align stage.
- **Features live in subdirectories**: feature sources compile to `assets/source/features/`, optimize to `assets/3d/features/` (recursive default walk in `optimize-3d` preserves relative paths; explicit `--output-dir assets/3d/features` also works), and bake via `bake.fish -f` or by tile name. `hero.fish` accepts feature names (`assets/features/<name>.ulam`, dualblob commons). If a feature colour/geometry edit "doesn't show up" in renders, check mtimes: stale `assets/3d/features/*.glb` or bake stamps are the usual cause — `optimize-3d` skips by mtime.
- **`biome.png` exports are not the runtime biome map**: `--export-world-map` fills hexagons with per-hex-centre factors (mosaic by construction). The runtime map is a per-pixel continuous field (cached lattice, 256², UNORM + Linear sampling — no mip chain needed at its low spatial frequency). Don't diagnose biome smoothness from the export mosaic.
- **Biome properties**: world map channels are R=savanna (terrain savanna tint, gated by baked per-tile `biome_weight`), G=coastal shelf (benthic seagrass tint + seabed decal placement), B=mud (mud tint gated by baked bw; bed texels author bw=1 so mud crosses seams, grass geometry authors bw=0 and stays untinted). A is unused (255). Per-tile baked `biome_weight` (BC4 linear) additionally gates seabed-vs-land decals — bed bw=0 in dualblob is load-bearing for decals, which is why bab bed bw was fixed in bab authoring rather than by ungating mud in shaders.

## 9. Common Commands

```fish
# 1. Align Y=0 on newly generated source .glb files (or verify with --dry-run)
cargo run --release -p asset-tools -- align assets/source
cargo run --release -p asset-tools -- align --dry-run assets/3d assets/impostors

# Optional: run standalone tile seamlessness check across all three GLB stages
cargo run --release -p asset-tools -- assert-seamless

# 2. Light low-error glb-opt pass (assets/source -> assets/3d)
cargo run --release -p asset-tools -- optimize-3d
# Keep db_01_full_water.glb unsimplified (--ratio 1.0) so hex-edge tessellation stays hole-free
glb-opt --ratio 1.0 --preserve-colors assets/source/db_01_full_water.glb assets/3d/db_01_full_water.glb

# 3. Rebuild low-poly impostors (assets/3d -> assets/impostors)
cargo run --release -p asset-tools -- optimize-impostors

# 4. Build release baker and re-bake all 3D tiles (and any features)
cargo build --release --bin baker
./scripts/bake.fish --all
# Or bake only non-tile features:
./scripts/bake.fish --features
```
