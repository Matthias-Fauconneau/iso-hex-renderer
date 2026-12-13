# Water Rendering Specification

Architecture and invariants for decoupling water from offline tile baking and rendering runtime water planes across all four render modes (`3d`, `impostor`, `scatter`, `sprite`). For coordinate conventions, see [coordinates.md](coordinates.md); for baking and asset conventions, see [baking.md](baking.md); for the core renderer pipelines, see [rendering.md](rendering.md).

## 1. Motivation & Design

- **No hex-seam or sprite-dilation artifacts**: Water is stripped during `optimize-3d` and ignored by `baker`, exposing the underlying submerged terrain bed (`BED_Y` / `RIVER_BED_Y`) in `3d`, `impostor`, `scatter`, and `sprite` passes.
- **Per-tile hex-fan approximation**: Sea/coast tiles (`WATER_Y = -0.03`) and upland rivers (`RIVER_WATER_Y = 0.14`) sit at different elevations, and `river_mouth_*` tiles transition from `0.14` on `W` (`x = -6`) to `-0.03` on `E`/`SE`/`NE` (`x >= 0`). Because a single plane cannot hit `0.14` at `x = -6` and `-0.03` at both `x = 0` (`N`/`S` corners) and `x = +6` (`E`), each tile's water surface is stored as a 7-vertex hex fan `fan_y: [center, c0..c5]` (center + 6 corners in GLB space). Flat/planar tiles evaluate a least-squares plane at those 7 vertices, while `river_mouth_*` slopes along the `W` triangle (`0.531 -> 0.361` aligned) and stays flat (`0.361`) on `E`, `SE`, and `NE`.
- **Renderer parity**: All four renderers (`3d`, `impostor`, `scatter`, `sprite`) render the same `water_plane.wgsl` hex-fan pass after their opaque terrain pass. Elevated upland river fans (aligned center height ~0.53 vs sea/slope ~0.36) tint olive-teal in the fragment shader by `fan_center_y`, matching the reference inlet; sea/slope water stays blue-teal.

## 2. Asset & Pipeline Contract

- **Source geometry (`assets/dualblob/`, `assets/river/`)**:
  - Sea/coast (`assets/dualblob/common.ulam`): `GROUND_Y = 0.28`, `WATER_Y = -0.03`, `BED_Y = -0.36`, `BOT_Y = -0.52` (pre-`align`; the global aligned offset is `+0.3909`, from the minimum authored Y across all source tiles).
  - Upland rivers (`assets/river/common.ulam`): `RIVER_WATER_Y = 0.14`, `RIVER_BED_Y = -0.18`, with `river_mouth_*` sloping from `RIVER_WATER_Y` down to `WATER_Y`.
  - **Underwater ground invariant**: Every tile with `receiver_water` must also include `receiver_ground` underneath (including `db_01_full_water`, which combines `mud_top` at `BED_Y` with `water`).
- **`asset-tools optimize-3d` (`tools/src/optimize_3d.rs`)**:
  - Accepts `--ignore-material <GLOB>` (comma-separated or repeatable, defaulting to `*_water`; pass `--ignore-material=` to disable) and `--max-plane-error` (default `0.15`).
  - Strips matching primitives before `glb-opt`, verifies `receiver_ground` is present whenever water is removed, filters out water vertices tucked below `receiver_ground`, fits a plane `y = a*x + b*z + c` (or pins `center_y` within `r < 0.6` and active boundary edges within `|dist_to_edge| < 0.15` using `a.max(b)` at shared corners when `max_error > 0.025` so `river_mouth_*` West edges keep aligned `0.531`), rejects geometry exceeding `--max-plane-error`, and writes `asset.extras.water_plane` (`{ fan_y: [center, c0..c5], max_error, rms_error }`) into `assets/3d/<tile>.glb` when visible water is present (full-land tiles like `db_02_full_land*` emit no `water_plane`).
  - `glb-opt` runs with `SimplifyOptions::LOCK_BORDER` so sloped river and coast boundary edges retain their exact `assets/source` vertices without creating subpixel cracks.
  - `asset-tools align` shifts `water_plane.fan_y` together with the mesh vertices whenever it changes `align_y_offset`, keeping the runtime water surface in the same frame as the terrain (otherwise the fan stays behind and exposes the submerged bed, most visibly as a dark wedge at river mouths).
- **`baker` (`src/bin/baker.rs`)**:
  - Defaults to `--ignore-material *_water` (pass `--ignore-material=` to include water).
- **Seamlessness (`tools/src/assert_seamless.rs`)**:
  - Validates `receiver_water` seams in directories that contain water (`assets/source`) and validates `receiver_ground` seams (including `db_01_full_water` submerged bed) in water-stripped directories (`assets/3d`, `assets/impostors`).

## 3. Runtime Water Pass

- **Metadata loading (`src/renderer/mod.rs`)**: `HexRenderer::new` reads `asset.extras.water_plane` from the JSON header of each `assets/3d/<variant>.glb`.
- **Shader (`shaders/water_plane.wgsl`)**:
  - Vertex shader generates an 18-vertex (6-triangle) hex fan in GLB XZ (`apothem = 6.001` to prevent 1px subpixel edge cracks), evaluates per-vertex `ly` from `fan_y_0` (`[center, c0, c1, c2]`) and `fan_y_1` (`[c3, c4, c5]`), rotates by `yaw_radians`, scales by `GLB_TO_WORLD_SCALE`, and projects with `view_proj`.
  - Before the water pass, `render_water_planes` copies the opaque terrain `D32_SFLOAT_S8_UINT` depth-stencil buffer into `water_depth_copy` and binds its `ImageAspects::DEPTH` view as `terrain_depth` (`texture_depth_2d`).
  - Fragment shader computes true geometric ray-path water depth (`raw_ray_depth`) and applies shelf-driven bathymetry (`shelf_t` from `biome_map.g`, gated away from the immediate shoreline via `smoothstep(0.012, 0.065, raw_ray_depth)` and `(1.0 - river_t)` so shallow beaches and river banks always feather smoothly to zero opacity while open sea deepens virtually up to `0.45`).
  - Beer-Lambert absorption (`color_t = 1 - exp(-ray_depth * 7.0)`, `body_alpha = 1 - exp(-ray_depth * 6.8)`) keeps shallow shelf water transparent so submerged sand, seagrass, rocks, and decals show through, transitioning to deep marine blue-teal offshore.
  - In lit modes (`lighting_mode != 0`), computes anti-aliased multi-octave world-space wave normals (`wave_gradient` attenuated by `dpdx`/`dpdy` footprint), subtle shallow-shelf caustics (`shallow_caustics`), Schlick dielectric Fresnel sky reflection, Blinn-Phong sun specular glints, and lacy shoreline surf foam; `lighting_mode == 0` (`albedo`) omits surface specular/Fresnel for clean structural/albedo parity. Interactive mode animates `time_secs` from `App::start_time`; headless renders fix `time_secs = 0.0` for deterministic parity.
  - **Shelf depth tint lives here, not in terrain depth.** The fragment samples the biome map (bindings 2/3) and adjusts `ray_depth` by the shelf-driven offset formerly baked into terrain depth (`mix(-0.65, 0.22, shelf_t) * (1/6) * submerged_t`, faded to 0 at the biome-map border so clamped edge texels cannot band the open sea). Terrain depth buffers (`hex_tile.wgsl` / `mesh3d.wgsl` frag depth) carry true surface depth only — an earlier benthic depth shift there corrupted the fan depth test at river mouths (fans rejected over channel beds whose shifted depth rose above the fan, reading as sand dams across outlets) in both sprite and 3D modes. Sampling biome twice per water fragment (terrain tint + this modulation) is the accepted cost of keeping terrain depth honest.
  - Alpha blending with `DepthCompare::Less`, `write_enable: true`, `D32_SFLOAT_S8_UINT` stencil test (`CompareOp::NotEqual` against `1`, `Replace` with `1`—preventing double-blended overlaps along `apothem = 6.001` shared edges), and Y-flipped Vulkan viewport (`offset = [0, h]`, `extent = [w, -h]`).
  - **Depth convention parity**: `use_world_y_depth = 0` uses `clip_pos.z` (matching `mesh3d.wgsl` in `3d`, `impostor`, and `scatter` modes; `ray_depth = max((terrain_z - water_z) * 100.0, 0.0)`); `use_world_y_depth = 1` outputs `clamp(0.5 - world_y * 0.1, 0.0, 0.9999)` (matching `hex_tile.wgsl` in `sprite` mode; `ray_depth = max((terrain_z - water_z) * 10.0, 0.0) / max(sin_pitch, 0.01)`).
- **Pass ordering (`src/app/paint.rs`)**:
  - `3d` / `impostor`: `mesh3d.render(...)` -> `render_water_planes(..., mesh3d.depth_view())` (skipped in `--3d-source` mode, which renders `assets/source/*.glb` directly).
  - `scatter`: `impostor.render(...)` -> `render_water_planes(..., impostor.depth_view())` -> `render_scatter(...)` (so elevated foliage composites over water).
  - `sprite`: `HexRenderer::render(...)` (terrain + underwater features, with shadow casters from all cells) -> `render_water_planes(..., HexRenderer::depth_view())` (storing depth via `AttachmentStoreOp::Store`) -> `HexRenderer::render_overlay(...)` (above-ground features, so semi-transparent edges alpha-blend over water while submerged bases remain occluded by water depth).
