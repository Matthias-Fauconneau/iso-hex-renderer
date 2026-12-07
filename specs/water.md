# Water Rendering Specification

Architecture and invariants for decoupling water from offline tile baking and rendering runtime water planes across all four render modes (`3d`, `impostor`, `scatter`, `sprite`). For coordinate conventions, see [coordinates.md](coordinates.md); for baking and asset conventions, see [baking.md](baking.md); for the core renderer pipelines, see [rendering.md](rendering.md).

## 1. Motivation & Design

- **No hex-seam or sprite-dilation artifacts**: Water is stripped during `optimize-3d` and ignored by `baker`, exposing the underlying submerged terrain bed (`BED_Y` / `RIVER_BED_Y`) in `3d`, `impostor`, `scatter`, and `sprite` passes.
- **Per-tile plane approximation**: Sea/coast tiles (`WATER_Y = -0.03`) and upland rivers (`RIVER_WATER_Y = 0.14`) sit at different elevations, and `river_mouth_*` tiles transition between them. Fitting a per-variant plane `y = a*x + b*z + c` in GLB space captures flat sea, flat rivers, and sloped river mouths uniformly.
- **Renderer parity**: All four renderers (`3d`, `impostor`, `scatter`, `sprite`) render the same `water_plane.wgsl` hex-fan pass after their opaque terrain pass.

## 2. Asset & Pipeline Contract

- **Source geometry (`ulam/`)**:
  - Sea/coast (`ulam/dualblob/common.ulam`): `GROUND_Y = 0.28`, `WATER_Y = -0.03`, `BED_Y = -0.36`, `BOT_Y = -0.52` (pre-`align` `+0.52` shift).
  - Upland rivers (`ulam/river/common.ulam`): `RIVER_WATER_Y = 0.14`, `RIVER_BED_Y = -0.06`, with `river_mouth_*` sloping from `RIVER_WATER_Y` down to `WATER_Y`.
  - **Underwater ground invariant**: Every tile with `receiver_water` must also include `receiver_ground` underneath (including `db_01_full_water`, which combines `mud_top` at `BED_Y` with `water`).
- **`asset-tools optimize-3d` (`tools/src/optimize_3d.rs`)**:
  - Accepts `--ignore-material <GLOB>` (comma-separated or repeatable, defaulting to `*_water`; pass `--ignore-material=` to disable) and `--max-plane-error` (default `0.15`).
  - Strips matching primitives before `glb-opt`, verifies `receiver_ground` is present whenever water is removed, filters out water vertices tucked below `receiver_ground`, fits `y = a*x + b*z + c` via least squares, rejects non-planar geometry exceeding `--max-plane-error`, and writes `asset.extras.water_plane` (`{ a, b, c, max_error, rms_error }`) into `assets/3d/<tile>.glb` when visible water is present (full-land tiles like `db_02_full_land*` emit no `water_plane`).
- **`baker` (`src/bin/baker.rs`)**:
  - Defaults to `--ignore-material *_water` (pass `--ignore-material=` to include water).
- **Seamlessness (`tools/src/assert_seamless.rs`)**:
  - Validates `receiver_water` seams in directories that contain water (`assets/source`) and validates `receiver_ground` seams (including `db_01_full_water` submerged bed) in water-stripped directories (`assets/3d`, `assets/impostors`).

## 3. Runtime Water Pass (v0)

- **Metadata loading (`src/renderer/mod.rs`)**: `HexRenderer::new` reads `asset.extras.water_plane` from the JSON header of each `assets/3d/<variant>.glb`.
- **Shader (`shaders/water_plane.wgsl`)**:
  - Vertex shader generates an 18-vertex (6-triangle) hex fan in GLB XZ (`apothem = 6.0`), evaluates `ly = plane_abc.x * lx + plane_abc.y * lz + plane_abc.z`, rotates by `yaw_radians`, scales by `GLB_TO_WORLD_SCALE`, and projects with `view_proj`.
  - Fragment shader outputs a translucent teal water plane (`vec4(0.04, 0.22, 0.28, 0.60)`) with alpha blending, `DepthCompare::LessOrEqual`, depth write disabled, and Y-flipped Vulkan viewport (`offset = [0, h]`, `extent = [w, -h]`).
  - **Depth convention parity**: `use_world_y_depth = 0` uses `clip_pos.z` (matching `mesh3d.wgsl` in `3d`, `impostor`, and `scatter` modes); `use_world_y_depth = 1` outputs `clamp(0.5 - world_y * 0.1, 0.0, 0.9999)` (matching `hex_tile.wgsl` in `sprite` mode).
- **Pass ordering (`src/app/paint.rs`)**:
  - `3d` / `impostor`: `mesh3d.render(...)` -> `render_water_planes(..., mesh3d.depth_view())` (skipped in `--3d-source` mode, which renders `assets/source/*.glb` directly).
  - `scatter`: `impostor.render(...)` -> `render_water_planes(..., impostor.depth_view())` -> `render_scatter(...)` (so elevated foliage composites over water).
  - `sprite`: `HexRenderer::render(...)` -> `render_water_planes(..., HexRenderer::depth_view())`.
