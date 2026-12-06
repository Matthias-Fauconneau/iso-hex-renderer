# Audit: Negative Viewport Height & Naga Y-Flip Removal (`2026-12-06`)

**Status:** Passed (spec discrepancy fixed in `813b6c8`; all E2E checks pass)  
**Spec:** [specs/coordinates.md](../coordinates.md)

## Scope

Audit [specs/coordinates.md](../coordinates.md) against `build.rs`, Vulkan pipeline viewports and rasterization state, and shader vertical clip/NDC transforms after switching from Naga's `ADJUST_COORDINATE_SPACE` Y-flip to Vulkan negative viewport height.

## Findings

1. **`build.rs` (`27-29`)**:
   - `naga::back::spv::Options::default()` has `WriterFlags::ADJUST_COORDINATE_SPACE` explicitly removed (`spv_options.flags.remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE)`).
   - Vertex shaders emit Cartesian `+Y`-up `clip_pos.y` unmodified.

2. **Pipeline Viewports (`offset = [0.0, height]`, `extent = [width, -height]`)**:
   - `src/renderer/mod.rs`: `shadow_pipeline` (`1356-1359`), `hex_pipeline` (`1496-1499`), `resolve_pipeline` (`2004-2007`).
   - `src/renderer/mesh3d.rs`: `shadow_map` pass (`1194-1197`), main 3D/impostor pass (`1382-1385`).
   - `src/bin/baker.rs`: `sun_shadow` (`2654-2657`), `sun_caster` (`2845-2848`), `foliage` (`2995-2998`), main baker pass (`3158-3161`).

3. **Pipeline Rasterization State (`front_face`)**:
   - `src/renderer/mesh3d.rs:598` and `src/bin/baker.rs:2166` set `front_face: FrontFace::CounterClockwise` (`src/renderer/mod.rs` pipelines use `CullMode::None` with default `FrontFace::CounterClockwise`).
   - **Discrepancy resolved (`813b6c8`)**: `specs/coordinates.md` previously stated `front_face` was inverted to `vk::FrontFace::CLOCKWISE`. Because Vulkan evaluates triangle signed area in framebuffer space *after* the viewport transform—and removing Naga's Y-flip while negating viewport height yields the exact same framebuffer coordinates—`FrontFace::CounterClockwise` preserves backface culling.

4. **Vertical Clip/NDC & Screen Transforms**:
   - `shaders/hex_tile.wgsl:55-65`: `pixel_pos = sprite_world_px - u.camera_offset`, `ndc.y = -pixel_pos.y * u.view_proj_scale.y` -> `+cam_off_px[1] * (2.0 / height)` in Cartesian `+Y`-up `ndc.y`.
   - `src/renderer/mesh3d.rs:233-256` (`build_iso_ortho_view_proj`): `view[3][1] = camera_offset_px[1] / px_per_world`, `proj[1][1] = (2.0 * px_per_world) / height.max(1.0)` -> `+camera_offset_px[1] * (2.0 / height)` in Cartesian `+Y`-up `clip_y`.
   - `shaders/shadow_pass.wgsl:61-62`: `clip_pos.y = 1.0 - shadow_uv.y * 2.0` maps `shadow_uv.y = 0.0` (`-wz` North) to `+1.0`, rasterizing to `y = 0` (top of `shadow_buffer`) under negative viewport height.
   - `shaders/scatter.wgsl:124-126` & `src/app/paint.rs:527-530`: `dst_px = tile.screen_pos + rot_px - u.camera_offset + vp_half` subtracts `scatter_cam_off[1]` in screen-pixel space (`0` at top).

## Verification (`cargo run --release -p asset-tools -- e2e`)

- **Tier 1 (`cargo test -p iso-hex-renderer`)**: 7/7 `baker.rs` tests passed (including `world-y` uprightness check); 12/12 `main.rs` tests passed.
- **Tier 2 (assets)**: `assets/source`, `assets/3d`, `assets/impostors` seamless checks (42 tiles each) and 2580 baked `KTX2`/`FOL1` files passed.
- **Tier 3 (headless GPU parity)**:
  - `pan_direction_{sprite,3d,impostor,scatter}`: all passed (`dy = -36.00px`).
  - `upright_and_culling`: passed (`blue_front=629, yellow_back=0, tip_y=321.8 < wall_y=341.9`).
  - All 13 `debug_*` and `mangrove_*` cross-mode parity cases passed.
