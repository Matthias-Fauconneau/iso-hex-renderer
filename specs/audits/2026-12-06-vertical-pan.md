# Audit: Vertical Camera Panning Across Render Paths (`2026-12-06`)

**Status:** Passed (all paths aligned; `specs/coordinates.md` clarified in `9b898cf`)  
**Spec:** [specs/coordinates.md](../coordinates.md)

## Scope

Verify that positive vertical camera pan (`+cam_off_px[1]`) consistently translates rendered geometry **upward** on screen (`-y` screen displacement) across `sprite`, `3d`/`impostor`, and `scatter`, and confirm alignment via headless image comparison.

## Findings

1. **`sprite` (`shaders/hex_tile.wgsl:55-57`, `src/app/paint.rs:733-734`)**:
   - `pixel_pos = sprite_world_px - u.camera_offset` and `ndc.y = -pixel_pos.y * u.view_proj_scale.y`, where `u.camera_offset = frame.cam_off_px` and `u.view_proj_scale.y = 2.0 / frame.height`.
   - Positive `cam_off_px[1]` adds `+cam_off_px[1] * (2.0 / height)` to WGSL `ndc.y`.
   - Because `build.rs:27-29` compiles WGSL with `naga::back::spv::Options::default()`, Naga applies its SPIR-V coordinate-space Y-flip, so positive WGSL `ndc.y` moves geometry **upward** on screen.

2. **`3d` / `impostor` (`src/renderer/mesh3d.rs:233-256`, `shaders/mesh3d.wgsl:99`)**:
   - `build_iso_ortho_view_proj` sets `view[3][1] = camera_offset_px[1] / px_per_world` and `proj[1][1] = sy = (2.0 * px_per_world) / height.max(1.0)`.
   - `mat4_mul(proj, view)` yields a clip-space Y offset of `+camera_offset_px[1] * (2.0 / height)` in WGSL `clip_pos.y`, matching `hex_tile.wgsl` identically.

3. **`scatter` (`shaders/scatter.wgsl:125`, `src/app/paint.rs:527-530`, `shaders/scatter_resolve.wgsl:77`)**:
   - `dst_px = tile.screen_pos + rot_px - u.camera_offset + vp_half` with `u.camera_offset.y = (frame.cam_off_px[1] * sy_scale).round()`.
   - `scatter.wgsl` indexes the scatter buffer in screen-pixel space (`px.y = 0` at top, sampled via `floor(pos.xy * u.inv_scale)` in `scatter_resolve.wgsl`), so subtracting positive `u.camera_offset.y` decreases `dst_px.y` and moves geometry **upward**.

## Visual Verification (`./scripts/compare_modes.py`, `1280x720`)

- **Pan direction (`--renderer sprite --debug-world --pan 0,0` vs `--pan 0,120`)**:
  - `Diff: 11.78% pixels > 5/255, mean abs diff = 8.39`; `--pan 0,120` visibly shifts the hex cluster upward.
- **`sprite` vs `3d --3d-shadow map` (`--common "--debug-world --pan 0,120"`)**:
  - `Diff: 3.57% pixels > 5/255, mean abs diff = 0.53`; features remain aligned.
- **`sprite` vs `3d --3d-shadow map` (`--common "--pan 0,120"`)**:
  - `Diff: 60.54% pixels > 5/255, mean abs diff = 11.86`; riverbanks and coastlines remain vertically aligned.
- **`scatter` vs `3d --3d-shadow map` (`--common "--pan 0,120"`)**:
  - `Diff: 59.67% pixels > 5/255, mean abs diff = 12.61`; features remain vertically aligned.
