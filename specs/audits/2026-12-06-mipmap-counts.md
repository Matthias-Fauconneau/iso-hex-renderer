# Audit: View Pass Mipmap Counts (`2026-12-06`)

**Status:** Passed (spec aligned with implementation)  
**Spec:** [specs/baking.md](../baking.md)

## Scope

Verify whether view-pass mipmap counts (`albedo`, `normal`, `height`, `foliage.bin`, `shadow`) agree across:
1. CLI invocation (`scripts/bake.fish`)
2. Offline baker generation (`src/bin/baker.rs`)
3. Runtime dispatch (`src/app/paint.rs`, `src/renderer/mod.rs`)

## Findings

1. **CLI invocation (`scripts/bake.fish:159-164`)**:
   - Invokes `baker` with `--zstd --mipmap --mipmap-count 7 --mipmap-filter lanczos3` and no `--mipmap-mode` filter.
   - Requests 7 mip levels (`0..=6`) for all view passes.

2. **Baker generation (`src/bin/baker.rs:1563-1630`)**:
   - `generate_mips` is `true` for every mode when `mipmap_modes` is empty.
   - `RenderMode::Foliage` calls `build_rgba8_mips(..., ktx2.mipmap_count)` and `encode_foliage_bin(&mips)`, writing 7 levels into `{yaw}_foliage.bin`.
   - `RenderMode::Albedo`, `RenderMode::WorldY`, `RenderMode::Normals`, and `RenderMode::Shadow` all pass `ktx2.mipmap_count` (`Some(7)`) to `build_rgba8_mips` / `build_r16_max_mips` / `build_rgba16_mips`, writing 7 levels into each KTX2 file.

3. **Runtime dispatch (`src/app/paint.rs:489-508`, `src/renderer/mod.rs:1793-1815`)**:
   - `paint.rs` selects `mip_level` in `0..=6` based on `frame.tile_px` (using mip 5 for `8.0..16.0` px and mip 6 for `< 8.0` px, or `< 16.0` px when `is_rotating && self.rotate_half_res`).
   - `paint_scatter` in `src/renderer/mod.rs` clamps `req_mip` to `min_tex_mips.min(min_fol_mips).saturating_sub(1)`, so both `{yaw}_foliage.bin` and the view KTX2 textures (`albedo`, `normal`, `height`, `shadow`) require all 7 levels (`0..=6`) to avoid clamping at mip 4.

## Verification

- Inspected `assets/baked/dense_00_none/0_*` headers:
  - `0_albedo.ktx2`, `0_normal.ktx2`, `0_height.ktx2`, `0_shadow_{0..5}.ktx2`: `levelCount = 7`
  - `0_foliage.bin`: `FOL1`, `mip_count = 7`
- Confirmed `specs/baking.md` documents 7 levels across all view-pass outputs.
