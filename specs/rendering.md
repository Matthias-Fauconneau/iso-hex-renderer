# Impostor, Scatter, & Sun-Caster Shadow Pipeline

Architecture and invariants for low-poly impostors, scatter composition, projective sprite shading, and sun-caster shadow baking. For coordinate conventions and sign math, see [coordinates.md](coordinates.md); for the end-to-end asset & baking pipeline, see [baking.md](baking.md).

- **No runtime raymarching**: Runtime shaders must never raymarch; all shadows and lighting use pre-baked passes and analytical/buffer lookups.

## 1. Impostor Pipeline Runtime Contract

- **Pre-baked meshes (`assets/impostors/*.glb`)**: Produced via `asset-tools optimize-impostors` (see [baking.md](baking.md) §4 for optimization stages). Drops fine foliage while keeping terrain seams watertight via connected-border preservation.
- **Material filtering**: Substring matching via `--omit-material` strips non-ground primitives (e.g. canopy leaves) so the impostor mesh renders purely the base terrain and primary trunk structure.

## 2. Scatter + Impostor Composition

- **1x impostor background + elevated scatter foreground**: In `RendererMode::Scatter` and yaw transitions, `impostor_renderer` (`assets/impostors/*.glb`) renders the base terrain/trunks at 1x target resolution first (switching to `Mesh` shading while rotating), using `AttachmentStoreOp::Store` on `depth_attachment` so `impostor_depth` remains valid for the subsequent compute scatter pass. `Mesh3dRenderer` lazily loads only tile variants whose conservative AABB (`UNLOADED_VARIANT_BOUNDS_MIN/MAX`) intersects `view_proj` (or `shadow_view_proj` when the directional shadow pass runs), merging loaded variants into a single `merged_vb`/`merged_ib` with pre-baked `node_model`, a `Mesh3dMaterial` storage buffer + `mat_ds` (rebuilt only when new variants load), front-to-back instance/bucket sorting, and `draw_indexed_indirect`.
- **Single-pass 64-bit `atomicMin` scatter + occlusion culling in `shaders/scatter.wgsl`**: `baker` (`--mode foliage --impostor <IMPOSTOR.GLB>`) bakes a per-yaw `{yaw}_foliage.bin` (`FOL1` packed `u32` `(x | (y << 16))` coordinates across 7 2×2 `max` mip levels) for texels strictly in front of or absent from the impostor mesh. `render_scatter` packs visible tiles' `(point_offset, point_count, prefix_end)` into `ScatterTile` (using scalar `u32` tail padding in WGSL rather than `vec3<u32>` so the storage buffer stride stays 96 bytes matching Rust) and dispatches 1D (`64` threads/group) in a single `scatter_main` pass (`atomicMin` on `(depth_u32 << 32) | color_u32` in `array<atomic<u64>>`, unpacked by `scatter_resolve.wgsl`), while `impostor_depth` culls points behind impostor geometry (`texel_ndc_z > imp_z + 0.0002`, where `pixel_world_y = tile.world_pos.y + local_y` and `local_y = h_raw * u.height_scale`).
- **Mip-level scatter dispatch (`shaders/scatter.wgsl`, `src/app/paint.rs`)**: `paint_scatter` selects `mip_level` (`0..=6`) from `frame.tile_px` (`>= 256 -> 0`, `>= 128 -> 1`, `>= 64 -> 2`, `>= 32 -> 3`, `>= 16 -> 4`, `>= 8 -> 5`, `< 8 -> 6`), clamped in `render_scatter` to `min_mip_levels - 1`, and dispatches 1D over the selected mip's packed foliage points at `1:1` viewport resolution when zoomed out (no `256px/tile` buffer upscale), while sampling `albedo.rgb`, `normal`, and `shadow` at continuous `u.tex_lod = log2(512 / scatter_tile_px)`. `uv` scales `(px_coord + 0.5) * (1 << mip) / tile.tex_size` so odd-dimensioned sprite mips stay anchored to `tile.tex_size`, `scatter_cam_off` stays unrounded, and `floor(dst_px + 1e-4)` avoids boundary underflow. Optional `--rotate-half-res` (off by default) uses `mip_level + 1` and `0.5x` scatter resolution during rotation.
- **Free yaw**: Explicit `scatter` mode does not snap yaw to 60° steps (`has_free_yaw`).

## 3. Projective Sprite Shading (`--impostor-shading`, key `p`)

- **Modes**: `mesh` (impostor `.glb` shading only), `proj-checked` (default), `proj` (unconditional).
- **Nearest-neighbor sampling**: `proj_textures` (both albedo and height) use `Filter::Nearest` (`proj_sampler`) to prevent silhouette and height bleeding across foreground/background edges.
- **Height & yaw-match gating (`proj-checked`)**: A projected view sample is accepted only when `alpha >= 0.9`, `|sprite_height - local_y| <= 0.03` (occlusion check: ensures the 3D fragment matches the frontmost baked surface height rather than a hidden trunk/ground behind a canopy), and its yaw-match (`1 - blend` or `blend`) passes gating:
  - With a fallback (`use_caster_shadow != 2u`, e.g. `both` / `impostor`): `t = clamp((match - 0.5) * 2, 0, 1)` and `w = t^2`, easing smoothly to `0` at `blend = 0.5` (`30°` mid-rotation) so `proj` hands off without popping to 100% `caster_shadow_buf` / impostor shading, and combining shadows via `mix(caster_vis, min(caster_vis, proj_intra_vis), proj_shadow_w)` so `proj` never erases `caster` inter-tile shadows.
  - Without a fallback (`use_caster_shadow == 2u`, `--3d-shadow proj` proj-only): `w_a = 1 - blend` and `w_b = blend` (`w_a + w_b = 1`), cross-fading full-strength intra-tile shadows across `[0, 1]`.

## 4. Sun-Caster Shadow Baking & Runtime

- **Receiver-only material exclusion (`src/bin/baker.rs`)**: `.ulam` scripts tag ground/mud/water surfaces via `material(..., name: "receiver_*")`, and `baker` skips `!prim.casts_shadow` primitives during `--sun-out` so only elevated trunks/foliage/pillars cast shadows without any magic `world_y` threshold.
- **Metadata validation**: `scripts/bake.fish` writes `sun_elev` (`77°`) alongside `pitch` (`45°`), and `HexRenderer` asserts that all baked variants match and agree with the runtime sun elevation.
- **Shadow modes**:
  - `scatter` / yaw transitions render `shadow_buffer` once via `render_caster_shadows` and share it with the impostor background (skipping `Mesh3dRenderer`'s depth shadow pass).
  - `3d`, `impostor`, and `scatter` modes support `--3d-shadow <map|caster|proj|both>` (cycle interactively with `g`; in `scatter`, `map` behaves like `both`, `caster` skips `intra_vis`/`proj`, and `proj` skips `render_caster_shadows`).
    - `shadow_buffer` is camera-centered and sized to the visible viewport (`world_to_shadow_uv`), stored as `R16G16_UNORM` (`R = shadow_alpha`, `G = clamp(caster_top_y / height_scale, 0, 1)` with `BlendOp::Max`). `height_scale` (`2` by default in `scripts/bake.fish`, passed via `--world-y-scale` to `baker` and written to `assets/baked/<variant>/height_scale`) is validated at load time by `HexRenderer` and passed via uniforms (`u.height_scale`) to `shadow_pass.wgsl`, `hex_tile.wgsl`, `scatter.wgsl`, and `mesh3d.wgsl` so `height.ktx2`, `sun_caster.ktx2`, and `shadow_buffer` share one configurable world-Y headroom (`y_scale = px_per_world * cos_pitch`). `mesh3d.wgsl`'s `sample_caster_shadow` applies a normal-offset bias (`0.025`) and smooth `caster_top_y` height gate to prevent tall impostors from self-shadowing.
  - **60°-bracketed caster shadow caching**: `paint_3d` and `paint_scatter` cache `caster_shadow_buf` across small pans (`PAN_PAD = 3.0`) and `60°` yaw brackets centered on `shadow_ref_angle = (floor(view_angle / FRAC_PI_3) + 0.5) * FRAC_PI_3` (`caster_rot_sin_cos` in `Mesh3dUniforms` and `ScatterUniforms` rotates world/view coordinates into `shadow_ref_angle` space). `HexRenderer::render` invalidates `cached_caster_shadow` whenever `sprite` overwrites `shadow_buffer`.
- **Why `world_y` instead of sun-space `Z` depth**: `baker` fits each tile/angle with its own ortho bounds, so normalized `Z` would vary per tile. `world_y` shares a global `Y = 0` origin and `* sqrt(3)` scale across all tiles, allowing `BlendOp::Max` compositing in `shadow_buffer` and direct comparison against `biased_y` without a sun-space projection matrix.
- **Height-gating vs `shadow_map` depth-compare**: `smoothstep(biased_y - 0.01, biased_y + 0.05, caster_top_y)` is geometrically equivalent to `shadow_map_z < ndc.z - bias`, except `caster_top_y` is 2px-disk-dilated and `max`-mipmapped so `coverage` edges have valid heights—making `caster` slightly prone to over-shadowing uneven canopy tops compared to exact per-pixel `D32_SFLOAT` PCF.
- **`proj` vs `caster` tradeoffs**:
  - `proj` (`{yaw}_shadow_{sun_rel}.ktx2`) resolves multi-layer intra-tile self-shadowing at 512px/tile, but has camera-occlusion blind spots (e.g. behind trunks near light yaw `0°`) and no inter-tile shadows.
  - `caster` (`sun_caster` → `shadow_buffer`) has no camera-occlusion blind spots and handles inter-tile shadows with fractional coverage, but only stores one max `caster_top_y` per sun column.
  - `both` combines them (`min(caster, proj)`). In `sprite`/`scatter`, `proj` (`intra_vis`) has no occlusion blind spots because only baked-visible pixels are drawn, so `caster` only adds inter-tile shadows there.

## 5. Baked Texture Layout (`assets/baked/<tile>/`)

- `{yaw}_albedo.ktx2`: BC7 (`intel_bc7`), sRGB RGBA with 7 alpha-weighted box mipmaps.
- `{yaw}_normal.ktx2`: BC5 (`R8G8_UNORM`), 2-channel view-space `(vx, vy)` normal (`vz >= 0` reconstructed in shader and un-pitched by `pitch` into view-rotated world space, preserving downward `world_n.y < 0` normals; 7 alpha-weighted box mipmaps).
- `{yaw}_height.ktx2`: BC4 (`R8_UNORM`), scaled `local_y` (7 2×2 `max` mipmaps).
- `{yaw}_foliage.bin`: `FOL1` binary, packed `u32` `(x | (y << 16))` foliage coordinates across 7 2×2 `max` mip levels (replaces `{yaw}_foliage.ktx2`).
- `{yaw}_shadow_{sun_rel}.ktx2`: BC4 (`R8_UNORM`), 6 per camera yaw (one per relative sun direction), intra-tile visibility (`intra_vis`; 7 alpha-weighted box mipmaps).
- `{yaw}_biome_mask.ktx2`: BC4 (`R8_UNORM`), linear `biome_weight` mask (`0` on ground features/foliage/water, `1` on unconstrained ground; 7 alpha-weighted box mipmaps).
- `sun_caster_{0..5}.ktx2` / `sun_meta_{0..5}.json`: per-`sun_rel` (`cell.yaw_index % 6`) sun-view 2×2 supersampled fractional coverage (`R`) + dilated `world_y` (`G`), baked at `--sun-resolution 1024` with a full mipmap chain (2×2 box filter for `R` coverage, conservative 2×2 max for `G` `world_y`) for inter-tile shadows (`sun_caster.ktx2` / `sun_meta.json` kept as `sun_rel = 0` aliases).

## 6. Runtime Biome Shading & `biome_weight` Mask

- **Design invariant (no per-tint tile variants)**: Full-tile ground tints must be handled through this runtime biome mechanism rather than by authoring separate tinted tile variants. Baking full-tile tints into discrete tile assets causes either a combinatorial explosion of transition tiles or regular hexagonal honeycomb tiling artifacts across tile boundaries.
- **Authoring & glTF transport**: `.ulam` scripts author `biome_weight` (`0.0` on ground features such as coastal grass, meadow turf, shoreline fringes, water, and foliage; `1.0` on generic unconstrained ground). `ulam` exports `biome_weight` as `TEXCOORD_1.x` on vertex-colored primitives and as a linear `L8` PNG in `occlusionTexture` on `tex_res > 0` textured primitives (`receiver_ground`).
- **Offline baking**: `baker --mode biome-mask` (`shaders/baker.wgsl` `fs_biome_mask`) reads `occlusionTexture.r` (or `TEXCOORD_1.x` fallback), dilates receiver edges by 6 passes, and writes `{yaw}_biome_mask.ktx2` (`BC4`, linear).
- **Runtime shading (`hex_tile.wgsl`, `scatter.wgsl`, `mesh3d.wgsl`)**: All four renderers (`3d`, `impostor`, `scatter`, `sprite`) apply the same `apply_biome_shading(albedo_rgb, world_xz, biome_weight, coast_factor)` function before lighting:
  - `App::paint_frame` runs `ensure_mangrove_coverage` before checking `biome_map_epoch != Some(world_epoch)` so `biome_map`, terrain decals, and per-cell `decal_slice` rebuild on the same frame that streaming adds cells (preventing 1-frame decal flicker).
  - `world_xz` is unrotated world-space XZ (computed via `view_sin_cos` in `hex_tile.wgsl` and `scatter.wgsl` so biome noise stays world-locked across camera rotations).
  - `coast_factor` (`HexCell.coast_factor`, `0.0` on water, `0.15` coastal ring 1, `0.55` ring 2, `0.90` inland) is blended with 3-octave world-space FBM (`biome_fbm(world_xz * 0.055)`) to shift `biome_weight > 0` ground between dark coastal mud and warm golden savanna loam while leaving `biome_weight == 0` features untouched.
