# Impostor, Scatter, & Sun-Caster Shadow Pipeline

Architecture and invariants for low-poly impostors, scatter composition, projective sprite shading, and sun-caster shadow baking. For coordinate conventions and sign math, see [coordinates.md](coordinates.md); for the end-to-end asset & baking pipeline, see [baking.md](baking.md).

- **No runtime raymarching**: Runtime shaders must never raymarch; all shadows and lighting use pre-baked passes and analytical/buffer lookups.

## 1. Impostor Optimization (`scripts/optimize_impostors.py`)

- **Area trimming over uniform decimation**: `glb-opt --ratio` simplifies every submesh/primitive independently, which crushes coarse ~800-tri terrain/water primitives before high-poly leaves. `optimize_impostors.py` trims triangles below `--min-area` (`0.01`) instead, then runs `glb-opt --ratio 1.0` for vertex cache/fetch compaction.
- **Connected-border preservation**: Small triangles within `--border-eps` (`0.1`) of the hex apothem (`6.0`) are preserved **only** if their connected component contains at least one `area >= min_area` triangle inside the core (`hex_dist < apothem - border_eps`). This keeps terrain seams watertight while trimming disconnected overhanging foliage.
- **glTF 2.0 validity**: Empty primitives and 0-count accessors are pruned and the `BIN` chunk is repacked so `gltf::import` validation passes.

## 2. Scatter + Impostor Composition

- **1x impostor background + elevated scatter foreground**: In `RendererMode::Scatter` and yaw transitions, `impostor_renderer` (`assets/impostors/*.glb`) renders the base terrain/trunks at 1x target resolution first.
- **Foliage mask + occlusion culling in `shaders/scatter.wgsl`**: `baker` (`--mode foliage --impostor <IMPOSTOR.GLB>`) bakes a per-yaw `{yaw}_foliage.ktx2` mask marking texels strictly in front of or absent from the impostor mesh. When `has_impostor_depth != 0`, `scatter.wgsl` culls non-foliage texels (`foliage < 0.5`) via this mask and uses `impostor_depth` only for occlusion behind impostor geometry (`texel_ndc_z > imp_z + 0.0002`), preserving low foliage resting on the terrain/impostor surface.
- **Pinhole resolve (`shaders/scatter_resolve.wgsl`)**: Uses a yaw-dependent pinhole fill radius (`0` when aligned to a 60° yaw so borders are never fattened, `1..=2` between yaws) gated by opposite-side bracketing so only interior foliage gaps are filled, and alpha-blends over the impostor background (`AttachmentLoadOp::Load`). When aligned (`transition_blend` within `0.02` of `0` or `1`), the far bracketing yaw pass is skipped.
- **Free yaw**: Explicit `scatter` mode does not snap yaw to 60° steps (`has_free_yaw`).

## 3. Projective Sprite Shading (`--impostor-shading`, key `p`)

- **Modes**: `mesh` (impostor `.glb` shading only), `proj-checked` (default), `proj` (unconditional).
- **Nearest-neighbor sampling**: `proj_textures` (both albedo and height) use `Filter::Nearest` (`proj_sampler`) to prevent silhouette and height bleeding across foreground/background edges.
- **Height & yaw-match gating (`proj-checked`)**: A projected view sample is accepted only when `alpha >= 0.9`, `|sprite_height - local_y| <= 0.03`, and its yaw-match weight (`1 - blend` or `blend`) is `>= 0.25`. Accepted views are weighted by `match^2` and blended with the impostor's own shading (and `min`-combined with `proj_shadow_ids` intra-tile visibility when shadowed) so occluded or mid-rotation surfaces fall back smoothly.

## 4. Sun-Caster Shadow Baking & Runtime

- **Receiver-only material exclusion (`src/bin/baker.rs`)**: `.ulam` scripts tag ground/mud/water surfaces via `material(..., name: "receiver_*")`, and `baker` skips `!prim.casts_shadow` primitives during `--sun-out` so only elevated trunks/foliage/pillars cast shadows without any magic `world_y` threshold.
- **Metadata validation**: `scripts/bake.fish` writes `sun_elev` (`77°`) alongside `pitch` (`45°`), and `HexRenderer` asserts that all baked variants match and agree with the runtime sun elevation.
- **Shadow modes**:
  - `scatter` / yaw transitions render `shadow_buffer` once via `render_caster_shadows` and share it with the impostor background (skipping `Mesh3dRenderer`'s depth shadow pass).
  - `3d` and `impostor` modes support `--3d-shadow <map|caster|proj>` (cycle interactively with `g`).
  - `shadow_buffer` is camera-centered and sized to the visible viewport (`world_to_shadow_uv`), stored as `R16G16_UNORM` (`R = shadow_alpha`, `G = clamp(caster_top_y * 0.5, 0, 1)` with `BlendOp::Max`). `mesh3d.wgsl`'s `sample_caster_shadow` applies a normal-offset bias (`0.025`) and smooth `caster_top_y` height gate to prevent tall impostors from self-shadowing.

## 5. Baked Texture Layout (`assets/baked/<tile>/`)

- `{yaw}_albedo.ktx2`: BC7 (`intel_bc7`), sRGB RGBA with mipmaps (`--mipmap-mode albedo`).
- `{yaw}_normal.ktx2`: BC5 (`R8G8_UNORM`), 2-channel `xz` normal (`n_y` reconstructed in shader; no B/A channels).
- `{yaw}_height.ktx2`: BC4 (`R8_UNORM`), scaled `local_y`.
- `{yaw}_foliage.ktx2`: BC4 (`R8_UNORM`), binary foliage mask (`255` where full mesh is in front of or absent from the impostor, `0` otherwise).
- `{yaw}_shadow_{sun_rel}.ktx2`: BC4 (`R8_UNORM`), 6 per camera yaw (one per relative sun direction), intra-tile visibility (`intra_vis`).
- `sun_caster_{0..5}.ktx2` / `sun_meta_{0..5}.json`: per-`sun_rel` (`cell.yaw_index % 6`) sun-view 2×2 supersampled fractional coverage (`R`) + dilated `world_y` (`G`), baked at `--sun-resolution 1024` with a full mipmap chain (2×2 box filter for `R` coverage, conservative 2×2 max for `G` `world_y`) for inter-tile shadows (`sun_caster.ktx2` / `sun_meta.json` kept as `sun_rel = 0` aliases).
