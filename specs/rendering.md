# Hybrid Renderer Overview

High-level map of the render modes and where each contract lives in detail: impostor/scatter composition in [impostor-scatter.md](impostor-scatter.md), shadow modes in [shadows.md](shadows.md), biome shading in [biome.md](biome.md), baked assets in [baking.md](baking.md), water in [water.md](water.md), coordinates in [coordinates.md](coordinates.md).

- **No runtime raymarching**: runtime shaders must never raymarch; all shadows and lighting use pre-baked passes and analytical/buffer lookups.

## Shader bindings

Uniform/storage structs are generated from SPIR-V reflection by the local `vulkano-spirv` fork (standalone gitignored checkout, path-patched like `ui/`; emits explicit padding from `Offset` decorations plus per-struct `size_of` asserts). We don't use upstream `vulkano-shaders` (yet): it is a shaderc/slangc-compiling monolith whose generated loaders and `Padded` construction API would churn every uniform site plus the `ui` integration, while our pipeline is reflection-only by design (naga WGSL in `build.rs`, ld-embedded `_binary_*_spv` symbols, `ui` loaders). Upstream's layout handling is more general (per-element strides via `Padded`); revisit if it gains a matching reflection-only mode or our offset-assert PR lands. See the fork's README for the full comparison.

## Modes

- **sprite**: baked 512px sprites per tile/yaw plus the shared runtime water fans; stepped 60° yaw with transition blending through the scatter path. Cheapest mode; unaligned initial yaw autorotates to the nearest step.
- **scatter**: impostor terrain base at 1× resolution plus a single-pass foliage-point foreground (mip-dispatched by screen tile size); free yaw, no snapping.
- **impostor**: trimmed meshes from `assets/impostors` with projective sprite shading (`--impostor-shading mesh|proj-checked|proj`) reprojecting baked foliage detail onto the mesh.
- **3d**: full meshes from `assets/3d` (or unoptimized `assets/source` with `--3d-source`); also selected automatically at close zoom above `--3d-tile-px` (0 disables).

All modes share world-space biome shading ([biome.md](biome.md)), runtime hex-fan water ([water.md](water.md)), the shadow system below, and `--lighting albedo|diffuse|shadowed|shadow-debug` (key `m`; albedo/diffuse skip shadow terms). Verification tiers: [testing.md](testing.md).

## Shadows (summary)

`--3d-shadow map|caster|proj|both` (key `g`): runtime shadow map (`map`), baked intra-tile visibility (`proj`), and/or runtime sun-caster inter-tile shadows composited through a shared `shadow_buffer` in `world_y` space. Details — modes, 60°-bracketed caching, height gating, tradeoffs: [shadows.md](shadows.md). Baking: [baking.md](baking.md) §5–§7.

## Biome shading (summary)

Four world-space channels (savanna/shelf/mud/sand) tint terrain ground continuously across hex seams, gated per-texel by the baked `biome_weight` mask (features and grass untinted). Definitions, caching, and application order: [biome.md](biome.md).
