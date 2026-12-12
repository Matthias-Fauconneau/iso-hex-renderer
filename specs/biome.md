# Runtime Biome Shading & World-Space Biome Map

World-space tint fields carried in one RGBA texture (the *biome map*), sampled per fragment by the terrain shaders, gated per-texel by the baked `biome_weight` mask. Authoring/transport of `biome_weight` (`0.0` on grass/turf/fringes/water/foliage, `1.0` on unconstrained ground; `ulam` TEXCOORD_1.x / L8 mask) and its bake (`baker --mode biome-mask`, 6-pass receiver dilation → `{yaw}_biome_mask.ktx2`) are specified in [baking.md](baking.md) §2/§5/§6.

## Channels

All four channels are continuous fields derived from the shared water field `sample_water_field(x, z) -> (elev, chan_factor)` (`crates/world/src/procedural.rs`), so contours follow terrain/network geometry, never tile boundaries:

| Ch | Name | Definition | Runtime effect |
| :--- | :--- | :--- | :--- |
| R | savanna | `coast_elev*0.45 + fbm(x*0.055)*0.55`, reduced by `1-0.45*swale` in wet swales; `coast_elev = clamp((elev-thr)/0.28)` | mixes ground toward warm savanna loam (`x(0.95, 1.30, 0.62)`) |
| G | shelf | `max(elev_shelf, chan_shelf)`; `elev_shelf = 1-smoothstep(0.06, 0.30, depth_below + warp)`, `warp = fbm(x*0.22)*0.16`; `chan_shelf = 1-smoothstep(0, 0.85, chan_factor)` | reef shelf: seabed depth shift + benthic seagrass/sand (below) |
| B | mud | `max(bank, tidal_zone) * (0.55+0.45*noise)`; bank by distance to river centerline segments (0.5–1.5 falloff), tidal zone = elevation band around the threshold × segment proximity | dark mud tint (`(0.165, 0.145, 0.108)`) on beds/banks/flats |
| A | sand | elevation band `smoothstep(thr-0.04, thr+0.10, elev) * (1-smoothstep(thr+0.22, thr+0.55, elev))`, broken by fbm noise | pale sand apron (`(0.52, 0.48, 0.38)`) just above the waterline, applied after mud |

## Build & caching

- `build_biome_map_cached`: texels sit on a power-of-two lattice (`BASE_STEP = 1/32` world, per-axis level chosen so `size` texels cover the span); extending the world reuses every previously computed texel and only evaluates new ones. Cache key includes `mud_epoch` (river-network rebuilds invalidate mud). Memory is bounded: all levels drop when the cache exceeds 4M texels.
- Renderer texture size is 1024² (`paint_frame`); texel fills are parallel (rayon over misses / over rows in the direct shrub path), past the point where serial 1024² cost a multi-second first frame.
- `asset-tools dump-biome` dumps all four channels (`R/G/B/A` → savanna/shelf/mud/sand PNGs + false-colour preview) for tuning without rendering.

## Runtime application

`apply_biome_shading` (in `hex_tile.wgsl`, `mesh3d.wgsl`, `scatter.wgsl`) runs before lighting, in this order: savanna/mud mix by `biome_weight`, mud-channel mix, sand-channel mix. Gates: `clamp(biome_weight*2.0)` in sprite/3D/impostor, `*2.5` in scatter (terrain variants only — feature sprites keep baked albedo everywhere). Consequences:

- `biome_weight == 0` (grass, foliage, water, features) is never tinted — the grass invariant.
- `world_xz` is unrotated world-space XZ (un-rotated via `view_sin_cos` where needed) so fields stay world-locked across camera rotations and stream seamlessly across hex boundaries.
- `App::paint_frame` runs `ensure_mangrove_coverage` before the biome-epoch check, so biome map, decals and per-cell `decal_slice` rebuild on the same frame streaming adds cells (no 1-frame decal flicker).

Shelf (G) additionally drives, in the terrain shaders: the per-pixel seabed depth shift `mix(-0.65, 0.22, shelf_t)/6` (so the runtime water pass reads smooth shelf-driven depth — see [water.md](water.md)) and benthic shading on submerged ground — seagrass meadows in the mid-shelf band, bare pale sand at `shelf_t > 0.82`.

## Invariants

- **No per-tint tile variants**: full-tile ground tints must go through these world-space fields, never baked per-tint tile assets (combinatorial transition-tile explosion + hexagonal honeycomb artifacts).
- **Channels only tint**: mud/sand *geometry* comes from tiles; the fields only darken/lighten. Baked tile ground colour stays canonical-neutral so seams match; all darkening is world-space.
