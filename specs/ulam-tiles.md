# Authoring Seamless `.ulam` Tile Scripts

Guidelines and invariants for writing procedural `.ulam` hex tile families (`ulam/dualblob/`, `ulam/river/`, `ulam/slope/`) that remain visually and geometrically seamless across `assets/source`, `assets/3d`, `assets/impostors`, and baked sprite/scatter passes.

## 1. Geometry & Edge Profile Continuity

- **Pin boundary height profiles & avoid `L-W` corner pinches**:
  - **Land edges**: Pin inactive edges and corners to `GROUND_Y` via `dual_land_lock(...)`. On edges ending at a `W` corner, use a sufficiently wide inset (`inset_a/b = 2.55` in `dual_edge_land_dist`) so `L-W` corners taper smoothly into the coastal bank instead of pinching out into sharp corner teeth (keep the mirrored `dual_blob_height` in `src/world/procedural.rs` in sync for mangrove placement). Keep `d_water = max_f(0.0, min_f(de_min, dv_min))` with zero offset on `dv_min` so `L-W` edges (`de_min`-dominated) and `L-L` corner-nick edges (`dv_min`-dominated) share the exact same distance profile across the inset.
  - **River/coast edges**: Ensure any interior meander or undulation vanishes before the hex rim (`rim_t = smoothstep(0.62, 0.90, hn)`, `edge_blend = smoothstep(0.68, 0.92, hn)`) so adjacent tiles share an identical cross-section.
  - **Slope/escarpment edges**: `ulam/slope/` uses the same `dual_land_lock` / `inset = 2.55` distance profile between `GROUND_Y = 0.28` (active `low_edge_mask` / `adjacent_water_vertex_mask`) and `HIGH_Y = GROUND_Y + STEP_H` (`STEP_H = 1.25`; the baker fits each variant's `height_scale` to its maximum world Y, so no fixed upper Y cap is required). Exposed rock strata set `biome_weight = 0.0`, while flat upper/lower aprons set `biome_weight = 1.0`, rim-pinned `silt = 0.90`, and matching `db_02_full_land` halophyte scrub and coastal grass.
- **Smooth raw hex-grid water masks**:
  - `ProceduralWorld::is_water` applies 2 passes of `smooth_water_step` to prune 1-hex islands/peninsulas, 1-hex pockets, and 1-hex bridges/channels before resolving tile variants.
- **Zero-slope transitions & no double-locking at feeding/coast edges**:
  - Transition tiles (e.g. `river_mouth_*`) must keep their upstream entry (`x = -apothem`) identical to the feeding tile family well into the interior (`flare_t = smoothstep(-apothem * 0.55, apothem * 0.55, x)` stays `0.0` for `x <= -3.3`) so both height and smooth vertex normals match across the boundary.
  - Because `dual_blob_height_variant` already applies `dual_land_lock`, transition tiles must lock only `y_river` (`lerp(GROUND_Y, y_river, dual_land_lock(x, z, 8, 0, apothem))`) before `min_f(y_river_locked, y_coast)`—never apply `dual_land_lock` a second time over `y_coast`, or `L-W` corner bevel slopes will diverge from `db_*` tiles.
- **No `receiver_skirt` workarounds**:
  - Connect `receiver_ground` edges directly without side/bottom skirts (`BOT_Y`), which can poke through curved banks on `gridmesh` boundaries and mask gaps from `assert-seamless`.
  - `asset-tools align` stores `asset.extras.align_y_offset` per GLB, and `HexRenderer` forwards it to `ProceduralWorld` at load time, so skirtless tiles of arbitrary min/max Y remain aligned with procedural tree/groundcover placement.

## 2. Albedo, Bank Fringe & Biome Continuity

- **Pin per-tile noise across the entire active bank**:
  - Per-tile `seed` Worley/FBM patterns (`silt_raw`, `fringe_cell`) must blend to a shared deterministic value at active edges (`rim_blend = smoothstep(0.78, 0.95, hn)`).
  - Because `1.0 - inactive_lock` fades out along sloped banks before reaching `GROUND_Y`, use `bank_rim_pin = rim_blend * max_f(1.0 - inactive_lock, 1.0 - smoothstep(GROUND_Y - 0.03, GROUND_Y, y))` so both the submerged bed and the sloped bank pin cleanly across tile seams.
- **Match appearance attributes (wetness, roughness, bank bands, riverbed albedo) across shared edges**:
  - Adjacent and transition tiles must share the same surface appearance attributes—such as `wet` ramp, roughness/specular cues, `bank_band` thresholds (`wy - 0.03..wy + 0.02` and `wy + 0.08..wy + 0.13`), and submerged riverbed RGB (`lerp((0.08, 0.07, 0.05), (0.065, 0.055, 0.042), flare_t)`)—at their shared boundaries so translucent water and directional lighting never reveal an albedo or material step.
  - Note that edge height checks alone cannot catch appearance mismatches; verify them with `assert-seamless` edge color checks and both `--lighting albedo` and `--lighting shadowed` close-ups.
- **World-space biome continuity**:
  - Set `biome_weight = 1.0 - feature_mask` (`1.0` on dry land, `0.0` on submerged beds/fringes) so `apply_biome_shading` varies smoothly in world XZ across tile boundaries.

## 3. Pipeline & Verification

- **Preserve border vertices during simplification**: `glb-opt` runs with `SimplifyOptions::LOCK_BORDER` so `optimize-3d` never decimates or shifts hex boundary vertices.
- **Preserve non-planar `water_plane` edges**: `optimize-3d` resolves shared corners of non-planar `fan_y` transitions with `a.max(b)` so adjacent sea edges (`0.490`) do not pull down river-entry corners (`0.660`).
- **Verify geometry, edge colors, and close-ups**:
  - Run `asset-tools assert-seamless assets/source assets/3d assets/impostors` (checks edge heights, interior coverage, and `land rim` / `nicked land rim` / `river ground` / `river water` / `coast ground` / `coast water` edge colors).
  - Inspect close-up renders (`--zoom 16`) in both `--lighting albedo` and `--lighting shadowed`, using `--pick X,Y` to identify the exact tile variants and yaws at any seam.
