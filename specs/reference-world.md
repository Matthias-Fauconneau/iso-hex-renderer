# Reference World (benchmark against `specs/bab.jpeg`)

Hand-authored geography for comparing renders against the target image.
Runtime-loaded definition — geography constants live in the JSON file,
not in Rust. Everything downstream (tile derivation, biome fields,
mangrove spawning, decals) derives from the same fields/graph, exactly
as in procedural worlds.

## Definition format (`worlds/reference.json`)

A normal `ProceduralParams` file with `layout: "reference"` plus a
`reference` block (`ReferenceWorldDef` in `crates/world/src/procedural.rs`):

- `strait_center_z`, `strait_slope`, `strait_curve`, `half_width` —
  analytic strait centreline/coasts in world coords (x east, z south).
- `delta_center_x`, `delta_width`, `delta_protrusion` — gaussian bulge
  of the north shoreline toward the strait at the delta.
- `islet` — `{x, z, radius, height}` elevation bump in the strait.
- `shelf_width`, `shelf_depth` — wide shallow reef shelf: the
  nearshore seabed stays at `shelf_depth` (just below the water
  threshold) for `shelf_width` world units offshore, then drops to
  deep water. The water pass reads this as the broad turquoise band
  around the coast instead of a sharp deep drop-off.
- `islet_shelf_width` — reef apron around the islet, fading from
  `shelf_depth` at the islet edge to deep water.
- `rivers` — designed polylines `[{name, points: [[x,z], ...]}]`,
  authored inland → offshore. Shared points form junctions and the
  distributary fan; mouths/estuary tiles derive from the paths.
  `stream_meander` (0 = authored points verbatim, current for
  Reference) replaces interiors at load with seeded meandering walks
  between the authored endpoints when > 0 — infrastructure retained
  for the main Strait generation goal, deliberately not used here:
  the hand-authored graph is authoritative for the benchmark.
- `camera_yaw_deg` (180 = looking south from the north/Arabia shore),
  `camera_pan` (CLI pan units), `camera_zoom` — benchmark framing
  (informational; CLI flags win).

Elevation: signed coast distance → `lerp(-0.55, 0.34, smoothstep(-2.5, 6.5, d))`
plus small fbm detail, the islet bump and the authored sand bars. The
optional shallow shelf keeps the near-threshold seabed at `shelf_depth`
across `shelf_width` before dropping to deep water, with a matching reef
apron around the islet; the water pass reads that as the broad turquoise
band. `chan_factor` from distance to river polylines fades into deep
water so shelf tint dissolves offshore instead of ending in rectangles.

## Benchmark render

```fish
./target/release/iso-hex-renderer --world-params worlds/reference.json -r 1920x1080 -o /tmp/ref.png
# (yaw/zoom/pan default from the definition's camera block; explicit
# --yaw/--zoom/--pan flags override it)
```

(Preset camera: yaw 180, zoom 0.65, pan centred at world (-2,-4) —
delta centre-left, islet (west, x=-11) right-of-centre at yaw 180,
~51% land in frame. Pan ≈ world × (295, 209) px, zoom-invariant;
verify with `--pick 960,540`.)

## Acceptance (enforced by `reference_world_builds_connected_delta` test)

- ≥3 designed mouth tiles; connectivity validates.
- Zero fallback placements (`BAB-FALLBACK` warnings / `bab_fallback`
  cells.csv column) in the generated radius-16 world.
- Catalogue assert-seamless clean (archetypes used by the reference
  signatures are part of the normal bab catalogue).

## Diagnostics (no renderer required)

`iso-hex-world` is a standalone crate, so `asset-tools` can build and
inspect worlds without Vulkan or baked assets:

```fish
# Connectivity / fallback / class report; --export-dir also writes
# variants.png, classification.png, biome.png, cells.csv
./target/release/asset-tools validate-world --world-params worlds/reference.json

# Biome channel dump for tuning: savanna (R), shelf (G), mud (B)
# -> biome_rgba.png, savanna.png, shelf.png, mud.png, biome_preview.png
./target/release/asset-tools dump-biome --world-params worlds/reference.json --out-dir /tmp/biome
```

Both accept `--layout <strait|archipelago|reference>` to override the
params file and `--radius` (default 16). `validate-world` exits non-zero
on connectivity errors or bab fallbacks (pass `--allow-fallback` to
report only). This mirrors the `reference_world_builds_connected_delta`
acceptance test without rewriting the preset.

Tuning loop: edit only `worlds/reference.json` (coast/river/camera
constants) and re-render; Rust changes should be rare and generic. Use
`dump-biome` to verify the shelf/mud/savanna masks before re-rendering.
