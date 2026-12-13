# Reference World (benchmark against `specs/bab.jpeg`)

Hand-authored geography for comparing renders against the target image.
Runtime-loaded definition — geography constants live in the JSON file,
not in Rust. Everything downstream (tile derivation, biome fields,
mangrove spawning, decals) derives from the same fields/graph, exactly
as in procedural worlds.

## Definition format (`worlds/reference.json`)

A normal `ProceduralParams` file with `layout: "reference"` plus a
`reference` block (`ReferenceWorldDef` in `crates/world/src/procedural.rs`):

- `strait_center_offset`, `strait_slope`, `strait_curve`, `half_width`,
  `strait_angle_deg` — analytic strait centreline/coasts in axis
  coordinates: with `u`/`v` the along-strait/crossing unit vectors at
  `strait_angle_deg` from +x (east) toward +z (south), a point's axis
  coordinates are `s = p·u`, `t = p·v`, and the centreline is
  `t(s) = strait_center_offset + strait_slope·s + strait_curve·sin(0.02s)`.
  At 45° the strait runs NW–SE and the crossing direction (+t) points
  south-west, matching the real Bab-el-Mandeb orientation. `half_width`
  44 puts the far (south-west) coast outside the benchmark frame at
  the preset zoom, as in the target. (The modelled strait is ~610 GLB m
  wide; the real strait was ~5 km wide at 50 kya lowstand — widening
  to physical scale is deferred future work, not a parameter tweak.)
- `coast_bulges` — `[{along, width, protrusion}]` gaussian bulges of
  the north-east shoreline toward the strait (+t), one per
  distributary mouth (`along` is the `s` coordinate of its centre),
  reproducing the delta-front profile in `specs/bab.jpeg` (the
  single-bulge form did not match it).
- `islets` — `[{x, z, radius, height}]` rocky islet/rocklet bumps in
  the strait at their authored centres, each with the reef apron below.
- `shelf_width`, `shelf_depth` — wide shallow reef shelf: the
  nearshore seabed stays at `shelf_depth` (just below the water
  threshold) for `shelf_width` world units offshore, then drops to
  deep water. The water pass reads this as the broad turquoise band
  around the coast instead of a sharp deep drop-off.
- `islet_shelf_width` — reef apron around each islet, fading from
  `shelf_depth` at the islet edge to deep water.
- `bars` — authored elevation bumps centred between distributary
  mouths: `{x, z, radius, height, angle_deg, aspect}` (elliptical
  falloff, major axis along `angle_deg`).
- `rivers` — designed polylines `[{name, points: [[x,z], ...]}]`,
  authored inland → offshore as hex-centre sequences (a stem and a
  NE tributary feeding one inland junction, five distributaries
  ending one hex past the waterline at the `coast_bulges` centres).
  Shared points form junctions and the distributary fan;
  mouths/estuary tiles derive from the paths (land tested per hex by
  `!is_water`). `stream_meander` (0 = authored points verbatim,
  current for Reference) replaces interiors at load with seeded
  meandering walks between the authored endpoints when > 0 —
  infrastructure retained for the main Strait generation goal,
  deliberately not used here: the hand-authored graph is
  authoritative for the benchmark.
- Missing archetype signatures are authored as new archetypes (see
  Diagnostics), never avoided by tweaking the river graph or
  geography to dodge a signature: the graph follows the target
  image, the catalogue follows the graph.
- Channel carving is tile geometry, never field water: the reference
  sampler floors its river `chan_factor` above 0 so authored courses
  (points at hex centres) never classify as field water where they
  converge at the junction.
- `camera_yaw_deg`, `camera_pan` (CLI pan units), `camera_zoom` —
  benchmark framing (informational; CLI flags win). The benchmark
  viewpoint is the north-east (Arabia/Yemen) shore looking
  south-west across the strait. Solve new pans
  with `--frame-world X,Z` / `--frame-hex Q,R` (prints the resolved
  FRAME pan) instead of hand-iterating `--pick`.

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

(Preset camera: viewpoint on the north-east (Arabia/Yemen) shore
looking south-west across the strait — compass yaw 225 (see
`specs/coordinates.md` for the yaw convention) — zoom 0.17, pan
`[3133, -4870]` centred at world (10.6,-23.3) — delta
front centre-left, islet group (s=-40) right-of-centre in the
sea band, far (south) coast outside the frame. Pan is stored in
base (yaw-0) pixel space and is yaw-invariant; solve new pans with
`--frame-world`/`--frame-hex` and verify with `--pick 960,540`.)

## Acceptance (enforced by `reference_world_builds_connected_delta` test)

- ≥3 designed mouth tiles; connectivity validates.
- Zero fallback placements (`BAB-FALLBACK` warnings / `bab_fallback`
  cells.csv column) in the generated radius-16 world.
- Catalogue assert-seamless clean (archetypes used by the reference
  signatures are part of the normal bab catalogue).
- No tile family has been visually signed off yet; catalogue or
  gallery presence does not imply approval. Hero-tile inspection
  per `specs/ulam-tiles.md` remains pending for every family.

## Diagnostics (no renderer required)

`iso-hex-world` is a standalone crate, so `asset-tools` can build and
inspect worlds without Vulkan or baked assets:

```fish
# Connectivity / fallback / class report; --export-dir also writes
# variants.png, classification.png, biome.png, cells.csv
./target/release/asset-tools validate-world --world-params worlds/reference.json

# Bab archetype coverage + mouth-to-sea connections + per-river
# endpoint status; --json feeds scripts/add_archetypes.py
./target/release/asset-tools bab-coverage --world-params worlds/reference.json --radius 48 --json /tmp/coverage.json

# Author archetypes for the missing signatures (catalogue shift +
# ulam stubs; --compile also builds/bakes via hero.fish)
python3 scripts/add_archetypes.py --compile /tmp/coverage.json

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
