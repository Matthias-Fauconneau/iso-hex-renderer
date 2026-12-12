# Reference World (benchmark against `specs/bab.jpeg`)

Hand-authored geography for comparing renders against the target image.
Runtime-loaded definition — geography constants live in the JSON file,
not in Rust. Everything downstream (tile derivation, biome fields,
mangrove spawning, decals) derives from the same fields/graph, exactly
as in procedural worlds.

## Definition format (`worlds/reference.json`)

A normal `ProceduralParams` file with `layout: "reference"` plus a
`reference` block (`ReferenceWorldDef` in `src/world/procedural.rs`):

- `strait_center_z`, `strait_slope`, `strait_curve`, `half_width` —
  analytic strait centreline/coasts in world coords (x east, z south).
- `delta_center_x`, `delta_width`, `delta_protrusion` — gaussian bulge
  of the north shoreline toward the strait at the delta.
- `islet` — `{x, z, radius, height}` elevation bump in the strait.
- `rivers` — designed polylines `[{name, points: [[x,z], ...]}]`,
  authored inland → offshore. Shared points form junctions and the
  distributary fan; mouths/estuary tiles derive from the paths.
- `camera_yaw_deg` (180 = looking south from the north/Arabia shore),
  `camera_pan` (CLI pan units), `camera_zoom` — benchmark framing
  (informational; CLI flags win).

Elevation: signed coast distance → `lerp(-0.55, 0.34, smoothstep(-2.5, 6.5, d))`
plus small fbm detail and the islet bump. `chan_factor` from distance
to river polylines, faded into deep water so shelf tint dissolves
offshore instead of ending in rectangles.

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

Tuning loop: edit only `worlds/reference.json` (coast/river/camera
constants) and re-render; Rust changes should be rare and generic.
