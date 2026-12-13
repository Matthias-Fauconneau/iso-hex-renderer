# Design Issues

Open cross-cutting design questions that don't belong to any single
subsystem spec. Each entry stands alone: context, costs, options
considered, current interim rule, and status. Resolved issues move
to `specs/audits/` with a dated note.

## DI-1: Bab archetype proliferation (opened 2026-12-13, open)

Derived-signature coverage has grown the bab catalogue to 273
variants (`bab_01`–`bab_259` plus mirrors), many near-identical tiles
differing by one edge state, chirality, or roll. Most recently
`bab_235`–`bab_259` were authored for rotated-rasterization
signatures.

Costs:

- Bake time and storage per tile (compile + align + optimize + bake
  for every variant, and rebakes when shared builders change).
- Catalogue churn whenever borderline derivations shift (a one-hex
  placement change can orphan or demand tiles).
- Review burden: every tile needs visual inspection before it can be
  trusted, and none has been signed off yet.

Options, unevaluated:

- Reduce the required signature set: deduplicate near-identical
  signatures via mirrors/rolls more aggressively, and/or accept
  priced fallbacks for rare signatures instead of authoring exact
  tiles. (Geometry generation itself is already parametric —
  `build_bab_tile(seed, s0..s5, bow)` in `assets/river/common.ulam`
  with one-line stubs per signature — so the costs above are baked
  outputs per signature/yaw and catalogue/review churn, not
  per-tile authoring effort; generating meshes inside the baker
  would skip GLB intermediates but not per-signature bakes.)

Note the primary renderer is sprite (see `specs/rendering.md`), so
bake count is the operative cost: every entry in the catalogue is a
baked sprite set at six yaws.

Interim rule: new signatures still get archetypes per the
missing-signature rule in `specs/reference-world.md` until this is
resolved. No part of the catalogue spec depends on the outcome.
