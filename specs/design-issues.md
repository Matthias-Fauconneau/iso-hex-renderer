# Design Issues

Open cross-cutting design questions that don't belong to any single subsystem spec. Each entry stands alone: context, costs, options considered, current interim rule, and status. Resolved issues move to `specs/audits/` with a dated note.

## DI-1: Bab archetype proliferation (opened 2026-12-13, open)

Derived-signature coverage has grown the bab catalogue to 273 variants (`bab_01`–`bab_259` plus mirrors), many near-identical tiles differing by one edge state, chirality, or roll. Most recently `bab_235`–`bab_259` were authored for rotated-rasterization signatures.

Costs:

- Bake time and storage per tile (compile + align + optimize + bake for every variant, and rebakes when shared builders change).
- Catalogue churn whenever borderline derivations shift (a one-hex placement change can orphan or demand tiles).
- Review burden: every tile needs visual inspection before it can be trusted, and none has been signed off yet.

Options, unevaluated:

- Reduce the required signature set: deduplicate near-identical signatures via mirrors/rolls more aggressively, and/or accept priced fallbacks for rare signatures instead of authoring exact tiles. (Geometry generation itself is already parametric — `build_bab_tile(seed, s0..s5, bow)` in `assets/river/common.ulam` with one-line stubs per signature — so the costs above are baked outputs per signature/yaw and catalogue/review churn, not per-tile authoring effort; generating meshes inside the baker would skip GLB intermediates but not per-signature bakes.)

Note the primary renderer is sprite (see `specs/rendering.md`), so bake count is the operative cost: every entry in the catalogue is a baked sprite set at six yaws.

Interim rule (adopted 2026-12-13): stop authoring new `bab_XXX` variants for rare derived signatures after `bab_260`–`bab_268`; rely on `resolve_bab_fallback` / `resolve_bab_tier0` (with sea-edge and must-be-land hard filters) to absorb rare signatures. Status: mitigated.

## DI-2: Asymmetric smoothed water classification breaks shared-edge agreement (opened 2026-12-13, open)

`is_water` applies a smoothing step over neighbour centres, so the
same shared edge can classify as water from one side and land from
the other. Bab derivation consumes the centre-based `water_mask`,
which violates the symmetric-derivation contract in
`specs/ulam-tiles.md` and produces Land/Water disagreements on
bab-bab edges (e.g. Strait-layout hexes (17,-10)/(18,-10) in the
world tests). Making the edge test edge-midpoint-based fixes bab-bab
agreement but disagrees with dualblob edge masks (also centre-based)
at borderline shores, trading one mismatch class for another — both
variants were tried and regressed the suite (6 → 10–12 failures).

Root fix direction: one symmetric edge definition shared by bab
derivation and dualblob mask derivation (edge-midpoint sampling),
accepting the resulting placement churn (re-verify coverage,
author any new signatures, re-check seam asserts). The fallback
pricing fixes in `resolve_bab_fallback`/`resolve_bab_tier0`
(must-be-land hard filter, sea edges in must-match) address the
flip-side failures in the meantime; the remaining test failures
trace to this issue.
