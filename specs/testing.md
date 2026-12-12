# Verification Tiers (`asset-tools e2e`)

What the end-to-end suite asserts, in three tiers, and when to run it.
Parity-case axes and the limit-calibration policy live in the header
comment above `PARITY_CASES` in `tools/src/e2e.rs`.

- **Tier 1 — unit tests**: `cargo test -p iso-hex-renderer` (skip with `--skip-cargo-test`).
- **Tier 2 — asset invariants** (no GPU; skip with `--skip-assets`): `assert-seamless` over `assets/source`, `assets/3d`, `assets/impostors` (edge height/color contracts, water-plane fan contracts), plus baked-asset checks (KTX2/FOL1 present at 7 mip levels, metadata floats parse).
- **Tier 3 — headless GPU parity** (skip with `--skip-gpu`): renders go through the renderer's `--batch` mode — jobs grouped by world-selection flags into at most ~`--jobs` shard processes, each loading Vulkan/assets once; `--3d-tile-px 0` is always injected so close zoom tests the requested renderer. Two families:
  - *Parity cases* (`PARITY_CASES` in `tools/src/e2e.rs`; the header comment there is canonical for axes and the limit-calibration policy): cross-renderer pixel agreement on the reference world, each case one axis combination (mode pair × camera × lighting) with limits ~1.35×/1.4× its measured disagreement.
  - *Structural checks* on purpose-built worlds (debug tile / open-water / default procedural layout): `pan_direction_*` (per-mode pan sign via foreground centroid), `upright_and_culling` (front/back-face culling + pillar uprightness ROI), hole checks (magenta clear = missing geometry), `mouth_water_seamless_3d` (water-fan seam ridges/gaps). These assert properties parity cases cannot isolate, so they deliberately do not share the reference world.
- **`--quick`**: Tier 3 parity subset only (`QUICK_CASES` — every mode at the def view, fractional yaw, feature scatter, mouth close-up); skips Tiers 1–2 and all structural checks. **`--filter <substr>`** limits Tier 3 to matching cases/checks. Failures always keep `preview.png` (+ PNGs with `--keep-artifacts`) under `--out-dir`.
- **Run scope**: full suite when renderer/shader/baker texture modes change; world-generation, biome-field, catalogue and preset changes verify via `cargo test`, `assert-seamless` and targeted renders instead (see `AGENTS.md`).
