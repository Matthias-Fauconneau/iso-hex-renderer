# Agent Guidelines

- **Keep `AGENTS.md` high-level**: Avoid referencing internal code identifiers, magic constants, or formulas that may rot as code evolves; document detailed conventions in `specs/` instead.
- **Split larger work into focused commits**: When a task spans multiple distinct concerns (e.g. scripts/tooling, rendering changes, and docs/specs), commit them as separate logical commits rather than one giant commit.
- **Write self-contained commit descriptions**: Include a clear body in every commit explaining *why* the change was made, what invariants/edge cases were addressed, and how it was verified—do not rely on chat history for context.
- **Follow `specs/` invariants**: Read [specs/rendering.md](specs/rendering.md) and [specs/coordinates.md](specs/coordinates.md) before modifying rendering, shadows, baking, or coordinate transforms, and preserve their performance/pre-baked-pass constraints.
- **Always use `./scripts/bake.fish`** directly when baking or re-baking assets (never write one-off bash bake loops), so the project's bake script is exercised and verified for non-agent workflows.
- **Assert baked-vs-runtime invariants at load time**: Record baking parameters (such as camera pitch and sun elevation) in asset metadata and validate them against runtime expectations so asset/shader drift fails fast.
- **Check lowest world Y after generating tiles**: After generating tile `.glb` files, run `./scripts/align_glb_y.py` so that the lowest point starts at `Y = 0`, preventing negative Y values from clamping in world-Y baking.
- **Use `./scripts/optimize_impostors.py`** when generating low-poly impostors rather than raw `glb-opt`.
- **Verify visual changes cheaply first, then spot-check**: Don't rely solely on `shadowed` vs `diffuse-only` pixel diffs (a globally shadowed frame still has a large diff); compare against `--renderer 3d --3d-shadow map` or check brightness first, and use image reads sparingly (at reduced resolution).
- **Isolate one pipeline layer at a time**: When debugging a composite rendering mode, test each pass or layer independently (e.g., lighting/shadow modes or standalone 3D/SDF modes) before inspecting composite frames.
- **Debugging signs, Y-flips, and rotations**:
  - Test with `--debug-world` (single off-center pillar) using a non-30°-multiple `--yaw` and non-zero `--pan`, comparing against `--renderer 3d --3d-shadow map`.
  - When a bug is ambiguous or hard to isolate with existing flags/assets, proactively propose or ask for better diagnostic inputs or tooling (e.g., simpler debug geometry or missing CLI overrides) before looping.
  - When unsure about a sign or stuck in a visual debug loop, stop and ask the user to verify interactively rather than looping on image reads.
