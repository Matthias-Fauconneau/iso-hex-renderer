# Thinking-Level Heuristics

Thinking-level heuristics are most useful in personal workflow notes, since thinking level is chosen before starting a session. This note captures concrete observations from developing `iso-hex-renderer`.

## Task-to-Effort Lookup

- **`low`**: Mechanical, single-file edits—renames, CLI flags, boilerplate, docs cleanup, running known scripts.
- **`medium`** *(good default)*: Multi-file changes, cross-boundary debugging (e.g. host + shader math), or tasks where guessing wrong triggers expensive compile/visual-verify loops.
- **`high`** *(or `/plan` / `/boost`)*: Greenfield architecture, subtle concurrency/state bugs, or breaking out when `medium` stalls.

## Case Study: Impostor & Scatter SDF Shadow Integration (2026-12-05, Gemini 4 Hydrogen — `medium`)

Observed during the session implementing impostor optimization (`scripts/optimize_impostors.py`), 1x impostor + depth-culled scatter compositing, projective sprite shading (`proj-checked`), and SDF shadow baking/coordinate alignment (commits through `5c4f0fd` / `87754eb`). `medium` was a good fit; `low` would likely have cost *more* total time and turns due to trial-and-error:

1. **Cross-pipeline sign & coordinate math**: Tracing transforms across Rust (`main.rs`, `mesh3d.rs`, `mod.rs`, `baker.rs`) and WGSL (`shadow_pass.wgsl`, `mesh3d.wgsl`, `scatter.wgsl`)—especially isolating the `shadow_pass.wgsl` `clip_pos.y` flip, the `--sun-view 180,77` `rot_uv` signs, and the `scatter_cam_off[1]` pan mismatch—requires holding multiple coordinate conventions in mind at once. On `low`, it's much easier to guess signs and burn extra compile/render/image-read loops.
2. **Non-obvious failure modes**:
   - Realizing `glb-opt --ratio` was crushing coarse ~800-tri terrain primitives and emitting 0-triangle `min/max = [None]` accessors, then designing area trimming + connected-component border preservation.
   - Recognizing that pre-seeding `color_buf` would break `scatter_resolve.wgsl`'s `fill_color`, and instead compositing over a 1x impostor background with `impostor_depth` culling.
   - Catching that `baker.rs`'s `--sun-out` included flat terrain/water in the SDF mask (`world_y <= 0.085`).

In short: `medium` gave enough reasoning budget to analyze root causes and design clean fixes without over-thinking straightforward edits (like CLI flags, `AGENTS.md`, or `specs/`). **`high`** likely wouldn't have caught the `shadow_pass.wgsl` Y-flip or `180°` `--sun-view 180,77` bake offset statically on first read either—what actually unlocked them was better diagnostic inputs (`--debug-world` single off-center pillar + `--pan` + non-30° `--yaw`), where `medium` resolved them cleanly without `high` latency.
