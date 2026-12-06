# Agent Guidelines

- **Keep `AGENTS.md` high-level**: Avoid referencing internal code identifiers, magic constants, or formulas that may rot as code evolves; document detailed conventions in `specs/` instead.
- **Split larger work into focused commits**: When a task spans multiple distinct concerns (e.g. scripts/tooling, rendering changes, and docs/specs), commit them as separate logical commits rather than one giant commit.
- **Write self-contained commit descriptions**: Include a clear body in every commit explaining *why* the change was made, what invariants/edge cases were addressed, and how it was verified—do not rely on chat history for context.
- **Follow `specs/` invariants**: Read [specs/rendering.md](specs/rendering.md) and [specs/coordinates.md](specs/coordinates.md) before modifying rendering, shadows, baking, or coordinate transforms, and preserve their performance/pre-baked-pass constraints.
- **All 3D geometry is generated using `ulam`**: Tile `.glb` assets are generated from `.ulam` scripts in `ulam/` (for example, `ulam/debug_tile.ulam` and `ulam/mangrove/common.ulam` + `tile_*.ulam` / `dense_*.ulam`)—modify and re-run the `.ulam` source rather than hand-patching `.glb` binaries. `ulam/` is the generic Rust compiler repo (see [ulam/AGENTS.md](ulam/AGENTS.md); keep `ulam` generic without `iso-hex-renderer`-specific jargon—non-shadow-casting ground/water is tagged via `material(..., name: "receiver_*")`).
- **Trace geometry errors back to `.ulam` scripts**: Whenever a geometry, seam, or mesh-validation error is found in `.glb` assets, trace it back to the originating `.ulam` script(s) and report the root cause in `.ulam` when possible.
- **Follow the explicit asset & baking pipeline** (see [specs/baking.md](specs/baking.md)):
  1. Generate source `.glb` meshes from `.ulam` scripts in `ulam/` (never hand-patch `.glb` binaries).
  2. Run `cargo run --release -p asset-tools -- align` on the generated `.glb` files (and on `assets/3d` / `assets/impostors` if already present) so global `min_y == 0`—preventing negative Y values (such as submerged water/skirts) from clamping to `0.0` during world-Y baking.
  3. Run `cargo run --release -p asset-tools -- optimize-3d` (`assets/source` → `assets/3d`).
  4. Run `cargo run --release -p asset-tools -- optimize-impostors` (`assets/3d` → `assets/impostors`) rather than raw `glb-opt`.
  5. Build `baker` (`cargo build --release --bin baker`) and run `./scripts/bake.fish <assets/3d/tile.glb>` directly (never write one-off bake loops).
- **Assert baked-vs-runtime invariants at load time**: Record baking parameters (such as camera pitch, sun elevation, and `height_scale`) in asset metadata and validate them against runtime expectations so asset/shader drift fails fast.
- **Verify visual changes cheaply first, then spot-check**: Use `cargo run --release -p asset-tools -- compare` to render two modes, check mean brightness and pixel diffs first, and inspect the reduced-resolution `preview.png` sparingly (don't rely solely on `shadowed` vs `diffuse-only` pixel diffs). Use `cargo run --release -p asset-tools -- e2e` for end-to-end unit, asset, and headless parity checks.
- **Run quick asset sanity checks early in any debug loop**: If a visual, seam, or depth debugging loop starts taking multiple iterations, immediately verify asset invariants (`cargo run --release -p asset-tools -- align --dry-run assets/3d assets/impostors`, baked metadata files, and `min`/`max` Y bounds) before continuing to iterate on shaders or runtime code.
- **Propose missing tools or scripts early**: If a task would be noticeably faster or more reliable with a dedicated tool or helper script that is unavailable or misconfigured, proactively ask the user or propose adding it rather than falling back to repetitive manual searches.
- **Ask if you need to inspect `.ktx2` files**: `ctt` CLI does not export PNGs directly; if you need to inspect or decode a baked `.ktx2` texture (e.g., to isolate baking vs runtime issues), let the user know rather than writing ad-hoc decoders.
- **Ask for clarification immediately when ambiguous**: If a request is ambiguous, uses shorthand, or lacks context, ask the user right away without running tools, searching files, or guessing.
- **Confirm geometric details before generating**: Before writing `.ulam` geometry or generating new `.glb` assets, confirm exact geometric details (such as edge/corner heights, skirt presence, bank profile, and placement rules) with the user.
- **Ask before changing agreed design decisions**: If an implementation constraint makes an agreed approach impractical (e.g. switching types, APIs, or conventions from what was discussed), ask the user before deviating.
- **Ask before avoiding useful external dependencies**: Do not silently skip or hand-roll around an external dependency (e.g., a crate or tool) to avoid dependency overhead—propose adding it and ask the user.
- **Surface CLI/API ergonomic mismatches**: When hitting a tool error from an unexpected flag, subcommand, or naming mismatch, propose aligning the CLI/API with conventions rather than silently working around it in callers.
- **Document hints and generalize rules**: When the user gives a `[hint]` (architecture, repo boundary, or domain convention), document it in `AGENTS.md` or the relevant `specs/` file so it persists across sessions. When adding a `[rule]`, introspect on the underlying thinking gap and generalize the rule rather than encoding a narrow literal patch.
- **No legacy shims or backwards-compatibility aliases**: Do not keep deprecated CLI aliases, fallback paths, or legacy compatibility shims during refactors—cleanly replace them with the canonical representation.
- **Isolate one pipeline layer at a time**: When debugging a composite rendering mode, test each pass or layer independently (e.g., lighting/shadow modes or standalone 3D/caster modes) before inspecting composite frames.
- **Avoid tweaking magic constants to mask rendering bugs**: Diagnose the structural cause of a visual/projection bug rather than tuning ad-hoc bias, gate, or scale constants.
- **Never hardcode irrational constants in code**: Compute irrational values from expressions (e.g., `3.0f32.sqrt()`, `sqrt(3.0)`, `FRAC_PI_3`) rather than literal decimal approximations.
- **Prefer precomputed high-quality solutions to runtime approximations**: When a visual artifact stems from a coarse or lossy runtime/bake representation, solve it with higher-quality precomputation (e.g., supersampled coverage) rather than runtime sampling hacks.
- **Debugging signs, Y-flips, and rotations**:
  - Test with `--debug-world` (single off-center pillar) using a non-30°-multiple `--yaw` and non-zero `--pan`, comparing against `--renderer 3d --3d-shadow map`.
  - Exercise edge cases and asymmetries (e.g., corners, seams, varied yaw, non-zero pan, extreme heights, and off-center geometry) to uncover artifacts rather than defaulting to trivial/uniform cases.
  - When unsure about a sign or stuck in a visual debug loop, stop and ask the user to verify interactively rather than looping on image reads.

## File Map

- **App, CLI, camera & frame orchestration**: `src/main.rs`, `src/cli.rs`, `src/modes.rs`, `src/headless.rs`, `src/app/mod.rs`, `src/app/paint.rs`
- **Hex grid & tile variant resolution**: `src/world/mod.rs`
- **Sprite, scatter & sun-caster shadow renderer**: `src/renderer/mod.rs`, `src/renderer/ktx2_loader.rs`, `shaders/hex_tile.wgsl`, `shaders/scatter.wgsl`, `shaders/scatter_resolve.wgsl`, `shaders/shadow_pass.wgsl`
- **3D & impostor mesh renderer**: `src/renderer/mesh3d.rs`, `shaders/mesh3d.wgsl`
- **Offline tile baker**: `src/bin/baker.rs`, `shaders/baker.wgsl`, `scripts/bake.fish`
- **Asset prep, impostors, visual diffing & E2E**: `tools/src/main.rs` (`align`, `assert-seamless`, `optimize-3d`, `optimize-impostors`, `compare`, `e2e`)
- **Architecture & domain specifications**: `specs/baking.md`, `specs/rendering.md`, `specs/coordinates.md`, `specs/thinking-levels.md`
- **Audit reports**: `specs/audits/`
