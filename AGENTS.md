# Agent Guidelines

- **`ARCHITECTURE.md`**: Repository directory map, entry points, and end-to-end asset-to-render data flow (read before exploring the codebase).

## 1. Operating Rules & Workflow Principles

### Verification & Anti-Speculation
- **Code & Test Authority**: Never guess or assume sign conventions, transforms, or compiler behaviors. Verify against actual source, ASTs, or test execution.
- **Independent Premise Verification**: When checking a mathematical derivation or coordinate transform, trace steps independently before deciding a verdict. Never flip signs speculatively to mask visual seam errors.
- **Isolate One Layer at a Time**: When diagnosing composite rendering issues, isolate individual passes (lighting, shadows, or individual render modes) before debugging composite frames.
- **Zero-Warning Discipline**: All Rust builds must compile with zero warnings (`cargo check`, `cargo test`). Fix warnings immediately rather than silencing them.
- **Unit Tests Are `#[test]` Units**: Never add bare `assert_eq!`/`assert!` blocks as de-facto tests outside `#[test]` functions; every unit test is a named `#[test]` unit (grouping related assertions inside it is fine).
- **No Artifacts in History**: Never commit build artifacts (`target/`, `Cargo.lock` where gitignored, generated outputs). Check `git diff --cached --stat` before every commit; artifacts that slip in must be purged by rewriting the offending commit immediately — a follow-up deletion leaves the blobs in history forever.
- **No Legacy Shims**: Do not preserve deprecated CLI aliases, fallback branches, or compatibility shims during refactors—cleanly replace them with the canonical design.
- **Propagate Errors With `?`**: Return `Result` and propagate fallible operations with `?` instead of calling `.unwrap()` unless an invariant is statically guaranteed and documented.
- **Never Run the Renderer in Debug**: execute only the release binary (`target/release/iso-hex-renderer`); debug builds are for compile checking only — debug runs are far slower and their timings/renders are not representative.

### Communication & Scoping
- **Keep `AGENTS.md` High-Level**: Document implementation specifics, formulas, and numeric constants in `specs/` rather than here to prevent specification rot.
- **Targeted, Logical Commits**: Partition distinct concerns (e.g. tooling, renderer passes, docs/specs) into separate commits. Include clear descriptions detailing the *why*, the invariants preserved, and the verification performed.
- **Never Wrap Commit Bodies**: Write commit message bodies as unwrapped single lines per paragraph (no hard-wrapping at ~72 columns); terminals and mailers wrap for display. Applies in all repos, including upstream PR branches.
- **Clarification First**: If a prompt or task is ambiguous, uses unexplained shorthand, or lacks crucial context, ask for clarification immediately rather than speculating.
- **Confirm Design & Dependencies**: Ask before deviating from agreed architectural decisions or avoiding external crates/tools with hand-rolled workarounds. Propose missing CLI tools early when they improve workflows.
- **Permanent Tools Over Ad-Hoc Scripts**: When a task needs a capability the tooling lacks (rendering, parsing, decoding, inspection), build or extend a permanent tool in the repo — or ask — instead of writing one-off scripts. Prefer existing tools and flags (`glbviewer`, `baker`, gallery, `asset-tools`) before reaching for anything new; one-off scripts are not reproducible for the next agent and duplicate logic that belongs in a maintained tool.
- **Generalize Lessons**: When receiving a guidance hint or rule, document it in `AGENTS.md` or the matching `specs/` file, generalizing the underlying architectural principle rather than patching a narrow literal symptom.

## 2. Geometry & Asset Pipeline

- **Geometry Authority in `assets/`**: All 3D tile meshes originate from declarative `.ulam` scripts under `assets/` (`river/`, `dualblob/`, `slope/`, `features/`)—never edit `.glb` binaries directly. `ulam/` is only the compiler checkout, never an asset location. Trace geometric, seam, or bounding errors back to the originating `.ulam` sources.
- **Geometry Clarification**: Confirm edge heights, water bank profiles, and placement semantics before generating or altering `.ulam` procedural geometry.
- **No Skirt Workarounds**: Hex tiles must be seamless by connecting their edges directly—never add side/bottom skirts to hide seam gaps (exposing gaps to the hole detector is preferred).
- **Hero-Tile Iteration**: When refining a tile family (e.g. `coast_*`, `mouth_*`, `tile_*`), iterate on a single representative hero tile first—compiling and **visually inspecting** it directly with `glbviewer` (without baking) to ensure it meets the visual goals before generalizing to family constraints and batch-compiling/baking the full family. Always show newly authored archetype tiles visually (hero renders or contact sheet) inline for inspection — new archetypes are never landed sight-unseen.
- **Incremental Gallery Monitoring**: When batch-compiling a tile family, run `./scripts/gallery.py --watch` alongside the build so the contact-sheet gallery updates incrementally as tiles finish.
- **Quick Iteration Bakes**: All iteration/visual-check bakes use quick encode (`hero.fish --quick` / `bake.fish --quick`, ~3× faster, slightly lower BC7 quality). Quick vs normal encode quality difference is negligible (user ruling 2026-12-12) — use quick freely, no need to gate normal bakes (note `.baked` stamps don't distinguish quick vs normal; touch the baker binary or delete stamps to force a rebake).
- **Standard Asset Progression** (see `specs/baking.md`):
  1. Compile procedural `.glb` assets from `assets/**/*.ulam`.
  2. Normalize bounds via `asset-tools -- align` so global ground minimum height is standardized at zero.
  3. Optimize source meshes to runtime variants (`optimize-3d`, `optimize-impostors`).
  4. Bake view passes, normal maps, and shadow casters using `./scripts/bake.fish` (never hand-roll one-off baking loops).
- **Runtime Invariant Validation**: Store bake parameters (pitch, elevation, height scale) in asset metadata and validate against engine expectations at load time to catch asset/shader drift early.
- **Asset Sanity First**: Run asset boundary checks (`align --dry-run`, metadata verification) early in any visual or depth debugging loop before modifying runtime shaders.
- **Sparse Feature Overlays**: Feature overlays (e.g., `features/vachellia_tortilis_*`) are to be used sparingly for sparse hero/landmark elements such as scattered trees. Dense groundcover, scrub, and seamless edge-matching belong in the terrain tile variants themselves (`FULL_LAND_VARIANTS`), not in per-plant feature overlays.
- **Biome-Driven Ground Tinting**: Full-tile ground tints and continuous terrain color variations must be handled through the runtime biome shading mechanism (`biome_weight` mask + world-space shading) rather than baking separate per-tint tile variants, avoiding both a combinatorial explosion of transition tiles and hexagonal honeycomb tiling artifacts.
- **Prefer Biomes, Features, or Decals Over Land Tile Variants**: Always evaluate whether a terrain design can be implemented via world-space biome shading, sparse feature overlays, or ground decals before adding a dedicated `FULL_LAND_VARIANTS` tile—pure-land tile variants must never produce hexagonal honeycomb ("beehive") tiling artifacts.

## 3. High-Level System Invariants

All detailed formulas, axis orientations, and matrix layouts live in `specs/`. Across all modifications, agents must preserve these core principles:

- **Follow `specs/` Invariants**: Read and adhere to the active performance, pre-baking, and coordinate contracts in `specs/rendering.md`, `specs/coordinates.md`, and `specs/baking.md`.
- **Root-Cause Fixes Only**: Diagnose the structural cause of a visual or projection bug rather than tuning ad-hoc bias, gate, scale, or magic constants.
- **Exact Numeric Representation**: Never hardcode irrational constants as literal decimal approximations; compute them from symbolic standard library expressions.
- **High-Quality Precomputation**: When a visual artifact stems from a coarse or lossy representation, resolve it via higher-quality precomputation rather than iterative runtime sampling loops.
- **View-Independent Determinism Not Required**: World generation and streaming do not need to be order-independent with respect to camera/view dynamics; prefer simpler or higher-quality stateful generation over complex stateless workarounds when order-independence is the only constraint.

## 4. Diagnostics & Verification Protocol

- **Invariance & Parity Suite**: Validate visual modifications using `asset-tools -- compare` and `asset-tools -- e2e` across all render modes (`3d`, `impostor`, `scatter`, `sprite`). **E2E scope**: run the E2E parity suite only when renderer/shader code changes (`src/renderer/`, `shaders/`, baker texture modes); world-generation, biome-field, asset-catalogue and preset changes verify via `cargo test`, assert-seamless and targeted renders instead. Always pass `--3d-tile-px 0` in E2E/parity checks so close-zoom renders test the requested renderer instead of auto-switching to `3d`. Check mean brightness and pixel diff metrics first, do not rely solely on shadowed vs. diffuse-only diffs, and inspect downscaled preview images sparingly.
- **Failure Artifacts**: When `asset-tools -- e2e` or headless comparison passes fail, inspect the emitted failure image (`path.png`) or diff metrics directly to diagnose visual regressions before modifying shader logic or matrix code.
- **Preserve Inspection Renders**: Do not delete temporary visual inspection images (such as `glbviewer` hero renders or comparison outputs) so the user can inspect them directly.
- **Show Visuals When They Carry Information**: When a turn actually produces or checks something visual (a render, gallery, screenshot, comparison), embed it inline so it can be inspected. For non-visual turns (builds, commits, factual answers) skip images entirely; never manufacture a render just to have one.
- **Edge-Case Diagnostics**: When troubleshooting rotations, panning, or sign flips, test with off-center geometry under non-trivial, non-symmetric camera angles and non-zero offsets rather than symmetrical test cases.
- **Interactive Escalation**: When unsure about a coordinate sign or stuck in a visual debugging cycle, stop and ask the user to verify interactively rather than looping repeatedly on agent image-read tools.

## 5. Specification Index (`specs/`)

- **`specs/coordinates.md`**: 2D/3D axes, yaw rotations, shadow transforms, and Vulkan viewport conventions.
- **`specs/baking.md`**: Asset baking pipeline, multi-mip generation, foliage binning, and normal vector encoding.
- **`specs/rendering.md`**: Hybrid renderer overview — mode summaries and pointers to the detail specs below.
- **`specs/impostor-scatter.md`**: Impostor pipeline contract, single-pass scatter composition and mip dispatch, projective sprite shading.
- **`specs/shadows.md`**: Runtime shadow modes (`map`/`caster`/`proj`/`both`), sun-caster caching, height gating, tradeoffs.
- **`specs/biome.md`**: Biome-map channels (savanna/shelf/mud/sand), `biome_weight` gating, cached lattice build, runtime application order.
- **`specs/water.md`**: Decoupled hex-fan water rendering, depth tinting, and stencil edge guard.
- **`specs/reference-world.md`**: Hand-authored benchmark world vs `specs/bab.jpeg` — definition format (`ReferenceWorldDef`), river graph semantics, camera, acceptance criteria, diagnostics.
- **`specs/testing.md`**: `asset-tools e2e` verification tiers (unit tests, asset invariants, headless GPU parity), `--quick`/`--filter` semantics, and run-scope rules.
- **`specs/ulam-tiles.md`**: Authoring seamless `.ulam` tile scripts (edge profiles, bank pinning, and pipeline checks).
- **`specs/gallery/tile-families.md`**: Per-family tile galleries, edge/vertex bitmask grouping, and active vs. unused variant notes after smoothing.
- **`specs/thinking-levels.md`**: Session effort heuristics, failure mode mitigations, and cross-boundary debugging strategies.
- **`specs/design-issues.md`**: Open cross-cutting design questions (numbered DI entries with context, costs, options, interim rules).
- **`specs/audits/`**: Targeted audit records and historical verification logs.

## 6. File Map

- **App, CLI & Frame Orchestration**: `src/main.rs`, `src/cli.rs`, `src/modes.rs`, `src/headless.rs`, `src/app/`
- **World & Hex Grid**: `crates/world/` (`iso-hex-world`: catalogue, `ProceduralWorld`, CPU decal textures)
- **Render Pipelines & Shaders**: `src/renderer/`, `shaders/`
- **Offline Baker**: `src/bin/baker.rs`, `shaders/baker.wgsl`, `scripts/bake.fish`
- **Tooling & Asset Processing**: `tools/src/main.rs` (`validate-world`, `dump-biome`, `align`, `assert-seamless`, `optimize-*`, `compare`, `e2e`)
- **Procedural Geometry**: `assets/{river,dualblob,slope,features}/*.ulam`
- **System Specifications**: `specs/`
