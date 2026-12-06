# AGENTS.md

Operating guidelines, core invariants, and specification index for automated agents and contributors working in `iso-hex-renderer`.

---

## 1. Operating Rules & Workflow Principles

### Verification & Anti-Speculation
- **Code & Test Authority**: Never guess or assume sign conventions, transforms, or compiler behaviors. Verify against actual source, ASTs, or execution.
- **Independent Premise Verification**: When checking a mathematical derivation or coordinate transform, trace steps independently before deciding a verdict. Never flip signs speculatively to mask visual seam errors.
- **Isolate One Layer at a Time**: When diagnosing composite rendering issues, isolate individual passes (lighting, shadows, or individual render modes) before debugging composite frames.
- **Zero-Warning Discipline**: All Rust builds must compile with zero warnings (`cargo check`, `cargo test`). Fix warnings immediately rather than silencing them.
- **No Legacy Shims**: Do not preserve deprecated CLI aliases, fallback branches, or compatibility shims during refactors—replace them directly with the canonical design.

### Communication & Scoping
- **Keep `AGENTS.md` High-Level**: Document implementation specifics, formulas, and numeric constants in `specs/` rather than here to prevent specification rot.
- **Targeted, Logical Commits**: Partition distinct concerns (e.g. tooling, renderer passes, docs/specs) into separate commits. Include clear descriptions detailing the *why*, the invariants preserved, and the verification performed.
- **Clarification First**: If a prompt or task is ambiguous, uses unexplained shorthand, or lacks crucial context, ask for clarification immediately rather than speculating.
- **Confirm Design & Dependencies**: Ask before deviating from agreed architectural decisions or avoiding external crates/tools with hand-rolled workarounds. Propose missing CLI tools early when they improve workflows.
- **Generalize Lessons**: When receiving a guidance hint or rule, document it in `AGENTS.md` or the matching `specs/` file, generalizing the underlying architectural principle rather than patching a narrow literal symptom.

---

## 2. Geometry & Asset Pipeline

- **Geometry Authority in `ulam`**: All 3D tile meshes originate from declarative `.ulam` scripts in `ulam/`—never edit `.glb` binaries directly. Trace geometric, seam, or bounding errors back to the originating `.ulam` sources.
- **Geometry Clarification**: Confirm edge heights, skirts, water bank profiles, and placement semantics before generating or altering `.ulam` procedural geometry.
- **Standard Asset Progression** (see `specs/baking.md`):
  1. Compile procedural `.glb` assets from `ulam/`.
  2. Normalize bounds via `asset-tools -- align` so global ground minimum height is standardized at zero.
  3. Optimize source meshes to runtime variants (`optimize-3d`, `optimize-impostors`).
  4. Bake view passes, normal maps, and shadow casters using `./scripts/bake.fish` (never hand-roll one-off baking loops).
- **Runtime Invariant Validation**: Store bake parameters (pitch, elevation, height scale) in asset metadata and validate against engine expectations at load time to catch asset/shader drift early.
- **Asset Sanity First**: Run asset boundary checks (`align --dry-run`, metadata verification) early in any visual or depth debugging loop before modifying runtime shaders.

---

## 3. High-Level System Invariants

Detailed formulas and matrix layouts live in `specs/`; all agents must preserve these top-level system contracts:

- **Coordinate Frame & Viewports** (`specs/coordinates.md`):
  - Shaders author clip space using standard Cartesian $+Y$-up conventions.
  - The rendering pipeline bridges to Vulkan framebuffer layout at the rasterizer via negative viewport height rather than compiler-side instruction rewriting.
  - Primitive front-face winding remains counter-clockwise post-viewport to preserve standard backface culling.
  - Camera vertical panning semantics: positive camera offset shifts the viewpoint downward, moving rendered geometry upward on screen across all render paths.
- **Baking & Mip Pipelines** (`specs/baking.md`):
  - View passes and foliage bins generate a full set of seven pre-filtered mip levels (`0..=6`).
  - Normal maps pack unified 3D world vectors directly matching runtime coordinate frames.
- **Rendering & Compositing** (`specs/rendering.md`):
  - Hybrid rendering combines 1x impostor background passes with single-pass depth-culled scatter passes.
  - Projective sprite shading (`proj-checked`) and sun-caster depth maps preserve exact world-space alignment without arbitrary fudge factors.
- **Constants & Precision**:
  - Never hardcode irrational constants as raw floating-point literals; evaluate them from symbolic standard library expressions.
  - Prefer precomputed, high-quality discrete solutions over runtime sampling hacks when addressing visual artifacts.

---

## 4. Diagnostics & Verification Protocol

- **Invariance & Parity Suite**: Validate visual modifications using `asset-tools -- compare` (checking mean brightness and pixel diff metrics first) and `asset-tools -- e2e` for cross-mode parity (`3d`, `impostor`, `scatter`, `sprite`).
- **Edge-Case Diagnostics**: When troubleshooting rotations, panning, or sign flips, test with off-center geometry under non-trivial, non-symmetric camera angles and non-zero offsets rather than symmetrical test cases.
- **Interactive Escalation**: If an image diff or sign debugging loop fails to converge after multiple turns, stop and request interactive verification rather than looping blindly.

---

## 5. Specification Index (`specs/`)

- **`specs/coordinates.md`**: 2D/3D axes, yaw rotations, shadow transforms, and Vulkan negative viewport conventions.
- **`specs/baking.md`**: Asset baking pipeline, multi-mip generation, foliage binning, and normal vector encoding.
- **`specs/rendering.md`**: Hybrid renderer architecture, impostor compositing, single-pass scatter, projective sprites, and sun-caster shadow maps.
- **`specs/thinking-levels.md`**: Session effort heuristics, failure mode mitigations, and cross-boundary debugging strategies.
- **`specs/audits/`**: Targeted audit records and historical verification logs.

---

## 6. File Map

- **App, CLI & Frame Orchestration**: `src/main.rs`, `src/cli.rs`, `src/modes.rs`, `src/headless.rs`, `src/app/`
- **World & Hex Grid**: `src/world/`
- **Render Pipelines & Shaders**: `src/renderer/`, `shaders/`
- **Offline Baker**: `src/bin/baker.rs`, `shaders/baker.wgsl`, `scripts/bake.fish`
- **Tooling & Asset Processing**: `tools/src/main.rs`
- **Procedural Geometry**: `ulam/`
- **System Specifications**: `specs/`
