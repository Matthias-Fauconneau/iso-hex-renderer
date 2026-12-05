# Agent Guidelines

- **Never raymarch** in runtime shaders (e.g. `shaders/hex_tile.wgsl`, `shaders/shadow_pass.wgsl`). All shadows and lighting must use pre-baked passes (such as per-yaw shadow maps and sun-view height/shadow maps) and analytical/buffer lookups.
- **Always use `./scripts/bake.fish`** directly when baking or re-baking assets (never write one-off bash bake loops), so the project's bake script is exercised and verified for non-agent workflows.
- **Check lowest world Y after generating tiles**: After generating tile `.glb` files, run `./scripts/align_glb_y.py` (or inspect the minimum world-space Y across the entire tile set and translate all `.glb` tiles uniformly along Y by `-min_y`) so that the lowest point starts at `Y = 0`, preserving relative vertical alignment and preventing negative Y values from clamping in `world-y` baking.
- **When debugging visual outputs, give up earlier**: If a visual/rendering bug isn't resolved after a couple of iterations, stop, let the user inspect the output before looping further, and suggest how to proceed.
- **Verify visual changes cheaply first, then spot-check an image**: Don't rely solely on `shadowed` vs `diffuse-only` pixel diffs (a globally shadowed frame still has a large diff); compare against `--renderer 3d --3d-shadow map` or check mean brightness first, and use `read_file` on a rendered PNG sparingly (or at reduced resolution) to confirm visual correctness without burning context.
- **Impostor & SDF baking invariants**:
  - Use `./scripts/optimize_impostors.py` (area trimming + connected-border preservation + 0-prim pruning) rather than raw `glb-opt --ratio`, which crushes coarse terrain primitives and leaves invalid empty accessors.
  - Keep `sun_caster` / `sun_sdf_16bit` (`src/bin/baker.rs`) gated above terrain `world_y` (`> 0.085`) so flat ground/water never casts a full-hex SDF shadow.
  - Keep projective sprite lookups (`proj_textures` in `shaders/mesh3d.wgsl`) on `Filter::Nearest` so foreground/background heights and silhouettes don't bleed.
