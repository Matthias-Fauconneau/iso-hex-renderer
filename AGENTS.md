# Agent Guidelines

- **Never raymarch** in runtime shaders (e.g. `shaders/hex_tile.wgsl`, `shaders/shadow_pass.wgsl`). All shadows and lighting must use pre-baked passes (such as per-yaw shadow maps and sun-view height/shadow maps) and analytical/buffer lookups.
- **Always use `./scripts/bake.fish`** directly when baking or re-baking assets (never write one-off bash bake loops), so the project's bake script is exercised and verified for non-agent workflows.
- **Check lowest world Y after generating tiles**: After generating tile `.glb` files, run `./scripts/align_glb_y.py` (or inspect the minimum world-space Y across the entire tile set and translate all `.glb` tiles uniformly along Y by `-min_y`) so that the lowest point starts at `Y = 0`, preserving relative vertical alignment and preventing negative Y values from clamping in `world-y` baking.
- **When debugging visual outputs, give up earlier**: If a visual/rendering bug isn't resolved after a couple of iterations, stop, let the user inspect the output before looping further, and suggest how to proceed.
