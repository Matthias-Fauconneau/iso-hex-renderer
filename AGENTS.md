# Agent Guidelines

- **Never raymarch** in runtime shaders (e.g. `shaders/hex_tile.wgsl`, `shaders/shadow_pass.wgsl`). All shadows and lighting must use pre-baked passes (such as per-yaw shadow maps and sun-view height/shadow maps) and analytical/buffer lookups.
- **Always use `./scripts/bake.fish`** directly when baking or re-baking assets (never write one-off bash bake loops), so the project's bake script is exercised and verified for non-agent workflows.
