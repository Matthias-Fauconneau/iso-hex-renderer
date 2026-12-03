Expand the existing single-tile renderer to load all the new river variants in `assets/baked/` (`river_01_end` through `river_13_open6` alongside the solid mangrove tile) and render a pointy-top axial hex grid with a meandering river network:

1. Resolve each hex's 6-bit active river neighbor mask via 60° bit-rotation to its canonical baked variant and yaw index (`0..6`).
2. Populate both the shadow pass and lit tile pass with a sample winding river (including bends and a junction) matching the existing isometric projection scale.
3. Compile and verify the full river grid renders cleanly.