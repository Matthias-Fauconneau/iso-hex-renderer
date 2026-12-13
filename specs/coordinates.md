# 2D / 3D Coordinate & Sign Conventions

Quick reference for axis signs, Y-flips, rotations, and shadow/projection transforms across `src/` and `shaders/`.

## 1. World & Hex Grid Space

| Space | Axes | Origin / Scale | Where |
| :--- | :--- | :--- | :--- |
| **Axial hex** | `(q, r)` (`±X` flat edges) | `x = sqrt(3) * (q + r * 0.5)`, `z = -1.5 * r` | `crates/world/src/lib.rs` |
| **Unified 2.5D / 3D world** | `+X` East (right), `+Y` Up, `+Z` South (down on screen at `yaw=0`) | Hex width = `sqrt(3)`, `GLB_TO_WORLD_SCALE = sqrt(3) / 12.0` (GLB apothem = `6.0`) | `HexCell::world_pos`, `Mesh3dCell::world_pos` |

## 2. View Yaw & Tile Rotation

- **View yaw (`view_angle`)**: Increasing `view_angle` (`e` / right-drag right) rotates the camera CCW around `+Y` (`Quat::from_rotation_y(view_angle)` in `build_iso_ortho_view_proj`), rotating world geometry CW on screen.
- **External yaw is a compass bearing**: CLI `--yaw` and the reference definition's `camera_yaw_deg` are compass bearings (0° = north (−Z), 90° = east (+X), 180° = south (+Z), 270° = west (−X), increasing clockwise viewed from above). The internal `view_angle` is the negation of the bearing, converted once at ingestion (`parse_yaw_degrees` and the preset application in `effective_camera_with`, both in `src/cli.rs`). Internally the heading (direction into the screen) is `(−sin(view_angle), −cos(view_angle))` in (X, Z); e.g. compass 225° (south-west) is internal view angle 135°. Do not flip the internal convention: baked sun-caster textures encode it. The sign difference is structural, not a bug: in any right-handed up-axis system, positive rotation about the up axis appears counter-clockwise viewed from above, while compass bearings increase clockwise — a Z-up world would keep the same mismatch (and rewrite every transform), so conversion stays at the boundary and internal angles must never be fed compass numbers directly.
- **2.5D view-space XZ** (`view_cells`, `build_shadow_casters`, `sample_caster_shadow`, `sun_view`):
  ```text
  wx = wx0 * cos(v) - wz0 * sin(v)
  wz = wx0 * sin(v) + wz0 * cos(v)
  ```
- **Per-tile yaw (`cell.yaw_index` in `0..5`, `60°` steps)**:
  - `Mesh3dRenderer`: `inst_yaw_radians = -(cell.yaw_index as f32) * FRAC_PI_3` (`rotate_y(local_p, c, s)`).
  - `Sprite` / `Scatter`: selects `yaw_textures[(cell.yaw_index + yaw_idx) % 6]`.
  - **Baked normals (`*_normal.ktx2`)**: `shaders/baker.wgsl` packs 3D world normals (`+Z` = South), matching the unified 2.5D/3D space directly (`rot_nx = n_xz.x * cos_yaw - n_xz.y * sin_yaw`, `rot_nz = n_xz.x * sin_yaw + n_xz.y * cos_yaw`).

## 3. Screen Space, Panning, & Vulkan Negative Viewport

- **Screen pixels**: origin at viewport center (`vp_half` added in `scatter.wgsl`), `+X` right, `+Y` **down**.
  ```text
  sx = px_per_world * wx                                        (px_per_world = tile_px / sqrt(3))
  sy = (px_per_world * sin(pitch)) * wz + (px_per_world * cos(pitch)) * wy
  ```
- **Vulkan Negative Viewport & NDC**:
  - All Vulkan pipelines configure `vk::Viewport { y: height, height: -height }`. This handles the Y-inversion in hardware rasterization without compiler hacks (`WriterFlags::ADJUST_COORDINATE_SPACE` is disabled in `build.rs`).
  - Shaders operate in standard Cartesian clip space: `clip_pos.y = +1` is **top**, `clip_pos.y = -1` is **bottom**, and `clip_pos.z in [0, 1]` is near to far.
  - Front-face winding in pipeline rasterization state remains `FrontFace::CounterClockwise` (`vk::FrontFace::COUNTER_CLOCKWISE`), because Vulkan evaluates triangle winding in framebuffer space after the negative-height viewport transform (matching the prior Naga-flipped + positive-viewport framebuffer orientation).
- **Vertical pan (`cam_off_px[1]`)**:
  - Semantic: `+cam_off_px[1]` shifts the camera downward relative to the world, causing rendered geometry to move **up** on screen (`-y` screen displacement).
  - `shaders/hex_tile.wgsl` (`sprite`): `pixel_pos = screen_pos - camera_offset`, `ndc.y = -pixel_pos.y * (2 / height)` -> maps to `+cam_off_px[1] * (2 / height)` in Cartesian `ndc.y` (upward on screen).
  - `build_iso_ortho_view_proj` (`3d` / `impostor`): `view[3][1] = +cam_off_px[1] / px_per_world` -> applies `+cam_off_px[1] * (2 / height)` in Cartesian `clip_y` (upward on screen).
  - `shaders/scatter.wgsl` (`scatter`): `dst_px.y = screen_pos.y - u.camera_offset.y + vp_half.y` with `scatter_cam_off[1] = +(cam_off_px[1] * sy_scale)` (screen-pixel space, `0` at top).

## 4. Sun Direction & Shadow Buffer

- **Base sun** (`77°` elevation / `13°` zenith, South `+Z`):
  - Unified `sun_dir`: `[0, sin(77°), cos(77°)]`
  - View-rotated: `sun_view = [sun_dir.x * cos_v - sun_dir.z * sin_v, sun_dir.y, sun_dir.x * sin_v + sun_dir.z * cos_v]`
- **Shadow buffer window (`world_to_shadow_uv`)**:
  - Camera center in view-space XZ: `cam_wx = cam_off_px[0] / px_per_world`, `cam_wz = cam_off_px[1] / (px_per_world * sin(pitch))`.
  - `world_to_shadow_uv = [inv_x, inv_z, 0.5 - cx * inv_x, 0.5 - cz * inv_z]` (`build_caster_shadow_uv`, view-dependent bounds & 64px-aligned extent via `snap_shadow_bounds`).
- **`shaders/shadow_pass.wgsl` & bake yaw**:
  - Output clip position: `clip_pos = vec4(shadow_uv.x * 2.0 - 1.0, 1.0 - shadow_uv.y * 2.0, 0.0, 1.0)` so `-wz` (North, `shadow_uv.y = 0`) writes to the top of `shadow_buffer` in Cartesian NDC (`+1.0`), matching `textureSampleLevel(..., shadow_uv)` in `mesh3d.wgsl`, `scatter.wgsl`, and `hex_tile.wgsl`.
  - `sun_caster_{sun_rel}.ktx2` (`sun_rel = cell.yaw_index % 6`) is baked at `--sun-view 0,<sun_elev>` (`scripts/bake.fish`: `77°` for mangrove, `45°` for `debug_tile`) with the camera rotated by `Quat::from_rotation_y(sun_rel * 60°)` so tile yaw is baked under the fixed sun (`ShadowCasterInstance::yaw_radians = view_angle`).
  - **Sun-view foreshortening unscale (`App::make_shadow_caster`)**: because `baker` renders `sun_caster` from an orthographic camera pitched at `sun_elev`, its vertical (`v`) axis is foreshortened by `sin(sun_elev)` (`screen_y = z_shadow_on_y0 * sin(sun_elev)`). Both `quad_size.y` and `center_offset.y` must be divided by `sin(sun_elev)` (`sun_z_scale = sun_world_scale / sin(sun_elev)`) to map back to world Z on the `Y = 0` plane; omitting this squashes Z anisotropically and shifts shadows differently per tile yaw.
  - Because `quad_size` is non-square, `shadow_pass.wgsl` rotates `center_offset` from local sun space to view-world XZ in the vertex shader (`rot_offset`, matching `wx = x*c - z*s, wz = x*s + z*c`), expands the quad to the rotated AABB, and applies the inverse rotation (`local_xy`) in the fragment shader before dividing by `quad_size`:
    ```wgsl
    let c = cos(in.yaw_radians);
    let s = sin(in.yaw_radians);
    // Vertex (local -> view-world XZ):
    let rot_offset = vec2<f32>(in.center_offset.x * c - in.center_offset.y * s, in.center_offset.x * s + in.center_offset.y * c);
    // Fragment (view-world XZ -> local):
    let local_xy = vec2<f32>(in.world_offset.x * c + in.world_offset.y * s, -in.world_offset.x * s + in.world_offset.y * c);
    let rot_uv = local_xy / in.quad_size + 0.5;
    ```

## 5. Projective Sprite Lookup (`shaders/mesh3d.wgsl`)

- `local_world_pos = world_pos - inst_world_pos` is already rotated by `-cell.yaw_index * 60°`.
- Each framing view `k in {a, b}` rotates `local_world_pos` by `proj_angle_k = -(yaw_k_idx as f32) * FRAC_PI_3` and projects with `proj_pitch_sc = [sin(pitch), cos(pitch)]`:
  ```wgsl
  let rx = local_p.x * rot_sc.y + local_p.z * rot_sc.x;
  let rz = -local_p.x * rot_sc.x + local_p.z * rot_sc.y;
  let vy = local_p.y * u.proj_pitch_sc.y - rz * u.proj_pitch_sc.x;
  let uv = (vec2<f32>(rx, -vy) - rect.zw) / rect.xy + 0.5;
  ```
- Sampled with `Filter::Nearest` (`proj_sampler`) to prevent silhouette and height bleeding.

## 6. Quaternion Conventions (`glam::Quat`)

- **Right-hand rule**: thumb along the positive axis (`+X` East, `+Y` Up, `+Z` South), fingers curl toward `+θ`.
  - Around `+Y`: `+θ` rotates CCW from above (`+Z` South → `+X` East → `-Z` North → `-X` West).
  - Around `+X`: `+θ` pitches `+Y` toward `+Z`, so tilting a camera downward uses `-pitch`.
- **Multiplication order (`A * B`)**:
  - Right-to-left (world/extrinsic): applies `B` first, then `A` around a fixed world axis (`R_world * R_existing`).
  - Left-to-right (local/intrinsic): applies `A` first, then `B` around the rotated local axis (`R_existing * R_local`).
  - Example: `Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-pitch)` yaws around vertical world `+Y`, then pitches around the camera's new horizontal X axis.
- **Camera pose vs. view transform (`.inverse()`)**:
  - `(A * B).inverse() == B.inverse() * A.inverse()`.
  - Rotating a camera by `+θ` moves world geometry by `-θ` in view space.
  - To rotate a tile around world `+Y` by `-theta` before viewing with `pass.view.rotation()`, multiply `Quat::from_rotation_y(theta)` on the **left** (`Quat::from_rotation_y(theta).mul(pass.view.rotation())`), so its inverse is `pass.view.rotation().inverse() * Quat::from_rotation_y(-theta)`.
