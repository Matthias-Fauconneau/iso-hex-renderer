enable wgpu_binding_array;

struct ScatterUniforms {
    viewport_size: vec2<u32>,
    camera_offset: vec2<f32>,
    world_to_shadow_uv: vec4<f32>,
    sun_dir: vec3<f32>,
    ambient_strength: f32,
    sun_color: vec3<f32>,
    y_scale: f32,
    sky_ambient: vec3<f32>,
    lighting_mode: u32,
    ground_ambient: vec3<f32>,
    sin_pitch: f32,
    rot_sin_cos: vec2<f32>,
    tile_count: u32,
    view_tie: u32,
};

struct ScatterTile {
    screen_pos: vec2<f32>,
    sprite_size: vec2<f32>,
    world_pos: vec3<f32>,
    yaw_radians: f32,
    center_offset: vec2<f32>,
    tex_size: vec2<u32>,
    tex_ids: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: ScatterUniforms;
@group(0) @binding(1) var<storage, read> tiles: array<ScatterTile>;
@group(0) @binding(2) var<storage, read_write> depth_buf: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> color_buf: array<u32>;

@group(1) @binding(0) var textures: binding_array<texture_2d<f32>, 2048>;
@group(1) @binding(1) var linear_sampler: sampler;
@group(1) @binding(2) var shadow_buffer: texture_2d<f32>;

struct ProjectedTexel {
    valid: bool,
    min_px: vec2<i32>,
    max_px: vec2<i32>,
    depth_u32: u32,
    uv: vec2<f32>,
    local_y: f32,
    albedo: vec4<f32>,
};

fn project_texel(gid: vec3<u32>) -> ProjectedTexel {
    var res: ProjectedTexel;
    res.valid = false;

    if (gid.z >= u.tile_count) {
        return res;
    }
    let tile = tiles[gid.z];
    if (gid.x >= tile.tex_size.x || gid.y >= tile.tex_size.y) {
        return res;
    }

    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / vec2<f32>(tile.tex_size);
    let albedo = textureSampleLevel(textures[tile.tex_ids.x], linear_sampler, uv, 0.0);
    if (albedo.a < 0.05) {
        return res;
    }

    let h_raw = textureSampleLevel(textures[tile.tex_ids.z], linear_sampler, uv, 0.0).r;
    let local_y = h_raw;

    // Local screen offset from tile center in the baked sprite
    let local_px = (uv - 0.5) * tile.sprite_size + tile.center_offset;

    // Unproject vertical World Y lift to ground plane, rotate by delta, then re-apply World Y lift
    let gx0 = local_px.x;
    let gy0 = local_px.y + local_y * u.y_scale;
    let uy = gy0 / u.sin_pitch;
    let sin_d = u.rot_sin_cos.x;
    let cos_d = u.rot_sin_cos.y;
    let rx0 = gx0 * cos_d - uy * sin_d;
    let ry0 = (gx0 * sin_d + uy * cos_d) * u.sin_pitch;
    let rot_px = vec2<f32>(rx0, ry0 - local_y * u.y_scale);

    let vp_half = vec2<f32>(f32(u.viewport_size.x), f32(u.viewport_size.y)) * 0.5;
    let dst_px = tile.screen_pos + rot_px - u.camera_offset + vp_half;
    let px_per_texel = max(
        tile.sprite_size.x / max(f32(tile.tex_size.x), 1.0),
        tile.sprite_size.y / max(f32(tile.tex_size.y), 1.0),
    );
    var min_px = vec2<i32>(floor(dst_px));
    var max_px = min_px;
    if (px_per_texel > 0.6) {
        min_px = vec2<i32>(floor(dst_px - 0.5));
        max_px = min_px + vec2<i32>(1, 1);
    }

    let vp_max = vec2<i32>(i32(u.viewport_size.x) - 1, i32(u.viewport_size.y) - 1);
    if (max_px.x < 0 || max_px.y < 0 || min_px.x > vp_max.x || min_px.y > vp_max.y) {
        return res;
    }
    min_px = max(min_px, vec2<i32>(0, 0));
    max_px = min(max_px, vp_max);

    let pixel_world_y = tile.world_pos.y + local_y;
    let depth_norm = clamp(0.5 - pixel_world_y * 0.1, 0.0, 0.9999);
    let depth_21 = u32(depth_norm * 2097151.0);
    let painter_10 = 1023u - min(gid.z, 1023u);

    res.valid = true;
    res.min_px = min_px;
    res.max_px = max_px;
    res.depth_u32 = (depth_21 << 11u) | (painter_10 << 1u) | (u.view_tie & 1u);
    res.uv = uv;
    res.local_y = local_y;
    res.albedo = albedo;
    return res;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(clamped, vec3<f32>(1.0 / 2.2));
}

@compute @workgroup_size(8, 8, 1)
fn scatter_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = project_texel(gid);
    if (!p.valid) {
        return;
    }
    for (var py = p.min_px.y; py <= p.max_px.y; py = py + 1) {
        for (var px = p.min_px.x; px <= p.max_px.x; px = px + 1) {
            let idx = u32(py) * u.viewport_size.x + u32(px);
            atomicMin(&depth_buf[idx], p.depth_u32);
        }
    }
}

@compute @workgroup_size(8, 8, 1)
fn scatter_color(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = project_texel(gid);
    if (!p.valid) {
        return;
    }
    var any_visible = false;
    for (var py = p.min_px.y; py <= p.max_px.y; py = py + 1) {
        for (var px = p.min_px.x; px <= p.max_px.x; px = px + 1) {
            let idx = u32(py) * u.viewport_size.x + u32(px);
            if (p.depth_u32 <= atomicLoad(&depth_buf[idx])) {
                any_visible = true;
            }
        }
    }
    if (!any_visible) {
        return;
    }

    let tile = tiles[gid.z];
    var lit_rgb = p.albedo.rgb;
    if (u.lighting_mode != 0u) {
        let n_xz = textureSampleLevel(textures[tile.tex_ids.y], linear_sampler, p.uv, 0.0).rg * 2.0 - 1.0;
        let n_y = sqrt(max(0.0, 1.0 - dot(n_xz, n_xz)));
        let cos_yaw = cos(tile.yaw_radians);
        let sin_yaw = sin(tile.yaw_radians);
        let rot_nx = n_xz.x * cos_yaw + n_xz.y * sin_yaw;
        let rot_nz = -n_xz.x * sin_yaw + n_xz.y * cos_yaw;
        let world_normal = normalize(vec3<f32>(rot_nx, n_y, rot_nz));

        var cast_shadow = 0.0;
        if (u.lighting_mode == 2u) {
            let intra_vis = textureSampleLevel(textures[tile.tex_ids.w], linear_sampler, p.uv, 0.0).r;
            let intra_shadow = 1.0 - intra_vis;

            let pixel_world_y = tile.world_pos.y + p.local_y;
            let sun_horiz = u.sun_dir.xz / max(u.sun_dir.y, 0.15);
            let sample_world_xz = tile.world_pos.xz + sun_horiz * pixel_world_y;
            let shadow_uv = sample_world_xz * u.world_to_shadow_uv.xy + u.world_to_shadow_uv.zw;
            let inter_shadow = textureSampleLevel(shadow_buffer, linear_sampler, shadow_uv, 0.0).r;
            cast_shadow = max(intra_shadow, inter_shadow);
        }

        let sun_dir_norm = normalize(u.sun_dir);
        let n_dot_l = max(dot(world_normal, sun_dir_norm), 0.0);
        let direct = u.sun_color * n_dot_l * (1.0 - cast_shadow);
        let ambient = mix(u.ground_ambient, u.sky_ambient, world_normal.y * 0.5 + 0.5) * u.ambient_strength;
        lit_rgb = p.albedo.rgb * (direct + ambient);
    }

    let srgb = linear_to_srgb(lit_rgb);
    let packed = pack4x8unorm(vec4<f32>(srgb, p.albedo.a));
    for (var py = p.min_px.y; py <= p.max_px.y; py = py + 1) {
        for (var px = p.min_px.x; px <= p.max_px.x; px = px + 1) {
            let idx = u32(py) * u.viewport_size.x + u32(px);
            if (p.depth_u32 <= atomicLoad(&depth_buf[idx])) {
                color_buf[idx] = packed;
            }
        }
    }
}
