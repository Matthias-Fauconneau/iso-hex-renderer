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
    px_per_world: f32,
    cos_pitch: f32,
    has_impostor_depth: u32,
    shadow_flags: u32,
    caster_rot_sin_cos: vec2<f32>,
    height_scale: f32,             // Global normalization for the shadow buffer's encoded caster height
    tex_lod: f32,
    view_sin_cos: vec2<f32>,
    biome_map_tex_id: u32,
    feature_start: u32,
    world_to_biome_uv: vec4<f32>,
};

struct ScatterTile {
    screen_pos: vec2<f32>,
    sprite_size: vec2<f32>,
    world_pos: vec3<f32>,
    yaw_radians: f32,
    center_offset: vec2<f32>,
    tex_size: vec2<u32>,
    tex_ids: vec4<u32>,
    point_offset: u32,
    point_count: u32,
    prefix_end: u32,
    variant_yaw: u32,
    biome_mask_id: u32,
    height_scale: f32,
    tint_origin: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: ScatterUniforms;
@group(0) @binding(1) var<storage, read> tiles: array<ScatterTile>;
@group(0) @binding(2) var<storage, read_write> scatter_buf: array<atomic<u64>>;
@group(0) @binding(3) var<storage, read> foliage_points: array<u32>;
@group(0) @binding(4) var<storage, read_write> depth_buf: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> accum_buf: array<atomic<u32>>;

@group(1) @binding(0) var textures: binding_array<texture_2d<f32>, BINDLESS_TEXTURES>;
@group(1) @binding(1) var linear_sampler: sampler;
@group(1) @binding(2) var shadow_buffer: texture_2d<f32>;
@group(1) @binding(3) var impostor_depth: texture_depth_2d;

struct ProjectedTexel {
    valid: bool,
    tile_idx: u32,
    pixel: vec2<i32>,
    depth_u32: u32,
    uv: vec2<f32>,
    local_y: f32,
    world_xz: vec2<f32>,
    albedo: vec4<f32>,
};

fn project_texel(gid: vec3<u32>) -> ProjectedTexel {
    var res: ProjectedTexel;
    res.valid = false;

    if (u.tile_count == 0u) {
        return res;
    }
    let total_points = tiles[u.tile_count - 1u].prefix_end;
    if (gid.x >= total_points) {
        return res;
    }

    var lo = 0u;
    var hi = u.tile_count - 1u;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (gid.x < tiles[mid].prefix_end) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    let tile = tiles[lo];
    var prev_end = 0u;
    if (lo > 0u) {
        prev_end = tiles[lo - 1u].prefix_end;
    }
    let pt = foliage_points[tile.point_offset + (gid.x - prev_end)];
    let px_coord = vec2<u32>(pt & 0xFFFFu, pt >> 16u);

    let mip = (u.shadow_flags >> 8u) & 0xFFu;
    let mip_f = f32(mip);
    let uv = (vec2<f32>(f32(px_coord.x), f32(px_coord.y)) + 0.5) * f32(1u << mip) / vec2<f32>(tile.tex_size);
    let alpha = textureSampleLevel(textures[tile.tex_ids.x], linear_sampler, uv, mip_f).a;
    let alpha_cutoff = select(0.5, 0.6, mip == 0u);
    if (alpha < alpha_cutoff) {
        return res;
    }
    let albedo = vec4<f32>(
        textureSampleLevel(textures[tile.tex_ids.x], linear_sampler, uv, u.tex_lod).rgb,
        alpha,
    );

    let h_raw = textureSampleLevel(textures[tile.tex_ids.z], linear_sampler, uv, mip_f).r;
    let local_y = h_raw * tile.height_scale;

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
    let px = vec2<i32>(floor(dst_px + 1e-4));

    if (px.x < 0 || px.y < 0 || px.x >= i32(u.viewport_size.x) || px.y >= i32(u.viewport_size.y)) {
        return res;
    }

    let dx_view = rx0 / max(u.px_per_world, 1e-4);
    let dz_view = ry0 / (max(u.px_per_world, 1e-4) * max(u.sin_pitch, 1e-4));
    let wx_texel = tile.world_pos.x + dx_view;
    let wz_texel = tile.world_pos.z + dz_view;
    let pixel_world_y = tile.world_pos.y + local_y;
    if (u.has_impostor_depth != 0u) {
        let texel_ndc_z = 0.5 - 0.01 * (pixel_world_y * u.sin_pitch + wz_texel * u.cos_pitch);
        let imp_dim = textureDimensions(impostor_depth);
        let imp_px = clamp(
            vec2<i32>(floor(vec2<f32>(px) * vec2<f32>(imp_dim) / vec2<f32>(u.viewport_size))),
            vec2<i32>(0),
            vec2<i32>(imp_dim) - vec2<i32>(1),
        );
        let imp_z = textureLoad(impostor_depth, imp_px, 0);
        if (imp_z < 0.9999 && texel_ndc_z > imp_z + 0.0002) {
            return res;
        }
    }

    let depth_norm = clamp(0.5 - pixel_world_y * 0.1, 0.0, 0.9999);
    let depth_21 = u32(depth_norm * 2097151.0);
    let painter_10 = 1023u - min(gid.z, 1023u);

    res.valid = true;
    res.tile_idx = lo;
    res.pixel = px;
    res.depth_u32 = (depth_21 << 11u) | (painter_10 << 1u) | (u.view_tie & 1u);
    res.uv = uv;
    res.local_y = local_y;
    res.world_xz = vec2<f32>(wx_texel, wz_texel);
    res.albedo = albedo;
    return res;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(clamped, vec3<f32>(1.0 / 2.2));
}

// Per-instance albedo variation for feature instances (canopy stands):
// deterministic hash of instance origin -> brightness/hue jitter so
// neighbouring trees do not read as one flat colour.
fn instance_tint(origin_xz: vec2<f32>) -> vec3<f32> {
    let h1 = fract(sin(dot(origin_xz, vec2<f32>(127.1, 311.7))) * 43758.5453);
    let h2 = fract(sin(dot(origin_xz, vec2<f32>(269.5, 183.3))) * 28001.8384);
    let b = 0.80 + 0.40 * h1;
    return vec3<f32>(b * (0.92 + 0.16 * h2), b * (0.97 + 0.10 * h1), b * (0.88 + 0.14 * (1.0 - h2)));
}

fn apply_biome_shading(albedo_rgb: vec3<f32>, world_xz: vec2<f32>, world_y: f32, biome_weight: f32) -> vec3<f32> {
    let biome_uv = clamp(world_xz * u.world_to_biome_uv.xy + u.world_to_biome_uv.zw, vec2<f32>(0.0), vec2<f32>(1.0));
    // Sample mud before the early-out so the mud gate below can use it.
    let mud_t = textureSampleLevel(textures[u.biome_map_tex_id], linear_sampler, biome_uv, 0.0).b;
    if (biome_weight <= 0.001 && mud_t <= 0.001) {
        return albedo_rgb;
    }
    let savanna_t = textureSampleLevel(textures[u.biome_map_tex_id], linear_sampler, biome_uv, 0.0).r;
    let mud_rgb = albedo_rgb * vec3<f32>(1.12, 0.98, 0.66);
    let savanna_rgb = albedo_rgb * vec3<f32>(0.90, 1.24, 0.46);
    let biome_rgb = mix(mud_rgb, savanna_rgb, smoothstep(0.15, 0.85, savanna_t));
    var shaded_rgb = mix(albedo_rgb, biome_rgb, clamp(biome_weight, 0.0, 1.0));
    // World-space mud channel (B): tint follows river-network distance,
    // independent of tile edges; gated by biome_weight like the savanna mix.
    let mud_w = mud_t * clamp(biome_weight * 2.5, 0.0, 1.0);
    var rgb = mix(shaded_rgb, vec3<f32>(0.085, 0.072, 0.058), mud_w);
    let sand_t = textureSampleLevel(textures[u.biome_map_tex_id], linear_sampler, biome_uv, 0.0).a;
    let sand_w = sand_t * clamp(biome_weight * 2.5, 0.0, 1.0);
    rgb = mix(rgb, vec3<f32>(0.68, 0.59, 0.40), sand_w);
    // Elevated mountain escarpments (tier >= 2): volcanic basalt & red-ochre strata
    let strata_w = smoothstep(0.28, 0.72, world_y) * clamp(biome_weight * 2.0, 0.0, 1.0);
    if (strata_w > 0.001) {
        let band = sin(world_y * 26.0 + world_xz.x * 0.22 - world_xz.y * 0.18) * 0.5 + 0.5;
        let rock_col = mix(vec3<f32>(0.16, 0.13, 0.11), vec3<f32>(0.38, 0.21, 0.13), band);
        rgb = mix(rgb, rock_col, strata_w * 0.65);
    }
    return rgb;
}

fn shade_projected_texel(p: ProjectedTexel) -> vec3<f32> {
    let tile = tiles[p.tile_idx];
    let unrot_xz = vec2<f32>(
        p.world_xz.x * u.view_sin_cos.y + p.world_xz.y * u.view_sin_cos.x,
        -p.world_xz.x * u.view_sin_cos.x + p.world_xz.y * u.view_sin_cos.y,
    );
    let biome_weight = textureSampleLevel(textures[tile.biome_mask_id], linear_sampler, p.uv, u.tex_lod).r;
    // Feature variants (index >= u.feature_start) keep their baked albedo.
    var base_rgb = p.albedo.rgb;
    if ((tile.variant_yaw >> 8u) < u.feature_start) {
        base_rgb = apply_biome_shading(base_rgb, unrot_xz, tile.world_pos.y + 0.11, biome_weight);
    } else {
        base_rgb *= instance_tint(tile.tint_origin);
    }
    var lit_rgb = base_rgb;
    if (u.lighting_mode != 0u) {
        let n_raw = textureSampleLevel(textures[tile.tex_ids.y], linear_sampler, p.uv, u.tex_lod).rgb * 2.0 - 1.0;
        let n_len = clamp(length(n_raw), 0.0, 1.0);
        let v_n = n_raw / max(n_len, 1e-4);
        let unpitched_y = v_n.y * u.cos_pitch + v_n.z * u.sin_pitch;
        let unpitched_z = -v_n.y * u.sin_pitch + v_n.z * u.cos_pitch;
        let rot_nx = v_n.x * u.rot_sin_cos.y - unpitched_z * u.rot_sin_cos.x;
        let rot_nz = v_n.x * u.rot_sin_cos.x + unpitched_z * u.rot_sin_cos.y;
        let world_normal = normalize(vec3<f32>(rot_nx, unpitched_y, rot_nz));

        var cast_shadow = 0.0;
        if (u.lighting_mode >= 2u) {
            var intra_shadow = 0.0;
            if ((u.shadow_flags & 2u) != 0u) {
                let intra_vis = textureSampleLevel(textures[tile.tex_ids.w], linear_sampler, p.uv, u.tex_lod).r;
                intra_shadow = 1.0 - intra_vis;
            }

            var inter_shadow = 0.0;
            if ((u.shadow_flags & 1u) != 0u) {
                let biased_xz = p.world_xz + world_normal.xz * 0.025;
                let biased_y = tile.world_pos.y + p.local_y + world_normal.y * 0.025;
                let sun_horiz = u.sun_dir.xz / max(u.sun_dir.y, 0.15);
                let rel_xz = biased_xz - sun_horiz * biased_y;
                let sample_world_xz = vec2<f32>(
                    rel_xz.x * u.caster_rot_sin_cos.y - rel_xz.y * u.caster_rot_sin_cos.x,
                    rel_xz.x * u.caster_rot_sin_cos.x + rel_xz.y * u.caster_rot_sin_cos.y,
                );
                let shadow_uv = sample_world_xz * u.world_to_shadow_uv.xy + u.world_to_shadow_uv.zw;
                let shadow_sample = textureSampleLevel(shadow_buffer, linear_sampler, shadow_uv, 0.0).rg;
                let caster_top_y = shadow_sample.g * u.height_scale;
                let height_gate = smoothstep(biased_y - 0.01, biased_y + 0.05, caster_top_y);
                inter_shadow = shadow_sample.r * height_gate;
            }
            cast_shadow = max(intra_shadow, inter_shadow);
        }

        if (u.lighting_mode == 3u) {
            lit_rgb = vec3<f32>(1.0 - cast_shadow);
        } else {
            let sun_dir_norm = normalize(u.sun_dir);
            let n_dot_l = max(dot(world_normal, sun_dir_norm), 0.0) * n_len;
            let direct = u.sun_color * n_dot_l * (1.0 - cast_shadow);
            let ambient = mix(u.ground_ambient, u.sky_ambient, world_normal.y * 0.5 + 0.5) * u.ambient_strength;
            lit_rgb = base_rgb * (direct + ambient);
        }
    }
    return linear_to_srgb(lit_rgb);
}

@compute @workgroup_size(64, 1, 1)
fn scatter_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = project_texel(gid);
    if (!p.valid) {
        return;
    }
    let idx = u32(p.pixel.y) * u.viewport_size.x + u32(p.pixel.x);
    atomicMin(&depth_buf[idx], p.depth_u32);
}

@compute @workgroup_size(64, 1, 1)
fn scatter_accum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = project_texel(gid);
    if (!p.valid) {
        return;
    }
    let idx = u32(p.pixel.y) * u.viewport_size.x + u32(p.pixel.x);
    let min_d = atomicLoad(&depth_buf[idx]);
    // Accumulate foliage points within ~0.05 world-Y units of the frontmost depth.
    if ((p.depth_u32 >> 11u) > (min_d >> 11u) + 10485u) {
        return;
    }

    let srgb = shade_projected_texel(p);
    let r_u8 = u32(clamp(round(srgb.r * 255.0), 0.0, 255.0));
    let g_u8 = u32(clamp(round(srgb.g * 255.0), 0.0, 255.0));
    let b_u8 = u32(clamp(round(srgb.b * 255.0), 0.0, 255.0));
    atomicAdd(&accum_buf[idx * 2u], (r_u8 << 16u) | g_u8);
    atomicAdd(&accum_buf[idx * 2u + 1u], (b_u8 << 16u) | 1u);
}

@compute @workgroup_size(64, 1, 1)
fn scatter_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = project_texel(gid);
    if (!p.valid) {
        return;
    }
    let idx = u32(p.pixel.y) * u.viewport_size.x + u32(p.pixel.x);
    let depth64 = u64(p.depth_u32);
    if (depth64 > (atomicLoad(&scatter_buf[idx]) >> 32u)) {
        return;
    }

    let srgb = shade_projected_texel(p);
    let color_u32 = pack4x8unorm(vec4<f32>(srgb, p.albedo.a));
    let packed = (depth64 << 32u) | u64(color_u32);
    atomicMin(&scatter_buf[idx], packed);
}
