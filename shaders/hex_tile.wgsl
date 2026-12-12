enable wgpu_binding_array;

struct Uniforms {
    view_proj_scale: vec2<f32>,    // Screen scale (2.0 / viewport_size)
    camera_offset: vec2<f32>,      // Camera pan in screen pixels
    world_to_shadow_uv: vec4<f32>, // Must match shadow_pass Uniforms
    sun_dir: vec3<f32>,            // Normalized direction TOWARD the sun
    ambient_strength: f32,
    sun_color: vec3<f32>,
    y_scale: f32,              // Vertical screen pixels per 1.0 unit of World Y
    sky_ambient: vec3<f32>,
    lighting_mode: u32,            // 0 = albedo, 1 = diffuse-only, 2 = shadowed, 3 = shadow-debug
    ground_ambient: vec3<f32>,
    _pad0: u32,
    px_per_world: f32,
    sin_pitch: f32,
    height_scale: f32,             // Global normalization for the shadow buffer's encoded caster height
    cos_pitch: f32,
    view_sin_cos: vec2<f32>,
    biome_map_tex_id: u32,
    _pad1: u32,
    world_to_biome_uv: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

@group(1) @binding(0) var textures: binding_array<texture_2d<f32>, BINDLESS_TEXTURES>;
@group(1) @binding(1) var linear_sampler: sampler;
@group(1) @binding(2) var shadow_buffer: texture_2d<f32>;

struct GroundDecal {
    center_xz: vec2<f32>,
    inv_half_extents: vec2<f32>,
    rot_sin_cos: vec2<f32>,
    tex_id: u32,
    opacity: f32,
};

@group(1) @binding(3) var<storage, read> decals: array<GroundDecal>;
@group(1) @binding(4) var<storage, read> decal_indices: array<u32>;

struct VertexInput {
    @location(0) corner: vec2<f32>,        // Sprite quad corner [-0.5 .. 0.5]
    @location(1) screen_pos: vec2<f32>,    // Pre-projected isometric screen center
    @location(2) world_pos: vec3<f32>,     // World base (x, y_floor, z) for shadow lookup & depth
    @location(3) sprite_size: vec2<f32>,   // Sprite dimensions in screen pixels
    @location(4) yaw_radians: f32,         // Tile rotation (0, pi/3, 2*pi/3, ...)
    @location(5) albedo_tex_id: u32,       // Bindless index for _albedo.ktx2 (BC7 sRGB)
    @location(6) normal_tex_id: u32,       // Bindless index for _normal.ktx2 (BC5)
    @location(7) height_tex_id: u32,       // Bindless index for _height.ktx2 (BC4)
    @location(8) shadow_tex_id: u32,       // Bindless index for _shadow.ktx2 (BC4, 1=lit, 0=shadow)
    @location(9) biome_mask_tex_id: u32,   // Bindless index for _biome_mask.ktx2 (BC4)
    @location(10) decal_slice: u32,        // Packed (offset | (count << 24)) into decal_indices
    @location(11) height_scale: f32,       // Per-tile height_scale for _height.ktx2
    @location(12) tint_origin: vec2<f32>,   // Unrotated cell origin (world XZ) for tint hash
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_base: vec3<f32>,
    @location(2) yaw_radians: f32,
    @location(3) @interpolate(flat) albedo_tex_id: u32,
    @location(4) @interpolate(flat) normal_tex_id: u32,
    @location(5) @interpolate(flat) height_tex_id: u32,
    @location(6) @interpolate(flat) shadow_tex_id: u32,
    @location(7) rel_px: vec2<f32>,
    @location(8) @interpolate(flat) biome_mask_tex_id: u32,
    @location(9) @interpolate(flat) decal_slice: u32,
    @location(10) @interpolate(flat) height_scale: f32,
    @location(11) @interpolate(flat) tint_origin: vec2<f32>,
};

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    let sprite_world_px = in.screen_pos + in.corner * in.sprite_size;
    let pixel_pos = sprite_world_px - u.camera_offset;
    let ndc = vec2<f32>(pixel_pos.x * u.view_proj_scale.x, -pixel_pos.y * u.view_proj_scale.y);

    let tile_origin_px = vec2<f32>(
        u.px_per_world * in.world_pos.x,
        u.px_per_world * u.sin_pitch * in.world_pos.z - in.world_pos.y * u.y_scale,
    );

    // Depth sorted via isometric painter's order (or refined in fragment using height_tex)
    out.clip_pos = vec4<f32>(ndc, 0.5, 1.0);
    out.uv = in.corner + 0.5;
    out.world_base = in.world_pos;
    out.tint_origin = in.tint_origin;
    out.yaw_radians = in.yaw_radians;
    out.albedo_tex_id = in.albedo_tex_id;
    out.normal_tex_id = in.normal_tex_id;
    out.height_tex_id = in.height_tex_id;
    out.shadow_tex_id = in.shadow_tex_id;
    out.rel_px = sprite_world_px - tile_origin_px;
    out.biome_mask_tex_id = in.biome_mask_tex_id;
    out.decal_slice = in.decal_slice;
    out.height_scale = in.height_scale;

    return out;
}

fn benthic_hash(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

fn benthic_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = benthic_hash(i);
    let b = benthic_hash(i + vec2<f32>(1.0, 0.0));
    let c = benthic_hash(i + vec2<f32>(0.0, 1.0));
    let d = benthic_hash(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Mirrors GLB_TO_WORLD_SCALE; sea surface = (WATER_Y -0.03 + ALIGN_Y_OFFSET 0.52) GLB units. Must match mesh3d.wgsl.
const GLB_TO_WORLD: f32 = sqrt(3.0) / 12.0;
const WATER_LEVEL: f32 = 0.49 * GLB_TO_WORLD;
// Per-pixel seabed depth shift (shelf factor) in world Y; must match mesh3d.wgsl.
const SEABED_DEPTH_SCALE: f32 = 1.0 / 6.0;

fn apply_benthic_shading(albedo_rgb: vec3<f32>, world_xz: vec2<f32>, world_y: f32, biome_weight: f32) -> vec3<f32> {
    let biome_uv = clamp(world_xz * u.world_to_biome_uv.xy + u.world_to_biome_uv.zw, vec2<f32>(0.0), vec2<f32>(1.0));
    let shelf_t = textureSampleLevel(textures[u.biome_map_tex_id], linear_sampler, biome_uv, 0.0).g;

    var rgb = albedo_rgb;

    // 1. Continuous dwarf seagrass carpets (Halodule / Halophila) in 1-4m muddy-sand shelf pockets
    let sub_mask = (1.0 - smoothstep(WATER_LEVEL - 0.008, WATER_LEVEL, world_y)) * smoothstep(0.08, 0.35, shelf_t);
    if (sub_mask > 0.001) {
        let depth_band = smoothstep(0.20, 0.45, shelf_t) * (1.0 - smoothstep(0.74, 0.96, shelf_t));
        let meadow_n = benthic_noise(world_xz * 0.85) * 0.70 + benthic_noise(world_xz * 2.6) * 0.30;
        let meadow_w = sub_mask * depth_band * smoothstep(0.32, 0.72, meadow_n) * 0.45;
        let emerald_rgb = vec3<f32>(0.032, 0.145, 0.064);
        rgb = mix(rgb, emerald_rgb, meadow_w);
        // Bare pale sand on the shallowest shelf (landward of the
        // seagrass band), so reef-shelf water reads bright turquoise
        // over sand rather than dark mud.
        let sand_patch = 0.55 + 0.45 * benthic_noise(world_xz * 0.5);
        let sand_w = sub_mask * smoothstep(0.82, 0.98, shelf_t) * 0.65 * sand_patch;
        rgb = mix(rgb, vec3<f32>(0.38, 0.36, 0.27), sand_w);
    }


    return rgb;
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

fn apply_biome_shading(albedo_rgb: vec3<f32>, world_xz: vec2<f32>, biome_weight: f32) -> vec3<f32> {
    let biome_uv = clamp(world_xz * u.world_to_biome_uv.xy + u.world_to_biome_uv.zw, vec2<f32>(0.0), vec2<f32>(1.0));
    // Sample mud before the early-out so the mud gate below can use it.
    let mud_t = textureSampleLevel(textures[u.biome_map_tex_id], linear_sampler, biome_uv, 0.0).b;
    if (biome_weight <= 0.001 && mud_t <= 0.001) {
        return albedo_rgb;
    }
    let savanna_t = textureSampleLevel(textures[u.biome_map_tex_id], linear_sampler, biome_uv, 0.0).r;
    let mud_rgb = albedo_rgb * vec3<f32>(0.72, 0.70, 0.68);
    let savanna_rgb = albedo_rgb * vec3<f32>(0.95, 1.30, 0.62);
    let biome_rgb = mix(mud_rgb, savanna_rgb, smoothstep(0.15, 0.85, savanna_t));
    var shaded_rgb = mix(albedo_rgb, biome_rgb, clamp(biome_weight, 0.0, 1.0));
    // World-space mud channel (B): tint follows river-network distance,
    // independent of tile edges; gated by biome_weight like the savanna mix.
    let mud_w = mud_t * clamp(biome_weight * 2.0, 0.0, 1.0);
    var rgb = mix(shaded_rgb, vec3<f32>(0.165, 0.145, 0.108), mud_w);
    // Shoreline sand (biome alpha): pale apron just above the waterline,
    // applied after mud so the dry upper beach reads sand, mud below.
    let sand_t = textureSampleLevel(textures[u.biome_map_tex_id], linear_sampler, biome_uv, 0.0).a;
    let sand_w = sand_t * clamp(biome_weight * 2.0, 0.0, 1.0) * 0.85;
    rgb = mix(rgb, vec3<f32>(0.52, 0.48, 0.38), sand_w);
    return rgb;
}

fn apply_ground_decals(
    albedo_rgb: vec3<f32>,
    world_xz: vec2<f32>,
    biome_weight: f32,
    world_y: f32,
    decal_slice: u32,
    ddx: vec2<f32>,
    ddy: vec2<f32>,
) -> vec3<f32> {
    let count = (decal_slice >> 24u) & 0x7Fu;
    if (count == 0u) {
        return albedo_rgb;
    }
    let offset = decal_slice & 0x00FFFFFFu;
    let land_mask = clamp(biome_weight, 0.0, 1.0);
    let bed_mask = (1.0 - land_mask) * (1.0 - smoothstep(WATER_LEVEL - 0.008, WATER_LEVEL, world_y));
    var rgb = albedo_rgb;
    for (var i = 0u; i < count; i = i + 1u) {
        let d = decals[decal_indices[offset + i]];
        let is_seabed = d.opacity < 0.0;
        let mask = select(land_mask, bed_mask, is_seabed);
        if (mask <= 0.001) {
            continue;
        }
        let delta = world_xz - d.center_xz;
        let c = d.rot_sin_cos.y;
        let s = d.rot_sin_cos.x;
        let local = vec2<f32>(delta.x * c + delta.y * s, -delta.x * s + delta.y * c) * d.inv_half_extents;
        if (abs(local.x) <= 1.0 && abs(local.y) <= 1.0) {
            let uv = local * 0.5 + 0.5;
            let gx = vec2<f32>(ddx.x * c + ddx.y * s, -ddx.x * s + ddx.y * c) * (d.inv_half_extents * 0.5);
            let gy = vec2<f32>(ddy.x * c + ddy.y * s, -ddy.x * s + ddy.y * c) * (d.inv_half_extents * 0.5);
            let sample = textureSampleGrad(textures[d.tex_id], linear_sampler, uv, gx, gy);
            rgb = mix(rgb, sample.rgb, sample.a * abs(d.opacity) * mask);
        }
    }
    return rgb;
}

fn shade_subpixel(
    in: VertexOutput,
    uv: vec2<f32>,
    sun_dir_norm: vec3<f32>,
    cos_yaw: f32,
    sin_yaw: f32,
) -> vec4<f32> {
    // 1. Sample Albedo (BC7 sRGB -> hardware automatically decodes to linear RGB) & Biome Mask
    let raw_albedo = textureSample(textures[in.albedo_tex_id], linear_sampler, uv);
    let local_y = textureSampleLevel(textures[in.height_tex_id], linear_sampler, uv, 0.0).r * in.height_scale;
    let dx_view = in.rel_px.x / max(u.px_per_world, 1e-4);
    let dz_view = (in.rel_px.y + local_y * u.y_scale) / (max(u.px_per_world, 1e-4) * max(u.sin_pitch, 1e-4));
    let view_xz = in.world_base.xz + vec2<f32>(dx_view, dz_view);
    let world_xz = vec2<f32>(
        view_xz.x * u.view_sin_cos.y + view_xz.y * u.view_sin_cos.x,
        -view_xz.x * u.view_sin_cos.x + view_xz.y * u.view_sin_cos.y,
    );
    let ddx = dpdx(world_xz);
    let ddy = dpdy(world_xz);
    let biome_weight = textureSample(textures[in.biome_mask_tex_id], linear_sampler, uv).r;
    let world_y = in.world_base.y + local_y;
    var shaded_rgb = raw_albedo.rgb;
    // Feature sprites (trees, palms) keep their baked albedo; terrain biome/benthic/decal shading applies only to ground tiles.
    if ((in.decal_slice & 0x80000000u) == 0u) {
        shaded_rgb = apply_biome_shading(shaded_rgb, world_xz, biome_weight);
        shaded_rgb = apply_benthic_shading(shaded_rgb, world_xz, world_y, biome_weight);
        shaded_rgb = apply_ground_decals(shaded_rgb, world_xz, biome_weight, world_y, in.decal_slice, ddx, ddy);
    } else {
        shaded_rgb *= instance_tint(in.tint_origin);
    }
    let albedo = vec4<f32>(shaded_rgb, raw_albedo.a);
    if (u.lighting_mode == 0u) {
        return albedo;
    }

    // 2. Unpack BC7 View-Space Normal (X, Y, Z) with Toksvig length, and un-pitch into view-rotated world space
    let n_raw = textureSample(textures[in.normal_tex_id], linear_sampler, uv).rgb * 2.0 - 1.0;
    let n_len = clamp(length(n_raw), 0.0, 1.0);
    let v_n = n_raw / max(n_len, 1e-4);
    let world_normal = normalize(vec3<f32>(
        v_n.x,
        v_n.y * u.cos_pitch + v_n.z * u.sin_pitch,
        -v_n.y * u.sin_pitch + v_n.z * u.cos_pitch,
    ));

    // 3. Combine pre-baked per-yaw intra-tile shadow with offscreen inter-tile shadow buffer
    var cast_shadow = 0.0;
    if (u.lighting_mode >= 2u) {
        let intra_visibility = textureSample(textures[in.shadow_tex_id], linear_sampler, uv).r;
        let intra_shadow = 1.0 - intra_visibility;

        let biased_y = in.world_base.y + local_y + world_normal.y * 0.025;

        // Offset shadow lookup along sun ray by pixel height so tall walls self-receive shadows accurately
        let sun_horiz = u.sun_dir.xz / max(u.sun_dir.y, 0.15);
        let sample_world_xz = view_xz + world_normal.xz * 0.025 - sun_horiz * biased_y;
        let shadow_uv = sample_world_xz * u.world_to_shadow_uv.xy + u.world_to_shadow_uv.zw;
        let shadow_sample = textureSample(shadow_buffer, linear_sampler, shadow_uv).rg;
        let caster_top_y = shadow_sample.g * u.height_scale;
        let height_gate = smoothstep(biased_y - 0.01, biased_y + 0.05, caster_top_y);
        let inter_shadow = shadow_sample.r * height_gate;

        cast_shadow = max(intra_shadow, inter_shadow);
    }
    if (u.lighting_mode == 3u) {
        return vec4<f32>(vec3<f32>(1.0 - cast_shadow), albedo.a);
    }

    // 4. Hemisphere Ambient + Directional Sun Lighting (Toksvig normal-length attenuation)
    let n_dot_l = max(dot(world_normal, sun_dir_norm), 0.0) * n_len;
    let direct = u.sun_color * n_dot_l * (1.0 - cast_shadow);
    let ambient = mix(u.ground_ambient, u.sky_ambient, world_normal.y * 0.5 + 0.5) * u.ambient_strength;

    let lit_rgb = albedo.rgb * (direct + ambient);
    return vec4<f32>(lit_rgb, albedo.a);
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    let sun_dir_norm = normalize(u.sun_dir);
    let cos_yaw = cos(in.yaw_radians);
    let sin_yaw = sin(in.yaw_radians);

    let is_feature = (in.decal_slice & 0x80000000u) != 0u;
    var color = shade_subpixel(in, in.uv, sun_dir_norm, cos_yaw, sin_yaw);
    if (is_feature) {
        if (color.a < 0.125) {
            discard;
        }
    } else {
        if (color.a < 0.5) {
            discard;
        }
        color.a = 1.0;
    }

    let local_y = textureSampleLevel(textures[in.height_tex_id], linear_sampler, in.uv, 0.0).r * in.height_scale;
    var pixel_world_y = in.world_base.y + local_y;
    if (!is_feature && abs(in.world_base.y) < 0.001 && pixel_world_y < WATER_LEVEL) {
        let dx_view = in.rel_px.x / max(u.px_per_world, 1e-4);
        let dz_view = (in.rel_px.y + local_y * u.y_scale) / (max(u.px_per_world, 1e-4) * max(u.sin_pitch, 1e-4));
        let view_xz = in.world_base.xz + vec2<f32>(dx_view, dz_view);
        let world_xz = vec2<f32>(
            view_xz.x * u.view_sin_cos.y + view_xz.y * u.view_sin_cos.x,
            -view_xz.x * u.view_sin_cos.x + view_xz.y * u.view_sin_cos.y,
        );
        let biome_uv = clamp(world_xz * u.world_to_biome_uv.xy + u.world_to_biome_uv.zw, vec2<f32>(0.0), vec2<f32>(1.0));
        let shelf_t = textureSampleLevel(textures[u.biome_map_tex_id], linear_sampler, biome_uv, 0.0).g;
        let submerged_t = clamp((WATER_LEVEL - pixel_world_y) / (WATER_LEVEL - 0.027), 0.0, 1.0);
        pixel_world_y = pixel_world_y + mix(-0.65, 0.22, shelf_t) * SEABED_DEPTH_SCALE * submerged_t;
    }
    let depth = clamp(0.5 - pixel_world_y * 0.1, 0.0, 0.9999);

    var out: FragmentOutput;
    out.color = color;
    out.depth = depth;
    return out;
}
