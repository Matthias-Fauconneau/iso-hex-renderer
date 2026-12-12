enable wgpu_binding_array;

struct Mesh3dUniforms {
    view_proj: mat4x4<f32>,
    shadow_view_proj: mat4x4<f32>,
    sun_dir: vec3<f32>,
    ambient_strength: f32,
    sun_color: vec3<f32>,
    lighting_mode: u32,
    sky_ambient: vec3<f32>,
    glb_to_world: f32,
    ground_ambient: vec3<f32>,
    height_scale: f32,             // Global normalization for the shadow buffer's encoded caster height
    world_to_shadow_uv: vec4<f32>,
    sun_view: vec3<f32>,
    use_caster_shadow: u32,
    caster_rot_sin_cos: vec2<f32>,
    _pad2: vec2<f32>,
    proj_sin_cos_a: vec2<f32>,
    proj_sin_cos_b: vec2<f32>,
    proj_pitch_sc: vec2<f32>,
    proj_blend: f32,
    use_proj_sprites: u32,
    world_to_biome_uv: vec4<f32>,
};

struct Mesh3dMaterial {
    base_color: vec4<f32>,
    alpha_cutoff: f32,
    is_masked: u32,
    tex_id: u32,
    biome_mask_tex_id: u32,
};

@group(0) @binding(0) var<uniform> u: Mesh3dUniforms;
@group(1) @binding(0) var shadow_map: texture_depth_2d;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;
@group(1) @binding(2) var caster_shadow_buf: texture_2d<f32>;
@group(1) @binding(3) var caster_shadow_sampler: sampler;
@group(1) @binding(4) var proj_textures: binding_array<texture_2d<f32>, BINDLESS_TEXTURES>;
@group(1) @binding(5) var proj_sampler: sampler;
@group(1) @binding(6) var proj_linear_sampler: sampler;
@group(1) @binding(7) var biome_map_tex: texture_2d<f32>;

struct GroundDecal {
    center_xz: vec2<f32>,
    inv_half_extents: vec2<f32>,
    rot_sin_cos: vec2<f32>,
    tex_id: u32,
    opacity: f32,
};

@group(1) @binding(8) var<storage, read> decals: array<GroundDecal>;
@group(1) @binding(9) var<storage, read> decal_indices: array<u32>;
@group(2) @binding(0) var base_color_textures: binding_array<texture_2d<f32>, 256>;
@group(2) @binding(1) var base_color_sampler: sampler;
@group(2) @binding(2) var<storage, read> materials: array<Mesh3dMaterial>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) inst_world_pos: vec3<f32>,
    @location(5) inst_yaw_radians: f32,
    @location(6) proj_tex_ids: vec2<u32>,
    @location(7) proj_rect_a: vec4<f32>,
    @location(8) proj_rect_b: vec4<f32>,
    @location(9) proj_height_ids: vec2<u32>,
    @location(10) proj_shadow_ids: vec2<u32>,
    @location(11) mat_id: u32,
    @location(12) biome_weight: f32,
    @location(13) decal_slice: u32,
    @location(14) inst_height_scale: f32,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) vertex_color: vec4<f32>,
    @location(3) shadow_clip: vec4<f32>,
    @location(4) world_pos: vec3<f32>,
    @location(5) local_world_pos: vec3<f32>,
    @location(6) @interpolate(flat) proj_tex_ids: vec2<u32>,
    @location(7) @interpolate(flat) proj_rect_a: vec4<f32>,
    @location(8) @interpolate(flat) proj_rect_b: vec4<f32>,
    @location(9) @interpolate(flat) proj_height_ids: vec2<u32>,
    @location(10) @interpolate(flat) proj_shadow_ids: vec2<u32>,
    @location(11) @interpolate(flat) mat_id: u32,
    @location(12) biome_weight: f32,
    @location(13) @interpolate(flat) decal_slice: u32,
    @location(14) @interpolate(flat) inst_height_scale: f32,
};

fn rotate_y(v: vec3<f32>, cos_yaw: f32, sin_yaw: f32) -> vec3<f32> {
    return vec3<f32>(
        v.x * cos_yaw + v.z * sin_yaw,
        v.y,
        -v.x * sin_yaw + v.z * cos_yaw,
    );
}

// Mirrors GLB_TO_WORLD_SCALE; sea surface = (WATER_Y -0.03 + ALIGN_Y_OFFSET 0.52) GLB units.
const GLB_TO_WORLD: f32 = sqrt(3.0) / 12.0;
const WATER_LEVEL: f32 = 0.49 * GLB_TO_WORLD;
// Per-pixel seabed depth shift (shelf factor) in world Y; must match hex_tile.wgsl.
const SEABED_DEPTH_SCALE: f32 = 1.0 / 6.0;

fn compute_world(in: VertexInput) -> vec3<f32> {
    let c = cos(in.inst_yaw_radians);
    let s = sin(in.inst_yaw_radians);
    return rotate_y(in.position, c, s) * u.glb_to_world + in.inst_world_pos;
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    var world_pos = compute_world(in);
    let c = cos(in.inst_yaw_radians);
    let s = sin(in.inst_yaw_radians);
    let world_n = normalize(rotate_y(in.normal, c, s));

    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_normal = world_n;
    out.uv = in.uv;
    out.vertex_color = in.color;
    out.shadow_clip = u.shadow_view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.local_world_pos = world_pos - in.inst_world_pos;
    out.proj_tex_ids = in.proj_tex_ids;
    out.proj_rect_a = in.proj_rect_a;
    out.proj_rect_b = in.proj_rect_b;
    out.proj_height_ids = in.proj_height_ids;
    out.proj_shadow_ids = in.proj_shadow_ids;
    out.mat_id = in.mat_id;
    out.biome_weight = in.biome_weight;
    out.decal_slice = in.decal_slice;
    out.inst_height_scale = in.inst_height_scale;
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

fn apply_benthic_shading(albedo_rgb: vec3<f32>, world_xz: vec2<f32>, world_y: f32, biome_weight: f32) -> vec3<f32> {
    let biome_uv = clamp(world_xz * u.world_to_biome_uv.xy + u.world_to_biome_uv.zw, vec2<f32>(0.0), vec2<f32>(1.0));
    let shelf_t = textureSampleLevel(biome_map_tex, proj_linear_sampler, biome_uv, 0.0).g;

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
    let mud_t = textureSampleLevel(biome_map_tex, proj_linear_sampler, biome_uv, 0.0).b;
    if (biome_weight <= 0.001 && mud_t <= 0.001) {
        return albedo_rgb;
    }
    let savanna_t = textureSampleLevel(biome_map_tex, proj_linear_sampler, biome_uv, 0.0).r;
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
    let sand_t = textureSampleLevel(biome_map_tex, proj_linear_sampler, biome_uv, 0.0).a;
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
            let sample = textureSampleGrad(proj_textures[d.tex_id], proj_linear_sampler, uv, gx, gy);
            rgb = mix(rgb, sample.rgb, sample.a * abs(d.opacity) * mask);
        }
    }
    return rgb;
}

@vertex
fn vs_shadow(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world_pos = compute_world(in);
    out.clip_pos = u.shadow_view_proj * vec4<f32>(world_pos, 1.0);
    out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
    out.uv = in.uv;
    out.vertex_color = in.color;
    out.shadow_clip = out.clip_pos;
    out.world_pos = world_pos;
    out.local_world_pos = world_pos - in.inst_world_pos;
    out.proj_tex_ids = in.proj_tex_ids;
    out.proj_rect_a = in.proj_rect_a;
    out.proj_rect_b = in.proj_rect_b;
    out.proj_height_ids = in.proj_height_ids;
    out.proj_shadow_ids = in.proj_shadow_ids;
    out.mat_id = in.mat_id;
    out.biome_weight = in.biome_weight;
    out.decal_slice = in.decal_slice;
    out.inst_height_scale = in.inst_height_scale;
    return out;
}

@fragment
fn fs_shadow_depth(in: VertexOutput) {
    let mat = materials[in.mat_id];
    let tex = textureSample(base_color_textures[mat.tex_id], base_color_sampler, in.uv);
    let alpha = tex.a * mat.base_color.a * in.vertex_color.a;
    if (mat.is_masked != 0u && alpha < mat.alpha_cutoff) {
        discard;
    }
}

fn sample_shadow(shadow_clip: vec4<f32>, ndotl: f32) -> f32 {
    let ndc = shadow_clip.xyz / shadow_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let bias = 0.0005 + 0.0015 * (1.0 - ndotl);
    let cmp_depth = ndc.z - bias;
    let texel = 1.0 / vec2<f32>(textureDimensions(shadow_map));

    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let sample_uv = uv + vec2<f32>(f32(dx), f32(dy)) * texel;
            sum = sum + textureSampleCompareLevel(shadow_map, shadow_sampler, sample_uv, cmp_depth);
        }
    }
    return sum / 9.0;
}

fn sample_caster_shadow(world_pos: vec3<f32>, world_normal: vec3<f32>) -> f32 {
    let biased_pos = world_pos + world_normal * 0.025;
    let wx = biased_pos.x * u.caster_rot_sin_cos.y - biased_pos.z * u.caster_rot_sin_cos.x;
    let wz = biased_pos.x * u.caster_rot_sin_cos.x + biased_pos.z * u.caster_rot_sin_cos.y;
    let sun_horiz = u.sun_view.xz / max(u.sun_view.y, 0.15);
    let sample_world_xz = vec2<f32>(wx, wz) - sun_horiz * biased_pos.y;
    let shadow_uv = sample_world_xz * u.world_to_shadow_uv.xy + u.world_to_shadow_uv.zw;
    let s = textureSampleLevel(caster_shadow_buf, caster_shadow_sampler, shadow_uv, 0.0).rg;
    let caster_top_y = s.g * u.height_scale;
    let height_gate = smoothstep(biased_pos.y - 0.01, biased_pos.y + 0.05, caster_top_y);
    return 1.0 - s.r * height_gate;
}

fn project_sprite_uv(local_p: vec3<f32>, rot_sc: vec2<f32>, rect: vec4<f32>) -> vec2<f32> {
    let rx = local_p.x * rot_sc.y + local_p.z * rot_sc.x;
    let rz = -local_p.x * rot_sc.x + local_p.z * rot_sc.y;
    let vy = local_p.y * u.proj_pitch_sc.y - rz * u.proj_pitch_sc.x;
    let screen_xy = vec2<f32>(rx, -vy);
    return (screen_xy - rect.zw) / max(rect.xy, vec2<f32>(1e-4)) + 0.5;
}

fn shade_main(in: VertexOutput, is_front: bool) -> vec4<f32> {
    let mat = materials[in.mat_id];
    let tex = textureSample(base_color_textures[mat.tex_id], base_color_sampler, in.uv);
    var albedo = tex * mat.base_color * in.vertex_color;
    if (mat.is_masked != 0u && albedo.a < mat.alpha_cutoff) {
        discard;
    }
    let ddx_w = dpdx(in.world_pos.xz);
    let ddy_w = dpdy(in.world_pos.xz);

    var proj_intra_vis = 1.0;
    var proj_shadow_w = 0.0;
    if (u.use_proj_sprites != 0u) {
        let uv_a = project_sprite_uv(in.local_world_pos, u.proj_sin_cos_a, in.proj_rect_a);
        let uv_b = project_sprite_uv(in.local_world_pos, u.proj_sin_cos_b, in.proj_rect_b);
        let ddx_a = dpdx(uv_a);
        let ddy_a = dpdy(uv_a);
        let ddx_b = dpdx(uv_b);
        let ddy_b = dpdy(uv_b);
        let in_a = uv_a.x >= 0.0 && uv_a.x <= 1.0 && uv_a.y >= 0.0 && uv_a.y <= 1.0;
        let in_b = uv_b.x >= 0.0 && uv_b.x <= 1.0 && uv_b.y >= 0.0 && uv_b.y <= 1.0;
        if (u.use_proj_sprites >= 2u) {
            let match_a = 1.0 - u.proj_blend;
            let match_b = u.proj_blend;
            var t_a = match_a;
            var t_b = match_b;
            var w_a = match_a;
            var w_b = match_b;
            if (u.use_caster_shadow != 2u) {
                t_a = clamp((match_a - 0.5) * 2.0, 0.0, 1.0);
                t_b = clamp((match_b - 0.5) * 2.0, 0.0, 1.0);
                w_a = t_a * t_a;
                w_b = t_b * t_b;
            }
            var proj_sum = vec3<f32>(0.0);
            var proj_vis_sum = 0.0;
            var proj_w = 0.0;
            if (in_a && t_a > 0.0) {
                let samp_a = textureSampleLevel(proj_textures[in.proj_tex_ids.x], proj_sampler, uv_a, 0.0);
                if (samp_a.a >= 0.5) {
                    let h_a = textureSampleLevel(proj_textures[in.proj_height_ids.x], proj_sampler, uv_a, 0.0).r * in.inst_height_scale;
                    if (abs(h_a - in.local_world_pos.y) <= 0.06) {
                        proj_sum = proj_sum + samp_a.rgb * w_a;
                        if (u.lighting_mode >= 2u) {
                            proj_vis_sum = proj_vis_sum + textureSampleGrad(proj_textures[in.proj_shadow_ids.x], proj_linear_sampler, uv_a, ddx_a, ddy_a).r * w_a;
                        }
                        proj_w = proj_w + w_a;
                    }
                }
            }
            if (in_b && t_b > 0.0) {
                let samp_b = textureSampleLevel(proj_textures[in.proj_tex_ids.y], proj_sampler, uv_b, 0.0);
                if (samp_b.a >= 0.5) {
                    let h_b = textureSampleLevel(proj_textures[in.proj_height_ids.y], proj_sampler, uv_b, 0.0).r * in.inst_height_scale;
                    if (abs(h_b - in.local_world_pos.y) <= 0.06) {
                        proj_sum = proj_sum + samp_b.rgb * w_b;
                        if (u.lighting_mode >= 2u) {
                            proj_vis_sum = proj_vis_sum + textureSampleGrad(proj_textures[in.proj_shadow_ids.y], proj_linear_sampler, uv_b, ddx_b, ddy_b).r * w_b;
                        }
                        proj_w = proj_w + w_b;
                    }
                }
            }
            if (u.use_proj_sprites == 4u) {
                if (proj_w > 0.0) {
                    return vec4<f32>(0.1, 0.9, 0.2, 1.0);
                }
                var had_opaque = false;
                if (in_a && t_a > 0.0) {
                    let s_a = textureSampleLevel(proj_textures[in.proj_tex_ids.x], proj_sampler, uv_a, 0.0);
                    had_opaque = had_opaque || (s_a.a >= 0.9);
                }
                if (in_b && t_b > 0.0) {
                    let s_b = textureSampleLevel(proj_textures[in.proj_tex_ids.y], proj_sampler, uv_b, 0.0);
                    had_opaque = had_opaque || (s_b.a >= 0.9);
                }
                if (had_opaque) {
                    return vec4<f32>(0.95, 0.15, 0.1, 1.0);
                }
                return vec4<f32>(0.15, 0.2, 0.3, 1.0);
            }
            if (proj_w > 0.0) {
                if (u.use_proj_sprites == 2u) {
                    let proj_rgb = proj_sum / proj_w;
                    albedo = vec4<f32>(mix(albedo.rgb, proj_rgb, clamp(proj_w, 0.0, 1.0)), 1.0);
                }
                if (u.lighting_mode >= 2u) {
                    proj_intra_vis = proj_vis_sum / proj_w;
                    proj_shadow_w = clamp(proj_w, 0.0, 1.0);
                }
            }
        } else {
            let samp_a = textureSampleLevel(proj_textures[in.proj_tex_ids.x], proj_sampler, uv_a, 0.0);
            let samp_b = textureSampleLevel(proj_textures[in.proj_tex_ids.y], proj_sampler, uv_b, 0.0);
            let valid_a = in_a && samp_a.a >= 0.5;
            let valid_b = in_b && samp_b.a >= 0.5;
            if (valid_a && valid_b) {
                albedo = vec4<f32>(mix(samp_a.rgb, samp_b.rgb, u.proj_blend), 1.0);
                if (u.lighting_mode >= 2u) {
                    let vis_a = textureSampleGrad(proj_textures[in.proj_shadow_ids.x], proj_linear_sampler, uv_a, ddx_a, ddy_a).r;
                    let vis_b = textureSampleGrad(proj_textures[in.proj_shadow_ids.y], proj_linear_sampler, uv_b, ddx_b, ddy_b).r;
                    proj_intra_vis = mix(vis_a, vis_b, u.proj_blend);
                    proj_shadow_w = 1.0;
                }
            } else if (valid_a) {
                albedo = vec4<f32>(samp_a.rgb, 1.0);
                if (u.lighting_mode >= 2u) {
                    proj_intra_vis = textureSampleGrad(proj_textures[in.proj_shadow_ids.x], proj_linear_sampler, uv_a, ddx_a, ddy_a).r;
                    proj_shadow_w = 1.0;
                }
            } else if (valid_b) {
                albedo = vec4<f32>(samp_b.rgb, 1.0);
                if (u.lighting_mode >= 2u) {
                    proj_intra_vis = textureSampleGrad(proj_textures[in.proj_shadow_ids.y], proj_linear_sampler, uv_b, ddx_b, ddy_b).r;
                    proj_shadow_w = 1.0;
                }
            }
        }
    }

    var bw = in.biome_weight;
    if (mat.biome_mask_tex_id != 0xFFFFFFFFu) {
        bw = textureSample(base_color_textures[mat.biome_mask_tex_id], base_color_sampler, in.uv).r;
    }
    var shaded_rgb = albedo.rgb;
    // Feature instances (index >= FEATURE_VARIANT_START) keep their baked albedo.
    if ((in.decal_slice & 0x80000000u) == 0u) {
        shaded_rgb = apply_biome_shading(shaded_rgb, in.world_pos.xz, bw);
        shaded_rgb = apply_benthic_shading(shaded_rgb, in.world_pos.xz, in.world_pos.y, bw);
        shaded_rgb = apply_ground_decals(shaded_rgb, in.world_pos.xz, bw, in.world_pos.y, in.decal_slice, ddx_w, ddy_w);
    } else {
        shaded_rgb *= instance_tint(in.world_pos.xz - in.local_world_pos.xz);
    }
    albedo = vec4<f32>(shaded_rgb, albedo.a);

    if (u.lighting_mode == 0u) {
        return vec4<f32>(albedo.rgb, 1.0);
    }

    var n = normalize(in.world_normal);
    if (!is_front) {
        n = -n;
    }

    let sun_dir_norm = normalize(u.sun_dir);
    let n_dot_l = max(dot(n, sun_dir_norm), 0.0);

    var visibility = 1.0;
    if (u.lighting_mode >= 2u) {
        if (u.use_caster_shadow == 1u) {
            visibility = sample_caster_shadow(in.world_pos, n);
        } else if (u.use_caster_shadow == 0u) {
            visibility = sample_shadow(in.shadow_clip, n_dot_l);
        }
        if (proj_shadow_w > 0.0) {
            visibility = mix(visibility, min(visibility, proj_intra_vis), proj_shadow_w);
        }
    }
    if (u.lighting_mode == 3u) {
        return vec4<f32>(vec3<f32>(visibility), 1.0);
    }

    let direct = u.sun_color * n_dot_l * visibility;
    let ambient = mix(u.ground_ambient, u.sky_ambient, n.y * 0.5 + 0.5) * u.ambient_strength;
    let lit_rgb = albedo.rgb * (direct + ambient);
    return vec4<f32>(lit_rgb, 1.0);
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var out: FragmentOutput;
    out.color = shade_main(in, is_front);
    // Offshore seabed drops deeper than the coastal shelf: shift depth per pixel (same as hex_tile.wgsl)
    // so the water pass sees smooth shelf-driven depth instead of coarse per-vertex interpolation.
    var dy = 0.0;
    let inst_y = in.world_pos.y - in.local_world_pos.y;
    if (abs(inst_y) < 0.001 && in.world_pos.y < WATER_LEVEL) {
        let submerged_t = clamp((WATER_LEVEL - in.world_pos.y) / (WATER_LEVEL - 0.027), 0.0, 1.0);
        let biome_uv = clamp(in.world_pos.xz * u.world_to_biome_uv.xy + u.world_to_biome_uv.zw, vec2<f32>(0.0), vec2<f32>(1.0));
        let shelf_t = textureSampleLevel(biome_map_tex, proj_linear_sampler, biome_uv, 0.0).g;
        dy = mix(-0.65, 0.22, shelf_t) * SEABED_DEPTH_SCALE * submerged_t;
    }
    // The water pass measures ray length along the view direction; a vertical offset dy corresponds to
    // dy / sin_pitch of ray length (same convention as hex_tile.wgsl), i.e. dy / sin_pitch * |dz_clip/dray|.
    let dz_per_ray = length(vec3<f32>(u.view_proj[0][2], u.view_proj[1][2], u.view_proj[2][2]));
    out.depth = clamp(in.clip_pos.z + sign(u.view_proj[1][2]) * dz_per_ray * dy / max(u.proj_pitch_sc.x, 1e-4), 0.0, 1.0);
    return out;
}
