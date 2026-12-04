enable wgpu_binding_array;

struct Uniforms {
    view_proj_scale: vec2<f32>,    // Screen scale (2.0 / viewport_size)
    camera_offset: vec2<f32>,      // Camera pan in screen pixels
    world_to_shadow_uv: vec4<f32>, // Must match shadow_pass Uniforms
    sun_dir: vec3<f32>,            // Normalized direction TOWARD the sun
    ambient_strength: f32,
    sun_color: vec3<f32>,
    y_scale: f32,                  // Vertical screen pixels per 1.0 unit of World Y
    sky_ambient: vec3<f32>,
    lighting_mode: u32,            // 0 = albedo, 1 = diffuse-only, 2 = shadowed
    ground_ambient: vec3<f32>,
    sin_pitch: f32,                // sin(camera_pitch) for isometric sprite rotation
    rot_a_sin_cos: vec2<f32>,      // (sin(delta_a), cos(delta_a))
    rot_b_sin_cos: vec2<f32>,      // (sin(delta_b), cos(delta_b))
    transition_blend: f32,         // 0.0 = steady state (tex A only), (0..1) = cross-fade A -> B
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

@group(1) @binding(0) var textures: binding_array<texture_2d<f32>, 1024>;
@group(1) @binding(1) var linear_sampler: sampler;
@group(1) @binding(2) var shadow_buffer: texture_2d<f32>;

struct VertexInput {
    @location(0) corner: vec2<f32>,         // Sprite quad corner [-0.5 .. 0.5]
    @location(1) screen_pos: vec2<f32>,     // Pre-projected isometric tile center
    @location(2) world_pos: vec3<f32>,      // World base (x, y_floor, z) for shadow lookup & depth
    @location(3) yaw_radians: f32,          // Effective view-space tile rotation
    @location(4) sprite_sizes: vec4<f32>,   // xy = size_a, zw = size_b in screen pixels
    @location(5) center_offsets: vec4<f32>, // xy = offset_a, zw = offset_b in screen pixels
    @location(6) tex_ids_a: vec4<u32>,      // (albedo, normal, height, shadow) for A
    @location(7) tex_ids_b: vec4<u32>,      // (albedo, normal, height, shadow) for B
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv_a: vec2<f32>,
    @location(1) uv_b: vec2<f32>,
    @location(2) world_base: vec3<f32>,
    @location(3) yaw_radians: f32,
    @location(4) @interpolate(flat) tex_ids_a: vec4<u32>,
    @location(5) @interpolate(flat) tex_ids_b: vec4<u32>,
    @location(6) @interpolate(flat) sprite_sizes: vec4<f32>,
};

fn inv_iso_rotate(rel_px: vec2<f32>, sin_cos: vec2<f32>, sin_pitch: f32) -> vec2<f32> {
    let uy = rel_px.y / sin_pitch;
    let lx = rel_px.x * sin_cos.y + uy * sin_cos.x;
    let ly = (-rel_px.x * sin_cos.x + uy * sin_cos.y) * sin_pitch;
    return vec2<f32>(lx, ly);
}

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    var pixel_pos: vec2<f32>;
    if (u.transition_blend <= 0.0001) {
        pixel_pos = in.screen_pos + in.center_offsets.xy + in.corner * in.sprite_sizes.xy - u.camera_offset;
        out.uv_a = in.corner + 0.5;
        out.uv_b = out.uv_a;
    } else {
        let extent_a = in.sprite_sizes.xy + abs(in.center_offsets.xy) * 2.0;
        let extent_b = in.sprite_sizes.zw + abs(in.center_offsets.zw) * 2.0;
        let max_size = max(extent_a, extent_b) * 1.45;
        let rel_px = in.corner * max_size;
        pixel_pos = in.screen_pos + rel_px - u.camera_offset;

        let local_a = inv_iso_rotate(rel_px, u.rot_a_sin_cos, u.sin_pitch);
        let local_b = inv_iso_rotate(rel_px, u.rot_b_sin_cos, u.sin_pitch);
        out.uv_a = (local_a - in.center_offsets.xy) / in.sprite_sizes.xy + 0.5;
        out.uv_b = (local_b - in.center_offsets.zw) / in.sprite_sizes.zw + 0.5;
    }

    let ndc = vec2<f32>(pixel_pos.x * u.view_proj_scale.x, -pixel_pos.y * u.view_proj_scale.y);

    // Depth sorted via isometric painter's order (or refined in fragment using height_tex)
    out.clip_pos = vec4<f32>(ndc, 0.5, 1.0);
    out.world_base = in.world_pos;
    out.yaw_radians = in.yaw_radians;
    out.tex_ids_a = in.tex_ids_a;
    out.tex_ids_b = in.tex_ids_b;
    out.sprite_sizes = in.sprite_sizes;

    return out;
}

fn reproject_uv(
    uv_0: vec2<f32>,
    height_tex_id: u32,
    sin_cos: vec2<f32>,
    sprite_size: vec2<f32>,
) -> vec2<f32> {
    let h_dir = (u.y_scale / sprite_size) * vec2<f32>(sin_cos.x / u.sin_pitch, sin_cos.y - 1.0);
    var uv = uv_0;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let h_raw = textureSampleLevel(
            textures[height_tex_id],
            linear_sampler,
            clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)),
            0.0,
        ).r;
        let h = max(pow(h_raw, 2.2) - 0.025, 0.0);
        let next_uv = uv_0 + h * h_dir;
        uv = mix(uv, next_uv, 0.75);
    }
    return uv;
}

fn shade_subpixel(
    world_base: vec3<f32>,
    tex_ids: vec4<u32>,
    uv: vec2<f32>,
    sun_dir_norm: vec3<f32>,
    cos_yaw: f32,
    sin_yaw: f32,
) -> vec4<f32> {
    let in_bounds = all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
    let safe_uv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));

    // 1. Sample Albedo (BC7 sRGB -> hardware automatically decodes to linear RGB)
    let albedo = textureSample(textures[tex_ids.x], linear_sampler, safe_uv);
    if (u.lighting_mode == 0u) {
        return select(vec4<f32>(0.0), albedo, in_bounds);
    }

    // 2. Unpack BC5 World Normal (X, Z) and reconstruct Y (Up)
    let n_xz = textureSample(textures[tex_ids.y], linear_sampler, safe_uv).rg * 2.0 - 1.0;
    let n_y = sqrt(max(0.0, 1.0 - dot(n_xz, n_xz)));

    // Rotate (n.x, n.z) clockwise by tile yaw around the Y-axis so rotated hexes face the fixed sun
    let rot_nx = n_xz.x * cos_yaw + n_xz.y * sin_yaw;
    let rot_nz = -n_xz.x * sin_yaw + n_xz.y * cos_yaw;
    let world_normal = normalize(vec3<f32>(rot_nx, n_y, rot_nz));

    // 3. Combine pre-baked per-yaw intra-tile shadow with offscreen inter-tile shadow buffer
    var cast_shadow = 0.0;
    if (u.lighting_mode == 2u) {
        let intra_visibility = textureSample(textures[tex_ids.w], linear_sampler, safe_uv).r;
        let intra_shadow = 1.0 - intra_visibility;

        let local_y = textureSample(textures[tex_ids.z], linear_sampler, safe_uv).r;
        let pixel_world_y = world_base.y + local_y;

        // Offset shadow lookup along sun ray by pixel height so tall walls self-receive shadows accurately
        let sun_horiz = u.sun_dir.xz / max(u.sun_dir.y, 0.15);
        let sample_world_xz = world_base.xz + sun_horiz * pixel_world_y;
        let shadow_uv = sample_world_xz * u.world_to_shadow_uv.xy + u.world_to_shadow_uv.zw;
        let inter_shadow = textureSample(shadow_buffer, linear_sampler, shadow_uv).r;

        cast_shadow = max(intra_shadow, inter_shadow);
    }

    // 4. Hemisphere Ambient + Directional Sun Lighting
    let n_dot_l = max(dot(world_normal, sun_dir_norm), 0.0);
    let direct = u.sun_color * n_dot_l * (1.0 - cast_shadow);
    let ambient = mix(u.ground_ambient, u.sky_ambient, world_normal.y * 0.5 + 0.5) * u.ambient_strength;

    let lit_rgb = albedo.rgb * (direct + ambient);
    return select(vec4<f32>(0.0), vec4<f32>(lit_rgb, albedo.a), in_bounds);
}

fn shade_tile_tex(
    world_base: vec3<f32>,
    tex_ids: vec4<u32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
    sun_dir_norm: vec3<f32>,
    cos_yaw: f32,
    sin_yaw: f32,
) -> vec4<f32> {
    let offsets = array<vec2<f32>, 4>(
        -du - dv,
         du - dv,
        -du + dv,
         du + dv,
    );

    var sum_rgb = vec3<f32>(0.0);
    var sum_a = 0.0;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let s = shade_subpixel(world_base, tex_ids, uv + offsets[i], sun_dir_norm, cos_yaw, sin_yaw);
        if (s.a >= 0.05) {
            sum_rgb += s.rgb * s.a;
            sum_a += s.a;
        }
    }
    return vec4<f32>(sum_rgb * 0.25, sum_a * 0.25);
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    let du_a = dpdx(in.uv_a) * 0.25;
    let dv_a = dpdy(in.uv_a) * 0.25;
    let du_b = dpdx(in.uv_b) * 0.25;
    let dv_b = dpdy(in.uv_b) * 0.25;

    let sun_dir_norm = normalize(u.sun_dir);
    let cos_yaw = cos(in.yaw_radians);
    let sin_yaw = sin(in.yaw_radians);

    var uv_a = in.uv_a;
    var uv_b = in.uv_b;
    if (u.transition_blend > 0.0001) {
        uv_a = reproject_uv(in.uv_a, in.tex_ids_a.z, u.rot_a_sin_cos, in.sprite_sizes.xy);
        uv_b = reproject_uv(in.uv_b, in.tex_ids_b.z, u.rot_b_sin_cos, in.sprite_sizes.zw);
    }

    let premul_a = shade_tile_tex(in.world_base, in.tex_ids_a, uv_a, du_a, dv_a, sun_dir_norm, cos_yaw, sin_yaw);
    let local_y_a = textureSample(textures[in.tex_ids_a.z], linear_sampler, clamp(uv_a, vec2<f32>(0.0), vec2<f32>(1.0))).r;

    var premul = premul_a;
    var local_y = local_y_a;
    if (u.transition_blend > 0.0001) {
        let premul_b = shade_tile_tex(in.world_base, in.tex_ids_b, uv_b, du_b, dv_b, sun_dir_norm, cos_yaw, sin_yaw);
        let local_y_b = textureSample(textures[in.tex_ids_b.z], linear_sampler, clamp(uv_b, vec2<f32>(0.0), vec2<f32>(1.0))).r;
        premul = mix(premul_a, premul_b, u.transition_blend);
        local_y = mix(local_y_a, local_y_b, u.transition_blend);
    }

    if (premul.a < 0.125) {
        discard;
    }

    let pixel_world_y = in.world_base.y + local_y;
    let depth = clamp(0.5 - pixel_world_y * 0.1, 0.0, 0.9999);

    var out: FragmentOutput;
    out.color = vec4<f32>(premul.rgb / premul.a, premul.a);
    out.depth = depth;
    return out;
}
