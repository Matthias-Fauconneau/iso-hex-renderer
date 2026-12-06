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
    supersample: u32,              // 1 = 2x2 supersampling, 0 = single sample
    px_per_world: f32,
    sin_pitch: f32,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

@group(1) @binding(0) var textures: binding_array<texture_2d<f32>, 2048>;
@group(1) @binding(1) var linear_sampler: sampler;
@group(1) @binding(2) var shadow_buffer: texture_2d<f32>;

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
};

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    let sprite_world_px = in.screen_pos + in.corner * in.sprite_size;
    let pixel_pos = sprite_world_px - u.camera_offset;
    let ndc = vec2<f32>(pixel_pos.x * u.view_proj_scale.x, -pixel_pos.y * u.view_proj_scale.y);

    let tile_origin_px = vec2<f32>(
        u.px_per_world * in.world_pos.x,
        u.px_per_world * u.sin_pitch * in.world_pos.z + in.world_pos.y * u.y_scale,
    );

    // Depth sorted via isometric painter's order (or refined in fragment using height_tex)
    out.clip_pos = vec4<f32>(ndc, 0.5, 1.0);
    out.uv = in.corner + 0.5;
    out.world_base = in.world_pos;
    out.yaw_radians = in.yaw_radians;
    out.albedo_tex_id = in.albedo_tex_id;
    out.normal_tex_id = in.normal_tex_id;
    out.height_tex_id = in.height_tex_id;
    out.shadow_tex_id = in.shadow_tex_id;
    out.rel_px = sprite_world_px - tile_origin_px;

    return out;
}

fn shade_subpixel(
    in: VertexOutput,
    uv: vec2<f32>,
    sun_dir_norm: vec3<f32>,
    cos_yaw: f32,
    sin_yaw: f32,
) -> vec4<f32> {
    // 1. Sample Albedo (BC7 sRGB -> hardware automatically decodes to linear RGB)
    let albedo = textureSample(textures[in.albedo_tex_id], linear_sampler, uv);
    if (u.lighting_mode == 0u) {
        return albedo;
    }

    // 2. Unpack BC5 World Normal (X, Z) at nearest texel and reconstruct Y (Up)
    // Nearest lookup avoids bilinearly shrinking high-frequency foliage n_xz and inflating n_y.
    let n_dim = textureDimensions(textures[in.normal_tex_id]);
    let n_px = clamp(
        vec2<i32>(floor(uv * vec2<f32>(n_dim))),
        vec2<i32>(0),
        vec2<i32>(n_dim) - vec2<i32>(1),
    );
    let n_xz = textureLoad(textures[in.normal_tex_id], n_px, 0).rg * 2.0 - 1.0;
    let n_y = sqrt(max(0.0, 1.0 - dot(n_xz, n_xz)));

    // Rotate (n.x, n.z) by -tile_yaw around Y to match view-rotated world space
    let rot_nx = n_xz.x * cos_yaw - n_xz.y * sin_yaw;
    let rot_nz = n_xz.x * sin_yaw + n_xz.y * cos_yaw;
    let world_normal = normalize(vec3<f32>(rot_nx, n_y, rot_nz));

    // 3. Combine pre-baked per-yaw intra-tile shadow with offscreen inter-tile shadow buffer
    var cast_shadow = 0.0;
    if (u.lighting_mode >= 2u) {
        let intra_visibility = textureSample(textures[in.shadow_tex_id], linear_sampler, uv).r;
        let intra_shadow = 1.0 - intra_visibility;

        let local_y = textureSample(textures[in.height_tex_id], linear_sampler, uv).r;
        let biased_y = in.world_base.y + local_y * sqrt(3.0) + world_normal.y * 0.025;

        // Offset shadow lookup along sun ray by pixel height so tall walls self-receive shadows accurately
        let dx_view = in.rel_px.x / max(u.px_per_world, 1e-4);
        let dz_view = (in.rel_px.y + local_y * u.y_scale) / (max(u.px_per_world, 1e-4) * max(u.sin_pitch, 1e-4));
        let sun_horiz = u.sun_dir.xz / max(u.sun_dir.y, 0.15);
        let sample_world_xz = in.world_base.xz + vec2<f32>(dx_view, dz_view) + world_normal.xz * 0.025 - sun_horiz * biased_y;
        let shadow_uv = sample_world_xz * u.world_to_shadow_uv.xy + u.world_to_shadow_uv.zw;
        let shadow_sample = textureSample(shadow_buffer, linear_sampler, shadow_uv).rg;
        let caster_top_y = shadow_sample.g * 2.0;
        let height_gate = smoothstep(biased_y - 0.01, biased_y + 0.05, caster_top_y);
        let inter_shadow = shadow_sample.r * height_gate;

        cast_shadow = max(intra_shadow, inter_shadow);
    }
    if (u.lighting_mode == 3u) {
        return vec4<f32>(vec3<f32>(1.0 - cast_shadow), albedo.a);
    }

    // 4. Hemisphere Ambient + Directional Sun Lighting
    let n_dot_l = max(dot(world_normal, sun_dir_norm), 0.0);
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
    let du = dpdx(in.uv) * 0.25;
    let dv = dpdy(in.uv) * 0.25;

    let sun_dir_norm = normalize(u.sun_dir);
    let cos_yaw = cos(in.yaw_radians);
    let sin_yaw = sin(in.yaw_radians);

    var color: vec4<f32>;
    if (u.supersample == 0u) {
        let s = shade_subpixel(in, in.uv, sun_dir_norm, cos_yaw, sin_yaw);
        if (s.a < 0.125) {
            discard;
        }
        color = s;
    } else {
        let offsets = array<vec2<f32>, 4>(
            -du - dv,
             du - dv,
            -du + dv,
             du + dv,
        );

        var sum_rgb = vec3<f32>(0.0);
        var sum_a = 0.0;
        for (var i = 0u; i < 4u; i = i + 1u) {
            let s = shade_subpixel(in, in.uv + offsets[i], sun_dir_norm, cos_yaw, sin_yaw);
            if (s.a >= 0.05) {
                sum_rgb += s.rgb * s.a;
                sum_a += s.a;
            }
        }

        if (sum_a < 0.5) {
            discard;
        }
        color = vec4<f32>(sum_rgb / sum_a, sum_a * 0.25);
    }

    let local_y = textureSample(textures[in.height_tex_id], linear_sampler, in.uv).r;
    let pixel_world_y = in.world_base.y + local_y;
    let depth = clamp(0.5 - pixel_world_y * 0.1, 0.0, 0.9999);

    var out: FragmentOutput;
    out.color = color;
    out.depth = depth;
    return out;
}
