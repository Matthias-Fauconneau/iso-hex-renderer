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
    _pad: f32,
    world_to_shadow_uv: vec4<f32>,
    sun_view: vec3<f32>,
    use_sdf_shadow: u32,
    sdf_rot_sin_cos: vec2<f32>,
    _pad2: vec2<f32>,
};

struct Mesh3dPush {
    node_model: mat4x4<f32>,
    base_color: vec4<f32>,
    alpha_cutoff: f32,
    is_masked: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Mesh3dUniforms;
@group(1) @binding(0) var shadow_map: texture_depth_2d;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;
@group(1) @binding(2) var sdf_shadow_buf: texture_2d<f32>;
@group(1) @binding(3) var sdf_shadow_sampler: sampler;
@group(2) @binding(0) var base_color_tex: texture_2d<f32>;
@group(2) @binding(1) var base_color_sampler: sampler;
@group(2) @binding(2) var<uniform> pc: Mesh3dPush;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) inst_world_pos: vec3<f32>,
    @location(5) inst_yaw_radians: f32,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) vertex_color: vec4<f32>,
    @location(3) shadow_clip: vec4<f32>,
    @location(4) world_pos: vec3<f32>,
};

fn rotate_y(v: vec3<f32>, cos_yaw: f32, sin_yaw: f32) -> vec3<f32> {
    return vec3<f32>(
        v.x * cos_yaw + v.z * sin_yaw,
        v.y,
        -v.x * sin_yaw + v.z * cos_yaw,
    );
}

fn compute_world(in: VertexInput) -> vec3<f32> {
    let local_p = (pc.node_model * vec4<f32>(in.position, 1.0)).xyz;
    let c = cos(in.inst_yaw_radians);
    let s = sin(in.inst_yaw_radians);
    return rotate_y(local_p, c, s) * u.glb_to_world + in.inst_world_pos;
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world_pos = compute_world(in);
    let local_n = (pc.node_model * vec4<f32>(in.normal, 0.0)).xyz;
    let c = cos(in.inst_yaw_radians);
    let s = sin(in.inst_yaw_radians);
    let world_n = normalize(rotate_y(local_n, c, s));

    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_normal = world_n;
    out.uv = in.uv;
    out.vertex_color = in.color;
    out.shadow_clip = u.shadow_view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    return out;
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
    return out;
}

@fragment
fn fs_shadow_depth(in: VertexOutput) {
    let tex = textureSample(base_color_tex, base_color_sampler, in.uv);
    let alpha = tex.a * pc.base_color.a * in.vertex_color.a;
    if (pc.is_masked != 0u && alpha < pc.alpha_cutoff) {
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

fn sample_sdf_shadow(world_pos: vec3<f32>) -> f32 {
    let wx0 = world_pos.x;
    let wz0 = -world_pos.z;
    let wx = wx0 * u.sdf_rot_sin_cos.y + wz0 * u.sdf_rot_sin_cos.x;
    let wz = -wx0 * u.sdf_rot_sin_cos.x + wz0 * u.sdf_rot_sin_cos.y;
    let sun_horiz = u.sun_view.xz / max(u.sun_view.y, 0.15);
    let sample_world_xz = vec2<f32>(wx, wz) + sun_horiz * world_pos.y;
    let shadow_uv = sample_world_xz * u.world_to_shadow_uv.xy + u.world_to_shadow_uv.zw;
    let shadow = textureSampleLevel(sdf_shadow_buf, sdf_shadow_sampler, shadow_uv, 0.0).r;
    return 1.0 - shadow;
}

@fragment
fn fs_main(in: VertexOutput, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let tex = textureSample(base_color_tex, base_color_sampler, in.uv);
    let albedo = tex * pc.base_color * in.vertex_color;
    if (pc.is_masked != 0u && albedo.a < pc.alpha_cutoff) {
        discard;
    }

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
    if (u.lighting_mode == 2u) {
        if (u.use_sdf_shadow != 0u) {
            visibility = sample_sdf_shadow(in.world_pos);
        } else {
            visibility = sample_shadow(in.shadow_clip, n_dot_l);
        }
    }

    let direct = u.sun_color * n_dot_l * visibility;
    let ambient = mix(u.ground_ambient, u.sky_ambient, n.y * 0.5 + 0.5) * u.ambient_strength;
    let lit_rgb = albedo.rgb * (direct + ambient);
    return vec4<f32>(lit_rgb, 1.0);
}
