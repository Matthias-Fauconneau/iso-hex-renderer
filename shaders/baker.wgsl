struct PassUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    light_dir: vec4<f32>,
    view_right: vec4<f32>,
    view_up: vec4<f32>,
    view_fwd: vec4<f32>,
    world_y_scale: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

struct DrawPush {
    model: mat4x4<f32>,
    normal_mat_0: vec4<f32>,
    normal_mat_1: vec4<f32>,
    normal_mat_2: vec4<f32>,
    base_color: vec4<f32>,
    alpha_cutoff: f32,
    is_masked: u32,
    is_receiver: u32,
    has_biome_mask_tex: u32,
};

@group(0) @binding(0) var<uniform> u: PassUniforms;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var base_color_tex: texture_2d<f32>;
@group(1) @binding(1) var base_color_sampler: sampler;
@group(1) @binding(2) var<uniform> pc: DrawPush;
@group(1) @binding(3) var biome_mask_tex: texture_2d<f32>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) biome_weight: f32,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) shadow_clip: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(5) biome_weight: f32,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world_pos = pc.model * vec4<f32>(in.position, 1.0);
    let n = vec3<f32>(
        dot(pc.normal_mat_0.xyz, in.normal),
        dot(pc.normal_mat_1.xyz, in.normal),
        dot(pc.normal_mat_2.xyz, in.normal),
    );
    out.clip_pos = u.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = n;
    out.uv = in.uv;
    out.shadow_clip = u.light_view_proj * world_pos;
    out.color = in.color;
    out.biome_weight = in.biome_weight;
    return out;
}

@vertex
fn vs_shadow(in: VertexInput) -> @builtin(position) vec4<f32> {
    let world_pos = pc.model * vec4<f32>(in.position, 1.0);
    return u.light_view_proj * world_pos;
}

@fragment
fn fs_albedo(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex = textureSample(base_color_tex, base_color_sampler, in.uv);
    let color = tex * pc.base_color * in.color;
    if (pc.is_masked != 0u && color.a < pc.alpha_cutoff) {
        discard;
    }
    return color;
}

@fragment
fn fs_normals(in: VertexOutput, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let tex = textureSample(base_color_tex, base_color_sampler, in.uv);
    if (pc.is_masked != 0u && tex.a * pc.base_color.a < pc.alpha_cutoff) {
        discard;
    }
    var n = normalize(in.world_normal);
    if (!is_front) {
        n = -n;
    }
    let vn = vec3<f32>(
        dot(n, u.view_right.xyz),
        dot(n, u.view_up.xyz),
        dot(n, u.view_fwd.xyz),
    );
    return vec4<f32>(vn * 0.5 + 0.5, 1.0);
}

@fragment
fn fs_world_y(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex = textureSample(base_color_tex, base_color_sampler, in.uv);
    if (pc.is_masked != 0u && tex.a * pc.base_color.a < pc.alpha_cutoff) {
        discard;
    }
    let y = clamp(in.world_pos.y * u.world_y_scale, 0.0, 1.0);
    return vec4<f32>(y, y, y, 1.0);
}

@fragment
fn fs_shadow(in: VertexOutput, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let tex = textureSample(base_color_tex, base_color_sampler, in.uv);
    if (pc.is_masked != 0u && tex.a * pc.base_color.a < pc.alpha_cutoff) {
        discard;
    }
    var n = normalize(in.world_normal);
    if (!is_front) {
        n = -n;
    }
    let ndotl = dot(n, u.light_dir.xyz);
    if (ndotl <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let ndc = in.shadow_clip.xyz / in.shadow_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }

    let bias = 0.0015 + 0.0035 * (1.0 - ndotl);
    let cmp_depth = ndc.z - bias;
    let dims = vec2<f32>(textureDimensions(shadow_map));
    let texel = 1.0 / dims;

    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let sample_uv = uv + vec2<f32>(f32(dx), f32(dy)) * texel;
            sum = sum + textureSampleCompareLevel(shadow_map, shadow_sampler, sample_uv, cmp_depth);
        }
    }
    let shadow = sum / 9.0;
    return vec4<f32>(shadow, shadow, shadow, 1.0);
}

@fragment
fn fs_shadow_depth(in: VertexOutput) {
    let tex = textureSample(base_color_tex, base_color_sampler, in.uv);
    if (pc.is_masked != 0u && tex.a * pc.base_color.a < pc.alpha_cutoff) {
        discard;
    }
}

@fragment
fn fs_receiver_mask(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex = textureSample(base_color_tex, base_color_sampler, in.uv);
    if (pc.is_masked != 0u && tex.a * pc.base_color.a < pc.alpha_cutoff) {
        discard;
    }
    return vec4<f32>(f32(pc.is_receiver), 0.0, 0.0, 1.0);
}

@fragment
fn fs_biome_mask(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex = textureSample(base_color_tex, base_color_sampler, in.uv);
    if (pc.is_masked != 0u && tex.a * pc.base_color.a < pc.alpha_cutoff) {
        discard;
    }
    var bw = in.biome_weight;
    if (pc.has_biome_mask_tex != 0u) {
        bw = textureSample(biome_mask_tex, base_color_sampler, in.uv).r;
    }
    return vec4<f32>(bw, bw, bw, 1.0);
}
