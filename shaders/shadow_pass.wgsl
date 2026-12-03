enable wgpu_binding_array;

struct Uniforms {
    world_to_shadow_uv: vec4<f32>, // xy = scale, zw = offset to map world XZ -> [0, 1] shadow buffer
    sun_dir: vec3<f32>,            // Normalized direction TOWARD the sun
    penumbra_scale: f32,           // Softness multiplier based on caster-receiver height gap
};

@group(0) @binding(0) var<uniform> u: Uniforms;

@group(1) @binding(0) var textures: binding_array<texture_2d<f32>, 512>;
@group(1) @binding(1) var linear_sampler: sampler;

struct VertexInput {
    @location(0) corner: vec2<f32>,       // Quad corner [-0.5 .. 0.5]
    @location(1) caster_pos: vec3<f32>,   // World (x, y_base, z) of the shadow caster
    @location(2) caster_height: f32,      // Top height of caster in world Y [0.0 .. 1.0+]
    @location(3) quad_size: vec2<f32>,    // Projected footprint size in world XZ
    @location(4) sdf_tex_id: u32,         // Bindless index for sun_sdf_16bit.ktx2
    @location(5) receiver_h_tex_id: u32,  // Bindless index for ground/tile height.ktx2 (or 0xFFFFFFFF if flat)
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_xz: vec2<f32>,
    @location(2) caster_top_y: f32,
    @location(3) @interpolate(flat) sdf_tex_id: u32,
    @location(4) @interpolate(flat) receiver_h_tex_id: u32,
};

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    // Shift quad center along horizontal sun projection based on caster height
    let sun_horiz = u.sun_dir.xz / max(u.sun_dir.y, 0.15);
    let projected_center = in.caster_pos.xz - sun_horiz * (in.caster_height * 0.5);
    let world_xz = projected_center + in.corner * in.quad_size;

    // Map world XZ into [-1, 1] NDC for the shadow buffer render target
    let shadow_uv = world_xz * u.world_to_shadow_uv.xy + u.world_to_shadow_uv.zw;
    out.clip_pos = vec4<f32>(shadow_uv * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(in.corner.x + 0.5, 0.5 - in.corner.y);
    out.world_xz = world_xz;
    out.caster_top_y = in.caster_pos.y + in.caster_height;
    out.sdf_tex_id = in.sdf_tex_id;
    out.receiver_h_tex_id = in.receiver_h_tex_id;

    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) f32 {
    // 1. Sample Sun-View SDF (0.5 = exact silhouette edge, >0.5 = inside shadow)
    let sdf = textureSample(textures[in.sdf_tex_id], linear_sampler, in.uv).r;

    // 2. Sample Receiver World Y (0.0 if flat ground plane)
    var receiver_y = 0.0;
    if (in.receiver_h_tex_id != 0xFFFFFFFFu) {
        receiver_y = textureSample(textures[in.receiver_h_tex_id], linear_sampler, in.uv).r;
    }

    // 3. Height comparison: shadow only lands if caster is higher than receiver
    let height_diff = in.caster_top_y - receiver_y;
    if (height_diff <= 0.004) {
        discard;
    }

    // 4. Penumbra softens naturally as height_diff increases
    let penumbra = clamp(height_diff * u.penumbra_scale, 0.008, 0.25);
    let shadow_alpha = smoothstep(0.5 - penumbra, 0.5 + penumbra, sdf);

    return shadow_alpha;
}
