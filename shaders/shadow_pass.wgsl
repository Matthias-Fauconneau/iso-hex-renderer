enable wgpu_binding_array;

struct Uniforms {
    world_to_shadow_uv: vec4<f32>, // xy = scale, zw = offset to map world XZ -> [0, 1] shadow buffer
    sun_dir: vec3<f32>,            // Normalized direction TOWARD the sun
    penumbra_scale: f32,           // Softness multiplier based on caster-receiver height gap
    height_scale: f32,             // Global normalization for the shadow buffer's encoded caster height
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

@group(1) @binding(0) var textures: binding_array<texture_2d<f32>, BINDLESS_TEXTURES>;
@group(1) @binding(1) var linear_sampler: sampler;

struct VertexInput {
    @location(0) corner: vec2<f32>,       // Quad corner [-0.5 .. 0.5]
    @location(1) caster_pos: vec3<f32>,   // World (x, y_base, z) of the shadow caster
    @location(2) caster_height: f32,      // Top height of caster in world Y [0.0 .. 1.0+]
    @location(3) quad_size: vec2<f32>,    // Projected footprint size in world XZ
    @location(4) center_offset: vec2<f32>,// Sun-view center offset in world XZ (tile-local)
    @location(5) caster_tex_id: u32,      // Bindless index for sun_caster.ktx2 (R=coverage, G=sun_world_y)
    @location(6) receiver_h_tex_id: u32,  // Bindless index for ground/tile height.ktx2 (or 0xFFFFFFFF if flat)
    @location(7) yaw_radians: f32,        // Tile rotation around Y-axis
    @location(8) height_scale: f32,       // Per-tile world-Y headroom for height/caster textures
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_offset: vec2<f32>,
    @location(2) caster_base_y: f32,
    @location(3) caster_height: f32,
    @location(4) @interpolate(flat) caster_tex_id: u32,
    @location(5) @interpolate(flat) receiver_h_tex_id: u32,
    @location(6) yaw_radians: f32,
    @location(7) @interpolate(flat) quad_size: vec2<f32>,
    @location(8) @interpolate(flat) height_scale: f32,
};

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    // Shift quad center along horizontal sun projection based on caster height and sun_meta center_offset
    let c = cos(in.yaw_radians);
    let s = sin(in.yaw_radians);
    let rot_offset = vec2<f32>(
        in.center_offset.x * c - in.center_offset.y * s,
        in.center_offset.x * s + in.center_offset.y * c,
    );
    let projected_center = in.caster_pos.xz + rot_offset;
    let aabb_size = vec2<f32>(
        abs(c) * in.quad_size.x + abs(s) * in.quad_size.y,
        abs(s) * in.quad_size.x + abs(c) * in.quad_size.y,
    );
    let world_offset = in.corner * aabb_size;
    let world_xz = projected_center + world_offset;

    // Map world XZ into [-1, 1] NDC for the shadow buffer render target
    let shadow_uv = world_xz * u.world_to_shadow_uv.xy + u.world_to_shadow_uv.zw;
    out.clip_pos = vec4<f32>(shadow_uv.x * 2.0 - 1.0, 1.0 - shadow_uv.y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(in.corner.x + 0.5, 0.5 - in.corner.y);
    out.world_offset = world_offset;
    out.caster_base_y = in.caster_pos.y;
    out.caster_height = in.caster_height;
    out.caster_tex_id = in.caster_tex_id;
    out.receiver_h_tex_id = in.receiver_h_tex_id;
    out.yaw_radians = in.yaw_radians;
    out.quad_size = in.quad_size;
    out.height_scale = in.height_scale;

    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec2<f32> {
    if (in.caster_height <= 0.004) {
        discard;
    }

    // Rotate world-space offset into tile-local sun space before normalizing by quad_size
    let c = cos(in.yaw_radians);
    let s = sin(in.yaw_radians);
    let local_xy = vec2<f32>(
        in.world_offset.x * c + in.world_offset.y * s,
        -in.world_offset.x * s + in.world_offset.y * c,
    );
    let rot_uv = local_xy / in.quad_size + 0.5;
    if (rot_uv.x < 0.0 || rot_uv.x > 1.0 || rot_uv.y < 0.0 || rot_uv.y > 1.0) {
        discard;
    }

    // 1. Sample Sun-View Caster BC5 (R = precomputed supersampled coverage, G = dilated sun-view world Y)
    let caster_sample = textureSample(textures[in.caster_tex_id], linear_sampler, rot_uv);
    let coverage = caster_sample.r;
    let caster_top_y = in.caster_base_y + caster_sample.g * in.height_scale;

    // 2. Sample Receiver World Y (0.0 if flat ground plane)
    var receiver_y = 0.0;
    if (in.receiver_h_tex_id != 0xFFFFFFFFu) {
        receiver_y = textureSample(textures[in.receiver_h_tex_id], linear_sampler, in.uv).r * in.height_scale;
    }

    // 3. Height comparison: shadow only lands if caster is higher than receiver
    let height_diff = caster_top_y - receiver_y;
    if (height_diff <= 0.004) {
        discard;
    }

    // 4. Pre-filtered coverage from baker preserves dappled canopy gaps without outward swelling
    let shadow_alpha = coverage;

    return vec2<f32>(shadow_alpha, clamp(caster_top_y / max(u.height_scale, 1e-4), 0.0, 1.0));
}
