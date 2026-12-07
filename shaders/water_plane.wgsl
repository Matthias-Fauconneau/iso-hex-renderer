struct WaterPlaneUniforms {
    view_proj: mat4x4<f32>,
    glb_to_world: f32,
    use_world_y_depth: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: WaterPlaneUniforms;

struct InstanceInput {
    @location(0) world_pos: vec3<f32>,
    @location(1) yaw_radians: f32,
    @location(2) fan_y_0: vec4<f32>, // center, c0, c1, c2
    @location(3) fan_y_1: vec3<f32>, // c3, c4, c5
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_y: f32,
};

fn hex_corner_xz(idx: u32) -> vec2<f32> {
    let a = 6.001;
    let r = (2.0 * a) / sqrt(3.0);
    let h = r * 0.5;
    switch idx {
        case 0u: { return vec2<f32>(a, h); }
        case 1u: { return vec2<f32>(0.0, r); }
        case 2u: { return vec2<f32>(-a, h); }
        case 3u: { return vec2<f32>(-a, -h); }
        case 4u: { return vec2<f32>(0.0, -r); }
        default: { return vec2<f32>(a, -h); }
    }
}

fn rotate_y(v: vec3<f32>, cos_yaw: f32, sin_yaw: f32) -> vec3<f32> {
    return vec3<f32>(
        v.x * cos_yaw + v.z * sin_yaw,
        v.y,
        -v.x * sin_yaw + v.z * cos_yaw,
    );
}

fn fan_corner_y(inst: InstanceInput, idx: u32) -> f32 {
    switch idx {
        case 0u: { return inst.fan_y_0.y; }
        case 1u: { return inst.fan_y_0.z; }
        case 2u: { return inst.fan_y_0.w; }
        case 3u: { return inst.fan_y_1.x; }
        case 4u: { return inst.fan_y_1.y; }
        default: { return inst.fan_y_1.z; }
    }
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstanceInput) -> VertexOutput {
    let tri = vid / 3u;
    let corner = vid % 3u;
    var xz = vec2<f32>(0.0, 0.0);
    var ly = inst.fan_y_0.x;
    if (corner == 1u) {
        xz = hex_corner_xz(tri);
        ly = fan_corner_y(inst, tri);
    } else if (corner == 2u) {
        let idx = (tri + 1u) % 6u;
        xz = hex_corner_xz(idx);
        ly = fan_corner_y(inst, idx);
    }

    let local_pos = vec3<f32>(xz.x, ly, xz.y);
    let c = cos(inst.yaw_radians);
    let s = sin(inst.yaw_radians);
    let world_pos = rotate_y(local_pos, c, s) * u.glb_to_world + inst.world_pos;

    var out: VertexOutput;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_y = world_pos.y;
    return out;
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main(in: VertexOutput) -> FragmentOutput {
    var out: FragmentOutput;
    out.color = vec4<f32>(0.04, 0.22, 0.28, 0.60);
    if (u.use_world_y_depth != 0u) {
        out.depth = clamp(0.5 - in.world_y * 0.1, 0.0, 0.9999);
    } else {
        out.depth = in.clip_pos.z;
    }
    return out;
}
