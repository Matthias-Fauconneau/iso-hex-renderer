struct WaterPlaneUniforms {
    view_proj: mat4x4<f32>,
    glb_to_world: f32,
    use_world_y_depth: u32,
    sin_pitch: f32,
    world_to_biome_uv: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: WaterPlaneUniforms;
@group(0) @binding(1) var terrain_depth: texture_depth_2d;
@group(0) @binding(2) var biome_map: texture_2d<f32>;
@group(0) @binding(3) var biome_sampler: sampler;

struct InstanceInput {
    @location(0) world_pos: vec3<f32>,
    @location(1) yaw_radians: f32,
    @location(2) fan_y_0: vec4<f32>, // center, c0, c1, c2
    @location(3) fan_y_1: vec3<f32>, // c3, c4, c5
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_y: f32,
    // Aligned fan-center height in GLB units: separates elevated upland
    // river water (~0.53) + mouths (interpolated) from sea and slope water
    // (~0.36), independent of tile stack height.
    @location(1) fan_center_y: f32,
    // Minimum aligned corner fan height: sea-connected tiles have a
    // sea-level corner (~0.36) and must tint as sea even at mouths.
    @location(2) fan_min_y: f32,
    // Corner height spread: sloped channel/mouth fans >> flat sea fans.
    @location(3) fan_spread: f32,
    @location(4) world_xz: vec2<f32>,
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
    out.fan_center_y = inst.fan_y_0.x;
    out.fan_min_y = min(min(min(inst.fan_y_0.y, inst.fan_y_0.z), min(inst.fan_y_0.w, inst.fan_y_1.x)), min(inst.fan_y_1.y, inst.fan_y_1.z));
    let fan_max_y = max(max(max(inst.fan_y_0.y, inst.fan_y_0.z), max(inst.fan_y_0.w, inst.fan_y_1.x)), max(inst.fan_y_1.y, inst.fan_y_1.z));
    out.fan_spread = fan_max_y - out.fan_min_y;
    out.world_xz = world_pos.xz;
    return out;
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main(in: VertexOutput) -> FragmentOutput {
    var out: FragmentOutput;
    let water_z = select(in.clip_pos.z, clamp(0.5 - in.world_y * 0.1, 0.0, 0.9999), u.use_world_y_depth != 0u);
    out.depth = water_z;

    let dim = vec2<i32>(textureDimensions(terrain_depth));
    let px = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), dim - vec2<i32>(1));
    let terrain_z = textureLoad(terrain_depth, px, 0);

    var ray_depth = 0.0;
    if (terrain_z >= 0.9999) {
        ray_depth = 0.12;
    } else if (u.use_world_y_depth != 0u) {
        let vertical_depth = max((terrain_z - water_z) * 10.0, 0.0);
        ray_depth = vertical_depth / max(u.sin_pitch, 0.01);
    } else {
        ray_depth = max((terrain_z - water_z) * 100.0, 0.0);
    }
    // Shelf-driven depth tint (formerly baked into terrain depth by the
    // benthic shift in hex_tile/mesh3d, which corrupted the fan depth
    // test at mouths): adjust ray depth here, where it only affects tint.
    let raw_ray_depth = ray_depth;
    var shelf_t = 0.0;
    if (terrain_z < 0.9999) {
        let water_level = 0.49 * u.glb_to_world;
        let terrain_y = in.world_y - ray_depth * u.sin_pitch;
        let submerged_t = clamp((water_level - terrain_y) / (water_level - 0.027), 0.0, 1.0);
        let raw_uv = in.world_xz * u.world_to_biome_uv.xy + u.world_to_biome_uv.zw;
        let biome_uv = clamp(raw_uv, vec2<f32>(0.0), vec2<f32>(1.0));
        shelf_t = textureSampleLevel(biome_map, biome_sampler, biome_uv, 0.0).g;
        // Fade modulation out at the biome-map border: outside the map
        // the clamped edge texels (far-shore shelf) would otherwise
        // create a hard tint discontinuity in open sea.
        let border = smoothstep(0.0, 0.03, min(min(raw_uv.x, 1.0 - raw_uv.x), min(raw_uv.y, 1.0 - raw_uv.y)));
        shelf_t *= border;
        let dy = mix(-0.65, 0.26, shelf_t) * (1.0 / 6.0) * submerged_t;
        ray_depth = max(ray_depth - dy / max(u.sin_pitch, 0.01), 0.0);
    }
    ray_depth = min(ray_depth, 0.25);

    // Wide ramp: channel depths are only ~0.03 world, so a steep ramp
    // stripes shallow banks (bowed-tile centres) as bright bands.
    let color_t = 1.0 - exp(-ray_depth * 10.0);
    let alpha_t = 1.0 - exp(-ray_depth * 10.0);
    // Elevated upland river water reads olive-teal in the reference (vs the
    // blue-teal sea): tint by local fan-center height.
    let river_t = smoothstep(0.42, 0.50, in.fan_center_y) * smoothstep(0.38, 0.44, in.fan_min_y);
    // Sloped channel/mouth fans read darker blue-teal than flat sea fans
    // at the same depth (target distributaries vs shelf shallows).
    let chan_t = smoothstep(0.05, 0.20, in.fan_spread);
    let sea_shallow = mix(vec3<f32>(0.025, 0.28, 0.33), vec3<f32>(0.045, 0.42, 0.44), shelf_t);
    let shallow_rgb = mix(mix(sea_shallow, vec3<f32>(0.055, 0.28, 0.26), river_t), vec3<f32>(0.028, 0.20, 0.25), chan_t * 0.8);
    let deep_rgb = mix(mix(vec3<f32>(0.005, 0.048, 0.115), vec3<f32>(0.025, 0.10, 0.09), river_t), vec3<f32>(0.006, 0.048, 0.095), chan_t * 0.8);
    let rgb = mix(shallow_rgb, deep_rgb, color_t);
    // Breaking surf / wave foam strictly along the geometric shoreline (unshifted depth)
    var foam = 0.0;
    if (terrain_z < 0.9999 && river_t < 0.5 && chan_t < 0.5) {
        let p = in.world_xz * 1.35;
        let n1 = sin(p.x * 1.7 + sin(p.y * 2.3)) * cos(p.y * 1.9 + cos(p.x * 2.1));
        let n2 = sin(p.x * 4.1 - p.y * 3.7) * 0.5;
        let breakup = smoothstep(-0.35, 0.45, n1 + n2);
        let shore_foam = smoothstep(0.014, 0.001, raw_ray_depth) * breakup;
        foam = clamp(shore_foam * 0.78, 0.0, 0.80) * (1.0 - river_t) * (1.0 - chan_t);
    }
    let rgb_with_foam = mix(rgb, vec3<f32>(0.84, 0.90, 0.92), foam);
    // Shallow water needs enough opacity to read as water: at 0.14 the
    // dark open-water bed dominated and the reef shelf looked grey-teal.
    let alpha = mix(mix(0.74, 0.94, alpha_t), 0.96, foam);
    out.color = vec4<f32>(rgb_with_foam, alpha);
    return out;
}
