struct WaterPlaneUniforms {
    view_proj: mat4x4<f32>,
    world_to_biome_uv: vec4<f32>,
    sun_dir: vec3<f32>,
    time_secs: f32,
    view_dir: vec3<f32>,
    lighting_mode: u32,
    glb_to_world: f32,
    use_world_y_depth: u32,
    sin_pitch: f32,
    _pad0: f32,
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

// Multi-octave directional wave gradient in world XZ, attenuated by pixel
// footprint so far-zoom renders stay free of aliasing shimmer.
fn wave_gradient(xz: vec2<f32>, t: f32, px_world: f32) -> vec2<f32> {
    var grad = vec2<f32>(0.0, 0.0);
    // Gentle domain warp breaks up periodic wave alignment.
    let warp = vec2<f32>(
        sin(xz.y * 0.55 + t * 0.35),
        cos(xz.x * 0.52 - t * 0.28),
    ) * 0.28;
    let p = xz + warp;

    // Octave 1: broad coastal swell
    let d1 = vec2<f32>(0.84, 0.54);
    let k1 = 2.2;
    let w1 = 1.0 - smoothstep(0.6, 2.2, px_world * k1);
    grad += d1 * (cos(dot(p, d1) * k1 + t * 1.15) * 0.045 * w1);

    // Octave 2: cross swell
    let d2 = vec2<f32>(-0.52, 0.85);
    let k2 = 4.6;
    let w2 = 1.0 - smoothstep(0.5, 1.8, px_world * k2);
    grad += d2 * (cos(dot(p, d2) * k2 - t * 1.45) * 0.055 * w2);

    // Octave 3: medium wind chop
    let d3 = vec2<f32>(0.91, -0.41);
    let k3 = 9.5;
    let w3 = 1.0 - smoothstep(0.45, 1.4, px_world * k3);
    grad += d3 * (cos(dot(p, d3) * k3 + t * 2.05) * 0.055 * w3);

    // Octave 4: fine surface ripples (close-zoom detail)
    let d4 = vec2<f32>(-0.35, -0.94);
    let k4 = 19.0;
    let w4 = 1.0 - smoothstep(0.4, 1.2, px_world * k4);
    grad += d4 * (cos(dot(p, d4) * k4 - t * 2.7) * 0.040 * w4);

    return grad;
}

// Fine, subtle shallow-water caustic shimmer on sunlit sand.
fn shallow_caustics(xz: vec2<f32>, t: f32, px_world: f32) -> f32 {
    let aa = 1.0 - smoothstep(0.03, 0.12, px_world);
    if (aa <= 0.001) {
        return 0.0;
    }
    let p = xz * 7.5;
    let a = sin(p.x * 1.3 + sin(p.y * 1.7 + t * 1.2));
    let b = cos(p.y * 1.5 - cos(p.x * 1.4 - t * 1.0));
    let c = pow(clamp(1.0 - abs(a + b) * 0.5, 0.0, 1.0), 5.0);
    return c * aa;
}

@fragment
fn fs_main(in: VertexOutput) -> FragmentOutput {
    var out: FragmentOutput;
    let water_z = select(in.clip_pos.z, clamp(0.5 - in.world_y * 0.1, 0.0, 0.9999), u.use_world_y_depth != 0u);
    out.depth = water_z;

    let dim = vec2<i32>(textureDimensions(terrain_depth));
    let px = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), dim - vec2<i32>(1));
    let terrain_z = textureLoad(terrain_depth, px, 0);

    var raw_ray_depth = 0.0;
    if (terrain_z >= 0.9999) {
        raw_ray_depth = 0.15;
    } else if (u.use_world_y_depth != 0u) {
        let vertical_depth = max((terrain_z - water_z) * 10.0, 0.0);
        raw_ray_depth = vertical_depth / max(u.sin_pitch, 0.01);
    } else {
        raw_ray_depth = max((terrain_z - water_z) * 100.0, 0.0);
    }

    // Elevated upland river water reads olive-teal in the reference (vs the
    // blue-teal sea): tint by local fan-center height.
    let river_t = smoothstep(0.42, 0.50, in.fan_center_y) * smoothstep(0.38, 0.44, in.fan_min_y);
    // Sloped channel/mouth fans read darker blue-teal than flat sea fans
    // at the same depth (target distributaries vs shelf shallows).
    let chan_t = smoothstep(0.05, 0.20, in.fan_spread);

    // Shelf-driven bathymetry: keep the coastal reef shelf genuinely shallow
    // and transparent so the sand, seagrass, rocks, and decals show through,
    // while deepening open sea beyond the shelf via virtual depth so the flat
    // BED_Y mesh disappears beneath deep ocean absorption.
    var shelf_t = 0.0;
    let raw_uv = in.world_xz * u.world_to_biome_uv.xy + u.world_to_biome_uv.zw;
    let biome_uv = clamp(raw_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    shelf_t = textureSampleLevel(biome_map, biome_sampler, biome_uv, 0.0).g;
    // Fade modulation out at the biome-map border so clamped edge texels
    // cannot band the open sea.
    let border = smoothstep(0.0, 0.03, min(min(raw_uv.x, 1.0 - raw_uv.x), min(raw_uv.y, 1.0 - raw_uv.y)));
    shelf_t *= border;

    var ray_depth = raw_ray_depth;
    if (terrain_z >= 0.9999) {
        ray_depth = mix(0.42, 0.12, shelf_t);
    } else {
        // Gate open-sea deepening away from the immediate shoreline so water
        // always feathers cleanly to zero opacity at the beach/bank edge.
        let offshore_t = smoothstep(0.012, 0.065, raw_ray_depth) * (1.0 - river_t);
        let deep_boost = (1.0 - shelf_t) * 0.30 * offshore_t;
        ray_depth = raw_ray_depth * mix(1.0, 0.72, shelf_t) + deep_boost;
    }
    ray_depth = clamp(ray_depth, 0.0, 0.45);

    // Beer-Lambert absorption: shallow depth stays clear and luminous,
    // transitioning smoothly into rich deep marine teal/blue offshore.
    let color_t = 1.0 - exp(-ray_depth * 7.0);
    let body_alpha = 1.0 - exp(-ray_depth * 6.8);

    let sea_shallow = mix(vec3<f32>(0.0, 0.44, 0.50), vec3<f32>(0.0, 0.58, 0.58), shelf_t);
    let shallow_rgb = mix(mix(sea_shallow, vec3<f32>(0.055, 0.26, 0.22), river_t), vec3<f32>(0.025, 0.20, 0.25), chan_t * 0.75);
    let deep_rgb = mix(mix(vec3<f32>(0.004, 0.048, 0.125), vec3<f32>(0.022, 0.095, 0.085), river_t), vec3<f32>(0.006, 0.048, 0.095), chan_t * 0.75);
    var body_rgb = mix(shallow_rgb, deep_rgb, color_t);

    // Breaking surf / lacy wave foam strictly along the coastal shoreline
    var foam = 0.0;
    if (terrain_z < 0.9999 && river_t < 0.5 && chan_t < 0.5) {
        let p = in.world_xz * 1.65;
        let n1 = sin(p.x * 1.7 + sin(p.y * 2.3 + u.time_secs * 0.6)) * cos(p.y * 1.9 + cos(p.x * 2.1 - u.time_secs * 0.5));
        let n2 = sin(p.x * 4.3 - p.y * 3.9 + u.time_secs * 0.8) * 0.5;
        let breakup = smoothstep(-0.15, 0.55, n1 + n2);
        let shore_band = smoothstep(0.0, 0.003, raw_ray_depth) * smoothstep(0.018, 0.004, raw_ray_depth);
        foam = clamp(shore_band * breakup * 0.72, 0.0, 0.72) * (1.0 - river_t) * (1.0 - chan_t);
    }

    if (u.lighting_mode == 0u) {
        // Albedo mode: flat Beer-Lambert water without surface specular/Fresnel.
        let rgb = mix(body_rgb, vec3<f32>(0.84, 0.90, 0.92), foam);
        let alpha = clamp(max(body_alpha, foam * 0.85), 0.0, 0.96);
        out.color = vec4<f32>(rgb, alpha);
        return out;
    }

    // Surface wave normal in world space, anti-aliased via screen footprint.
    let px_world = max(max(length(dpdx(in.world_xz)), length(dpdy(in.world_xz))), 1e-4);
    let wave_amp = smoothstep(0.0, 0.025, raw_ray_depth) * mix(1.25, 0.55, river_t);
    let grad = wave_gradient(in.world_xz, u.time_secs, px_world) * wave_amp;
    let N = normalize(vec3<f32>(-grad.x, 1.0, -grad.y));
    let V = normalize(u.view_dir);
    let L = normalize(u.sun_dir);

    // Subtle sunlit caustics in shallow clear shelf water.
    let caustic_band = smoothstep(0.004, 0.018, raw_ray_depth) * (1.0 - smoothstep(0.035, 0.08, raw_ray_depth)) * shelf_t * (1.0 - river_t);
    if (caustic_band > 0.001) {
        let c = shallow_caustics(in.world_xz, u.time_secs, px_world);
        body_rgb += vec3<f32>(0.04, 0.07, 0.06) * c * caustic_band;
    }

    // Water volume diffuse + hemisphere ambient (keeps turquoise saturated).
    let sun_color = vec3<f32>(1.0, 0.96, 0.88);
    let sky_ambient = vec3<f32>(0.55, 0.72, 0.95);
    let ground_ambient = vec3<f32>(0.28, 0.24, 0.18);
    let n_dot_l = max(dot(N, L), 0.0);
    let water_light = sun_color * (0.35 + 0.50 * n_dot_l) + mix(ground_ambient, sky_ambient, N.y * 0.5 + 0.5) * 0.25;
    let lit_body_rgb = body_rgb * water_light;

    // Dielectric Fresnel reflection (F0 = 0.02 for air-water).
    let n_dot_v = max(dot(N, V), 0.001);
    let fresnel = (0.02 + 0.78 * pow(1.0 - n_dot_v, 5.0)) * smoothstep(0.0, 0.012, raw_ray_depth);

    // Reflected sky gradient.
    let R = reflect(-V, N);
    let sky_t = clamp(R.y, 0.0, 1.0);
    let sky_rgb = mix(vec3<f32>(0.44, 0.64, 0.84), vec3<f32>(0.18, 0.38, 0.72), pow(sky_t, 0.70));

    // Sun specular glints (crisp microfacet sparkle + broad sheen).
    let H = normalize(L + V);
    let n_dot_h = max(dot(N, H), 0.0);
    let spec_crisp = pow(n_dot_h, 240.0) * 1.25;
    let spec_broad = pow(n_dot_h, 32.0) * 0.04;
    let sun_spec = sun_color * (spec_crisp + spec_broad) * smoothstep(0.0, 0.015, raw_ray_depth);

    // Physically consistent over-blending:
    // out = seabed*(1-body_a)*(1-fresnel) + body*body_a*(1-fresnel) + sky*fresnel + spec + foam
    let transmit = (1.0 - body_alpha) * (1.0 - fresnel);
    let water_alpha = clamp(1.0 - transmit, 0.0, 0.98);
    let final_alpha = clamp(max(water_alpha, foam * 0.90), 0.0, 0.98);
    let foam_rgb = vec3<f32>(0.88, 0.93, 0.95) * (sun_color * n_dot_l + sky_ambient * 0.45);
    let premul_rgb = lit_body_rgb * body_alpha * (1.0 - fresnel) + sky_rgb * fresnel + sun_spec;
    let blended_premul = mix(premul_rgb, foam_rgb * final_alpha, foam);

    out.color = vec4<f32>(blended_premul / max(final_alpha, 0.001), final_alpha);
    return out;
}
