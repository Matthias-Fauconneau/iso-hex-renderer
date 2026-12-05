struct ResolveUniforms {
    scatter_size: vec2<u32>,
    inv_scale: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: ResolveUniforms;
@group(0) @binding(1) var<storage, read> color_buf: array<u32>;

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vertex(@builtin(vertex_index) vid: u32) -> VertexOutput {
    var out: VertexOutput;
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn sample_buf(px: vec2<i32>) -> vec4<f32> {
    let w = i32(u.scatter_size.x);
    let h = i32(u.scatter_size.y);
    if (px.x < 0 || px.y < 0 || px.x >= w || px.y >= h) {
        return vec4<f32>(0.0);
    }
    let idx = u32(px.y * w + px.x);
    let c = unpack4x8unorm(color_buf[idx]);
    return vec4<f32>(srgb_to_linear(c.rgb) * c.a, c.a);
}

fn fill_color(px: vec2<i32>) -> vec4<f32> {
    let c = sample_buf(px);
    if (c.a >= 0.05) {
        return c;
    }

    // Single-ring (3x3) pinhole search only on empty foliage pixels (zero cost on hit pixels).
    var sum = vec4<f32>(0.0);
    var count = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let s = sample_buf(px + vec2<i32>(dx, dy));
            if (s.a >= 0.05) {
                sum += s;
                count += 1.0;
            }
        }
    }
    if (count > 0.0) {
        return sum / count;
    }
    return vec4<f32>(0.0);
}

@fragment
fn fragment(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    if (u.inv_scale.x > 1.25) {
        let base = vec2<i32>(floor((pos.xy - 0.25) * u.inv_scale));
        let p0 = fill_color(base);
        let p1 = fill_color(base + vec2<i32>(1, 0));
        let p2 = fill_color(base + vec2<i32>(0, 1));
        let p3 = fill_color(base + vec2<i32>(1, 1));
        let premul = (p0 + p1 + p2 + p3) * 0.25;
        if (premul.a < 0.125) {
            discard;
        }
        return vec4<f32>(premul.rgb / premul.a, premul.a);
    }

    let px = vec2<i32>(floor(pos.xy * u.inv_scale));
    let premul = fill_color(px);
    if (premul.a < 0.05) {
        discard;
    }
    return vec4<f32>(premul.rgb / premul.a, premul.a);
}
