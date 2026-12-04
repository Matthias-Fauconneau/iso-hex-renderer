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

    // Expanding ring search only on rare empty/disoccluded pixels (zero cost on hit pixels).
    for (var r = 1; r <= 8; r = r + 1) {
        var sum = vec4<f32>(0.0);
        var count = 0.0;
        for (var d = -r; d <= r; d = d + 1) {
            let s0 = sample_buf(px + vec2<i32>(d, -r));
            let s1 = sample_buf(px + vec2<i32>(d, r));
            if (s0.a >= 0.05) { sum += s0; count += 1.0; }
            if (s1.a >= 0.05) { sum += s1; count += 1.0; }
        }
        for (var d = -r + 1; d <= r - 1; d = d + 1) {
            let s2 = sample_buf(px + vec2<i32>(-r, d));
            let s3 = sample_buf(px + vec2<i32>(r, d));
            if (s2.a >= 0.05) { sum += s2; count += 1.0; }
            if (s3.a >= 0.05) { sum += s3; count += 1.0; }
        }
        if (count > 0.0) {
            return sum / count;
        }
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
