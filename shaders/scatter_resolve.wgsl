struct ResolveUniforms {
    viewport_size: vec2<u32>,
    transition_blend: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> u: ResolveUniforms;
@group(0) @binding(1) var<storage, read> color_a: array<u32>;
@group(0) @binding(2) var<storage, read> color_b: array<u32>;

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

fn sample_buf_a(px: vec2<i32>) -> vec4<f32> {
    let w = i32(u.viewport_size.x);
    let h = i32(u.viewport_size.y);
    if (px.x < 0 || px.y < 0 || px.x >= w || px.y >= h) {
        return vec4<f32>(0.0);
    }
    let idx = u32(px.y * w + px.x);
    let c = unpack4x8unorm(color_a[idx]);
    return vec4<f32>(srgb_to_linear(c.rgb), c.a);
}

fn sample_buf_b(px: vec2<i32>) -> vec4<f32> {
    let w = i32(u.viewport_size.x);
    let h = i32(u.viewport_size.y);
    if (px.x < 0 || px.y < 0 || px.x >= w || px.y >= h) {
        return vec4<f32>(0.0);
    }
    let idx = u32(px.y * w + px.x);
    let c = unpack4x8unorm(color_b[idx]);
    return vec4<f32>(srgb_to_linear(c.rgb), c.a);
}

fn fill_a(px: vec2<i32>) -> vec4<f32> {
    let c = sample_buf_a(px);
    if (c.a >= 0.05) {
        return vec4<f32>(c.rgb * c.a, c.a);
    }
    var sum = vec4<f32>(0.0);
    var count = 0.0;
    let n0 = sample_buf_a(px + vec2<i32>(1, 0));
    let n1 = sample_buf_a(px + vec2<i32>(-1, 0));
    let n2 = sample_buf_a(px + vec2<i32>(0, 1));
    let n3 = sample_buf_a(px + vec2<i32>(0, -1));
    if (n0.a >= 0.05) { sum += vec4<f32>(n0.rgb * n0.a, n0.a); count += 1.0; }
    if (n1.a >= 0.05) { sum += vec4<f32>(n1.rgb * n1.a, n1.a); count += 1.0; }
    if (n2.a >= 0.05) { sum += vec4<f32>(n2.rgb * n2.a, n2.a); count += 1.0; }
    if (n3.a >= 0.05) { sum += vec4<f32>(n3.rgb * n3.a, n3.a); count += 1.0; }
    if (count >= 2.0) {
        return sum / count;
    }
    return vec4<f32>(0.0);
}

fn fill_b(px: vec2<i32>) -> vec4<f32> {
    let c = sample_buf_b(px);
    if (c.a >= 0.05) {
        return vec4<f32>(c.rgb * c.a, c.a);
    }
    var sum = vec4<f32>(0.0);
    var count = 0.0;
    let n0 = sample_buf_b(px + vec2<i32>(1, 0));
    let n1 = sample_buf_b(px + vec2<i32>(-1, 0));
    let n2 = sample_buf_b(px + vec2<i32>(0, 1));
    let n3 = sample_buf_b(px + vec2<i32>(0, -1));
    if (n0.a >= 0.05) { sum += vec4<f32>(n0.rgb * n0.a, n0.a); count += 1.0; }
    if (n1.a >= 0.05) { sum += vec4<f32>(n1.rgb * n1.a, n1.a); count += 1.0; }
    if (n2.a >= 0.05) { sum += vec4<f32>(n2.rgb * n2.a, n2.a); count += 1.0; }
    if (n3.a >= 0.05) { sum += vec4<f32>(n3.rgb * n3.a, n3.a); count += 1.0; }
    if (count >= 2.0) {
        return sum / count;
    }
    return vec4<f32>(0.0);
}

@fragment
fn fragment(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(floor(pos.xy));
    let pa = fill_a(px);
    let pb = fill_b(px);
    let premul = mix(pa, pb, u.transition_blend);
    if (premul.a < 0.05) {
        discard;
    }
    return vec4<f32>(premul.rgb / premul.a, premul.a);
}
