struct ResolveUniforms {
    scatter_size: vec2<u32>,
    inv_scale: vec2<f32>,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: ResolveUniforms;
@group(0) @binding(1) var<storage, read> scatter_buf: array<u32>;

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
    if (u.mode != 0u) {
        let rg = scatter_buf[idx * 2u];
        let bc = scatter_buf[idx * 2u + 1u];
        let count = bc & 0xFFFFu;
        if (count == 0u) {
            return vec4<f32>(0.0);
        }
        let inv = 1.0 / (255.0 * f32(count));
        let rgb = vec3<f32>(
            f32(rg >> 16u) * inv,
            f32(rg & 0xFFFFu) * inv,
            f32(bc >> 16u) * inv,
        );
        return vec4<f32>(srgb_to_linear(rgb), 1.0);
    }
    if (scatter_buf[idx * 2u + 1u] == 0xFFFFFFFFu) {
        return vec4<f32>(0.0);
    }
    let c = unpack4x8unorm(scatter_buf[idx * 2u]);
    if (c.a < 0.05) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(srgb_to_linear(c.rgb) * c.a, c.a);
}

@fragment
fn fragment(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    if (u.inv_scale.x > 1.25) {
        let base = vec2<i32>(floor((pos.xy - 0.25) * u.inv_scale));
        let p0 = sample_buf(base);
        let p1 = sample_buf(base + vec2<i32>(1, 0));
        let p2 = sample_buf(base + vec2<i32>(0, 1));
        let p3 = sample_buf(base + vec2<i32>(1, 1));
        let premul = (p0 + p1 + p2 + p3) * 0.25;
        if (premul.a < 0.125) {
            discard;
        }
        return vec4<f32>(premul.rgb / premul.a, premul.a);
    }

    let px = vec2<i32>(floor(pos.xy * u.inv_scale));
    let premul = sample_buf(px);
    if (premul.a < 0.05) {
        discard;
    }
    return vec4<f32>(premul.rgb / premul.a, premul.a);
}
