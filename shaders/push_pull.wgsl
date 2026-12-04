struct MipUniforms {
    src_size: vec2<u32>,
    dst_size: vec2<u32>,
};

@group(0) @binding(0) var<uniform> u: MipUniforms;
@group(0) @binding(1) var<storage, read> src_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<u32>;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

fn load_src(px: vec2<i32>) -> vec4<f32> {
    let w = i32(u.src_size.x);
    let h = i32(u.src_size.y);
    let clamped = clamp(px, vec2<i32>(0, 0), vec2<i32>(w - 1, h - 1));
    let idx = u32(clamped.y * w + clamped.x);
    let c = unpack4x8unorm(src_buf[idx]);
    return vec4<f32>(srgb_to_linear(c.rgb), c.a);
}

@compute @workgroup_size(8, 8, 1)
fn pull(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_size.x || gid.y >= u.dst_size.y) {
        return;
    }
    let base = vec2<i32>(gid.xy) * 2;
    let c0 = load_src(base);
    let c1 = load_src(base + vec2<i32>(1, 0));
    let c2 = load_src(base + vec2<i32>(0, 1));
    let c3 = load_src(base + vec2<i32>(1, 1));

    var sum_rgb = vec3<f32>(0.0);
    var sum_a = 0.0;
    var count = 0.0;
    if (c0.a >= 0.05) { sum_rgb += c0.rgb * c0.a; sum_a += c0.a; count += 1.0; }
    if (c1.a >= 0.05) { sum_rgb += c1.rgb * c1.a; sum_a += c1.a; count += 1.0; }
    if (c2.a >= 0.05) { sum_rgb += c2.rgb * c2.a; sum_a += c2.a; count += 1.0; }
    if (c3.a >= 0.05) { sum_rgb += c3.rgb * c3.a; sum_a += c3.a; count += 1.0; }

    let out_idx = gid.y * u.dst_size.x + gid.x;
    if (count > 0.0 && sum_a > 1e-4) {
        let avg_rgb = linear_to_srgb(sum_rgb / sum_a);
        let avg_a = sum_a / count;
        dst_buf[out_idx] = pack4x8unorm(vec4<f32>(avg_rgb, avg_a));
    } else {
        dst_buf[out_idx] = 0u;
    }
}

@compute @workgroup_size(8, 8, 1)
fn push(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_size.x || gid.y >= u.dst_size.y) {
        return;
    }
    let out_idx = gid.y * u.dst_size.x + gid.x;
    let existing = unpack4x8unorm(dst_buf[out_idx]);
    if (existing.a >= 0.05) {
        return;
    }

    // Bilinear sample from coarse src_buf
    let src_f = (vec2<f32>(gid.xy) + 0.5) * 0.5 - 0.5;
    let p0 = vec2<i32>(floor(src_f));
    let f = fract(src_f);

    let c00 = load_src(p0);
    let c10 = load_src(p0 + vec2<i32>(1, 0));
    let c01 = load_src(p0 + vec2<i32>(0, 1));
    let c11 = load_src(p0 + vec2<i32>(1, 1));

    let w00 = (1.0 - f.x) * (1.0 - f.y) * step(0.05, c00.a);
    let w10 = f.x * (1.0 - f.y) * step(0.05, c10.a);
    let w01 = (1.0 - f.x) * f.y * step(0.05, c01.a);
    let w11 = f.x * f.y * step(0.05, c11.a);

    let w_sum = w00 + w10 + w01 + w11;
    if (w_sum > 1e-4) {
        let rgb = (c00.rgb * w00 + c10.rgb * w10 + c01.rgb * w01 + c11.rgb * w11) / w_sum;
        let a = (c00.a * w00 + c10.a * w10 + c01.a * w01 + c11.a * w11) / w_sum;
        dst_buf[out_idx] = pack4x8unorm(vec4<f32>(linear_to_srgb(rgb), a));
    }
}
