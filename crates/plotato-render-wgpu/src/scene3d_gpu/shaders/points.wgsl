struct PointIn {
    @builtin(vertex_index) vid: u32,
    @location(0) center: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) radius_pt: f32,
};

struct PointOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) @interpolate(flat) radius_px: f32,
    @location(2) @interpolate(flat) color: vec4<f32>,
};

@vertex
fn vs_point(in: PointIn) -> PointOut {
    let corner = vec2<f32>(f32((in.vid << 1u) & 2u), f32(in.vid & 2u)) - vec2<f32>(1.0);
    let r = max(in.radius_pt * scene.viewport.z, 0.5);
    let ext = r + 0.5;
    var out: PointOut;
    out.clip = scene.view_proj * vec4<f32>(in.center, 1.0);
    out.clip.x += corner.x * ext * 2.0 / max(scene.viewport.x, 1.0) * out.clip.w;
    out.clip.y -= corner.y * ext * 2.0 / max(scene.viewport.y, 1.0) * out.clip.w;
    out.local_px = corner * ext;
    out.radius_px = r;
    out.color = in.color;
    return out;
}

fn disc_shade(in: PointOut) -> vec4<f32> {
    let q = in.local_px / max(in.radius_px, 1e-4);
    let nz = sqrt(max(1.0 - dot(q, q), 0.0));
    let nl = abs(dot(vec3<f32>(q.x, -q.y, nz), scene.light_ambient.xyz));
    let rgb = clamp(in.color.rgb * (0.55 + 0.45 * nl), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb * in.color.a, in.color.a);
}

@fragment
fn fs_point_1x(in: PointOut) -> @location(0) vec4<f32> {
    if (dot(in.local_px, in.local_px) > in.radius_px * in.radius_px) {
        discard;
    }
    return disc_shade(in);
}

struct PointMsaaOut {
    @location(0) color: vec4<f32>,
    @builtin(sample_mask) mask: u32,
};

@fragment
fn fs_point_msaa(in: PointOut) -> PointMsaaOut {
    let cov = clamp(in.radius_px + 0.5 - length(in.local_px), 0.0, 1.0);
    let n = u32(cov * 4.0 + 0.5);
    if (n == 0u) {
        discard;
    }
    var out: PointMsaaOut;
    out.color = disc_shade(in);
    out.mask = (1u << n) - 1u;
    return out;
}
