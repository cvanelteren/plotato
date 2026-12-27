struct VolumeUniform {
    box_min: vec4<f32>,
    box_max: vec4<f32>,
    dims_step: vec4<f32>,
    window: vec4<f32>,
};

@group(1) @binding(0) var<uniform> vol: VolumeUniform;
@group(1) @binding(1) var vol_tex: texture_3d<f32>;
@group(1) @binding(2) var vol_samp: sampler;
@group(1) @binding(3) var lut_tex: texture_2d<f32>;
@group(1) @binding(4) var depth_tex: texture_depth_2d;

struct VolOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
};

@vertex
fn vs_volume(@builtin(vertex_index) vid: u32) -> VolOut {
    var idx = array<u32, 36>(
        0u, 2u, 1u, 1u, 2u, 3u,
        4u, 5u, 6u, 5u, 7u, 6u,
        0u, 1u, 4u, 1u, 5u, 4u,
        2u, 6u, 3u, 3u, 6u, 7u,
        0u, 4u, 2u, 2u, 4u, 6u,
        1u, 3u, 5u, 3u, 7u, 5u
    );
    let i = idx[vid];
    let c = vec3<f32>(f32(i & 1u), f32((i >> 1u) & 1u), f32((i >> 2u) & 1u));
    var out: VolOut;
    out.world = mix(vol.box_min.xyz, vol.box_max.xyz, c);
    out.clip = scene.view_proj * vec4<f32>(out.world, 1.0);
    return out;
}

struct SampleVal {
    u: f32,
    valid: bool,
};

fn sample_scalar(uvw: vec3<f32>) -> SampleVal {
    let raw = textureSampleLevel(vol_tex, vol_samp, uvw, 0.0);
    if (vol.box_min.w > 0.5 && vol.box_min.w < 1.5) {
        if (raw.g < 0.5) {
            return SampleVal(0.0, false);
        }
        return SampleVal((raw.r / raw.g) * vol.window.x + vol.window.y, true);
    }
    return SampleVal(raw.r * vol.window.x + vol.window.y, true);
}

fn lut(u: f32) -> vec4<f32> {
    let i = i32(clamp(u, 0.0, 1.0) * 4095.0 + 0.5);
    return textureLoad(lut_tex, vec2<i32>(i, 0), 0);
}

fn sample_color(uvw: vec3<f32>) -> vec4<f32> {
    if (vol.box_min.w > 1.5) {
        let raw = textureSampleLevel(vol_tex, vol_samp, uvw, 0.0);
        return vec4<f32>(raw.rgb, raw.a * vol.box_max.w);
    }
    let s = sample_scalar(uvw);
    if (!s.valid) {
        return vec4<f32>(0.0);
    }
    return lut(s.u);
}

struct Span {
    t0: f32,
    t1: f32,
    o: vec3<f32>,
    d: vec3<f32>,
};

fn ray_span(world: vec3<f32>, frag: vec2<f32>) -> Span {
    let persp = scene.eye_h.w > 0.5;
    let d = ray_dir_from_eye(world);
    let o = select(world - d * 4.0, scene.eye_h.xyz, persp);
    let safe_d = vec3<f32>(
        select(d.x, 1e-12, abs(d.x) < 1e-12),
        select(d.y, 1e-12, abs(d.y) < 1e-12),
        select(d.z, 1e-12, abs(d.z) < 1e-12),
    );
    let inv = 1.0 / safe_d;
    let a = (vol.box_min.xyz - o) * inv;
    let b = (vol.box_max.xyz - o) * inv;
    let lo = min(a, b);
    let hi = max(a, b);
    let t0 = max(max(max(lo.x, lo.y), lo.z), 0.0);
    var t1 = min(min(hi.x, hi.y), hi.z);
    let dims = vec2<i32>(textureDimensions(depth_tex));
    let px = clamp(vec2<i32>(frag), vec2<i32>(0), max(dims - vec2<i32>(1), vec2<i32>(0)));
    let z = textureLoad(depth_tex, px, 0);
    if (z < 1.0) {
        let ca = scene.view_proj * vec4<f32>(o, 1.0);
        let cb = scene.view_proj * vec4<f32>(d, 0.0);
        let denom = z * cb.w - cb.z;
        if (abs(denom) > 1e-12) {
            t1 = min(t1, (ca.z - z * ca.w) / denom);
        }
    }
    return Span(t0, t1, o, d);
}

@fragment
fn fs_volume_dvr(in: VolOut) -> @location(0) vec4<f32> {
    let s = ray_span(in.world, in.clip.xy);
    if (s.t1 <= s.t0) {
        return vec4<f32>(0.0);
    }
    let ds = max(vol.dims_step.w, 1e-5);
    let inv_ext = 1.0 / max(vol.box_max.xyz - vol.box_min.xyz, vec3<f32>(1e-6));
    let n = min(i32(ceil((s.t1 - s.t0) / ds)), 4096);
    var acc = vec4<f32>(0.0);
    for (var i = 0; i < n; i++) {
        let t = s.t0 + (f32(i) + 0.5) * ds;
        if (t > s.t1) {
            break;
        }
        let p = s.o + s.d * t;
        let c = sample_color((p - vol.box_min.xyz) * inv_ext);
        acc += (1.0 - acc.a) * vec4<f32>(c.rgb * c.a, c.a);
        if (acc.a > 0.99) {
            break;
        }
    }
    return acc;
}

@fragment
fn fs_volume_shaded(in: VolOut) -> @location(0) vec4<f32> {
    let s = ray_span(in.world, in.clip.xy);
    if (s.t1 <= s.t0) {
        return vec4<f32>(0.0);
    }
    let ds = max(vol.dims_step.w, 1e-5);
    let ext = max(vol.box_max.xyz - vol.box_min.xyz, vec3<f32>(1e-6));
    let h = 1.0 / max(vol.dims_step.xyz, vec3<f32>(1.0));
    let n = min(i32(ceil((s.t1 - s.t0) / ds)), 4096);
    var acc = vec4<f32>(0.0);
    for (var i = 0; i < n; i++) {
        let t = s.t0 + (f32(i) + 0.5) * ds;
        if (t > s.t1) {
            break;
        }
        let p = s.o + s.d * t;
        let uvw = (p - vol.box_min.xyz) / ext;
        let c = sample_color(uvw);
        if (c.a > 0.002) {
            let sxp = sample_scalar(uvw + vec3<f32>(h.x, 0.0, 0.0));
            let sxm = sample_scalar(uvw - vec3<f32>(h.x, 0.0, 0.0));
            let syp = sample_scalar(uvw + vec3<f32>(0.0, h.y, 0.0));
            let sym = sample_scalar(uvw - vec3<f32>(0.0, h.y, 0.0));
            let szp = sample_scalar(uvw + vec3<f32>(0.0, 0.0, h.z));
            let szm = sample_scalar(uvw - vec3<f32>(0.0, 0.0, h.z));
            let gx = select(0.0, sxp.u - sxm.u, sxp.valid && sxm.valid);
            let gy = select(0.0, syp.u - sym.u, syp.valid && sym.valid);
            let gz = select(0.0, szp.u - szm.u, szp.valid && szm.valid);
            let g = vec3<f32>(gx, gy, gz);
            let rgb = shade_studio(c.rgb, g / (ext * h), p);
            acc += (1.0 - acc.a) * vec4<f32>(rgb * c.a, c.a);
        }
        if (acc.a > 0.99) {
            break;
        }
    }
    return acc;
}

@fragment
fn fs_volume_mip(in: VolOut) -> @location(0) vec4<f32> {
    let s = ray_span(in.world, in.clip.xy);
    if (s.t1 <= s.t0) {
        return vec4<f32>(0.0);
    }
    let ds = max(vol.dims_step.w, 1e-5);
    let inv_ext = 1.0 / max(vol.box_max.xyz - vol.box_min.xyz, vec3<f32>(1e-6));
    let n = min(i32(ceil((s.t1 - s.t0) / ds)), 4096);
    var m = 0.0;
    var any_valid = false;
    for (var i = 0; i < n; i++) {
        let t = s.t0 + (f32(i) + 0.5) * ds;
        if (t > s.t1) {
            break;
        }
        let p = s.o + s.d * t;
        let uvw = (p - vol.box_min.xyz) * inv_ext;
        if (vol.box_min.w > 1.5) {
            let raw = textureSampleLevel(vol_tex, vol_samp, uvw, 0.0);
            let lum = dot(raw.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            if (!any_valid || lum > m) {
                m = lum;
                any_valid = true;
            }
        } else {
            let sv = sample_scalar(uvw);
            if (sv.valid && (!any_valid || sv.u > m)) {
                m = sv.u;
                any_valid = true;
            }
        }
    }
    if (!any_valid) {
        return vec4<f32>(0.0);
    }
    let c = lut(m);
    return vec4<f32>(c.rgb * c.a, c.a);
}
