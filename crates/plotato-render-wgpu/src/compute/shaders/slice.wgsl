// Interactive 2D image-cube slice shader backed by an R32Float texture_2d_array LRU cache.
//
// Supports Linear (norm_kind == 0) and Log (norm_kind == 1) scalar normalization directly in
// WGSL via a 4096-entry LUT texture; all other ColorNorm variants use CPU per-plane coloring.

struct SliceUniform {
    fig_size: vec2<f32>,
    dims: vec2<f32>,
    rect_pt: vec4<f32>,
    uv_rect: vec4<f32>,
    vrange: vec4<f32>,
    layer: u32,
    norm_kind: u32,
    bilinear: u32,
    alpha: f32,
};

@group(0) @binding(0) var<uniform> su: SliceUniform;
@group(0) @binding(1) var frames: texture_2d_array<f32>;
@group(0) @binding(2) var lut_tex: texture_2d<f32>;

struct SliceOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_slice(@builtin(vertex_index) vid: u32) -> SliceOut {
    let c = vec2<f32>(f32(vid & 1u), f32((vid >> 1u) & 1u));
    let p = (su.rect_pt.xy + c * su.rect_pt.zw) / su.fig_size;
    var out: SliceOut;
    out.clip = vec4<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
    out.uv = mix(su.uv_rect.xy, su.uv_rect.zw, c);
    return out;
}

fn is_non_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7fffffffu) >= 0x7f800000u;
}

fn norm_t(v: f32) -> f32 {
    if (su.norm_kind == 1u) {
        return clamp((log(max(v, su.vrange.x)) - su.vrange.z) * su.vrange.w, 0.0, 1.0);
    }
    return clamp((v - su.vrange.x) * su.vrange.w, 0.0, 1.0);
}

@fragment
fn fs_slice(in: SliceOut) -> @location(0) vec4<f32> {
    if (any(in.uv < vec2<f32>(0.0)) || any(in.uv > vec2<f32>(1.0))) {
        discard;
    }
    let dims_i = vec2<i32>(su.dims);
    let max_i = max(dims_i - vec2<i32>(1), vec2<i32>(0));
    var v: f32 = 0.0;
    if (su.bilinear == 0u) {
        let xy = clamp(vec2<i32>(floor(in.uv * su.dims)), vec2<i32>(0), max_i);
        v = textureLoad(frames, xy, i32(su.layer), 0).r;
        if (is_non_finite(v)) {
            discard;
        }
    } else {
        let fxy = in.uv * su.dims - vec2<f32>(0.5);
        let i0 = vec2<i32>(floor(fxy));
        let frac = clamp(fxy - vec2<f32>(i0), vec2<f32>(0.0), vec2<f32>(1.0));
        let x0 = clamp(i0.x, 0, max_i.x);
        let x1 = clamp(i0.x + 1, 0, max_i.x);
        let y0 = clamp(i0.y, 0, max_i.y);
        let y1 = clamp(i0.y + 1, 0, max_i.y);

        let v00 = textureLoad(frames, vec2<i32>(x0, y0), i32(su.layer), 0).r;
        let v10 = textureLoad(frames, vec2<i32>(x1, y0), i32(su.layer), 0).r;
        let v01 = textureLoad(frames, vec2<i32>(x0, y1), i32(su.layer), 0).r;
        let v11 = textureLoad(frames, vec2<i32>(x1, y1), i32(su.layer), 0).r;

        let w00 = select((1.0 - frac.x) * (1.0 - frac.y), 0.0, is_non_finite(v00));
        let w10 = select(frac.x * (1.0 - frac.y), 0.0, is_non_finite(v10));
        let w01 = select((1.0 - frac.x) * frac.y, 0.0, is_non_finite(v01));
        let w11 = select(frac.x * frac.y, 0.0, is_non_finite(v11));
        let wsum = w00 + w10 + w01 + w11;
        if (wsum <= 0.0) {
            discard;
        }
        let s00 = select(v00, 0.0, is_non_finite(v00));
        let s10 = select(v10, 0.0, is_non_finite(v10));
        let s01 = select(v01, 0.0, is_non_finite(v01));
        let s11 = select(v11, 0.0, is_non_finite(v11));
        v = (w00 * s00 + w10 * s10 + w01 * s01 + w11 * s11) / wsum;
    }

    let lut_idx = i32(norm_t(v) * 4095.0 + 0.5);
    let c = textureLoad(lut_tex, vec2<i32>(lut_idx, 0), 0);
    let a = c.a * su.alpha;
    return vec4<f32>(c.rgb * a, a);
}
