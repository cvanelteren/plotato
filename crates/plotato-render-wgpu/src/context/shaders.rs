//! WGSL shaders for 2D geometry, instanced SDF markers, 3D meshes, globes, and textured quads.

pub(super) const SHADER_2D_WGSL: &str = r#"
struct Uniforms2D {
    fig_size: vec2<f32>,
    _pad: vec2<f32>,
    scale: vec2<f32>,
    offset: vec2<f32>,
};

@group(0) @binding(0)
var<uniform> u2d: Uniforms2D;

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let w = max(u2d.fig_size.x, 1e-6);
    let h = max(u2d.fig_size.y, 1e-6);
    let pt = in.pos * u2d.scale + u2d.offset;
    let ndc_x = (pt.x / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (pt.y / h) * 2.0;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

pub(super) const SHADER_MARKERS_WGSL: &str = r#"
struct Uniforms2D {
    fig_size: vec2<f32>,
    _pad: vec2<f32>,
    scale: vec2<f32>,
    offset: vec2<f32>,
};

@group(0) @binding(0)
var<uniform> u2d: Uniforms2D;

struct VsIn {
    @location(0) quad_pos: vec2<f32>,
    @location(1) cx: f32,
    @location(2) cy: f32,
    @location(3) radius: f32,
    @location(4) shape_id: u32,
    @location(5) fill_color: vec4<f32>,
    @location(6) edge_color: vec4<f32>,
    @location(7) edge_width: f32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_pt: vec2<f32>,
    @location(1) @interpolate(flat) radius: f32,
    @location(2) @interpolate(flat) shape_id: u32,
    @location(3) @interpolate(flat) fill_color: vec4<f32>,
    @location(4) @interpolate(flat) edge_color: vec4<f32>,
    @location(5) @interpolate(flat) edge_width: f32,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let r = max(in.radius, 0.0);
    let ew = max(in.edge_width, 0.0);
    let extent = select(0.0, r * 1.35 + ew * 0.5 + max(r * 0.25, 1.5), r > 0.0);
    let local_pt = in.quad_pos * extent;
    let center_pt = vec2<f32>(in.cx, in.cy) * u2d.scale + u2d.offset;
    let world_pt = center_pt + local_pt;

    let w = max(u2d.fig_size.x, 1e-6);
    let h = max(u2d.fig_size.y, 1e-6);
    let ndc_x = (world_pt.x / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (world_pt.y / h) * 2.0;

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.local_pt = local_pt;
    out.radius = r;
    out.shape_id = in.shape_id;
    out.fill_color = in.fill_color;
    out.edge_color = in.edge_color;
    out.edge_width = ew;
    return out;
}

fn sd_box(p: vec2<f32>, b: vec2<f32>) -> f32 {
    let d = abs(p) - b;
    return length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0);
}

fn sd_triangle(p: vec2<f32>, p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>) -> f32 {
    let e0 = p1 - p0;
    let e1 = p2 - p1;
    let e2 = p0 - p2;
    let v0 = p - p0;
    let v1 = p - p1;
    let v2 = p - p2;
    let pq0 = v0 - e0 * clamp(dot(v0, e0) / max(dot(e0, e0), 1e-12), 0.0, 1.0);
    let pq1 = v1 - e1 * clamp(dot(v1, e1) / max(dot(e1, e1), 1e-12), 0.0, 1.0);
    let pq2 = v2 - e2 * clamp(dot(v2, e2) / max(dot(e2, e2), 1e-12), 0.0, 1.0);
    let s = sign(e0.x * e2.y - e0.y * e2.x);
    let d = min(
        min(
            vec2<f32>(dot(pq0, pq0), s * (v0.x * e0.y - v0.y * e0.x)),
            vec2<f32>(dot(pq1, pq1), s * (v1.x * e1.y - v1.y * e1.x))
        ),
        vec2<f32>(dot(pq2, pq2), s * (v2.x * e2.y - v2.y * e2.x))
    );
    return -sqrt(d.x) * sign(d.y);
}

fn sd_star5(p_in: vec2<f32>, r: f32, rf: f32) -> f32 {
    let k1 = vec2<f32>(0.809016994375, -0.587785252292);
    let k2 = vec2<f32>(-k1.x, k1.y);
    var p = vec2<f32>(abs(p_in.x), -p_in.y);
    p -= 2.0 * max(dot(k1, p), 0.0) * k1;
    p -= 2.0 * max(dot(k2, p), 0.0) * k2;
    p.x = abs(p.x);
    p.y -= r;
    let ba = rf * vec2<f32>(-k1.y, k1.x) - vec2<f32>(0.0, 1.0);
    let h = clamp(dot(p, ba) / dot(ba, ba), 0.0, r);
    return length(p - ba * h) * sign(p.y * ba.x - p.x * ba.y);
}

fn sd_pointy_hexagon(p_in: vec2<f32>, apothem: f32) -> f32 {
    let k = vec3<f32>(-0.866025404, 0.5, 0.577350269);
    var p = abs(p_in.yx);
    p -= 2.0 * min(dot(k.xy, p), 0.0) * k.xy;
    p -= vec2<f32>(clamp(p.x, -k.z * apothem, k.z * apothem), apothem);
    return length(p) * sign(p.y);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Call fwidth in uniform control flow before branching on shape_id or discarding.
    let px_size_pt = max(fwidth(in.local_pt.x), fwidth(in.local_pt.y));
    let aa = max(px_size_pt * 0.75, 1e-4);

    if (in.radius <= 0.0) {
        discard;
    }

    let p = in.local_pt;
    let r = in.radius;
    var sd = 1e6;
    var sd_ring = 1e6;
    var use_custom_ring = false;
    var stroke_only = false;

    switch (in.shape_id) {
        case 0u: {
            // Circle
            sd = length(p) - r;
        }
        case 1u: {
            // Square
            sd = sd_box(p, vec2<f32>(0.875 * r));
        }
        case 2u: {
            // Diamond
            let rd = r * 1.12 * 0.70710678;
            let q = vec2<f32>(p.x + p.y, p.x - p.y) * 0.70710678;
            sd = sd_box(q, vec2<f32>(rd));
        }
        case 3u: {
            // TriangleUp (+y down in canvas space)
            let rt = r * 1.15;
            let dx = rt * 0.8660254;
            let dy_bot = rt * 0.55;
            sd = sd_triangle(p, vec2<f32>(0.0, -rt), vec2<f32>(dx, dy_bot), vec2<f32>(-dx, dy_bot));
        }
        case 4u: {
            // TriangleDown
            let rt = r * 1.15;
            let dx = rt * 0.8660254;
            let dy_top = rt * 0.55;
            sd = sd_triangle(p, vec2<f32>(0.0, rt), vec2<f32>(dx, -dy_top), vec2<f32>(-dx, -dy_top));
        }
        case 5u: {
            // Plus
            let sw_half = 0.5 * max(max(r * 0.45, in.edge_width), 0.8);
            sd = min(sd_box(p, vec2<f32>(r, sw_half)), sd_box(p, vec2<f32>(sw_half, r)));
            stroke_only = true;
        }
        case 6u: {
            // Cross
            let sw_half = 0.5 * max(max(r * 0.45, in.edge_width), 0.8);
            let arm_half = r * 0.78 * 1.41421356;
            let q = vec2<f32>(p.x + p.y, p.x - p.y) * 0.70710678;
            sd = min(sd_box(q, vec2<f32>(arm_half, sw_half)), sd_box(q, vec2<f32>(sw_half, arm_half)));
            stroke_only = true;
        }
        case 7u: {
            // Star (5-pointed)
            sd = sd_star5(p, r * 1.2, 0.4);
        }
        case 8u: {
            // Hexagon (pointy-top)
            let apothem = r * 1.08 * 0.8660254;
            sd = sd_pointy_hexagon(p, apothem);
        }
        case 9u: {
            // HalfCircleLeft: left semicircle filled + full circle outline ring
            let sd_circle = length(p) - r;
            sd = max(sd_circle, p.x);
            sd_ring = sd_circle;
            use_custom_ring = true;
        }
        case 10u: {
            // HLine ("_")
            let sw_half = 0.5 * max(max(r * 0.45, in.edge_width), 0.8);
            sd = sd_box(p, vec2<f32>(r, sw_half));
            stroke_only = true;
        }
        case 11u: {
            // VLine ("|")
            let sw_half = 0.5 * max(max(r * 0.45, in.edge_width), 0.8);
            sd = sd_box(p, vec2<f32>(sw_half, r));
            stroke_only = true;
        }
        default: {
            sd = length(p) - r;
        }
    }

    if (stroke_only) {
        let col = select(in.edge_color, in.fill_color, in.fill_color.a > 0.0);
        let cov = (1.0 - smoothstep(-aa, aa, sd)) * col.a;
        if (cov <= 1e-5) {
            discard;
        }
        return vec4<f32>(col.rgb, cov);
    }

    let fill_cov = (1.0 - smoothstep(-aa, aa, sd)) * in.fill_color.a;
    var ring_cov = 0.0;
    if (in.edge_width > 0.0 && in.edge_color.a > 0.0) {
        let r_sd = select(sd, sd_ring, use_custom_ring);
        let hw = 0.5 * in.edge_width;
        let cov_outer = 1.0 - smoothstep(-aa, aa, r_sd - hw);
        let cov_inner = 1.0 - smoothstep(-aa, aa, r_sd + hw);
        ring_cov = clamp(cov_outer - cov_inner, 0.0, 1.0) * in.edge_color.a;
    }

    let out_a = ring_cov + fill_cov * (1.0 - ring_cov);
    if (out_a <= 1e-5) {
        discard;
    }
    let out_rgb = (in.edge_color.rgb * ring_cov + in.fill_color.rgb * fill_cov * (1.0 - ring_cov)) / out_a;
    return vec4<f32>(out_rgb, out_a);
}
"#;

pub(super) const SHADER_3D_WGSL: &str = r#"
struct Uniforms3D {
    view_proj: mat4x4<f32>,
    light_dir: vec3<f32>,
    _pad: f32,
};

@group(0) @binding(0)
var<uniform> u3d: Uniforms3D;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = u3d.view_proj * vec4<f32>(in.pos, 1.0);
    out.normal = in.normal;
    out.color = in.color;
    return out;
}

@fragment
fn fs_lit(in: VsOut) -> @location(0) vec4<f32> {
    let n_len = length(in.normal);
    var factor = 1.0;
    if (n_len > 1e-5) {
        let n = in.normal / n_len;
        let l = normalize(u3d.light_dir);
        factor = 0.45 + 0.55 * abs(dot(n, l));
    }
    let rgb = clamp(in.color.rgb * factor, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb, in.color.a);
}

@fragment
fn fs_unlit(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

pub(super) const SHADER_GLOBE_WGSL: &str = r#"
struct UniformsGlobe {
    view_proj: mat4x4<f32>,
    light_dir: vec4<f32>,
    ocean_color: vec4<f32>,
    land_color: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> ug: UniformsGlobe;

@group(0) @binding(1)
var land_mask_tex: texture_2d<f32>;

@group(0) @binding(2)
var land_mask_sampler: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_normal: vec3<f32>,
};

const PI: f32 = 3.14159265358979323846;

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = ug.view_proj * vec4<f32>(in.pos, 1.0);
    out.local_normal = normalize(in.pos);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.local_normal);
    let lon = atan2(n.y, n.x);
    let lat = asin(clamp(n.z, -1.0, 1.0));
    let u = lon / (2.0 * PI) + 0.5;
    let v = 0.5 - lat / PI;

    let mask = textureSampleLevel(land_mask_tex, land_mask_sampler, vec2<f32>(u, v), 0.0).r;
    let base_col = mix(ug.ocean_color, ug.land_color, mask);

    let light = normalize(ug.light_dir.xyz);
    let shade = 0.88 + 0.12 * max(dot(n, light), 0.0);
    let rgb = clamp(base_col.rgb * shade, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb, base_col.a);
}
"#;

pub(super) const SHADER_IMAGE_WGSL: &str = r#"
struct UniformsImage {
    fig_size: vec2<f32>,
    rot_cos_sin: vec2<f32>,
    rect_pt: vec4<f32>,
    uv_rect: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> ui: UniformsImage;

@group(0) @binding(1)
var img_tex: texture_2d<f32>;

@group(0) @binding(2)
var img_sampler: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vid];
    let cx = ui.rect_pt.x + 0.5 * ui.rect_pt.z;
    let cy = ui.rect_pt.y + 0.5 * ui.rect_pt.w;
    let lx = (c.x - 0.5) * ui.rect_pt.z;
    let ly = (c.y - 0.5) * ui.rect_pt.w;
    let cs = ui.rot_cos_sin.x;
    let sn = ui.rot_cos_sin.y;
    let px = cx + lx * cs + ly * sn;
    let py = cy - lx * sn + ly * cs;
    let w = max(ui.fig_size.x, 1e-6);
    let h = max(ui.fig_size.y, 1e-6);
    var out: VsOut;
    out.clip_pos = vec4<f32>((px / w) * 2.0 - 1.0, 1.0 - (py / h) * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(
        mix(ui.uv_rect.x, ui.uv_rect.z, c.x),
        mix(ui.uv_rect.y, ui.uv_rect.w, c.y),
    );
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(img_tex, img_sampler, in.uv);
}
"#;
