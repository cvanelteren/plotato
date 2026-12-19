//! Cached `wgpu` device, queue, WGSL shaders, and 1x / 4x-MSAA render pipelines.

use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use megaplot_style::MarkerShape;
use wgpu::util::DeviceExt as _;

use crate::WgpuError;

pub const MSAA_SAMPLE_COUNT: u32 = 4;
pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Unit quad vertex for instanced marker rendering.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct QuadVertex {
    pub pos: [f32; 2],
}

impl QuadVertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 0,
            shader_location: 0,
        }],
    };
}

const UNIT_QUAD_VERTICES: [QuadVertex; 6] = [
    QuadVertex { pos: [-1.0, -1.0] },
    QuadVertex { pos: [1.0, -1.0] },
    QuadVertex { pos: [1.0, 1.0] },
    QuadVertex { pos: [-1.0, -1.0] },
    QuadVertex { pos: [1.0, 1.0] },
    QuadVertex { pos: [-1.0, 1.0] },
];

/// GPU-instanced analytical SDF marker instance in typographic points (`pt`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MarkerInstance {
    pub cx: f32,
    pub cy: f32,
    pub radius: f32,
    pub shape_id: u32,
    pub fill_color: [f32; 4],
    pub edge_color: [f32; 4],
    pub edge_width: f32,
}

impl MarkerInstance {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: 0,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: 4,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: 8,
                shader_location: 3,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32,
                offset: 12,
                shader_location: 4,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 16,
                shader_location: 5,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 32,
                shader_location: 6,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: 48,
                shader_location: 7,
            },
        ],
    };
}

/// Map a [`MarkerShape`] to its WGSL SDF shape identifier (`0..=8`).
#[inline]
pub fn marker_shape_id(shape: MarkerShape) -> Option<u32> {
    match shape {
        MarkerShape::None => None,
        MarkerShape::Circle => Some(0),
        MarkerShape::Square => Some(1),
        MarkerShape::Diamond => Some(2),
        MarkerShape::TriangleUp => Some(3),
        MarkerShape::TriangleDown => Some(4),
        MarkerShape::Plus => Some(5),
        MarkerShape::Cross => Some(6),
        MarkerShape::Star => Some(7),
        MarkerShape::Hexagon => Some(8),
    }
}

/// 2D GPU vertex in typographic point (`pt`) coordinates (top-left origin, `+y` down).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex2D {
    pub pos: [f32; 2],
    pub color: [f32; 4],
}

impl Vertex2D {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 8,
                shader_location: 1,
            },
        ],
    };
}

/// 2D shader uniform converting point coordinates to WebGPU NDC.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Uniforms2D {
    pub fig_size: [f32; 2],
    pub _pad: [f32; 2],
}

/// 3D GPU vertex in normalized `[-0.5, 0.5]^3` right-handed world space.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex3D {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

impl Vertex3D {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 24,
                shader_location: 2,
            },
        ],
    };
}

/// 3D shader uniform containing `view_proj` and directional light vector.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Uniforms3D {
    pub view_proj: [[f32; 4]; 4],
    pub light_dir: [f32; 3],
    pub _pad: f32,
}

/// Globe 3D shader uniform containing `view_proj`, directional light vector, and ocean/land colors.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct UniformsGlobe {
    pub view_proj: [[f32; 4]; 4],
    pub light_dir: [f32; 4],
    pub ocean_color: [f32; 4],
    pub land_color: [f32; 4],
}

const SHADER_2D_WGSL: &str = r#"
struct Uniforms2D {
    fig_size: vec2<f32>,
    _pad: vec2<f32>,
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
    let ndc_x = (in.pos.x / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.pos.y / h) * 2.0;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

const SHADER_MARKERS_WGSL: &str = r#"
struct Uniforms2D {
    fig_size: vec2<f32>,
    _pad: vec2<f32>,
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
    let world_pt = vec2<f32>(in.cx, in.cy) + local_pt;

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
        let hw = 0.5 * in.edge_width;
        let cov_outer = 1.0 - smoothstep(-aa, aa, sd - hw);
        let cov_inner = 1.0 - smoothstep(-aa, aa, sd + hw);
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

const SHADER_3D_WGSL: &str = r#"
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

const SHADER_GLOBE_WGSL: &str = r#"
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

    let mask = textureSample(land_mask_tex, land_mask_sampler, vec2<f32>(u, v)).r;
    let base_col = mix(ug.ocean_color, ug.land_color, mask);

    let light = normalize(ug.light_dir.xyz);
    let shade = 0.86 + 0.14 * max(dot(n, light), 0.0);
    let rgb = clamp(base_col.rgb * shade, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb, base_col.a);
}
"#;

/// Compiled pipeline bundle for either 1x or 4x MSAA rendering.
pub struct PipelineSet {
    pub pipeline_2d: wgpu::RenderPipeline,
    pub pipeline_markers: wgpu::RenderPipeline,
    pub pipeline_3d_solid: wgpu::RenderPipeline,
    pub pipeline_3d_line: wgpu::RenderPipeline,
    pub pipeline_3d_back_solid: wgpu::RenderPipeline,
    pub pipeline_3d_back_line: wgpu::RenderPipeline,
    pub pipeline_globe: wgpu::RenderPipeline,
}

/// Shared, lazily initialized `wgpu` instance, adapter, device, queue, and compiled pipelines.
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub bind_group_layout_2d: wgpu::BindGroupLayout,
    pub bind_group_layout_3d: wgpu::BindGroupLayout,
    pub bind_group_layout_globe: wgpu::BindGroupLayout,
    pub land_mask_texture: wgpu::Texture,
    pub land_mask_view: wgpu::TextureView,
    pub land_mask_sampler: wgpu::Sampler,
    pub quad_vbuf: wgpu::Buffer,
    pub pipelines_1x: PipelineSet,
    pub pipelines_msaa: PipelineSet,
}

static SHARED_CONTEXT: OnceLock<Result<GpuContext, String>> = OnceLock::new();

impl GpuContext {
    /// Return the shared lazily initialized GPU context.
    pub fn shared() -> Result<&'static GpuContext, WgpuError> {
        let res = SHARED_CONTEXT.get_or_init(|| Self::init().map_err(|e| e.to_string()));
        match res {
            Ok(ctx) => Ok(ctx),
            Err(msg) => {
                if msg.contains("no suitable GPU adapter") {
                    Err(WgpuError::NoAdapter)
                } else {
                    Err(WgpuError::Device(msg.clone()))
                }
            }
        }
    }

    #[inline]
    pub fn pipelines(&self, msaa: bool) -> &PipelineSet {
        if msaa {
            &self.pipelines_msaa
        } else {
            &self.pipelines_1x
        }
    }

    fn init() -> Result<Self, WgpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());

        let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        })) {
            Ok(adapter) => adapter,
            Err(_) => pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: true,
                compatible_surface: None,
                apply_limit_buckets: false,
            }))
            .map_err(|_| WgpuError::NoAdapter)?,
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("megaplot-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .map_err(|e| WgpuError::Device(format!("request_device failed: {e}")))?;

        let bind_group_layout_2d =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("megaplot-2d-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<Uniforms2D>() as u64,
                        ),
                    },
                    count: None,
                }],
            });

        let bind_group_layout_3d =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("megaplot-3d-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<Uniforms3D>() as u64,
                        ),
                    },
                    count: None,
                }],
            });

        let bind_group_layout_globe =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("megaplot-globe-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(
                                std::mem::size_of::<UniformsGlobe>() as u64,
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        const LAND_MASK_W: u32 = 2048;
        const LAND_MASK_H: u32 = 1024;
        let land_mask_bytes =
            megaplot_geo::land_mask_equirectangular(LAND_MASK_W as usize, LAND_MASK_H as usize);
        let land_mask_texture = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("megaplot-globe-land-mask"),
                size: wgpu::Extent3d {
                    width: LAND_MASK_W,
                    height: LAND_MASK_H,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &land_mask_bytes,
        );
        let land_mask_view =
            land_mask_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let land_mask_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("megaplot-globe-land-mask-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let shader_2d = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("megaplot-2d-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_2D_WGSL.into()),
        });
        let shader_markers = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("megaplot-markers-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_MARKERS_WGSL.into()),
        });
        let shader_3d = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("megaplot-3d-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_3D_WGSL.into()),
        });
        let shader_globe = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("megaplot-globe-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_GLOBE_WGSL.into()),
        });

        let pipeline_layout_2d = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("megaplot-2d-pl"),
            bind_group_layouts: &[Some(&bind_group_layout_2d)],
            immediate_size: 0,
        });
        let pipeline_layout_3d = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("megaplot-3d-pl"),
            bind_group_layouts: &[Some(&bind_group_layout_3d)],
            immediate_size: 0,
        });
        let pipeline_layout_globe =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("megaplot-globe-pl"),
                bind_group_layouts: &[Some(&bind_group_layout_globe)],
                immediate_size: 0,
            });

        let quad_vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("megaplot-marker-quad-vbuf"),
            contents: bytemuck::cast_slice(&UNIT_QUAD_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let pipelines_1x = create_pipeline_set(
            &device,
            &pipeline_layout_2d,
            &pipeline_layout_3d,
            &pipeline_layout_globe,
            &shader_2d,
            &shader_markers,
            &shader_3d,
            &shader_globe,
            1,
        );
        let pipelines_msaa = create_pipeline_set(
            &device,
            &pipeline_layout_2d,
            &pipeline_layout_3d,
            &pipeline_layout_globe,
            &shader_2d,
            &shader_markers,
            &shader_3d,
            &shader_globe,
            MSAA_SAMPLE_COUNT,
        );

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            bind_group_layout_2d,
            bind_group_layout_3d,
            bind_group_layout_globe,
            land_mask_texture,
            land_mask_view,
            land_mask_sampler,
            quad_vbuf,
            pipelines_1x,
            pipelines_msaa,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn create_pipeline_set(
    device: &wgpu::Device,
    pipeline_layout_2d: &wgpu::PipelineLayout,
    pipeline_layout_3d: &wgpu::PipelineLayout,
    pipeline_layout_globe: &wgpu::PipelineLayout,
    shader_2d: &wgpu::ShaderModule,
    shader_markers: &wgpu::ShaderModule,
    shader_3d: &wgpu::ShaderModule,
    shader_globe: &wgpu::ShaderModule,
    sample_count: u32,
) -> PipelineSet {
    let color_target = [Some(wgpu::ColorTargetState {
        format: COLOR_FORMAT,
        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
        write_mask: wgpu::ColorWrites::ALL,
    })];

    let multisample = wgpu::MultisampleState {
        count: sample_count,
        mask: !0,
        alpha_to_coverage_enabled: false,
    };

    let pipeline_2d = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("megaplot-2d-pipeline"),
        layout: Some(pipeline_layout_2d),
        vertex: wgpu::VertexState {
            module: shader_2d,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(Vertex2D::LAYOUT)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: shader_2d,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &color_target,
        }),
        multiview_mask: None,
        cache: None,
    });

    let pipeline_markers = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("megaplot-markers-pipeline"),
        layout: Some(pipeline_layout_2d),
        vertex: wgpu::VertexState {
            module: shader_markers,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(QuadVertex::LAYOUT), Some(MarkerInstance::LAYOUT)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: shader_markers,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &color_target,
        }),
        multiview_mask: None,
        cache: None,
    });

    let pipeline_3d_solid = create_3d_pipeline(
        device,
        pipeline_layout_3d,
        shader_3d,
        "megaplot-3d-solid",
        "fs_lit",
        wgpu::PrimitiveTopology::TriangleList,
        true,
        wgpu::CompareFunction::LessEqual,
        &color_target,
        multisample,
    );

    let pipeline_3d_line = create_3d_pipeline(
        device,
        pipeline_layout_3d,
        shader_3d,
        "megaplot-3d-line",
        "fs_unlit",
        wgpu::PrimitiveTopology::LineList,
        true,
        wgpu::CompareFunction::LessEqual,
        &color_target,
        multisample,
    );

    let pipeline_3d_back_solid = create_3d_pipeline(
        device,
        pipeline_layout_3d,
        shader_3d,
        "megaplot-3d-back-solid",
        "fs_unlit",
        wgpu::PrimitiveTopology::TriangleList,
        false,
        wgpu::CompareFunction::LessEqual,
        &color_target,
        multisample,
    );

    let pipeline_3d_back_line = create_3d_pipeline(
        device,
        pipeline_layout_3d,
        shader_3d,
        "megaplot-3d-back-line",
        "fs_unlit",
        wgpu::PrimitiveTopology::LineList,
        false,
        wgpu::CompareFunction::LessEqual,
        &color_target,
        multisample,
    );

    let pipeline_globe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("megaplot-globe-pipeline"),
        layout: Some(pipeline_layout_globe),
        vertex: wgpu::VertexState {
            module: shader_globe,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(Vertex3D::LAYOUT)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: shader_globe,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &color_target,
        }),
        multiview_mask: None,
        cache: None,
    });

    PipelineSet {
        pipeline_2d,
        pipeline_markers,
        pipeline_3d_solid,
        pipeline_3d_line,
        pipeline_3d_back_solid,
        pipeline_3d_back_line,
        pipeline_globe,
    }
}

#[allow(clippy::too_many_arguments)]
fn create_3d_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    label: &str,
    frag_entry: &str,
    topology: wgpu::PrimitiveTopology,
    depth_write_enabled: bool,
    depth_compare: wgpu::CompareFunction,
    color_target: &[Option<wgpu::ColorTargetState>],
    multisample: wgpu::MultisampleState,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(Vertex3D::LAYOUT)],
        },
        primitive: wgpu::PrimitiveState {
            topology,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(depth_write_enabled),
            depth_compare: Some(depth_compare),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample,
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(frag_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: color_target,
        }),
        multiview_mask: None,
        cache: None,
    })
}
