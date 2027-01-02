//! GPU vertex layouts, shader uniforms, render-target caches, and readback helpers.

use std::collections::VecDeque;

use bytemuck::{Pod, Zeroable};
use plotato_style::MarkerShape;

use crate::WgpuError;

pub(crate) const MSAA_SAMPLE_COUNT: u32 = 4;
pub(crate) const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub(crate) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Unit quad vertex for instanced marker rendering.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct QuadVertex {
    pub pos: [f32; 2],
}

impl QuadVertex {
    pub(super) const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 0,
            shader_location: 0,
        }],
    };
}

pub(super) const UNIT_QUAD_VERTICES: [QuadVertex; 6] = [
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

/// Map a [`MarkerShape`] to its WGSL SDF shape identifier (`0..=11`).
#[inline]
pub(crate) fn marker_shape_id(shape: MarkerShape) -> Option<u32> {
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
        MarkerShape::HalfCircleLeft => Some(9),
        MarkerShape::HLine => Some(10),
        MarkerShape::VLine => Some(11),
        MarkerShape::XFilled
        | MarkerShape::PlusFilled
        | MarkerShape::TriangleRight
        | MarkerShape::TriangleLeft
        | MarkerShape::Pentagon
        | MarkerShape::Point
        | MarkerShape::Pixel
        | MarkerShape::TriDown
        | MarkerShape::TriUp
        | MarkerShape::TriLeft
        | MarkerShape::TriRight
        | MarkerShape::Octagon => None,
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

/// 2D shader uniform converting point coordinates to WebGPU NDC, with optional per-axes
/// affine pan/zoom transform (`pt_out = pt_in * scale + offset`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Uniforms2D {
    pub fig_size: [f32; 2],
    pub _pad: [f32; 2],
    pub scale: [f32; 2],
    pub offset: [f32; 2],
}

impl Uniforms2D {
    #[inline]
    pub(crate) fn identity(fig_w: f64, fig_h: f64) -> Self {
        Self {
            fig_size: [fig_w as f32, fig_h as f32],
            _pad: [0.0, 0.0],
            scale: [1.0, 1.0],
            offset: [0.0, 0.0],
        }
    }

    #[inline]
    pub(crate) fn with_affine(fig_w: f64, fig_h: f64, scale: [f32; 2], offset: [f32; 2]) -> Self {
        Self {
            fig_size: [fig_w as f32, fig_h as f32],
            _pad: [0.0, 0.0],
            scale,
            offset,
        }
    }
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
pub(crate) struct Uniforms3D {
    pub view_proj: [[f32; 4]; 4],
    pub light_dir: [f32; 3],
    pub _pad: f32,
}

/// 2D textured image quad uniform in typographic point (`pt`) coordinates.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct UniformsImage {
    pub fig_size: [f32; 2],
    /// `[cos(theta), sin(theta)]` for CCW rotation around `rect_pt` center (`[1.0, 0.0]` = unrotated).
    pub rot_cos_sin: [f32; 2],
    pub rect_pt: [f32; 4], // [x, y, w, h]
    pub uv_rect: [f32; 4], // [u0, v0, u1, v1]
}

/// Globe 3D shader uniform containing `view_proj`, directional light vector, and ocean/land colors.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct UniformsGlobe {
    pub view_proj: [[f32; 4]; 4],
    pub light_dir: [f32; 4],
    pub ocean_color: [f32; 4],
    pub land_color: [f32; 4],
}

/// Cached RGBA8 GPU texture for 2D `imshow` / uniform `pcolormesh` quads.
pub struct CachedImageTexture {
    pub key: u64,
    pub width: u32,
    pub height: u32,
    pub _texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

/// Reusable offscreen render target bundle (color, optional MSAA, depth, and readback buffer).
pub struct CachedRenderTargets {
    pub width_px: u32,
    pub height_px: u32,
    pub msaa: bool,
    pub padded_bpr: u32,
    pub depth_gen: u64,
    pub msaa_tex: Option<wgpu::Texture>,
    pub msaa_view: Option<wgpu::TextureView>,
    pub output_tex: wgpu::Texture,
    pub output_view: wgpu::TextureView,
    pub depth_tex: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
    pub staging_buf: wgpu::Buffer,
}

/// Bounded LRU pool of reusable offscreen [`CachedRenderTargets`] keyed by
/// `(width_px, height_px, msaa)`.
pub(crate) struct RenderTargetPool {
    entries: VecDeque<CachedRenderTargets>,
    capacity: usize,
}

impl RenderTargetPool {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(capacity),
            capacity: capacity.max(1),
        }
    }

    pub(crate) fn acquire_or_create<F>(
        &mut self,
        width_px: u32,
        height_px: u32,
        msaa: bool,
        create: F,
    ) -> Result<&CachedRenderTargets, WgpuError>
    where
        F: FnOnce(u32, u32, bool) -> Result<CachedRenderTargets, WgpuError>,
    {
        if let Some(pos) = self
            .entries
            .iter()
            .position(|rt| rt.width_px == width_px && rt.height_px == height_px && rt.msaa == msaa)
        {
            if pos + 1 != self.entries.len()
                && let Some(entry) = self.entries.remove(pos)
            {
                self.entries.push_back(entry);
            }
        } else {
            while self.entries.len() >= self.capacity {
                self.entries.pop_front();
            }
            let created = create(width_px, height_px, msaa)?;
            self.entries.push_back(created);
        }
        self.entries.back().ok_or_else(|| {
            WgpuError::Device("render target pool empty after initialization".to_string())
        })
    }
}

/// Persistent GPU buffer that grows on demand and uploads via `queue.write_buffer`.
pub(crate) struct GrowingGpuBuffer {
    buf: Option<wgpu::Buffer>,
    capacity: u64,
    usage: wgpu::BufferUsages,
    label: &'static str,
}

impl GrowingGpuBuffer {
    pub(crate) const fn new(usage: wgpu::BufferUsages, label: &'static str) -> Self {
        Self {
            buf: None,
            capacity: 0,
            usage,
            label,
        }
    }

    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: &[u8],
    ) -> Option<&wgpu::Buffer> {
        if bytes.is_empty() {
            return None;
        }
        let needed = (bytes.len() as u64).next_multiple_of(4).max(4);
        if self.buf.is_none() || self.capacity < needed {
            let cap = needed.next_power_of_two().max(4096);
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: cap,
                usage: self.usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.buf = Some(buf);
            self.capacity = cap;
        }
        if let Some(buf) = self.buf.as_ref() {
            queue.write_buffer(buf, 0, bytes);
            Some(buf)
        } else {
            None
        }
    }
}

/// Reusable per-frame GPU vertex/index/instance/uniform buffers shared across headless renders.
pub(crate) struct FrameBufferPool {
    pub vbuf_2d: GrowingGpuBuffer,
    pub ibuf_2d: GrowingGpuBuffer,
    pub inst_buf: GrowingGpuBuffer,
    pub vbuf_3d: GrowingGpuBuffer,
    pub ibuf_3d: GrowingGpuBuffer,
    pub ubuf_2d: wgpu::Buffer,
    pub bg_2d: wgpu::BindGroup,
}

/// Compiled pipeline bundle for either 1x or 4x MSAA rendering.
pub struct PipelineSet {
    pub pipeline_2d: wgpu::RenderPipeline,
    pub pipeline_markers: wgpu::RenderPipeline,
    pub pipeline_image: wgpu::RenderPipeline,
    pub pipeline_3d_solid: wgpu::RenderPipeline,
    pub pipeline_3d_translucent: wgpu::RenderPipeline,
    pub pipeline_3d_line: wgpu::RenderPipeline,
    pub pipeline_3d_back_solid: wgpu::RenderPipeline,
    pub pipeline_3d_back_line: wgpu::RenderPipeline,
    pub pipeline_globe: wgpu::RenderPipeline,
}

/// Compute aligned row stride, unpadded row bytes, staging buffer byte size, and packed RGBA8
/// pixel buffer size using checked 64-bit / `usize` arithmetic to prevent `u32` overflow on
/// high-resolution canvases.
pub(crate) fn compute_readback_layout(
    width_px: u32,
    height_px: u32,
) -> Result<(u32, usize, u64, usize), WgpuError> {
    let unpadded_bpr_u64 = u64::from(width_px) * 4;
    let align = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let padded_bpr_u64 = unpadded_bpr_u64
        .div_ceil(align)
        .checked_mul(align)
        .ok_or_else(|| {
            WgpuError::Device(format!(
                "padded bytes-per-row overflow for width {width_px}"
            ))
        })?;
    let padded_bpr = u32::try_from(padded_bpr_u64).map_err(|_| {
        WgpuError::Device(format!(
            "padded bytes-per-row ({padded_bpr_u64}) exceeds u32::MAX for width {width_px}"
        ))
    })?;
    let unpadded_bpr = usize::try_from(unpadded_bpr_u64).map_err(|_| {
        WgpuError::Device(format!(
            "unpadded bytes-per-row ({unpadded_bpr_u64}) exceeds usize::MAX"
        ))
    })?;
    let readback_size = padded_bpr_u64
        .checked_mul(u64::from(height_px))
        .ok_or_else(|| {
            WgpuError::Device(format!(
                "staging readback buffer size overflow for {width_px}x{height_px}"
            ))
        })?;
    let pixel_bytes_u64 = unpadded_bpr_u64
        .checked_mul(u64::from(height_px))
        .ok_or_else(|| {
            WgpuError::Device(format!(
                "pixel buffer size overflow for {width_px}x{height_px}"
            ))
        })?;
    let pixel_bytes = usize::try_from(pixel_bytes_u64).map_err(|_| {
        WgpuError::Device(format!(
            "pixel buffer size ({pixel_bytes_u64}) exceeds usize::MAX for {width_px}x{height_px}"
        ))
    })?;
    Ok((padded_bpr, unpadded_bpr, readback_size, pixel_bytes))
}

/// RAII guard that guarantees `staging_buf.unmap()` runs on every exit path (including early
/// error returns or panics) so cached [`CachedRenderTargets`] are never left mapped and poisoned.
pub(crate) struct BufferUnmapGuard<'a> {
    buffer: &'a wgpu::Buffer,
}

impl<'a> BufferUnmapGuard<'a> {
    #[inline]
    pub(crate) fn new(buffer: &'a wgpu::Buffer) -> Self {
        Self { buffer }
    }
}

impl Drop for BufferUnmapGuard<'_> {
    fn drop(&mut self) {
        self.buffer.unmap();
    }
}
