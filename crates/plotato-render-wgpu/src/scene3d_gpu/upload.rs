//! Compact GPU vertex/instance/uniform layouts and 32 MiB chunked buffer upload utilities.

use std::ops::Range;

use bytemuck::{Pod, Zeroable};

use crate::WgpuError;

/// Maximum single write size (`32 MiB`) for chunked GPU buffer uploads.
pub(crate) const UPLOAD_CHUNK_BYTES: usize = 32 * 1024 * 1024;

/// Build device limits raising `max_buffer_size` and `max_storage_buffer_binding_size`
/// up to 1 GiB when the adapter supports it.
pub(crate) fn requested_device_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    const MAX_BUF_CAP: u64 = 1024 * 1024 * 1024;
    let al = adapter.limits();
    let mut lim = wgpu::Limits::default();
    lim.max_buffer_size = al.max_buffer_size.min(MAX_BUF_CAP).max(lim.max_buffer_size);
    lim.max_storage_buffer_binding_size = al
        .max_storage_buffer_binding_size
        .min(MAX_BUF_CAP)
        .max(lim.max_storage_buffer_binding_size);
    lim
}

/// 128-byte per-axes 3D scene uniform updated via `queue.write_buffer` on every orbit frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct Scene3DUniform {
    pub view_proj: [[f32; 4]; 4],
    pub eye_h: [f32; 4],
    pub light_ambient: [f32; 4],
    pub viewport: [f32; 4],
    pub material: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<Scene3DUniform>() == 128);

/// 64-byte per-volume raymarching uniform.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct VolumeUniform {
    /// `[min_x, min_y, min_z, sample_kind]` where `sample_kind`: `0.0` scalar, `1.0` Rg16Float NaN-masked, `2.0` Rgba8Unorm precolored.
    pub box_min: [f32; 4],
    /// `[max_x, max_y, max_z, global_alpha]`.
    pub box_max: [f32; 4],
    /// `[nx, ny, nz, ray_step]`.
    pub dims_step: [f32; 4],
    /// `[window_scale, window_offset, 0.0, 0.0]`.
    pub window: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<VolumeUniform>() == 64);

/// 16-byte geometry slot vertex for indexed lit meshes (`Float32x3` position + `Snorm16x2` octahedral normal).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MeshGeomVertex {
    pub pos: [f32; 3],
    pub oct_normal: [i16; 2],
}

const _: () = assert!(std::mem::size_of::<MeshGeomVertex>() == 16);

impl MeshGeomVertex {
    pub(crate) const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Snorm16x2,
                offset: 12,
                shader_location: 1,
            },
        ],
    };
}

/// 4-byte color slot vertex (`Unorm8x4`), uploaded independently when colormap or norm changes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MeshColorVertex {
    pub rgba: [u8; 4],
}

const _: () = assert!(std::mem::size_of::<MeshColorVertex>() == 4);

impl MeshColorVertex {
    pub(crate) const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Unorm8x4,
            offset: 0,
            shader_location: 2,
        }],
    };
}

/// 20-byte instanced 3D point impostor (`Float32x3` center + `Unorm8x4` color + `Float32` radius in pt).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct PointInstance {
    pub center: [f32; 3],
    pub rgba: [u8; 4],
    pub radius_pt: f32,
}

const _: () = assert!(std::mem::size_of::<PointInstance>() == 20);

impl PointInstance {
    pub(crate) const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Unorm8x4,
                offset: 12,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: 16,
                shader_location: 2,
            },
        ],
    };
}

/// 16-byte line/wireframe vertex (`Float32x3` position + `Unorm8x4` color).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct LineVertex {
    pub pos: [f32; 3],
    pub rgba: [u8; 4],
}

const _: () = assert!(std::mem::size_of::<LineVertex>() == 16);

impl LineVertex {
    pub(crate) const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Unorm8x4,
                offset: 12,
                shader_location: 1,
            },
        ],
    };
}

/// Per-frame GPU upload byte accounting for Scene3D layers and uniforms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct UploadStats {
    pub scene_uniform_bytes: u64,
    pub mesh_geometry_bytes: u64,
    pub mesh_color_bytes: u64,
    pub mesh_index_bytes: u64,
    pub points_bytes: u64,
    pub lines_bytes: u64,
    pub volume_voxel_bytes: u64,
    pub volume_lut_bytes: u64,
    pub volume_uniform_bytes: u64,
}

impl UploadStats {
    /// Total layer vertex, index, instance, volume voxel, transfer LUT, and volume uniform bytes.
    #[inline]
    pub(crate) fn layer_data_bytes(&self) -> u64 {
        self.mesh_geometry_bytes
            + self.mesh_color_bytes
            + self.mesh_index_bytes
            + self.points_bytes
            + self.lines_bytes
            + self.volume_voxel_bytes
            + self.volume_lut_bytes
            + self.volume_uniform_bytes
    }

    #[inline]
    pub(crate) fn accumulate(&mut self, other: Self) {
        self.scene_uniform_bytes += other.scene_uniform_bytes;
        self.mesh_geometry_bytes += other.mesh_geometry_bytes;
        self.mesh_color_bytes += other.mesh_color_bytes;
        self.mesh_index_bytes += other.mesh_index_bytes;
        self.points_bytes += other.points_bytes;
        self.lines_bytes += other.lines_bytes;
        self.volume_voxel_bytes += other.volume_voxel_bytes;
        self.volume_lut_bytes += other.volume_lut_bytes;
        self.volume_uniform_bytes += other.volume_uniform_bytes;
    }
}

/// Partition `total_len` bytes into contiguous 4-byte-aligned ranges of at most `max_chunk` bytes.
pub(crate) fn chunk_ranges(total_len: usize, max_chunk: usize) -> Vec<Range<usize>> {
    if total_len == 0 {
        return Vec::new();
    }
    let align = wgpu::COPY_BUFFER_ALIGNMENT as usize;
    let step = (max_chunk.max(align) / align) * align;
    let mut out = Vec::with_capacity(total_len.div_ceil(step));
    let mut off = 0usize;
    while off < total_len {
        let end = (off + step).min(total_len);
        out.push(off..end);
        off = end;
    }
    out
}

/// Allocate a GPU buffer and upload `data` in chunks of at most `max_chunk_bytes` via `queue.write_buffer`.
///
/// Returns the created buffer and the number of chunks written.
pub(crate) fn upload_buffer_chunked(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    data: &[u8],
    usage: wgpu::BufferUsages,
    max_chunk_bytes: usize,
) -> Result<(wgpu::Buffer, usize), WgpuError> {
    let align = wgpu::COPY_BUFFER_ALIGNMENT as usize;
    let padded_len = data.len().max(align).div_ceil(align) * align;
    let max_buf = device.limits().max_buffer_size;
    if (padded_len as u64) > max_buf {
        return Err(WgpuError::Device(format!(
            "buffer '{label}' size {padded_len} exceeds device max_buffer_size ({max_buf})"
        )));
    }
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: padded_len as u64,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let chunks = write_buffer_chunked(queue, &buf, data, max_chunk_bytes);
    Ok((buf, chunks))
}

/// Write `data` into an existing `COPY_DST` GPU buffer in 4-byte-aligned chunks of at most `max_chunk_bytes`.
pub(crate) fn write_buffer_chunked(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    data: &[u8],
    max_chunk_bytes: usize,
) -> usize {
    if data.is_empty() {
        return 0;
    }
    let align = wgpu::COPY_BUFFER_ALIGNMENT as usize;
    let ranges = chunk_ranges(data.len(), max_chunk_bytes);
    let count = ranges.len();
    for range in ranges {
        let slice = &data[range.clone()];
        if slice.len().is_multiple_of(align) {
            queue.write_buffer(buffer, range.start as u64, slice);
        } else {
            let mut padded = vec![0u8; slice.len().div_ceil(align) * align];
            padded[..slice.len()].copy_from_slice(slice);
            queue.write_buffer(buffer, range.start as u64, &padded);
        }
    }
    count
}

/// Compute a fast deterministic FNV-1a 64-bit hash over raw bytes for cache invalidation.
#[inline]
pub(crate) fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut h = OFFSET;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(PRIME);
    }
    h
}

/// Verify chunked buffer upload on the shared GPU device and return the number of chunks written.
pub(crate) fn probe_chunked_upload(
    total_bytes: usize,
    chunk_bytes: usize,
) -> Result<usize, WgpuError> {
    let ctx = crate::GpuContext::shared()?;
    let align = wgpu::COPY_BUFFER_ALIGNMENT as usize;
    let len = total_bytes.max(align).div_ceil(align) * align;
    let data = vec![0x5Au8; len];
    let (buf, chunks) = upload_buffer_chunked(
        &ctx.device,
        &ctx.queue,
        "plotato-chunked-upload-probe",
        &data,
        wgpu::BufferUsages::VERTEX,
        chunk_bytes,
    )?;
    ctx.queue.submit(std::iter::empty());
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    drop(buf);
    Ok(chunks)
}
