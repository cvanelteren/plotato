//! 3D volume texture encoding (`R16Float`, `R32Float`, `Rg16Float` NaN-masked, `Rgba8Unorm`),
//! transfer LUT upload, box-average downsampling, and raymarching bind groups.

use plotato_core::VolumeMode;
use plotato_core::scene3d::{SceneVolume, TRANSFER_TABLE_LEN, TransferTable};

use crate::WgpuError;
use crate::scene3d_gpu::pipelines::Scene3DPipelineBundle;
use crate::scene3d_gpu::upload::{UploadStats, VolumeUniform, fnv1a_bytes};

/// Maximum 3D texture dimension along any axis before display downsampling is applied.
pub(crate) const MAX_VOLUME_SIDE: u32 = 2048;

/// GPU 3D texture format chosen for a volume layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VolumeTextureFormat {
    /// Default filterable 16-bit float scalar volume (values rescaled to window range).
    R16Float,
    /// Full-precision 32-bit float scalar volume when `FLOAT32_FILTERABLE` is enabled.
    R32Float,
    /// Two-channel 16-bit float `(value * mask, mask)` preventing NaN bleed during filtering.
    Rg16Float,
    /// Precolored RGBA8 volume.
    Rgba8Unorm,
}

impl VolumeTextureFormat {
    #[inline]
    pub(crate) fn wgpu_format(self) -> wgpu::TextureFormat {
        match self {
            Self::R16Float => wgpu::TextureFormat::R16Float,
            Self::R32Float => wgpu::TextureFormat::R32Float,
            Self::Rg16Float => wgpu::TextureFormat::Rg16Float,
            Self::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        }
    }

    #[inline]
    pub(crate) fn bytes_per_voxel(self) -> u32 {
        match self {
            Self::R16Float => 2,
            Self::R32Float | Self::Rg16Float | Self::Rgba8Unorm => 4,
        }
    }

    #[inline]
    pub(crate) fn sample_kind_flag(self) -> f32 {
        match self {
            Self::R16Float | Self::R32Float => 0.0,
            Self::Rg16Float => 1.0,
            Self::Rgba8Unorm => 2.0,
        }
    }
}

/// Choose the optimal filterable 3D texture format for a scalar volume.
#[inline]
pub(crate) fn select_volume_format(has_nan: bool, float32_filterable: bool) -> VolumeTextureFormat {
    if has_nan {
        VolumeTextureFormat::Rg16Float
    } else if float32_filterable {
        VolumeTextureFormat::R32Float
    } else {
        VolumeTextureFormat::R16Float
    }
}

/// Convert an IEEE-754 `f32` to IEEE-754 binary16 (`f16`) bits, saturating finite overflows
/// to max finite half (`0x7BFF`) and encoding non-finite values as `0.0`.
#[inline]
pub(crate) fn f32_to_f16(val: f32) -> u16 {
    if !val.is_finite() {
        return 0;
    }
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let rounded = (m + 0x0000_1000) >> 13;
        return sign | (rounded as u16);
    }
    let rounded_mant = mant + 0x0000_1000;
    if rounded_mant >= 0x0080_0000 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded_mant >> 13) as u16)
}

/// Box-average a 3D scalar grid when any side exceeds `max_dim`, preserving NaN exclusion.
pub(crate) fn downsample_grid_box_average(
    values: &[f32],
    dims: [u32; 3],
    max_dim: u32,
) -> (Vec<f32>, [u32; 3], bool) {
    let cap = max_dim.max(1);
    let sx = dims[0].div_ceil(cap).max(1);
    let sy = dims[1].div_ceil(cap).max(1);
    let sz = dims[2].div_ceil(cap).max(1);
    if sx == 1 && sy == 1 && sz == 1 {
        return (values.to_vec(), dims, false);
    }
    let nx = dims[0] as usize;
    let ny = dims[1] as usize;
    let nz = dims[2] as usize;
    let dnx = dims[0].div_ceil(sx) as usize;
    let dny = dims[1].div_ceil(sy) as usize;
    let dnz = dims[2].div_ceil(sz) as usize;
    let mut out = Vec::with_capacity(dnx * dny * dnz);
    for oz in 0..dnz {
        let z0 = oz * sz as usize;
        let z1 = (z0 + sz as usize).min(nz);
        for oy in 0..dny {
            let y0 = oy * sy as usize;
            let y1 = (y0 + sy as usize).min(ny);
            for ox in 0..dnx {
                let x0 = ox * sx as usize;
                let x1 = (x0 + sx as usize).min(nx);
                let mut sum = 0.0_f64;
                let mut cnt = 0u32;
                for z in z0..z1 {
                    for y in y0..y1 {
                        let row = (z * ny + y) * nx;
                        for x in x0..x1 {
                            let v = values[row + x];
                            if v.is_finite() {
                                sum += f64::from(v);
                                cnt += 1;
                            }
                        }
                    }
                }
                out.push(if cnt > 0 {
                    (sum / f64::from(cnt)) as f32
                } else {
                    f32::NAN
                });
            }
        }
    }
    (out, [dnx as u32, dny as u32, dnz as u32], true)
}

/// Resident GPU state for a single 3D volumetric grid and its 64 KiB transfer LUT.
pub(crate) struct GpuVolume {
    pub _voxel_tex: wgpu::Texture,
    pub voxel_view: wgpu::TextureView,
    pub format: VolumeTextureFormat,
    pub dims: [u32; 3],
    pub upload_window: (f64, f64),
    pub lut_tex: wgpu::Texture,
    pub lut_view: wgpu::TextureView,
    pub transfer_hash: u64,
    pub uniform_buf: wgpu::Buffer,
    pub last_uniform: VolumeUniform,
    pub mode: VolumeMode,
    pub byte_size: u64,
    cached_bg_1x: Option<(u64, wgpu::BindGroup)>,
    cached_bg_msaa: Option<(u64, wgpu::BindGroup)>,
}

impl GpuVolume {
    /// Upload a lowered [`SceneVolume`] onto the GPU and record uploaded bytes in `stats`.
    pub(crate) fn upload_scalar(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vol: &SceneVolume,
        float32_filterable: bool,
        stats: &mut UploadStats,
    ) -> Result<Self, WgpuError> {
        let max_side = device
            .limits()
            .max_texture_dimension_3d
            .min(MAX_VOLUME_SIDE);
        let (src_vals, dims, downsampled) = if vol.data.dims.iter().any(|&d| d > max_side) {
            downsample_grid_box_average(&vol.data.values, vol.data.dims, max_side)
        } else {
            (Vec::new(), vol.data.dims, false)
        };
        let values: &[f32] = if downsampled {
            &src_vals
        } else {
            &vol.data.values
        };
        let format = select_volume_format(vol.has_nan, float32_filterable);
        let (vmin, vmax) = vol.window;
        let span = if (vmax - vmin).abs() > 1e-18 && vmin.is_finite() && vmax.is_finite() {
            vmax - vmin
        } else {
            1.0
        };

        let raw_bytes = encode_scalar_voxels(values, format, vmin, span);
        let voxel_tex = create_and_upload_3d_tex(
            device,
            queue,
            "plotato-scene3d-volume-tex",
            dims,
            format,
            &raw_bytes,
        );
        stats.volume_voxel_bytes += raw_bytes.len() as u64;
        let voxel_view = voxel_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let (lut_tex, lut_view, transfer_hash, lut_bytes) =
            create_lut_texture(device, queue, &vol.transfer);
        stats.volume_lut_bytes += lut_bytes;

        let uniform = compute_volume_uniform(vol, dims, format, (vmin, vmax), 1.0);
        let uniform_bytes = bytemuck::bytes_of(&uniform);
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plotato-scene3d-vol-ubuf"),
            size: std::mem::size_of::<VolumeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buf, 0, uniform_bytes);
        stats.volume_uniform_bytes += uniform_bytes.len() as u64;

        let byte_size =
            raw_bytes.len() as u64 + lut_bytes + std::mem::size_of::<VolumeUniform>() as u64;
        if downsampled {
            eprintln!(
                "plotato warning: volume {:?} exceeded max 3D texture side {max_side}; box-averaged to {:?} for GPU display",
                vol.data.dims, dims
            );
        }

        Ok(Self {
            _voxel_tex: voxel_tex,
            voxel_view,
            format,
            dims,
            upload_window: (vmin, vmax),
            lut_tex,
            lut_view,
            transfer_hash,
            uniform_buf,
            last_uniform: uniform,
            mode: vol.mode,
            byte_size,
            cached_bg_1x: None,
            cached_bg_msaa: None,
        })
    }

    /// Upload a precolored RGBA8 3D volume (`Rgba8Unorm`).
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn upload_precolored(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rgba8: &[u8],
        dims: [u32; 3],
        box_min: [f32; 3],
        box_max: [f32; 3],
        quality: f32,
        alpha: f32,
        mode: VolumeMode,
        stats: &mut UploadStats,
    ) -> Result<Self, WgpuError> {
        let expected = (dims[0] as usize)
            .checked_mul(dims[1] as usize)
            .and_then(|n| n.checked_mul(dims[2] as usize))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| WgpuError::Device("precolored volume dimensions overflow".into()))?;
        if rgba8.len() != expected {
            return Err(WgpuError::Device(format!(
                "precolored volume byte length {} != expected {expected}",
                rgba8.len()
            )));
        }
        let format = VolumeTextureFormat::Rgba8Unorm;
        let voxel_tex = create_and_upload_3d_tex(
            device,
            queue,
            "plotato-scene3d-volume-rgba8",
            dims,
            format,
            rgba8,
        );
        stats.volume_voxel_bytes += rgba8.len() as u64;
        let voxel_view = voxel_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let dummy_lut = TransferTable::build(
            &plotato_style::Colormap::by_name("Viridis").expect("viridis"),
            &plotato_core::ColorNorm::Linear,
            0.0,
            1.0,
            &[[0.0, 0.0], [1.0, 1.0]],
            1.0,
            alpha,
        );
        let (lut_tex, lut_view, transfer_hash, lut_bytes) =
            create_lut_texture(device, queue, &dummy_lut);
        stats.volume_lut_bytes += lut_bytes;

        let ds = compute_ray_step(box_min, box_max, dims, quality, 1.0);
        let uniform = VolumeUniform {
            box_min: [
                box_min[0],
                box_min[1],
                box_min[2],
                format.sample_kind_flag(),
            ],
            box_max: [box_max[0], box_max[1], box_max[2], alpha.clamp(0.0, 1.0)],
            dims_step: [dims[0] as f32, dims[1] as f32, dims[2] as f32, ds],
            window: [1.0, 0.0, 0.0, 0.0],
        };
        let uniform_bytes = bytemuck::bytes_of(&uniform);
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plotato-scene3d-vol-rgba8-ubuf"),
            size: std::mem::size_of::<VolumeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buf, 0, uniform_bytes);
        stats.volume_uniform_bytes += uniform_bytes.len() as u64;

        Ok(Self {
            _voxel_tex: voxel_tex,
            voxel_view,
            format,
            dims,
            upload_window: (0.0, 1.0),
            lut_tex,
            lut_view,
            transfer_hash,
            uniform_buf,
            last_uniform: uniform,
            mode,
            byte_size: rgba8.len() as u64 + lut_bytes + std::mem::size_of::<VolumeUniform>() as u64,
            cached_bg_1x: None,
            cached_bg_msaa: None,
        })
    }

    /// Update only the 64 KiB transfer LUT or 64 B `VolumeUniform` if changed; writes 0 bytes on orbit.
    pub(crate) fn sync_if_needed(
        &mut self,
        queue: &wgpu::Queue,
        vol: &SceneVolume,
        step_multiplier: f32,
        stats: &mut UploadStats,
    ) {
        self.mode = vol.mode;
        let lut_bytes = bytemuck::cast_slice(vol.transfer.entries());
        let new_hash = fnv1a_bytes(lut_bytes);
        if new_hash != self.transfer_hash {
            write_lut_texture(queue, &self.lut_tex, lut_bytes);
            self.transfer_hash = new_hash;
            stats.volume_lut_bytes += lut_bytes.len() as u64;
        }
        let next_u = compute_volume_uniform(
            vol,
            self.dims,
            self.format,
            self.upload_window,
            step_multiplier,
        );
        if next_u != self.last_uniform {
            let bytes = bytemuck::bytes_of(&next_u);
            queue.write_buffer(&self.uniform_buf, 0, bytes);
            self.last_uniform = next_u;
            stats.volume_uniform_bytes += bytes.len() as u64;
        }
    }

    /// Fetch or build the `@group(1)` volume bind group keyed by depth texture generation `depth_gen`.
    pub(crate) fn bind_group<'a>(
        &'a mut self,
        device: &wgpu::Device,
        bundle: &Scene3DPipelineBundle,
        depth_view: &wgpu::TextureView,
        depth_gen: u64,
        msaa: bool,
    ) -> &'a wgpu::BindGroup {
        let slot = if msaa {
            &mut self.cached_bg_msaa
        } else {
            &mut self.cached_bg_1x
        };
        let needs_rebuild = match slot {
            Some((gen_id, _)) => *gen_id != depth_gen,
            None => true,
        };
        if needs_rebuild {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("plotato-scene3d-vol-bg"),
                layout: bundle.volume_bgl(msaa),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.voxel_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&bundle.volume_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.lut_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                ],
            });
            *slot = Some((depth_gen, bg));
        }
        &slot.as_ref().expect("volume bind group initialized").1
    }
}

fn encode_scalar_voxels(
    values: &[f32],
    format: VolumeTextureFormat,
    vmin: f64,
    span: f64,
) -> Vec<u8> {
    let inv_span = 1.0 / span;
    match format {
        VolumeTextureFormat::R32Float => bytemuck::cast_slice(values).to_vec(),
        VolumeTextureFormat::R16Float => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                let u = if v.is_finite() {
                    ((f64::from(v) - vmin) * inv_span).clamp(0.0, 1.0) as f32
                } else {
                    0.0
                };
                out.extend_from_slice(&f32_to_f16(u).to_le_bytes());
            }
            out
        }
        VolumeTextureFormat::Rg16Float => {
            let one_h = f32_to_f16(1.0).to_le_bytes();
            let zero_h = [0u8, 0u8];
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                if v.is_finite() {
                    let u = ((f64::from(v) - vmin) * inv_span).clamp(0.0, 1.0) as f32;
                    out.extend_from_slice(&f32_to_f16(u).to_le_bytes());
                    out.extend_from_slice(&one_h);
                } else {
                    out.extend_from_slice(&zero_h);
                    out.extend_from_slice(&zero_h);
                }
            }
            out
        }
        VolumeTextureFormat::Rgba8Unorm => Vec::new(),
    }
}

fn create_and_upload_3d_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    dims: [u32; 3],
    format: VolumeTextureFormat,
    data: &[u8],
) -> wgpu::Texture {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: dims[0],
            height: dims[1],
            depth_or_array_layers: dims[2],
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: format.wgpu_format(),
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let bpp = format.bytes_per_voxel();
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(dims[0] * bpp),
            rows_per_image: Some(dims[1]),
        },
        wgpu::Extent3d {
            width: dims[0],
            height: dims[1],
            depth_or_array_layers: dims[2],
        },
    );
    tex
}

fn create_lut_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    transfer: &TransferTable,
) -> (wgpu::Texture, wgpu::TextureView, u64, u64) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("plotato-scene3d-vol-lut"),
        size: wgpu::Extent3d {
            width: TRANSFER_TABLE_LEN as u32,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let bytes = bytemuck::cast_slice(transfer.entries());
    write_lut_texture(queue, &tex, bytes);
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let hash = fnv1a_bytes(bytes);
    (tex, view, hash, bytes.len() as u64)
}

fn write_lut_texture(queue: &wgpu::Queue, tex: &wgpu::Texture, bytes: &[u8]) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some((TRANSFER_TABLE_LEN * 16) as u32),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: TRANSFER_TABLE_LEN as u32,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
}

#[inline]
fn compute_ray_step(
    box_min: [f32; 3],
    box_max: [f32; 3],
    dims: [u32; 3],
    quality: f32,
    step_multiplier: f32,
) -> f32 {
    let ex = (box_max[0] - box_min[0]).abs().max(1e-5);
    let ey = (box_max[1] - box_min[1]).abs().max(1e-5);
    let ez = (box_max[2] - box_min[2]).abs().max(1e-5);
    let voxel = (ex / dims[0].max(1) as f32)
        .min(ey / dims[1].max(1) as f32)
        .min(ez / dims[2].max(1) as f32);
    let q = quality.max(0.1);
    (voxel / q) * step_multiplier.max(0.25)
}

fn compute_volume_uniform(
    vol: &SceneVolume,
    dims: [u32; 3],
    format: VolumeTextureFormat,
    upload_window: (f64, f64),
    step_multiplier: f32,
) -> VolumeUniform {
    let ds = compute_ray_step(vol.box_min, vol.box_max, dims, vol.quality, step_multiplier);
    let (vmin, vmax) = vol.window;
    let span = if (vmax - vmin).abs() > 1e-18 && vmin.is_finite() && vmax.is_finite() {
        vmax - vmin
    } else {
        1.0
    };
    let (w_scale, w_offset) = match format {
        VolumeTextureFormat::R32Float => (1.0 / span, -vmin / span),
        VolumeTextureFormat::R16Float | VolumeTextureFormat::Rg16Float => {
            let (u_lo, u_hi) = upload_window;
            let u_span = if (u_hi - u_lo).abs() > 1e-18 {
                u_hi - u_lo
            } else {
                1.0
            };
            (u_span / span, (u_lo - vmin) / span)
        }
        VolumeTextureFormat::Rgba8Unorm => (1.0, 0.0),
    };
    VolumeUniform {
        box_min: [
            vol.box_min[0],
            vol.box_min[1],
            vol.box_min[2],
            format.sample_kind_flag(),
        ],
        box_max: [
            vol.box_max[0],
            vol.box_max[1],
            vol.box_max[2],
            vol.alpha.clamp(0.0, 1.0),
        ],
        dims_step: [dims[0] as f32, dims[1] as f32, dims[2] as f32, ds],
        window: [w_scale as f32, w_offset as f32, 0.0, 0.0],
    }
}
