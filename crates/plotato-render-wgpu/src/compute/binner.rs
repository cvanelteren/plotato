//! GPU compute-shader fixed-point 2D point binner implementing [`plotato_core::datashade::PointBinner`].

use crate::WgpuError;
use crate::context::{BufferUnmapGuard, GpuContext};
use plotato_core::datashade::binner::{
    MAX_GPU_STD_POINTS, Q_STD_MAX, Q_SUM_MAX, compute_fixed_point_mul, decode_order_preserving_f32,
};
use plotato_core::datashade::{
    DatashadeAgg, DatashadeGrid, FixedPointJob, MAX_DATASHADE_DIM, MIN_DATASHADE_DIM, PointBinner,
};
use std::sync::Arc;

/// WGSL source for the exact 32-bit fixed-point compute datashader.
pub const BIN_WGSL: &str = include_str!("shaders/bin.wgsl");

/// Maximum 2D workgroup count along X (strictly `< 65535`).
const MAX_WG_X: u32 = 32_768;

/// Workgroup size matching `@workgroup_size(256)` in `bin.wgsl`.
const WORKGROUP_SIZE: u32 = 256;

/// Default maximum points dispatched per chunk (16 MiB coordinates + 8 MiB values).
const DEFAULT_CHUNK_POINTS: usize = 2_000_000;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BinUniform {
    q_lo: [u32; 2],
    q_span: [u32; 2],
    shift: [u32; 2],
    m_hi: [u32; 2],
    m_lo: [u32; 2],
    dims: [u32; 2],
    n_points: u32,
    agg: u32,
    row_stride: u32,
    pad0: u32,
}

const _: () = assert!(std::mem::size_of::<BinUniform>() == 64);

/// Validate `bin.wgsl` through `wgpu::naga` without requiring a GPU adapter.
pub fn validate_bin_wgsl() -> Result<(), String> {
    let module = wgpu::naga::front::wgsl::parse_str(BIN_WGSL)
        .map_err(|e| format!("bin.wgsl parse error: {}", e.emit_to_string(BIN_WGSL)))?;
    let mut validator = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map_err(|e| format!("bin.wgsl validation error: {e}"))?;
    Ok(())
}

/// Compute 2D workgroup dispatch dimensions `(wg_x, wg_y, row_stride)` for `n_points`
/// guaranteeing both `wg_x < 65535` and `wg_y < 65535`.
#[inline]
pub fn compute_dispatch_2d(n_points: u32) -> (u32, u32, u32) {
    if n_points == 0 {
        return (0, 0, WORKGROUP_SIZE);
    }
    let total_groups = n_points.div_ceil(WORKGROUP_SIZE);
    let wg_x = total_groups.min(MAX_WG_X);
    let wg_y = total_groups.div_ceil(wg_x);
    debug_assert!(wg_x < 65_535 && wg_y < 65_535);
    (wg_x, wg_y, wg_x * WORKGROUP_SIZE)
}

/// GPU compute accelerator implementing [`PointBinner`] via `bin.wgsl`.
pub struct GpuPointBinner {
    ctx: Arc<GpuContext>,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    dummy_vals_buf: wgpu::Buffer,
}

impl GpuPointBinner {
    /// Create a [`GpuPointBinner`] on the provided [`GpuContext`].
    pub fn new(ctx: Arc<GpuContext>) -> Self {
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("plotato_compute_bin_wgsl"),
                source: wgpu::ShaderSource::Wgsl(BIN_WGSL.into()),
            });

        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("plotato_compute_bin_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(64),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("plotato_compute_bin_layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });

        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("plotato_compute_bin_pipeline"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("cs_bin"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let dummy_vals_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plotato_compute_dummy_vals"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        Self {
            ctx,
            pipeline,
            bgl,
            dummy_vals_buf,
        }
    }

    /// Create a [`GpuPointBinner`] using the shared process-wide [`GpuContext`].
    pub fn shared() -> Result<Self, WgpuError> {
        let ctx = GpuContext::shared()?;
        Ok(Self::new(ctx))
    }

    fn max_chunk_points(&self) -> usize {
        let max_binding = self.ctx.device.limits().max_storage_buffer_binding_size as usize;
        let by_limit = (max_binding / 8).max(1);
        DEFAULT_CHUNK_POINTS.min(by_limit)
    }
}

impl PointBinner for GpuPointBinner {
    fn bin(&self, job: &FixedPointJob<'_>) -> Result<Option<DatashadeGrid>, String> {
        let nx = job.dims[0] as usize;
        let ny = job.dims[1] as usize;
        if !(MIN_DATASHADE_DIM..=MAX_DATASHADE_DIM).contains(&nx)
            || !(MIN_DATASHADE_DIM..=MAX_DATASHADE_DIM).contains(&ny)
        {
            return Ok(None);
        }
        let Some((shift_x, m_hi_x, m_lo_x)) = compute_fixed_point_mul(job.q_span[0], job.dims[0])
        else {
            return Ok(None);
        };
        let Some((shift_y, m_hi_y, m_lo_y)) = compute_fixed_point_mul(job.q_span[1], job.dims[1])
        else {
            return Ok(None);
        };

        let needs_vals = job.agg.requires_values();
        if needs_vals {
            let Some(vq) = job.values_q else {
                return Ok(None);
            };
            if vq.len() != job.points_q.len() {
                return Ok(None);
            }
            if job.agg == DatashadeAgg::Std && job.points_q.len() > MAX_GPU_STD_POINTS {
                return Ok(None);
            }
        }

        let n_cells = match nx.checked_mul(ny) {
            Some(c) => c,
            None => return Ok(None),
        };

        if job.points_q.is_empty() {
            return Ok(Some(DatashadeGrid {
                values: vec![f64::NAN; n_cells],
                counts: vec![0u64; n_cells],
                nx,
                ny,
                x_bounds: (0.0, 1.0),
                y_bounds: (0.0, 1.0),
                vmin: 0.0,
                vmax: 1.0,
                total_binned: 0,
                agg: job.agg,
            }));
        }

        let words_per_cell: usize = if needs_vals { 5 } else { 1 };
        let cell_words = match n_cells.checked_mul(words_per_cell) {
            Some(w) => w,
            None => return Ok(None),
        };
        let cell_bytes = (cell_words * 4) as u64;
        if cell_bytes > self.ctx.device.limits().max_storage_buffer_binding_size {
            return Ok(None);
        }

        let cells_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plotato_compute_cells"),
            size: cell_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Initialize cells buffer: zero for all aggs, except Min slot k+1 starts at u32::MAX.
        if job.agg == DatashadeAgg::Min {
            let mut init = vec![0u32; cell_words];
            for cell in 0..n_cells {
                init[cell * 5 + 1] = u32::MAX;
            }
            self.ctx
                .queue
                .write_buffer(&cells_buf, 0, bytemuck::cast_slice(&init));
        } else {
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("plotato_compute_clear_cells"),
                });
            enc.clear_buffer(&cells_buf, 0, None);
            self.ctx.queue.submit(Some(enc.finish()));
        }

        let agg_code = match job.agg {
            DatashadeAgg::Count | DatashadeAgg::Any => 0u32,
            DatashadeAgg::Sum | DatashadeAgg::Mean => 1u32,
            DatashadeAgg::Min => 2u32,
            DatashadeAgg::Max => 3u32,
            DatashadeAgg::Std => 4u32,
        };

        let chunk_cap = self.max_chunk_points();
        let total_pts = job.points_q.len();
        let uniform_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plotato_compute_bin_uniform"),
            size: std::mem::size_of::<BinUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut offset = 0usize;
        while offset < total_pts {
            let end = (offset + chunk_cap).min(total_pts);
            let chunk_len = end - offset;
            let pts_slice = &job.points_q[offset..end];

            let pts_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("plotato_compute_pts_chunk"),
                size: (chunk_len * 8) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.ctx
                .queue
                .write_buffer(&pts_buf, 0, bytemuck::cast_slice(pts_slice));

            let vals_buf_owned = if needs_vals {
                let vq = job.values_q.expect("checked above");
                let buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("plotato_compute_vals_chunk"),
                    size: (chunk_len * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.ctx
                    .queue
                    .write_buffer(&buf, 0, bytemuck::cast_slice(&vq[offset..end]));
                Some(buf)
            } else {
                None
            };
            let vals_ref = vals_buf_owned.as_ref().unwrap_or(&self.dummy_vals_buf);

            let (wg_x, wg_y, row_stride) = compute_dispatch_2d(chunk_len as u32);
            let uni = BinUniform {
                q_lo: job.q_lo,
                q_span: job.q_span,
                shift: [shift_x, shift_y],
                m_hi: [m_hi_x, m_hi_y],
                m_lo: [m_lo_x, m_lo_y],
                dims: job.dims,
                n_points: chunk_len as u32,
                agg: agg_code,
                row_stride,
                pad0: 0,
            };
            self.ctx
                .queue
                .write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uni));

            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("plotato_compute_bin_bg"),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: pts_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: vals_ref.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: cells_buf.as_entire_binding(),
                        },
                    ],
                });

            let mut encoder =
                self.ctx
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("plotato_compute_bin_encoder"),
                    });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("plotato_compute_bin_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            self.ctx.queue.submit(Some(encoder.finish()));
            offset = end;
        }

        // Read back cells buffer synchronously.
        let staging_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plotato_compute_cells_staging"),
            size: cell_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut copy_enc =
            self.ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("plotato_compute_cells_copy"),
                });
        copy_enc.copy_buffer_to_buffer(&cells_buf, 0, &staging_buf, 0, cell_bytes);
        self.ctx.queue.submit(Some(copy_enc.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let unmap_guard = BufferUnmapGuard::new(&staging_buf);
        self.ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|e| format!("GPU readback channel failed: {e}"))?
            .map_err(|e| format!("GPU buffer map failed: {e:?}"))?;

        let raw_u32: Vec<u32> = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| format!("GPU mapped range failed: {e:?}"))?;
            bytemuck::cast_slice::<u8, u32>(&mapped).to_vec()
        };
        drop(unmap_guard);

        Ok(Some(decode_cells_to_grid(
            &raw_u32,
            nx,
            ny,
            job.agg,
            job.val_range,
        )))
    }
}

fn decode_cells_to_grid(
    raw: &[u32],
    nx: usize,
    ny: usize,
    agg: DatashadeAgg,
    val_range: (f64, f64),
) -> DatashadeGrid {
    let n_cells = nx * ny;
    let mut counts = vec![0u64; n_cells];
    let mut values = vec![f64::NAN; n_cells];
    let mut total_binned = 0u64;

    match agg {
        DatashadeAgg::Count => {
            for i in 0..n_cells {
                let c = u64::from(raw[i]);
                counts[i] = c;
                total_binned += c;
                if c > 0 {
                    values[i] = c as f64;
                }
            }
        }
        DatashadeAgg::Any => {
            for i in 0..n_cells {
                let c = u64::from(raw[i]);
                counts[i] = c;
                total_binned += c;
                if c > 0 {
                    values[i] = 1.0;
                }
            }
        }
        DatashadeAgg::Min | DatashadeAgg::Max => {
            for i in 0..n_cells {
                let k = i * 5;
                let c = u64::from(raw[k]);
                counts[i] = c;
                total_binned += c;
                if c > 0 {
                    values[i] = f64::from(decode_order_preserving_f32(raw[k + 1]));
                }
            }
        }
        DatashadeAgg::Sum => {
            let (v_min, v_max) = val_range;
            let scale = (v_max - v_min) / f64::from(Q_SUM_MAX);
            for i in 0..n_cells {
                let k = i * 5;
                let c = u64::from(raw[k]);
                counts[i] = c;
                total_binned += c;
                if c > 0 {
                    let sum_q = u64::from(raw[k + 1]) | (u64::from(raw[k + 2]) << 32);
                    values[i] = (c as f64) * v_min + (sum_q as f64) * scale;
                }
            }
        }
        DatashadeAgg::Mean => {
            let (v_min, v_max) = val_range;
            let scale = (v_max - v_min) / f64::from(Q_SUM_MAX);
            for i in 0..n_cells {
                let k = i * 5;
                let c = u64::from(raw[k]);
                counts[i] = c;
                total_binned += c;
                if c > 0 {
                    let sum_q = u64::from(raw[k + 1]) | (u64::from(raw[k + 2]) << 32);
                    values[i] = v_min + ((sum_q as f64) / (c as f64)) * scale;
                }
            }
        }
        DatashadeAgg::Std => {
            let (v_min, v_max) = val_range;
            let scale = (v_max - v_min) / f64::from(Q_STD_MAX);
            for i in 0..n_cells {
                let k = i * 5;
                let c = u64::from(raw[k]);
                counts[i] = c;
                total_binned += c;
                if c > 0 {
                    let sum_q = u64::from(raw[k + 1]) | (u64::from(raw[k + 2]) << 32);
                    let sum_sq_q = u64::from(raw[k + 3]) | (u64::from(raw[k + 4]) << 32);
                    let c128 = u128::from(c);
                    let s128 = u128::from(sum_q);
                    let sq128 = u128::from(sum_sq_q);
                    let num = (c128 * sq128).saturating_sub(s128 * s128);
                    let var_q = (num as f64) / ((c as f64) * (c as f64));
                    values[i] = var_q.max(0.0).sqrt() * scale;
                }
            }
        }
    }

    let mut data_min = f64::INFINITY;
    let mut data_max = f64::NEG_INFINITY;
    for (&v, &c) in values.iter().zip(counts.iter()) {
        if c > 0 && v.is_finite() {
            data_min = data_min.min(v);
            data_max = data_max.max(v);
        }
    }
    if !data_min.is_finite() || !data_max.is_finite() {
        data_min = 0.0;
        data_max = 1.0;
    }

    DatashadeGrid {
        values,
        counts,
        nx,
        ny,
        x_bounds: (0.0, 1.0),
        y_bounds: (0.0, 1.0),
        vmin: data_min,
        vmax: data_max,
        total_binned,
        agg,
    }
}
