//! Cached `wgpu` device, queue, WGSL shaders, and 1x / 4x-MSAA render pipelines.

mod pipelines;
mod shaders;
mod types;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use wgpu::util::DeviceExt as _;

use crate::WgpuError;

use pipelines::{PipelineBuildInputs, create_pipeline_set};
use shaders::{
    SHADER_2D_WGSL, SHADER_3D_WGSL, SHADER_GLOBE_WGSL, SHADER_IMAGE_WGSL, SHADER_MARKERS_WGSL,
};
use types::UNIT_QUAD_VERTICES;

pub(crate) use types::{
    BufferUnmapGuard, FrameBufferPool, GrowingGpuBuffer, RenderTargetPool, compute_readback_layout,
};
pub(crate) use types::{
    COLOR_FORMAT, CachedImageTexture, CachedRenderTargets, DEPTH_FORMAT, MSAA_SAMPLE_COUNT,
    PipelineSet, Uniforms2D, Uniforms3D, UniformsGlobe, UniformsImage, marker_shape_id,
};
pub use types::{MarkerInstance, Vertex2D, Vertex3D};

const IMAGE_CACHE_CAPACITY: usize = 16;
const RENDER_TARGET_POOL_CAPACITY: usize = 6;

/// Shared, lazily initialized `wgpu` instance, adapter, device, queue, and compiled pipelines.
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub bind_group_layout_2d: wgpu::BindGroupLayout,
    pub bind_group_layout_image: wgpu::BindGroupLayout,
    pub bind_group_layout_3d: wgpu::BindGroupLayout,
    pub bind_group_layout_globe: wgpu::BindGroupLayout,
    pub sampler_nearest: wgpu::Sampler,
    pub sampler_linear: wgpu::Sampler,
    pub land_mask_texture: wgpu::Texture,
    pub land_mask_view: wgpu::TextureView,
    pub land_mask_sampler: wgpu::Sampler,
    pub quad_vbuf: wgpu::Buffer,
    pub pipelines_1x: PipelineSet,
    pub pipelines_msaa: PipelineSet,
    pub float32_filterable: bool,
    pub(crate) scene3d_pipelines: OnceLock<crate::scene3d_gpu::pipelines::Scene3DPipelineBundle>,
    pub image_cache: Mutex<VecDeque<Arc<CachedImageTexture>>>,
    pub(crate) render_target_pool: Mutex<RenderTargetPool>,
    pub(crate) frame_buffers: Mutex<FrameBufferPool>,
}

static SHARED_CONTEXT: Mutex<Option<Arc<GpuContext>>> = Mutex::new(None);
static NEXT_DEPTH_GEN: AtomicU64 = AtomicU64::new(1);

fn get_or_init_retryable<T, E>(
    slot: &Mutex<Option<Arc<T>>>,
    init: impl FnOnce() -> Result<T, E>,
) -> Result<Arc<T>, E> {
    let mut guard = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(existing) = guard.as_ref() {
        return Ok(Arc::clone(existing));
    }
    let created = Arc::new(init()?);
    *guard = Some(Arc::clone(&created));
    Ok(created)
}

impl GpuContext {
    /// Return the shared lazily initialized GPU context.
    ///
    /// Transient initialization failures are not cached so subsequent calls can retry.
    pub fn shared() -> Result<Arc<GpuContext>, WgpuError> {
        get_or_init_retryable(&SHARED_CONTEXT, Self::init)
    }

    #[inline]
    pub fn pipelines(&self, msaa: bool) -> &PipelineSet {
        if msaa {
            &self.pipelines_msaa
        } else {
            &self.pipelines_1x
        }
    }

    pub(crate) fn scene3d_pipelines(
        &self,
    ) -> &crate::scene3d_gpu::pipelines::Scene3DPipelineBundle {
        self.scene3d_pipelines
            .get_or_init(|| crate::scene3d_gpu::pipelines::Scene3DPipelineBundle::new(&self.device))
    }

    /// Returns `true` if an RGBA8 GPU texture with `key` and exact `(width, height)` is cached.
    pub fn has_cached_image(&self, key: u64, width: u32, height: u32) -> bool {
        let Ok(cache) = self.image_cache.lock() else {
            return false;
        };
        cache
            .iter()
            .any(|e| e.key == key && e.width == width && e.height == height)
    }

    /// Fetch a cached RGBA8 GPU texture or upload `pixels` into the LRU texture cache.
    pub fn get_or_upload_image(
        &self,
        key: u64,
        width: u32,
        height: u32,
        pixels: Option<&[u8]>,
    ) -> Option<Arc<CachedImageTexture>> {
        if width == 0 || height == 0 {
            return None;
        }
        {
            let mut cache = self.image_cache.lock().ok()?;
            if let Some(pos) = cache
                .iter()
                .position(|e| e.key == key && e.width == width && e.height == height)
            {
                let entry = cache.remove(pos)?;
                cache.push_back(Arc::clone(&entry));
                return Some(entry);
            }
        }
        let rgba = pixels?;
        let expected = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?;
        if rgba.len() != expected {
            return None;
        }
        let premul_buf: Vec<u8>;
        let upload_rgba: &[u8] = if rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255) {
            rgba
        } else {
            premul_buf = pipelines::premultiply_rgba8(rgba);
            &premul_buf
        };
        let texture = self.device.create_texture_with_data(
            &self.queue,
            &wgpu::TextureDescriptor {
                label: Some("plotato-image-2d"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            upload_rgba,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let entry = Arc::new(CachedImageTexture {
            key,
            width,
            height,
            _texture: texture,
            view,
        });
        if let Ok(mut cache) = self.image_cache.lock() {
            if let Some(pos) = cache
                .iter()
                .position(|e| e.key == key && e.width == width && e.height == height)
            {
                cache.remove(pos);
            }
            while cache.len() >= IMAGE_CACHE_CAPACITY {
                cache.pop_front();
            }
            cache.push_back(Arc::clone(&entry));
        }
        Some(entry)
    }

    /// Acquire a pooled offscreen render target bundle matching `(width_px, height_px, msaa)`,
    /// reusing an existing LRU entry when available and invoking `f` while holding the pool lock.
    pub(crate) fn with_render_target<R>(
        &self,
        width_px: u32,
        height_px: u32,
        msaa: bool,
        f: impl FnOnce(&CachedRenderTargets) -> Result<R, WgpuError>,
    ) -> Result<R, WgpuError> {
        let mut pool = self
            .render_target_pool
            .lock()
            .map_err(|e| WgpuError::Device(format!("render target pool poisoned: {e}")))?;
        let rt = pool.acquire_or_create(width_px, height_px, msaa, |w, h, m| {
            self.create_render_targets(w, h, m)
        })?;
        f(rt)
    }

    /// Create a fresh offscreen render target bundle for `(width_px, height_px, msaa)`.
    pub fn create_render_targets(
        &self,
        width_px: u32,
        height_px: u32,
        msaa: bool,
    ) -> Result<CachedRenderTargets, WgpuError> {
        let (padded_bpr, _unpadded_bpr, readback_size, _pixel_bytes) =
            compute_readback_layout(width_px, height_px)?;
        let tex_extent = wgpu::Extent3d {
            width: width_px,
            height: height_px,
            depth_or_array_layers: 1,
        };
        let sample_count = if msaa { MSAA_SAMPLE_COUNT } else { 1 };
        let msaa_tex = if msaa {
            Some(self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("plotato-msaa-color"),
                size: tex_extent,
                mip_level_count: 1,
                sample_count: MSAA_SAMPLE_COUNT,
                dimension: wgpu::TextureDimension::D2,
                format: COLOR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            }))
        } else {
            None
        };
        let msaa_view = msaa_tex
            .as_ref()
            .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
        let output_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(if msaa {
                "plotato-resolve-color"
            } else {
                "plotato-1x-color"
            }),
            size: tex_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let output_view = output_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(if msaa {
                "plotato-depth-msaa"
            } else {
                "plotato-depth-1x"
            }),
            size: tex_extent,
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plotato-readback"),
            size: readback_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Ok(CachedRenderTargets {
            width_px,
            height_px,
            msaa,
            padded_bpr,
            depth_gen: NEXT_DEPTH_GEN.fetch_add(1, Ordering::Relaxed),
            msaa_tex,
            msaa_view,
            output_tex,
            output_view,
            depth_tex,
            depth_view,
            staging_buf,
        })
    }

    fn init() -> Result<Self, WgpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());

        let adapter =
            match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })) {
                Ok(adapter) => adapter,
                Err(_) => {
                    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::LowPower,
                        force_fallback_adapter: true,
                        compatible_surface: None,
                        apply_limit_buckets: false,
                    }))
                    .map_err(|_| WgpuError::NoAdapter)?
                }
            };

        let req_features = adapter.features() & wgpu::Features::FLOAT32_FILTERABLE;
        let req_limits = crate::scene3d_gpu::upload::requested_device_limits(&adapter);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("plotato-device"),
            required_features: req_features,
            required_limits: req_limits,
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .or_else(|_| {
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("plotato-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            }))
        })
        .map_err(|e| WgpuError::Device(format!("request_device failed: {e}")))?;
        let float32_filterable = device
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE);

        let bind_group_layout_2d =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("plotato-2d-bgl"),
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
                label: Some("plotato-3d-bgl"),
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
                label: Some("plotato-globe-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                UniformsGlobe,
                            >(
                            )
                                as u64),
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
            plotato_geo::land_mask_equirectangular(LAND_MASK_W as usize, LAND_MASK_H as usize);
        let land_mask_texture = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("plotato-globe-land-mask"),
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
        let land_mask_view = land_mask_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let land_mask_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("plotato-globe-land-mask-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let bind_group_layout_image =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("plotato-image-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                UniformsImage,
                            >(
                            )
                                as u64),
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

        let sampler_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("plotato-image-nearest"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("plotato-image-linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let shader_2d = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("plotato-2d-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_2D_WGSL.into()),
        });
        let shader_markers = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("plotato-markers-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_MARKERS_WGSL.into()),
        });
        let shader_image = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("plotato-image-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_IMAGE_WGSL.into()),
        });
        let shader_3d = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("plotato-3d-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_3D_WGSL.into()),
        });
        let shader_globe = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("plotato-globe-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_GLOBE_WGSL.into()),
        });

        let pipeline_layout_2d = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("plotato-2d-pl"),
            bind_group_layouts: &[Some(&bind_group_layout_2d)],
            immediate_size: 0,
        });
        let pipeline_layout_image =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("plotato-image-pl"),
                bind_group_layouts: &[Some(&bind_group_layout_image)],
                immediate_size: 0,
            });
        let pipeline_layout_3d = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("plotato-3d-pl"),
            bind_group_layouts: &[Some(&bind_group_layout_3d)],
            immediate_size: 0,
        });
        let pipeline_layout_globe =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("plotato-globe-pl"),
                bind_group_layouts: &[Some(&bind_group_layout_globe)],
                immediate_size: 0,
            });

        let quad_vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("plotato-marker-quad-vbuf"),
            contents: bytemuck::cast_slice(&UNIT_QUAD_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let build_inputs = PipelineBuildInputs {
            device: &device,
            layout_2d: &pipeline_layout_2d,
            layout_image: &pipeline_layout_image,
            layout_3d: &pipeline_layout_3d,
            layout_globe: &pipeline_layout_globe,
            shader_2d: &shader_2d,
            shader_markers: &shader_markers,
            shader_image: &shader_image,
            shader_3d: &shader_3d,
            shader_globe: &shader_globe,
        };
        let pipelines_1x = create_pipeline_set(&build_inputs, 1);
        let pipelines_msaa = create_pipeline_set(&build_inputs, MSAA_SAMPLE_COUNT);

        let u2d_init = Uniforms2D::identity(1.0, 1.0);
        let ubuf_2d = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("plotato-2d-ubuf"),
            contents: bytemuck::bytes_of(&u2d_init),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bg_2d = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("plotato-2d-bg"),
            layout: &bind_group_layout_2d,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf_2d.as_entire_binding(),
            }],
        });
        let frame_buffers = FrameBufferPool {
            vbuf_2d: GrowingGpuBuffer::new(wgpu::BufferUsages::VERTEX, "plotato-2d-vbuf"),
            ibuf_2d: GrowingGpuBuffer::new(wgpu::BufferUsages::INDEX, "plotato-2d-ibuf"),
            inst_buf: GrowingGpuBuffer::new(wgpu::BufferUsages::VERTEX, "plotato-markers-inst"),
            vbuf_3d: GrowingGpuBuffer::new(wgpu::BufferUsages::VERTEX, "plotato-3d-vbuf"),
            ibuf_3d: GrowingGpuBuffer::new(wgpu::BufferUsages::INDEX, "plotato-3d-ibuf"),
            ubuf_2d,
            bg_2d,
        };

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            bind_group_layout_2d,
            bind_group_layout_image,
            bind_group_layout_3d,
            bind_group_layout_globe,
            sampler_nearest,
            sampler_linear,
            land_mask_texture,
            land_mask_view,
            land_mask_sampler,
            quad_vbuf,
            pipelines_1x,
            pipelines_msaa,
            float32_filterable,
            scene3d_pipelines: OnceLock::new(),
            image_cache: Mutex::new(VecDeque::with_capacity(IMAGE_CACHE_CAPACITY)),
            render_target_pool: Mutex::new(RenderTargetPool::with_capacity(
                RENDER_TARGET_POOL_CAPACITY,
            )),
            frame_buffers: Mutex::new(frame_buffers),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readback_layout_avoids_u32_overflow_on_high_res_canvases() {
        // 32768 * 4 * 32768 = 4_294_967_296 == 2^32 (would overflow u32)
        let (padded_bpr, unpadded_bpr, readback_size, pixel_bytes) =
            compute_readback_layout(32_768, 32_768)
                .expect("32768x32768 layout should not overflow");
        assert_eq!(padded_bpr, 131_072);
        assert_eq!(unpadded_bpr, 131_072);
        assert_eq!(readback_size, 4_294_967_296_u64);
        assert_eq!(pixel_bytes, 4_294_967_296_usize);

        // Widths whose padded row stride exceeds u32::MAX must return an error cleanly.
        assert!(compute_readback_layout(u32::MAX, 1).is_err());
    }

    #[test]
    fn retryable_context_cache_does_not_pin_transient_failures() {
        let slot: Mutex<Option<Arc<u32>>> = Mutex::new(None);
        let first: Result<Arc<u32>, &str> = get_or_init_retryable(&slot, || Err("transient error"));
        assert_eq!(first.unwrap_err(), "transient error");

        let second: Result<Arc<u32>, &str> = get_or_init_retryable(&slot, || Ok(42));
        let arc1 = second.expect("retry after transient failure should succeed");
        assert_eq!(*arc1, 42);

        let third: Result<Arc<u32>, &str> =
            get_or_init_retryable(&slot, || Err("should not re-run init"));
        let arc2 = third.expect("cached value should be reused");
        assert!(Arc::ptr_eq(&arc1, &arc2));
    }

    #[test]
    fn buffer_unmap_guard_unmaps_on_early_return() {
        let Ok(ctx) = GpuContext::shared() else {
            return;
        };
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plotato-unmap-guard-test"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let early_err = || -> Result<(), &'static str> {
            let slice = buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _guard = BufferUnmapGuard::new(&buf);
            let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
            let _ = rx.recv();
            Err("simulated early return while mapped")
        };
        assert!(early_err().is_err());

        // Because the guard unmapped `buf` on the error path, mapping it again must succeed.
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let guard = BufferUnmapGuard::new(&buf);
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll should succeed");
        rx.recv()
            .expect("channel recv")
            .expect("second map_async must succeed after RAII unmap");
        drop(guard);
    }

    #[test]
    fn render_target_pool_reuses_distinct_sizes_and_msaa_modes() {
        let Ok(ctx) = GpuContext::shared() else {
            return;
        };
        // Use a dedicated pool so concurrent GPU tests sharing `GpuContext::shared()`
        // cannot evict entries out from under this unit test.
        let mut pool = RenderTargetPool::with_capacity(RENDER_TARGET_POOL_CAPACITY);
        let gen_a = pool
            .acquire_or_create(128, 96, true, |w, h, m| ctx.create_render_targets(w, h, m))
            .expect("target A")
            .depth_gen;
        let gen_b = pool
            .acquire_or_create(192, 128, false, |w, h, m| {
                ctx.create_render_targets(w, h, m)
            })
            .expect("target B")
            .depth_gen;
        let gen_a_1x = pool
            .acquire_or_create(128, 96, false, |w, h, m| ctx.create_render_targets(w, h, m))
            .expect("target A 1x")
            .depth_gen;
        assert_ne!(gen_a, gen_b);
        assert_ne!(gen_a, gen_a_1x);

        let gen_a_again = pool
            .acquire_or_create(128, 96, true, |w, h, m| ctx.create_render_targets(w, h, m))
            .expect("target A reuse")
            .depth_gen;
        let gen_b_again = pool
            .acquire_or_create(192, 128, false, |w, h, m| {
                ctx.create_render_targets(w, h, m)
            })
            .expect("target B reuse")
            .depth_gen;
        let gen_a_1x_again = pool
            .acquire_or_create(128, 96, false, |w, h, m| ctx.create_render_targets(w, h, m))
            .expect("target A 1x reuse")
            .depth_gen;
        assert_eq!(gen_a, gen_a_again, "pooled target A should be reused");
        assert_eq!(gen_b, gen_b_again, "pooled target B should be reused");
        assert_eq!(
            gen_a_1x, gen_a_1x_again,
            "pooled target A (1x) should be reused"
        );
    }

    #[test]
    fn render_target_pool_evicts_least_recently_used_entry() {
        let Ok(ctx) = GpuContext::shared() else {
            return;
        };
        let mut pool = RenderTargetPool::with_capacity(2);
        let gen_a = pool
            .acquire_or_create(64, 64, false, |w, h, m| ctx.create_render_targets(w, h, m))
            .expect("target A")
            .depth_gen;
        let gen_b = pool
            .acquire_or_create(96, 64, false, |w, h, m| ctx.create_render_targets(w, h, m))
            .expect("target B")
            .depth_gen;

        // Touch A so B becomes the least-recently-used entry.
        let gen_a_hit = pool
            .acquire_or_create(64, 64, false, |w, h, m| ctx.create_render_targets(w, h, m))
            .expect("target A hit")
            .depth_gen;
        assert_eq!(gen_a, gen_a_hit);

        // Inserting C must evict B while retaining A.
        let gen_c = pool
            .acquire_or_create(128, 64, false, |w, h, m| ctx.create_render_targets(w, h, m))
            .expect("target C")
            .depth_gen;
        assert_ne!(gen_c, gen_a);
        assert_ne!(gen_c, gen_b);

        let gen_a_retained = pool
            .acquire_or_create(64, 64, false, |w, h, m| ctx.create_render_targets(w, h, m))
            .expect("target A retained")
            .depth_gen;
        assert_eq!(gen_a, gen_a_retained, "recently used A must remain cached");

        let gen_b_recreated = pool
            .acquire_or_create(96, 64, false, |w, h, m| ctx.create_render_targets(w, h, m))
            .expect("target B recreated")
            .depth_gen;
        assert_ne!(
            gen_b, gen_b_recreated,
            "least-recently-used B must be evicted when capacity is exceeded"
        );
    }
}
