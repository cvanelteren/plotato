//! GPU buffer upload and per-item bind group preparation for [`SceneCache`].

use std::sync::Arc;

use glam::Vec3;
use wgpu::util::DeviceExt as _;

use crate::WgpuError;
use crate::context::{
    CachedImageTexture, GpuContext, Uniforms2D, Uniforms3D, UniformsGlobe, UniformsImage,
};
use crate::scene3d_gpu::pipelines::Scene3DPipelineBundle;
use crate::scene3d_gpu::retained::{PreparedAxes3D, Scene3DLruCache};

use super::rect_to_viewport_and_scissor;
use super::types::{DrawBatch3D, DrawBatchGlobe, DrawBatchImage, SceneCache, SceneItem};

pub(super) struct PreparedSceneResources<'a> {
    pub vbuf_2d: Option<wgpu::Buffer>,
    pub ibuf_2d: Option<wgpu::Buffer>,
    pub inst_buf: Option<wgpu::Buffer>,
    pub vbuf_3d: Option<wgpu::Buffer>,
    pub ibuf_3d: Option<wgpu::Buffer>,
    pub bg_2d: wgpu::BindGroup,
    pub bg_image_list: Vec<Option<(Arc<CachedImageTexture>, wgpu::BindGroup)>>,
    pub bg_3d_list: Vec<Option<wgpu::BindGroup>>,
    pub bg_globe_list: Vec<Option<wgpu::BindGroup>>,
    pub prepared_s3d_list: Vec<Option<PreparedAxes3D>>,
    pub s3d_cache: Option<Scene3DLruCache>,
    pub s3d_bundle: Option<&'a Scene3DPipelineBundle>,
}

pub(super) fn prepare_scene_resources<'a>(
    scene: &SceneCache,
    ctx: &'a GpuContext,
    dpi: f64,
    width_px: u32,
    height_px: u32,
) -> Result<PreparedSceneResources<'a>, WgpuError> {
    let has_2d = !scene.vertices_2d.is_empty() && !scene.indices_2d.is_empty();
    let vbuf_2d = has_2d.then(|| {
        ctx.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("plotato-2d-vbuf"),
                contents: bytemuck::cast_slice(&scene.vertices_2d),
                usage: wgpu::BufferUsages::VERTEX,
            })
    });
    let ibuf_2d = has_2d.then(|| {
        ctx.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("plotato-2d-ibuf"),
                contents: bytemuck::cast_slice(&scene.indices_2d),
                usage: wgpu::BufferUsages::INDEX,
            })
    });

    let inst_buf = (!scene.marker_instances.is_empty()).then(|| {
        ctx.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("plotato-markers-inst"),
                contents: bytemuck::cast_slice(&scene.marker_instances),
                usage: wgpu::BufferUsages::VERTEX,
            })
    });

    let has_3d = !scene.vertices_3d.is_empty() && !scene.indices_3d.is_empty();
    let vbuf_3d = has_3d.then(|| {
        ctx.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("plotato-3d-vbuf"),
                contents: bytemuck::cast_slice(&scene.vertices_3d),
                usage: wgpu::BufferUsages::VERTEX,
            })
    });
    let ibuf_3d = has_3d.then(|| {
        ctx.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("plotato-3d-ibuf"),
                contents: bytemuck::cast_slice(&scene.indices_3d),
                usage: wgpu::BufferUsages::INDEX,
            })
    });

    let u2d = Uniforms2D::identity(scene.fig_width_pt, scene.fig_height_pt);
    let ubuf_2d = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("plotato-2d-ubuf"),
            contents: bytemuck::bytes_of(&u2d),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let bg_2d = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("plotato-2d-bg"),
        layout: &ctx.bind_group_layout_2d,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ubuf_2d.as_entire_binding(),
        }],
    });

    let light_dir = Vec3::new(0.38, -0.52, 0.76).normalize().to_array();
    let mut bg_image_list: Vec<Option<(Arc<CachedImageTexture>, wgpu::BindGroup)>> =
        Vec::with_capacity(scene.items.len());
    let mut bg_3d_list: Vec<Option<wgpu::BindGroup>> = Vec::with_capacity(scene.items.len());
    let mut bg_globe_list: Vec<Option<wgpu::BindGroup>> = Vec::with_capacity(scene.items.len());
    let mut prepared_s3d_list: Vec<Option<PreparedAxes3D>> = vec![None; scene.items.len()];
    let has_s3d_layers = scene
        .items
        .iter()
        .any(|item| matches!(item, SceneItem::Batch3D(b3) if b3.layer_content.is_some()));
    let mut s3d_cache = has_s3d_layers.then(|| {
        let mut c = Scene3DLruCache::new(ctx.device.limits().max_buffer_size);
        c.begin_frame();
        c
    });
    let s3d_bundle = has_s3d_layers.then(|| ctx.scene3d_pipelines());
    let sx_px = (width_px as f64) / scene.fig_width_pt.max(1e-6);
    let sy_px = (height_px as f64) / scene.fig_height_pt.max(1e-6);

    for (item_idx, item) in scene.items.iter().enumerate() {
        match item {
            SceneItem::BatchImage(bi) => {
                let entry = prepare_image_batch(
                    ctx,
                    bi,
                    (scene.fig_width_pt, scene.fig_height_pt),
                    (sx_px, sy_px),
                );
                bg_image_list.push(entry);
                bg_3d_list.push(None);
                bg_globe_list.push(None);
            }
            SceneItem::Batch3D(b3) => {
                let bg = prepare_3d_batch(ctx, b3, light_dir);
                bg_image_list.push(None);
                bg_3d_list.push(Some(bg));
                bg_globe_list.push(None);
                if let (Some(lc), Some(cache), Some(bundle)) =
                    (b3.layer_content.as_ref(), s3d_cache.as_mut(), s3d_bundle)
                    && let Some((_, _, vw, vh, _, _, _, _)) =
                        rect_to_viewport_and_scissor(b3.plot_box, dpi, width_px, height_px)
                {
                    let (u, vp) = crate::scene3d_gpu::build_scene3d_uniform(
                        &b3.camera,
                        vw,
                        vh,
                        dpi,
                        &lc.lighting,
                    );
                    let prep = cache.prepare_axes(ctx, bundle, b3.axes_id, &lc.content, &u, vp)?;
                    prepared_s3d_list[item_idx] = Some(prep);
                }
            }
            SceneItem::BatchGlobe(bg_item) => {
                let (bg3, bg_globe) = prepare_globe_batch(ctx, bg_item, light_dir);
                bg_image_list.push(None);
                bg_3d_list.push(Some(bg3));
                bg_globe_list.push(Some(bg_globe));
            }
            _ => {
                bg_image_list.push(None);
                bg_3d_list.push(None);
                bg_globe_list.push(None);
            }
        }
    }

    Ok(PreparedSceneResources {
        vbuf_2d,
        ibuf_2d,
        inst_buf,
        vbuf_3d,
        ibuf_3d,
        bg_2d,
        bg_image_list,
        bg_3d_list,
        bg_globe_list,
        prepared_s3d_list,
        s3d_cache,
        s3d_bundle,
    })
}

fn prepare_image_batch(
    ctx: &GpuContext,
    bi: &DrawBatchImage,
    fig_size_pt: (f64, f64),
    scale_px: (f64, f64),
) -> Option<(Arc<CachedImageTexture>, wgpu::BindGroup)> {
    let dest_w_px = (bi.rect_pt.width * scale_px.0).ceil().max(1.0) as u32;
    let dest_h_px = (bi.rect_pt.height * scale_px.1).ceil().max(1.0) as u32;
    let downsampled_storage: Vec<u8>;
    let (upload_key, upload_w, upload_h, upload_pixels): (u64, u32, u32, Option<&[u8]>) = if bi
        .preserve_coverage
        && bi.nearest
        && (bi.width > dest_w_px || bi.height > dest_h_px)
        && let Some(src_px) = bi.rgba_pixels.as_deref()
    {
        let dw = bi.width.min(dest_w_px).max(1);
        let dh = bi.height.min(dest_h_px).max(1);
        let k = bi.texture_key.rotate_left(17)
            ^ ((dw as u64) << 32)
            ^ (dh as u64)
            ^ 0x9e37_79b9_7f4a_7c15;
        downsampled_storage = crate::cpu_direct::downsample_rgba_coverage(
            src_px,
            bi.width as usize,
            bi.height as usize,
            dw as usize,
            dh as usize,
        );
        (k, dw, dh, Some(downsampled_storage.as_slice()))
    } else {
        (
            bi.texture_key,
            bi.width,
            bi.height,
            bi.rgba_pixels.as_deref().map(Vec::as_slice),
        )
    };
    let tex = ctx.get_or_upload_image(upload_key, upload_w, upload_h, upload_pixels)?;
    let ui = UniformsImage {
        fig_size: [fig_size_pt.0 as f32, fig_size_pt.1 as f32],
        _pad0: [0.0, 0.0],
        rect_pt: [
            bi.rect_pt.x as f32,
            bi.rect_pt.y as f32,
            bi.rect_pt.width as f32,
            bi.rect_pt.height as f32,
        ],
        uv_rect: bi.uv_rect,
    };
    let ubuf_img = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("plotato-image-ubuf"),
            contents: bytemuck::bytes_of(&ui),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let sampler = if bi.nearest {
        &ctx.sampler_nearest
    } else {
        &ctx.sampler_linear
    };
    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("plotato-image-bg"),
        layout: &ctx.bind_group_layout_image,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf_img.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&tex.view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    Some((tex, bg))
}

fn prepare_3d_batch(ctx: &GpuContext, b3: &DrawBatch3D, light_dir: [f32; 3]) -> wgpu::BindGroup {
    let aspect = if b3.plot_box.width.is_finite()
        && b3.plot_box.height.is_finite()
        && b3.plot_box.width > 0.0
    {
        (b3.plot_box.width / b3.plot_box.height.max(1.0)) as f32
    } else {
        1.0
    };
    let u3d = Uniforms3D {
        view_proj: b3.camera.view_proj(aspect).to_cols_array_2d(),
        light_dir,
        _pad: 0.0,
    };
    let ubuf_3d = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("plotato-3d-ubuf"),
            contents: bytemuck::bytes_of(&u3d),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("plotato-3d-bg"),
        layout: &ctx.bind_group_layout_3d,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ubuf_3d.as_entire_binding(),
        }],
    })
}

fn prepare_globe_batch(
    ctx: &GpuContext,
    bg_item: &DrawBatchGlobe,
    light_dir: [f32; 3],
) -> (wgpu::BindGroup, wgpu::BindGroup) {
    let aspect = if bg_item.plot_box.width.is_finite()
        && bg_item.plot_box.height.is_finite()
        && bg_item.plot_box.width > 0.0
    {
        (bg_item.plot_box.width / bg_item.plot_box.height.max(1.0)) as f32
    } else {
        1.0
    };
    let vp = bg_item.camera.view_proj(aspect).to_cols_array_2d();
    let ug = UniformsGlobe {
        view_proj: vp,
        light_dir: [light_dir[0], light_dir[1], light_dir[2], 0.0],
        ocean_color: bg_item.ocean_color,
        land_color: bg_item.land_color,
    };
    let ubuf_globe = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("plotato-globe-ubuf"),
            contents: bytemuck::bytes_of(&ug),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let bg_globe = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("plotato-globe-bg"),
        layout: &ctx.bind_group_layout_globe,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf_globe.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&ctx.land_mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&ctx.land_mask_sampler),
            },
        ],
    });
    let u3d = Uniforms3D {
        view_proj: vp,
        light_dir,
        _pad: 0.0,
    };
    let ubuf_3d = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("plotato-globe-3d-ubuf"),
            contents: bytemuck::bytes_of(&u3d),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let bg3 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("plotato-globe-3d-bg"),
        layout: &ctx.bind_group_layout_3d,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ubuf_3d.as_entire_binding(),
        }],
    });
    (bg3, bg_globe)
}
