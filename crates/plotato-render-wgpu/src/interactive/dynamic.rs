//! Dynamic per-frame 2D pan/zoom chrome, 3D orbit chrome, and live item bind groups.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use glam::Vec3;
use plotato_core::{
    AxesProjection, Camera3D, FigureSpec, ScaleKind, SeriesSpec, Tick, TickResult,
    compute_ticks_with_spec, scale_forward,
};
use plotato_layout::{AxesLayout, LayoutResult, Rect};
use wgpu::util::DeviceExt as _;

use crate::WgpuError;
use crate::context::{GpuContext, Uniforms2D, Uniforms3D, UniformsGlobe, UniformsImage};
use crate::scene::{SceneItem, rect_to_viewport_and_scissor};
use crate::scene3d_gpu::pipelines::Scene3DPipelineBundle;
use crate::scene3d_gpu::retained::{PreparedAxes3D, Scene3DLruCache};
use crate::tessellate::{
    CartesianGridParams, CartesianTicksParams, DataMapper2D, MeshBuilder2D, MeshBuilder3D,
    WcsGraticuleParams, resolve_spine_x_span, resolve_spine_y_span, resolve_x_spine_y,
    resolve_y_spine_x, sort_translucent_triangles_3d, tessellate_axes_3d_back_chrome,
    tessellate_axes_3d_front_chrome, tessellate_axes_3d_ticks_and_labels,
    tessellate_cartesian_grid, tessellate_cartesian_ticks, tessellate_wcs_graticules,
};
use crate::text::TextLabel;

use super::RetainedGpuScene;

pub(super) type ChromeRanges3D = (Range<u32>, Range<u32>, Range<u32>);

pub(super) struct DynamicInteractiveChrome {
    pub axes_bg_2d: HashMap<usize, wgpu::BindGroup>,
    pub axes_affine: HashMap<usize, ([f64; 2], [f64; 2])>,
    pub dyn_grid_ranges: HashMap<usize, (Rect, Range<u32>)>,
    pub dyn_ticks_ranges: HashMap<usize, Range<u32>>,
    pub moved_2d_axes: HashSet<usize>,
    pub dyn_labels: Vec<TextLabel>,
    pub dyn_3d_chrome: HashMap<usize, ChromeRanges3D>,
    pub dyn_translucent_ibufs: HashMap<usize, (wgpu::Buffer, u32)>,
    pub dyn_vbuf_3d: Option<wgpu::Buffer>,
    pub dyn_ibuf_3d: Option<wgpu::Buffer>,
    pub dyn_vbuf: Option<wgpu::Buffer>,
    pub dyn_ibuf: Option<wgpu::Buffer>,
}

pub(super) struct InteractiveItemBindGroups<'a> {
    pub bg_image_list: Vec<Option<wgpu::BindGroup>>,
    pub bg_3d_list: Vec<Option<wgpu::BindGroup>>,
    pub bg_globe_list: Vec<Option<wgpu::BindGroup>>,
    pub prepared_s3d_list: Vec<Option<PreparedAxes3D>>,
    pub s3d_bundle: Option<&'a Scene3DPipelineBundle>,
}

pub(super) fn build_dynamic_chrome(
    retained: &RetainedGpuScene,
    spec: &FigureSpec,
    ctx: &GpuContext,
) -> DynamicInteractiveChrome {
    let mut axes_bg_2d: HashMap<usize, wgpu::BindGroup> = HashMap::new();
    let mut axes_affine: HashMap<usize, ([f64; 2], [f64; 2])> = HashMap::new();
    let mut dyn_grid_ranges: HashMap<usize, (Rect, Range<u32>)> = HashMap::new();
    let mut dyn_ticks_ranges: HashMap<usize, Range<u32>> = HashMap::new();
    let mut moved_2d_axes: HashSet<usize> = HashSet::new();
    let mut dyn_b2 = MeshBuilder2D::new(retained.scene.fig_width_pt, retained.scene.fig_height_pt);
    let mut dyn_labels: Vec<TextLabel> = Vec::new();
    let eff_theme = spec.effective_theme();
    let theme = &eff_theme;
    let minor_alpha_ov = spec
        .theme_override
        .as_ref()
        .and_then(|o| o.grid_minor_alpha);
    let default_grid_minor = spec
        .theme_override
        .as_ref()
        .and_then(|o| o.axes_grid_minor)
        .unwrap_or(false);

    for al in &retained.base_layout.axes {
        let Some(ax) = spec.axes_ref(al.axes_id) else {
            continue;
        };
        if !matches!(
            ax.projection,
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
        ) {
            continue;
        }
        let new_x = ax.config.xlim.unwrap_or(al.x_bounds);
        let new_y = ax.config.ylim.unwrap_or(al.y_bounds);
        let moved = (new_x.0 - al.x_bounds.0).abs() > 1e-12
            || (new_x.1 - al.x_bounds.1).abs() > 1e-12
            || (new_y.0 - al.y_bounds.0).abs() > 1e-12
            || (new_y.1 - al.y_bounds.1).abs() > 1e-12;
        if !moved {
            continue;
        }
        let Some((scale, offset)) = compute_2d_affine(&Affine2DParams {
            pb: al.plot_box,
            old_x: al.x_bounds,
            old_y: al.y_bounds,
            new_x,
            new_y,
            xscale: &ax.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: ax.config.invert_y,
        }) else {
            continue;
        };

        moved_2d_axes.insert(al.axes_id);
        axes_affine.insert(al.axes_id, (scale, offset));
        let u2d = Uniforms2D::with_affine(
            retained.scene.fig_width_pt,
            retained.scene.fig_height_pt,
            [scale[0] as f32, scale[1] as f32],
            [offset[0] as f32, offset[1] as f32],
        );
        let ubuf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("plotato-axes-2d-ubuf"),
                contents: bytemuck::bytes_of(&u2d),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("plotato-axes-2d-bg"),
            layout: &ctx.bind_group_layout_2d,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf.as_entire_binding(),
            }],
        });
        axes_bg_2d.insert(al.axes_id, bg);

        let pb = al.plot_box;
        let mapper = DataMapper2D {
            plot_box: pb,
            x_bounds: new_x,
            y_bounds: new_y,
            xscale: &ax.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: ax.config.invert_y,
        };

        let grid_start = dyn_b2.idx_pos();
        let (x_ticks, y_ticks) = if let AxesProjection::Wcs(wcs) = &ax.projection {
            let has_img = ax.series.iter().any(|s| {
                matches!(
                    s,
                    SeriesSpec::Image { .. }
                        | SeriesSpec::GeoRaster { .. }
                        | SeriesSpec::QuadMesh { .. }
                        | SeriesSpec::GeoMesh { .. }
                )
            });
            let wcs_grid = tessellate_wcs_graticules(
                &mut dyn_b2,
                &WcsGraticuleParams {
                    wcs,
                    x_bounds: new_x,
                    y_bounds: new_y,
                    invert_x: ax.config.invert_x,
                    invert_y: ax.config.invert_y,
                    has_img,
                    theme,
                    mapper: &mapper,
                    need_primary_struct: true,
                },
            )
            .unwrap_or_default();
            (
                TickResult {
                    major: wcs_grid
                        .bottom_ticks
                        .into_iter()
                        .map(|t| Tick {
                            value: t.pixel_pos,
                            label: t.label,
                            is_major: true,
                        })
                        .collect(),
                    minor: Vec::new(),
                    step: 1.0,
                },
                TickResult {
                    major: wcs_grid
                        .left_ticks
                        .into_iter()
                        .map(|t| Tick {
                            value: t.pixel_pos,
                            label: t.label,
                            is_major: true,
                        })
                        .collect(),
                    minor: Vec::new(),
                    step: 1.0,
                },
            )
        } else {
            let x_ticks = compute_ticks_with_spec(
                new_x.0,
                new_x.1,
                &ax.config.xscale,
                6,
                ax.config.x_locator.as_ref(),
                ax.config.x_formatter.as_ref(),
            );
            let y_ticks = compute_ticks_with_spec(
                new_y.0,
                new_y.1,
                &ax.config.yscale,
                6,
                ax.config.y_locator.as_ref(),
                ax.config.y_formatter.as_ref(),
            );
            let gmx = ax.config.grid_minor_x.unwrap_or(default_grid_minor);
            let gmy = ax.config.grid_minor_y.unwrap_or(default_grid_minor);
            tessellate_cartesian_grid(
                &mut dyn_b2,
                &CartesianGridParams {
                    pb,
                    ax,
                    x_ticks: &x_ticks,
                    y_ticks: &y_ticks,
                    grid_minor_x: gmx,
                    grid_minor_y: gmy,
                    theme,
                    minor_alpha_override: minor_alpha_ov,
                    mapper: &mapper,
                },
            );
            (x_ticks, y_ticks)
        };
        let grid_end = dyn_b2.idx_pos();
        dyn_grid_ranges.insert(al.axes_id, (pb, grid_start..grid_end));

        let ticks_start = dyn_b2.idx_pos();
        let (sx0, sx1, _) = resolve_spine_x_span(pb, al.spine_x_bounds, &mapper);
        let (sy0, sy1, _) = resolve_spine_y_span(pb, al.spine_y_bounds, &mapper);
        let x_spine_y = resolve_x_spine_y(pb, al.x_spine_loc.as_deref(), &mapper);
        let y_spine_x = resolve_y_spine_x(pb, al.y_spine_loc.as_deref(), &mapper);
        tessellate_cartesian_ticks(
            &mut dyn_b2,
            &mut dyn_labels,
            &CartesianTicksParams {
                pb,
                ax,
                x_ticks: &x_ticks,
                y_ticks: &y_ticks,
                show_x_ticklabels: al.show_x_ticklabels,
                show_y_ticklabels: al.show_y_ticklabels,
                tick_rotation_x: al.tick_rotation_x,
                tick_rotation_y: al.tick_rotation_y,
                sx_span: (sx0, sx1),
                sy_span: (sy0, sy1),
                x_spine_y,
                y_spine_x,
                x_tick_loc: al.x_tick_loc,
                y_tick_loc: al.y_tick_loc,
                tick_dir_x: al.tick_dir_x,
                tick_dir_y: al.tick_dir_y,
                tick_label_size_x: al.tick_label_size_x,
                tick_label_size_y: al.tick_label_size_y,
                theme,
                mapper: &mapper,
            },
        );
        let ticks_end = dyn_b2.idx_pos();
        dyn_ticks_ranges.insert(al.axes_id, ticks_start..ticks_end);
    }

    let mut dyn_b3 = MeshBuilder3D::new();
    let mut dyn_3d_chrome: HashMap<usize, ChromeRanges3D> = HashMap::new();
    let mut dyn_translucent_ibufs: HashMap<usize, (wgpu::Buffer, u32)> = HashMap::new();
    for item in &retained.scene.items {
        let SceneItem::Batch3D(b3) = item else {
            continue;
        };
        let live_cam = live_camera_3d(spec, b3.axes_id, &b3.camera);
        if live_cam == b3.camera {
            continue;
        }
        if let (Some(ax), Some(al)) = (
            spec.axes_ref(b3.axes_id),
            find_axes_layout(&retained.base_layout, b3.axes_id),
        ) {
            let (bs, bl) = tessellate_axes_3d_back_chrome(&mut dyn_b3, ax, al, &live_cam, theme);
            let fl = tessellate_axes_3d_front_chrome(&mut dyn_b3, &live_cam, theme);
            dyn_3d_chrome.insert(b3.axes_id, (bs, bl, fl));

            moved_2d_axes.insert(b3.axes_id);
            let ticks_start = dyn_b2.idx_pos();
            tessellate_axes_3d_ticks_and_labels(
                &mut dyn_b2,
                &mut dyn_labels,
                ax,
                al,
                &live_cam,
                theme,
            );
            let ticks_end = dyn_b2.idx_pos();
            dyn_ticks_ranges.insert(b3.axes_id, ticks_start..ticks_end);
        }
        if !b3.translucent_base_indices.is_empty() {
            let sorted = sort_translucent_triangles_3d(
                &retained.scene.vertices_3d,
                &b3.translucent_base_indices,
                &live_cam,
                b3.plot_box,
            );
            let count = sorted.len() as u32;
            let buf = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("plotato-dyn-3d-trans-ibuf"),
                    contents: bytemuck::cast_slice(&sorted),
                    usage: wgpu::BufferUsages::INDEX,
                });
            dyn_translucent_ibufs.insert(b3.axes_id, (buf, count));
        }
    }

    let has_dyn_3d = !dyn_b3.verts.is_empty() && !dyn_b3.indices.is_empty();
    let dyn_vbuf_3d = has_dyn_3d.then(|| {
        ctx.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("plotato-dyn-3d-chrome-vbuf"),
                contents: bytemuck::cast_slice(&dyn_b3.verts),
                usage: wgpu::BufferUsages::VERTEX,
            })
    });
    let dyn_ibuf_3d = has_dyn_3d.then(|| {
        ctx.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("plotato-dyn-3d-chrome-ibuf"),
                contents: bytemuck::cast_slice(&dyn_b3.indices),
                usage: wgpu::BufferUsages::INDEX,
            })
    });

    let has_dyn_2d = !dyn_b2.verts.is_empty() && !dyn_b2.indices.is_empty();
    let dyn_vbuf = has_dyn_2d.then(|| {
        ctx.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("plotato-dyn-chrome-vbuf"),
                contents: bytemuck::cast_slice(&dyn_b2.verts),
                usage: wgpu::BufferUsages::VERTEX,
            })
    });
    let dyn_ibuf = has_dyn_2d.then(|| {
        ctx.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("plotato-dyn-chrome-ibuf"),
                contents: bytemuck::cast_slice(&dyn_b2.indices),
                usage: wgpu::BufferUsages::INDEX,
            })
    });

    DynamicInteractiveChrome {
        axes_bg_2d,
        axes_affine,
        dyn_grid_ranges,
        dyn_ticks_ranges,
        moved_2d_axes,
        dyn_labels,
        dyn_3d_chrome,
        dyn_translucent_ibufs,
        dyn_vbuf_3d,
        dyn_ibuf_3d,
        dyn_vbuf,
        dyn_ibuf,
    }
}

pub(super) fn prepare_interactive_item_bgs<'a>(
    retained: &RetainedGpuScene,
    spec: &FigureSpec,
    ctx: &'a GpuContext,
    axes_affine: &HashMap<usize, ([f64; 2], [f64; 2])>,
    s3d_guard: &mut Scene3DLruCache,
    dpi: f64,
    size_px: (u32, u32),
) -> Result<InteractiveItemBindGroups<'a>, WgpuError> {
    let (width_px, height_px) = size_px;
    let light_dir = Vec3::new(0.38, -0.52, 0.76).normalize().to_array();
    let mut bg_image_list: Vec<Option<wgpu::BindGroup>> =
        Vec::with_capacity(retained.scene.items.len());
    let mut bg_3d_list: Vec<Option<wgpu::BindGroup>> =
        Vec::with_capacity(retained.scene.items.len());
    let mut bg_globe_list: Vec<Option<wgpu::BindGroup>> =
        Vec::with_capacity(retained.scene.items.len());
    let mut prepared_s3d_list: Vec<Option<PreparedAxes3D>> = vec![None; retained.scene.items.len()];
    let has_s3d_layers = retained
        .scene
        .items
        .iter()
        .any(|item| matches!(item, SceneItem::Batch3D(b3) if b3.layer_content.is_some()));
    let s3d_bundle = has_s3d_layers.then(|| ctx.scene3d_pipelines());
    s3d_guard.begin_frame();

    for (idx, item) in retained.scene.items.iter().enumerate() {
        match item {
            SceneItem::BatchImage(bi) => {
                if let Some(tex) = retained.image_textures[idx].as_ref() {
                    let (rx, ry, rw, rh) = if let Some(aid) = bi.data_axes_id
                        && let Some(&(sc, off)) = axes_affine.get(&aid)
                    {
                        let x0 = bi.rect_pt.x * sc[0] + off[0];
                        let y0 = bi.rect_pt.y * sc[1] + off[1];
                        let x1 = bi.rect_pt.right() * sc[0] + off[0];
                        let y1 = bi.rect_pt.bottom() * sc[1] + off[1];
                        (x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs())
                    } else {
                        (
                            bi.rect_pt.x,
                            bi.rect_pt.y,
                            bi.rect_pt.width,
                            bi.rect_pt.height,
                        )
                    };
                    let ui = UniformsImage {
                        fig_size: [
                            retained.scene.fig_width_pt as f32,
                            retained.scene.fig_height_pt as f32,
                        ],
                        _pad0: [0.0, 0.0],
                        rect_pt: [rx as f32, ry as f32, rw as f32, rh as f32],
                        uv_rect: bi.uv_rect,
                    };
                    let ubuf_img =
                        ctx.device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("plotato-retained-img-ubuf"),
                                contents: bytemuck::bytes_of(&ui),
                                usage: wgpu::BufferUsages::UNIFORM,
                            });
                    let sampler = if bi.nearest {
                        &ctx.sampler_nearest
                    } else {
                        &ctx.sampler_linear
                    };
                    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("plotato-retained-img-bg"),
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
                    bg_image_list.push(Some(bg));
                } else {
                    bg_image_list.push(None);
                }
                bg_3d_list.push(None);
                bg_globe_list.push(None);
            }
            SceneItem::Batch3D(b3) => {
                let cam = live_camera_3d(spec, b3.axes_id, &b3.camera);
                let aspect = if b3.plot_box.width.is_finite()
                    && b3.plot_box.height.is_finite()
                    && b3.plot_box.width > 0.0
                {
                    (b3.plot_box.width / b3.plot_box.height.max(1.0)) as f32
                } else {
                    1.0
                };
                let u3d = Uniforms3D {
                    view_proj: cam.view_proj(aspect).to_cols_array_2d(),
                    light_dir,
                    _pad: 0.0,
                };
                let ubuf_3d = ctx
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-retained-3d-ubuf"),
                        contents: bytemuck::bytes_of(&u3d),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("plotato-retained-3d-bg"),
                    layout: &ctx.bind_group_layout_3d,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ubuf_3d.as_entire_binding(),
                    }],
                });
                bg_image_list.push(None);
                bg_3d_list.push(Some(bg));
                bg_globe_list.push(None);
                if let (Some(lc), Some(bundle)) = (b3.layer_content.as_ref(), s3d_bundle)
                    && let Some((_, _, vw, vh, _, _, _, _)) =
                        rect_to_viewport_and_scissor(b3.plot_box, dpi, width_px, height_px)
                {
                    let (u, vp) =
                        crate::scene3d_gpu::build_scene3d_uniform(&cam, vw, vh, dpi, &lc.lighting);
                    let prep =
                        s3d_guard.prepare_axes(ctx, bundle, b3.axes_id, &lc.content, &u, vp)?;
                    prepared_s3d_list[idx] = Some(prep);
                }
            }
            SceneItem::BatchGlobe(bg_item) => {
                let cam = live_camera_3d(spec, bg_item.axes_id, &bg_item.camera);
                let aspect = if bg_item.plot_box.width.is_finite()
                    && bg_item.plot_box.height.is_finite()
                    && bg_item.plot_box.width > 0.0
                {
                    (bg_item.plot_box.width / bg_item.plot_box.height.max(1.0)) as f32
                } else {
                    1.0
                };
                let vp = cam.view_proj(aspect).to_cols_array_2d();
                let ug = UniformsGlobe {
                    view_proj: vp,
                    light_dir: [light_dir[0], light_dir[1], light_dir[2], 0.0],
                    ocean_color: bg_item.ocean_color,
                    land_color: bg_item.land_color,
                };
                let ubuf_globe = ctx
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("plotato-retained-globe-ubuf"),
                        contents: bytemuck::bytes_of(&ug),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let bg_globe = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("plotato-retained-globe-bg"),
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
                        label: Some("plotato-retained-globe-3d-ubuf"),
                        contents: bytemuck::bytes_of(&u3d),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let bg3 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("plotato-retained-globe-3d-bg"),
                    layout: &ctx.bind_group_layout_3d,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ubuf_3d.as_entire_binding(),
                    }],
                });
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

    Ok(InteractiveItemBindGroups {
        bg_image_list,
        bg_3d_list,
        bg_globe_list,
        prepared_s3d_list,
        s3d_bundle,
    })
}

pub(super) fn find_axes_layout(layout: &LayoutResult, axes_id: usize) -> Option<&AxesLayout> {
    fn search(al: &AxesLayout, target: usize) -> Option<&AxesLayout> {
        if al.axes_id == target {
            return Some(al);
        }
        for p in &al.panels {
            if let Some(found) = search(&p.axes, target) {
                return Some(found);
            }
        }
        for ins in &al.insets {
            if let Some(found) = search(&ins.axes, target) {
                return Some(found);
            }
        }
        None
    }
    for al in &layout.axes {
        if let Some(found) = search(al, axes_id) {
            return Some(found);
        }
    }
    None
}

struct Affine2DParams<'a> {
    pb: Rect,
    old_x: (f64, f64),
    old_y: (f64, f64),
    new_x: (f64, f64),
    new_y: (f64, f64),
    xscale: &'a ScaleKind,
    yscale: &'a ScaleKind,
    invert_x: bool,
    invert_y: bool,
}

fn compute_2d_affine(p: &Affine2DParams<'_>) -> Option<([f64; 2], [f64; 2])> {
    if p.pb.width <= 0.0 || p.pb.height <= 0.0 {
        return None;
    }
    let ox0 = scale_forward(p.old_x.0, p.xscale);
    let ox1 = scale_forward(p.old_x.1, p.xscale);
    let nx0 = scale_forward(p.new_x.0, p.xscale);
    let nx1 = scale_forward(p.new_x.1, p.xscale);
    let oy0 = scale_forward(p.old_y.0, p.yscale);
    let oy1 = scale_forward(p.old_y.1, p.yscale);
    let ny0 = scale_forward(p.new_y.0, p.yscale);
    let ny1 = scale_forward(p.new_y.1, p.yscale);

    let (u_old_0, u_old_1) = if p.invert_x { (ox1, ox0) } else { (ox0, ox1) };
    let (u_new_0, u_new_1) = if p.invert_x { (nx1, nx0) } else { (nx0, nx1) };
    let du_new = u_new_1 - u_new_0;
    if !du_new.is_finite() || du_new.abs() < 1e-18 {
        return None;
    }
    let sx = (u_old_1 - u_old_0) / du_new;
    let tx = p.pb.x + ((u_old_0 - u_new_0) / du_new) * p.pb.width - sx * p.pb.x;

    // Screen Y runs top (pb.y = max data y) to bottom (pb.bottom = min data y) when !invert_y.
    let (v_old_0, v_old_1) = if p.invert_y { (oy0, oy1) } else { (oy1, oy0) };
    let (v_new_0, v_new_1) = if p.invert_y { (ny0, ny1) } else { (ny1, ny0) };
    let dv_new = v_new_1 - v_new_0;
    if !dv_new.is_finite() || dv_new.abs() < 1e-18 {
        return None;
    }
    let sy = (v_old_1 - v_old_0) / dv_new;
    let ty = p.pb.y + ((v_old_0 - v_new_0) / dv_new) * p.pb.height - sy * p.pb.y;

    if sx.is_finite() && sy.is_finite() && tx.is_finite() && ty.is_finite() {
        Some(([sx, sy], [tx, ty]))
    } else {
        None
    }
}

pub(super) fn live_camera_3d(spec: &FigureSpec, axes_id: usize, fallback: &Camera3D) -> Camera3D {
    if let Some(ax) = spec.axes_ref(axes_id) {
        match &ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                return cam.clone();
            }
            _ => {}
        }
    }
    fallback.clone()
}
