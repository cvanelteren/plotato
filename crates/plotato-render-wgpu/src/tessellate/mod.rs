//! Fast 2D & 3D geometry tessellator producing flat vertex/index buffers for `wgpu`.

mod axes;
mod axes_3d;
mod axes_3d_frame;
mod display_list;
mod display_list_raster;
mod guides;
mod primitives;
mod scatter_pack;
mod series_1d;
mod series_2d;
mod sink;

use plotato_core::{AxesProjection, AxesSpec, FigureSpec, RenderOptions};
use plotato_layout::{AxesLayout, LayoutResult, PositionedText, Rect};
use plotato_style::{Color, Colormap, LineStyle, Theme};

use crate::WgpuError;
use crate::context::MarkerInstance;
use crate::scene::{
    Batch2DKind, DrawBatch2D, DrawBatchImage, DrawBatchMarkers, SceneCache, SceneItem,
};
use crate::tessellate_v2;
use crate::tessellate_v3;
use crate::text::{TextBbox, TextLabel};

pub(crate) use axes::{
    CartesianGridParams, CartesianTicksParams, WcsGraticuleParams, resolve_spine_x_span,
    resolve_spine_y_span, resolve_x_spine_y, resolve_y_spine_x, tessellate_cartesian_grid,
    tessellate_cartesian_ticks, tessellate_wcs_graticules, tick_endpoints,
};
pub(crate) use axes_3d::{tessellate_mesh_3d, tessellate_scatter_3d, tessellate_surface_3d};
pub(crate) use axes_3d_frame::{
    sort_translucent_triangles_3d, tessellate_axes_3d_back_chrome, tessellate_axes_3d_front_chrome,
    tessellate_axes_3d_ticks_and_labels,
};
pub(crate) use primitives::{
    DataMapper2D, Mapper3D, MeshBuilder2D, MeshBuilder3D, resolve_vmin_vmax,
};
#[cfg(test)]
pub(crate) use series_1d::decimate_line_minmax;
pub(crate) use series_1d::series_zorder;
pub(crate) use series_2d::{GeoRasterInput, tessellate_geo_raster};
pub(crate) use sink::MeshSink;

use axes::{collect_annotations, tessellate_axes_2d, tessellate_single_annotation};
use axes_3d::tessellate_axes_3d;
use guides::{tessellate_colorbar, tessellate_legend};

#[inline]
pub(crate) fn resolve_cmap(spec: &FigureSpec, name: &str) -> Colormap {
    spec.resolve_colormap(name).unwrap_or_else(|_| {
        Colormap::by_name("Viridis")
            .unwrap_or_else(|_| Colormap::from_stops("Viridis", &[Color::BLACK, Color::WHITE]))
    })
}

#[inline]
pub(crate) fn color_to_arr(c: Color, extra_alpha: f32) -> [f32; 4] {
    let r = if c.r.is_finite() {
        c.r.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let g = if c.g.is_finite() {
        c.g.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let b = if c.b.is_finite() {
        c.b.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let a =
        plotato_core::render_math::effective_alpha(f64::from(c.a), f64::from(extra_alpha)) as f32;
    [r, g, b, a]
}

pub(crate) struct SceneBuilder<'a> {
    pub b2: MeshBuilder2D,
    pub b3: MeshBuilder3D,
    pub fig_size_pt: (f64, f64),
    pub marker_instances: Vec<MarkerInstance>,
    pub items: Vec<SceneItem>,
    pub labels: Vec<TextLabel>,
    pub tick_label_ranges: Vec<(usize, std::ops::Range<usize>)>,
    pub spec: &'a FigureSpec,
    pub theme: &'a Theme,
    pub options: &'a RenderOptions,
    cur_2d_start: u32,
    cur_2d_scissor: Option<Rect>,
    cur_2d_kind: Batch2DKind,
    active_data_axes: Option<usize>,
}

impl<'a> SceneBuilder<'a> {
    fn new(
        fig_width_pt: f64,
        fig_height_pt: f64,
        spec: &'a FigureSpec,
        theme: &'a Theme,
        options: &'a RenderOptions,
    ) -> Self {
        let pooled = crate::scene::pool::take_scene_buffers();
        let mut b3 = MeshBuilder3D::new();
        b3.verts = pooled.vertices_3d;
        b3.indices = pooled.indices_3d;
        Self {
            b2: MeshBuilder2D::with_buffers(
                fig_width_pt,
                fig_height_pt,
                pooled.vertices_2d,
                pooled.indices_2d,
            ),
            b3,
            fig_size_pt: (fig_width_pt, fig_height_pt),
            marker_instances: pooled.marker_instances,
            items: pooled.items,
            labels: pooled.labels,
            tick_label_ranges: pooled.tick_label_ranges,
            spec,
            theme,
            options,
            cur_2d_start: 0,
            cur_2d_scissor: None,
            cur_2d_kind: Batch2DKind::Static,
            active_data_axes: None,
        }
    }

    pub(crate) fn begin_2d(&mut self, scissor: Option<Rect>) {
        let kind = match self.active_data_axes {
            Some(id) => Batch2DKind::Data(id),
            None => Batch2DKind::Static,
        };
        self.begin_2d_kind(scissor, kind);
    }

    pub(crate) fn begin_2d_kind(&mut self, scissor: Option<Rect>, kind: Batch2DKind) {
        if self.cur_2d_scissor != scissor || self.cur_2d_kind != kind {
            self.flush_2d();
            self.cur_2d_scissor = scissor;
            self.cur_2d_kind = kind;
            self.cur_2d_start = self.b2.idx_pos();
        }
    }

    pub(crate) fn set_active_data_axes(&mut self, axes_id: Option<usize>, scissor: Option<Rect>) {
        self.active_data_axes = axes_id;
        let kind = match axes_id {
            Some(id) => Batch2DKind::Data(id),
            None => Batch2DKind::Static,
        };
        self.begin_2d_kind(scissor, kind);
    }

    pub(crate) fn flush_2d(&mut self) {
        let end_idx = self.b2.idx_pos();
        if end_idx > self.cur_2d_start {
            self.items.push(SceneItem::Batch2D(DrawBatch2D {
                scissor: self.cur_2d_scissor,
                kind: self.cur_2d_kind,
                index_range: self.cur_2d_start..end_idx,
            }));
        }
        self.cur_2d_start = end_idx;
    }

    pub(crate) fn push_marker_instances(&mut self, scissor: Option<Rect>, start: u32, end: u32) {
        if end <= start {
            return;
        }
        self.flush_2d();
        let data_axes_id = self.active_data_axes;
        if let Some(SceneItem::BatchMarkers(prev)) = self.items.last_mut()
            && prev.scissor == scissor
            && prev.data_axes_id == data_axes_id
            && prev.instance_range.end == start
        {
            prev.instance_range.end = end;
        } else {
            self.items.push(SceneItem::BatchMarkers(DrawBatchMarkers {
                scissor,
                data_axes_id,
                instance_range: start..end,
            }));
        }
        self.cur_2d_scissor = scissor;
        self.cur_2d_start = self.b2.idx_pos();
    }

    pub(crate) fn push_image(&mut self, mut batch: DrawBatchImage) {
        let scissor = batch.scissor;
        batch.data_axes_id = self.active_data_axes;
        self.flush_2d();
        self.items.push(SceneItem::BatchImage(batch));
        self.cur_2d_scissor = scissor;
        self.cur_2d_start = self.b2.idx_pos();
    }
}

/// Build a complete `SceneCache` from `FigureSpec`, `LayoutResult`, and `RenderOptions`.
pub(crate) fn build_scene(
    spec: &FigureSpec,
    layout: &LayoutResult,
    options: &RenderOptions,
) -> Result<SceneCache, WgpuError> {
    let mut sb = SceneBuilder::new(
        layout.figure_width_pt,
        layout.figure_height_pt,
        spec,
        &layout.theme,
        options,
    );

    for al in &layout.axes {
        let Some(ax) = spec.axes_ref(al.axes_id) else {
            continue;
        };
        tessellate_axes_recursive(&mut sb, ax, al)?;
    }

    // Figure-relative overlays (`bounds_in_figure == true`) rendered AFTER all grid hosts
    // in global monotonic creation order (`inset.axes.id`).
    tessellate_all_figure_insets(&mut sb, spec, layout)?;

    // Colorbars & Legends (unclipped); record label boundary and opaque frame rects so
    // pre-legend labels (e.g. 3D ticks) are occluded behind framed legends/colorbars.
    let pre_overlay_label_end = sb.labels.len();
    let mut overlay_occluders: Vec<(Rect, f32)> = Vec::new();
    sb.begin_2d(None);
    for cb in &layout.colorbars {
        if let Some(frame_rect) = cb.frame_rect {
            overlay_occluders.push((frame_rect, 1.0));
        }
        tessellate_colorbar(
            &mut sb.b2,
            &mut sb.labels,
            cb,
            sb.spec,
            sb.theme,
            layout.figure_width_pt,
            layout.figure_height_pt,
        )?;
    }
    for leg in &layout.legends {
        if leg.frameon && (!leg.items.is_empty() || leg.title.is_some()) {
            let eff_a = (leg.facecolor.a * leg.framealpha).clamp(0.0, 1.0);
            if eff_a > 0.0 {
                overlay_occluders.push((leg.box_rect, eff_a));
            }
        }
        tessellate_legend(&mut sb.b2, &mut sb.labels, leg, sb.theme);
    }
    sb.flush_2d();

    for span in &layout.span_labels {
        push_positioned_label(&mut sb.labels, span);
    }
    if let Some(sup) = &layout.suptitle {
        push_positioned_label(&mut sb.labels, sup);
    }
    for ann in &spec.annotations {
        let px = ann.x * layout.figure_width_pt;
        let py = (1.0 - ann.y) * layout.figure_height_pt;
        tessellate_single_annotation(&mut sb, ann, px, py, None);
    }

    Ok(SceneCache {
        fig_width_pt: layout.figure_width_pt,
        fig_height_pt: layout.figure_height_pt,
        clear_color: layout.theme.figure_facecolor,
        font_family: layout.theme.font_families.join(", "),
        default_msaa: options.msaa,
        vertices_2d: sb.b2.verts,
        indices_2d: sb.b2.indices,
        marker_instances: sb.marker_instances,
        vertices_3d: sb.b3.verts,
        indices_3d: sb.b3.indices,
        items: sb.items,
        labels: sb.labels,
        pre_overlay_label_end,
        overlay_occluders,
        tick_label_ranges: sb.tick_label_ranges,
        text_mode: crate::native_fallback_text_mode(spec.text_mode),
    })
}

fn tessellate_axes_recursive(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
) -> Result<(), WgpuError> {
    match &ax.projection {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
            tessellate_axes_2d(sb, ax, al)?;
        }
        AxesProjection::ThreeD(cam) => {
            tessellate_axes_3d(sb, ax, al, cam)?;
        }
        AxesProjection::Polar => {
            tessellate_v2::tessellate_axes_polar(sb, ax, al)?;
        }
        AxesProjection::Geo {
            projection,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
            show_borders,
            show_rivers,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            lon_step,
            lat_step,
            show_lakes,
            round_boundary,
            show_minor_graticules,
            coast_color,
            border_color,
            river_color,
            lake_color,
            show_innerborders,
            innerborders_color,
            lon_lines,
            lat_lines,
            ..
        } => {
            tessellate_v2::tessellate_axes_geo(
                sb,
                ax,
                al,
                &tessellate_v2::GeoRenderParams {
                    projection: *projection,
                    show_coastlines: *show_coastlines,
                    show_graticules: *show_graticules,
                    ocean_color: *ocean_color,
                    land_color: *land_color,
                    show_borders: *show_borders,
                    show_rivers: *show_rivers,
                    center_lon: *center_lon,
                    lonlim: *lonlim,
                    latlim: *latlim,
                    boundinglat: *boundinglat,
                    lon_step: *lon_step,
                    lat_step: *lat_step,
                    lon_lines: lon_lines.as_deref(),
                    lat_lines: lat_lines.as_deref(),
                    show_lakes: *show_lakes,
                    round_boundary: *round_boundary,
                    show_minor_graticules: *show_minor_graticules,
                    coast_color: *coast_color,
                    border_color: *border_color,
                    river_color: *river_color,
                    lake_color: *lake_color,
                    show_innerborders: *show_innerborders,
                    innerborders_color: *innerborders_color,
                },
            )?;
        }
        AxesProjection::Globe3D { .. } => {
            tessellate_v2::tessellate_axes_globe3d(sb, ax, al)?;
        }
        AxesProjection::Taylor { .. } => {
            tessellate_v3::tessellate_axes_taylor(sb, ax, al)?;
        }
    }

    collect_annotations(sb, ax, al);
    let pb = al.plot_box;
    let is_inside_plot = |t: &PositionedText| -> bool {
        t.x >= pb.x && t.x <= pb.right() && t.y >= pb.y && t.y <= pb.bottom()
    };
    let push_styled_label =
        |sb: &mut SceneBuilder<'_>, t: &PositionedText, border: bool, border_w: f64, bbox: bool| {
            if t.text.is_empty() {
                return;
            }
            let text_bbox = if bbox {
                Some(TextBbox {
                    facecolor: Color::WHITE.with_alpha(0.92),
                    edgecolor: sb.theme.axes_edgecolor.with_alpha(0.85),
                    linewidth_pt: 0.5,
                    pad_x_pt: 3.0,
                    pad_y_pt: 1.8,
                    radius_pt: 1.5,
                })
            } else {
                None
            };
            sb.labels.push(TextLabel {
                text: t.text.clone(),
                x_pt: t.x,
                y_pt: t.y,
                font_size_pt: t.font_size,
                weight: t.weight,
                color: t.color,
                align: t.align,
                rotation_deg: t.rotation_deg,
                border_color: if border { Some(Color::WHITE) } else { None },
                border_width_pt: if border { border_w } else { 0.0 },
                bbox: text_bbox,
                linespacing: None,
                italic: false,
                font_family: None,
            });
        };
    if !matches!(ax.projection, AxesProjection::ThreeD(_)) {
        if let Some(xl) = &al.xlabel {
            push_positioned_label(&mut sb.labels, xl);
        }
        if let Some(yl) = &al.ylabel {
            push_positioned_label(&mut sb.labels, yl);
        }
    }
    // Outer titles and outer abc first
    if let Some(t) = &al.title
        && !is_inside_plot(t)
    {
        push_styled_label(sb, t, al.title_border, 2.0, al.title_bbox);
    }
    for t in &al.extra_titles {
        if !is_inside_plot(t) {
            push_styled_label(sb, t, al.title_border, 2.0, al.title_bbox);
        }
    }
    if let Some(a) = &al.abc_label
        && !a.text.is_empty()
        && !is_inside_plot(a)
    {
        push_styled_label(sb, a, al.abc_border, 2.0, al.abc_bbox);
    }
    // Inner titles and inner abc drawn LAST so they sit cleanly above all series & annotations
    if let Some(t) = &al.title
        && is_inside_plot(t)
    {
        push_styled_label(sb, t, al.title_border || !al.title_bbox, 2.5, al.title_bbox);
    }
    for t in &al.extra_titles {
        if is_inside_plot(t) {
            push_styled_label(sb, t, al.title_border || !al.title_bbox, 2.5, al.title_bbox);
        }
    }
    if let Some(a) = &al.abc_label
        && !a.text.is_empty()
        && is_inside_plot(a)
    {
        push_styled_label(sb, a, true, 2.0, al.abc_bbox);
    }

    for (panel_spec, panel_layout) in ax.panels.iter().zip(al.panels.iter()) {
        tessellate_axes_recursive(sb, &panel_spec.axes, &panel_layout.axes)?;
    }

    for (inset_spec, inset_layout) in ax.insets.iter().zip(al.insets.iter()) {
        if inset_spec.bounds_in_figure {
            continue;
        }
        tessellate_single_inset(sb, al.plot_box, inset_spec, inset_layout)?;
    }

    Ok(())
}

fn tessellate_single_inset(
    sb: &mut SceneBuilder<'_>,
    host_plot_box: Rect,
    inset_spec: &plotato_core::InsetSpec,
    inset_layout: &plotato_layout::InsetLayout,
) -> Result<(), WgpuError> {
    if inset_spec.indicate_zoom {
        let ind_col = if inset_spec.indicator_color.a > 0.0 {
            color_to_arr(inset_spec.indicator_color, 1.0)
        } else {
            color_to_arr(sb.theme.axes_edgecolor, 0.75)
        };
        let lw = inset_spec
            .indicator_linewidth
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.9);
        let conn_style = if inset_spec.indicator_dashed {
            LineStyle::Dashed
        } else {
            LineStyle::Solid
        };
        sb.begin_2d(Some(host_plot_box));
        if let Some(ind) = inset_layout.indicator_rect {
            if let Some(fc) = inset_spec.indicator_facecolor
                && fc.a > 0.0
            {
                sb.b2
                    .push_rect(ind.x, ind.y, ind.width, ind.height, color_to_arr(fc, 1.0));
            }
            sb.b2
                .push_rect_outline(ind.x, ind.y, ind.width, ind.height, lw, ind_col);
        }
        for &(p0, p1) in &inset_layout.connectors {
            sb.b2
                .push_polyline(&[(p0[0], p0[1]), (p1[0], p1[1])], lw, conn_style, ind_col);
        }
        sb.flush_2d();
    }

    tessellate_axes_recursive(sb, &inset_spec.axes, &inset_layout.axes)?;

    if matches!(inset_spec.axes.projection, AxesProjection::Cartesian2D)
        && inset_spec.axes.config.spines.is_none()
        && inset_spec.axes.config.axis_on
        && inset_spec.axes.config.frame_on
    {
        let ipb = inset_layout.axes.plot_box;
        sb.begin_2d(None);
        sb.b2.push_rect_outline(
            ipb.x,
            ipb.y,
            ipb.width,
            ipb.height,
            sb.theme.axes_linewidth,
            color_to_arr(sb.theme.axes_edgecolor, 1.0),
        );
        sb.flush_2d();
    }
    Ok(())
}

fn tessellate_all_figure_insets(
    sb: &mut SceneBuilder<'_>,
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<(), WgpuError> {
    fn collect<'a>(
        ax: &'a AxesSpec,
        al: &'a AxesLayout,
        out_list: &mut Vec<(
            usize,
            Rect,
            &'a plotato_core::InsetSpec,
            &'a plotato_layout::InsetLayout,
        )>,
    ) {
        for (panel_spec, panel_layout) in ax.panels.iter().zip(al.panels.iter()) {
            collect(&panel_spec.axes, &panel_layout.axes, out_list);
        }
        for (inset_spec, inset_layout) in ax.insets.iter().zip(al.insets.iter()) {
            if inset_spec.bounds_in_figure {
                out_list.push((inset_spec.axes.id, al.plot_box, inset_spec, inset_layout));
            }
            collect(&inset_spec.axes, &inset_layout.axes, out_list);
        }
    }

    let mut fig_insets = Vec::new();
    for al in &layout.axes {
        if let Some(ax) = spec.axes_ref(al.axes_id) {
            collect(ax, al, &mut fig_insets);
        }
    }
    fig_insets.sort_by_key(|(id, _, _, _)| *id);
    for (_, host_plot_box, inset_spec, inset_layout) in fig_insets {
        tessellate_single_inset(sb, host_plot_box, inset_spec, inset_layout)?;
    }
    Ok(())
}

pub(crate) use crate::text::push_positioned_label;
