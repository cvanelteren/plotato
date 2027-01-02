//! Globe3D orthographic sphere rendering and 3D axes rendering.

use super::axes_2d::*;
use super::geo::*;
use super::geo_series::*;
use super::prelude::*;
use super::primitives::*;
use plotato_core::display_list::DisplayRect;
use plotato_core::scene3d::Frame3D;
use plotato_core::scene3d::frame_draw::{
    CubeOctant, TickLabelInputs, back_grid_segments, compute_3d_ticks_and_labels,
};
use plotato_core::scene3d::painter_3d::{
    OrthoGlobe3dSink, Prim3dKind, Vector3dProfile, collect_sorted_3d_prims,
    try_lower_ortho_globe_3d_series,
};
use plotato_geo::globe_disc_bounds;

// ---------------------------------------------------------------------------
// Globe3D Rendering (Crisp Vector Orthographic Projection)
// ---------------------------------------------------------------------------

pub(super) fn globe_disc_rect(plot_box: Rect) -> Rect {
    let (x, y, w, h) = globe_disc_bounds(plot_box.x, plot_box.y, plot_box.width, plot_box.height);
    Rect::new(x, y, w, h)
}

struct PdfOrthoGlobeSink<'a, 'b> {
    surface: &'a mut Surface<'b>,
    mapper: &'a DataMapper2D<'a>,
    theme: &'a Theme,
}

impl OrthoGlobe3dSink for PdfOrthoGlobeSink<'_, '_> {
    fn map_ortho(&self, px: f64, py: f64) -> Option<[f64; 2]> {
        self.mapper.map_point(px, py)
    }

    fn strict_colormap(&self) -> bool {
        false
    }

    fn emit_polyline_runs(
        &mut self,
        runs: &[Vec<[f64; 2]>],
        color: Color,
        linewidth: f64,
        alpha: f32,
    ) {
        let c = color.with_alpha(color.a * alpha);
        for seg in runs {
            if seg.len() >= 2 {
                stroke_polyline(self.surface, seg, c, linewidth, &[], false);
            }
        }
    }

    fn emit_scatter_point(&mut self, pos: [f64; 2], radius_pt: f64, color: Color, alpha: f32) {
        let fill = color.with_alpha(color.a * alpha);
        draw_marker(
            self.surface,
            pos[0],
            pos[1],
            radius_pt,
            MarkerShape::Circle,
            fill,
            Some((self.theme.axes_edgecolor.with_alpha(0.3 * alpha), 0.3)),
        );
    }
}

pub(super) struct Globe3dConfig<'a> {
    pub(super) cam: &'a Camera3D,
    pub(super) show_coastlines: bool,
    pub(super) show_graticules: bool,
    pub(super) ocean_color: Color,
    pub(super) land_color: Color,
    pub(super) show_borders: bool,
    pub(super) show_rivers: bool,
}

pub(super) fn render_axes_globe3d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    cfg: &Globe3dConfig<'_>,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let cam = cfg.cam;
    let show_coastlines = cfg.show_coastlines;
    let show_graticules = cfg.show_graticules;
    let ocean_color = cfg.ocean_color;
    let land_color = cfg.land_color;
    let show_borders = cfg.show_borders;
    let show_rivers = cfg.show_rivers;
    plotato_core::scene3d::ensure_no_unimplemented_layers(&ax.series, "pdf")
        .map_err(|e| PdfError::Generation(e.to_string()))?;
    let pb = ax_layout.plot_box;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    fill_rect(surface, pb, bg);

    let disc_box = globe_disc_rect(pb);
    let radius_pt = 0.5 * disc_box.width;
    if !radius_pt.is_finite() || radius_pt <= 0.0 {
        draw_axes_texts(surface, ax_layout, fonts);
        return Ok(());
    }
    let cx = disc_box.center_x();
    let cy = disc_box.center_y();
    let circle_path = build_circle_path(cx, cy, radius_pt);

    let projection = GeoProjection::Orthographic {
        center_lon: cam.azim_deg,
        center_lat: cam.elev_deg,
    };
    let mapper = DataMapper2D {
        plot_box: disc_box,
        figure_size_pt: ax_layout.figure_size_pt,
        x_bounds: (-1.0, 1.0),
        y_bounds: (-1.0, 1.0),
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
    };

    // 1. Clean circular ocean disc
    if ocean_color.a > 0.0
        && let Some(ref cp) = circle_path
    {
        surface.set_fill(Some(make_fill(ocean_color)));
        surface.set_stroke(None);
        surface.draw_path(cp);
    }

    // 2. Clipped globe interior: graticules, land polygons, coastlines, borders, rivers, data overlays
    with_path_clip(surface, circle_path.as_ref(), |surface| {
        if show_graticules {
            let grat_col = theme.grid_color.with_alpha(0.22);
            for line in graticule_lines(projection, 20.0, 20.0) {
                let mapped: Vec<[f64; 2]> = line
                    .iter()
                    .filter_map(|p| mapper.map_point(p[0], p[1]))
                    .collect();
                stroke_polyline(surface, &mapped, grat_col, 0.45, &[], false);
            }
        }

        if show_coastlines {
            let coast_col = Color::from_rgba8(0x4A, 0x55, 0x68, 255);
            for poly in world_coastlines() {
                let clipped = orthographic_clip_polygon(poly, cam.azim_deg, cam.elev_deg);
                if land_color.a > 0.0 {
                    for ring in &clipped.fills {
                        let mapped: Vec<[f64; 2]> = ring
                            .iter()
                            .filter_map(|p| mapper.map_point(p[0], p[1]))
                            .collect();
                        fill_stroke_polygon(surface, &mapped, Some(land_color), None);
                    }
                }
                for seg in &clipped.arcs {
                    let mapped: Vec<[f64; 2]> = seg
                        .iter()
                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                        .collect();
                    stroke_polyline(surface, &mapped, coast_col, 0.55, &[], false);
                }
            }
        }

        if show_borders {
            let border_col = Color::from_rgba8(0x64, 0x74, 0x8B, 255);
            render_geo_polylines(
                surface,
                world_borders(),
                projection,
                0.0,
                &mapper,
                border_col,
                0.45,
            );
        }

        if show_rivers {
            let river_col = Color::from_rgba8(0x4A, 0x90, 0xD9, 255);
            render_geo_polylines(
                surface,
                world_rivers(),
                projection,
                0.0,
                &mapper,
                river_col,
                0.5,
            );
        }

        let mut order: Vec<usize> = (0..ax.series.len()).collect();
        order.sort_by_key(|&i| series_zorder(&ax.series[i]));
        let basis = OrthoBasis::new(cam.azim_deg, cam.elev_deg);

        for idx in order {
            let handled = {
                let mut sink = PdfOrthoGlobeSink {
                    surface,
                    mapper: &mapper,
                    theme,
                };
                try_lower_ortho_globe_3d_series(
                    spec,
                    &ax.series[idx],
                    basis.as_ref(),
                    &ax.config.color_norm,
                    theme,
                    &mut sink,
                )
                .map_err(|e| PdfError::Generation(e.to_string()))?
            };
            if !handled {
                let geo = plotato_core::geo_plots::marks::GeoCtx {
                    projection,
                    center_lon: 0.0,
                    lonlim: None,
                    latlim: None,
                    boundinglat: None,
                    round_boundary: true,
                    extent_clip: false,
                };
                render_geo_series(
                    surface,
                    spec,
                    &ax.series[idx],
                    geo,
                    &mapper,
                    (&ax.config.color_norm, ax.config.hatch, theme, fonts),
                )?;
            }
        }

        for ann in &ax.annotations {
            let pos = if ann.in_axes_fraction {
                Some([pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height])
            } else {
                project_lonlat(ann.x, ann.y, projection).and_then(|p| mapper.map_point(p[0], p[1]))
            };
            if let Some([ax_x, ax_y]) = pos {
                draw_annotation(surface, fonts, ann, ax_x, ax_y, theme);
            }
        }

        let patch_geo = plotato_core::geo_plots::marks::GeoCtx {
            projection,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            round_boundary: true,
            extent_clip: false,
        };
        for patch in &ax.patches {
            render_geo_patch(
                surface,
                spec,
                patch,
                patch_geo,
                &mapper,
                (&ax.config.color_norm, theme, fonts),
            );
        }

        Ok(())
    })?;

    // 3. Sharp outer circular horizon border
    let globe_border_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(Color::from_rgba8(0x22, 0x25, 0x2A, 255));
    if let Some(ref cp) = circle_path
        && let Some(stroke) =
            make_stroke(globe_border_col, 0.85, &[], LineCap::Round, LineJoin::Round)
    {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(cp);
    }

    draw_axes_texts(surface, ax_layout, fonts);

    Ok(())
}

// ---------------------------------------------------------------------------
// 3D Axes Rendering (Camera3D + Wireframe Box + Painter's Sort)
// ---------------------------------------------------------------------------

pub(super) fn render_axes_3d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = ax_layout.plot_box;
    let z_bounds = ax_layout.z_bounds.unwrap_or((0.0, 1.0));

    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if ax.config.axis_on || ax.config.facecolor.is_some() {
        fill_rect(surface, pb, bg);
    }

    let frame = Frame3D::from_axes_spec(
        cam.clone(),
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        ax,
        ax_layout.x_bounds,
        ax_layout.y_bounds,
        z_bounds,
    );
    let oct = CubeOctant::from_camera(cam);
    let edge_col = theme.axes_edgecolor;
    let edge_lw = theme.axes_linewidth;

    if ax.config.axis_on {
        // 1. Back panes and grid on the 3 cube faces facing away from the camera
        let pane_fill = bg.lerp(theme.axes_edgecolor, 0.035);
        let grid_col = theme.grid_color.with_alpha(theme.grid_alpha.max(0.08));
        let grid_lw = (theme.grid_linewidth * 0.85).max(0.45);
        for face in oct.back_pane_quads() {
            let pts: [[f64; 2]; 4] = face.map(|p| {
                let pr = frame.project_pt(p);
                [pr[0], pr[1]]
            });
            fill_stroke_polygon(surface, &pts, Some(pane_fill), None);
        }
        let x_vals: Vec<f64> = ax_layout.x_ticks.major.iter().map(|t| t.value).collect();
        let y_vals: Vec<f64> = ax_layout.y_ticks.major.iter().map(|t| t.value).collect();
        let z_vals: Option<Vec<f64>> = ax_layout
            .z_ticks
            .as_ref()
            .map(|zt| zt.major.iter().map(|t| t.value).collect());
        for (a, b) in back_grid_segments(&frame, &oct, &x_vals, &y_vals, z_vals.as_deref()) {
            let pa = frame.project_pt(a);
            let pb_p = frame.project_pt(b);
            stroke_line(
                surface,
                [pa[0], pa[1]],
                [pb_p[0], pb_p[1]],
                grid_col,
                grid_lw,
                &[],
                LineCap::Round,
            );
        }

        // 2. Back wireframe bounding cube edges
        for (a, b) in oct.back_cube_edges() {
            let pa = frame.project_pt(a);
            let pb_p = frame.project_pt(b);
            stroke_line(
                surface,
                [pa[0], pa[1]],
                [pb_p[0], pb_p[1]],
                edge_col,
                edge_lw,
                &[],
                LineCap::Round,
            );
        }
    }

    // 3. Collect 3D primitives with exact 3D intersection splitting when multiple solid series
    // coexist, plus exact barycentric scatter occlusion and painter's sort back-to-front.
    if super::projection_3d_layers::has_layer_series(ax) {
        super::projection_3d_layers::render_axes_3d_layers(
            surface, spec, ax, ax_layout, cam, theme, fonts,
        )?;
    } else {
        let prims = collect_sorted_3d_prims(spec, ax, &frame, theme, &Vector3dProfile::PDF)
            .map_err(|e| PdfError::Generation(e.to_string()))?;

        with_rect_clip(surface, pb, |surface| {
            for prim in prims {
                match prim.kind {
                    Prim3dKind::Quad {
                        pts, fill, stroke, ..
                    } => {
                        fill_stroke_polygon(surface, &pts, Some(fill), stroke);
                    }
                    Prim3dKind::Tri {
                        pts, fill, stroke, ..
                    } => {
                        fill_stroke_polygon(surface, &pts, Some(fill), stroke);
                    }
                    Prim3dKind::Line {
                        p0,
                        p1,
                        color,
                        width,
                        linestyle,
                        dash_pattern,
                        dash_offset,
                        ..
                    } => {
                        let (dash, cap) = resolve_line_dash_and_cap(
                            linestyle,
                            width,
                            dash_pattern.as_deref(),
                            None,
                        );
                        let off = dash_offset.filter(|v| v.is_finite()).unwrap_or(0.0);
                        stroke_line_with_offset(surface, p0, p1, color, width, (&dash, off), cap);
                    }
                    Prim3dKind::Point {
                        p,
                        radius,
                        color,
                        stroke,
                        ..
                    } => {
                        draw_marker(
                            surface,
                            p[0],
                            p[1],
                            radius,
                            MarkerShape::Circle,
                            color,
                            stroke,
                        );
                    }
                }
            }
            Ok(())
        })?;
    }

    if ax.config.axis_on {
        // 4. Subtle front wireframe edges
        let front_col = edge_col.with_alpha(edge_col.a * 0.35);
        for (a, b) in oct.front_cube_edges() {
            let pa = frame.project_pt(a);
            let pb_p = frame.project_pt(b);
            stroke_line(
                surface,
                [pa[0], pa[1]],
                [pb_p[0], pb_p[1]],
                front_col,
                edge_lw * 0.7,
                &[],
                LineCap::Round,
            );
        }

        // 5. Projected 3D tick marks, tick labels, and X/Y/Z axis labels (matching SVG/CPU/WGPU)
        let x_ticks: Vec<(f64, &str)> = ax_layout
            .x_ticks
            .major
            .iter()
            .map(|t| (t.value, t.label.as_str()))
            .collect();
        let y_ticks: Vec<(f64, &str)> = ax_layout
            .y_ticks
            .major
            .iter()
            .map(|t| (t.value, t.label.as_str()))
            .collect();
        let z_ticks: Option<Vec<(f64, &str)>> = ax_layout.z_ticks.as_ref().map(|zt| {
            zt.major
                .iter()
                .map(|t| (t.value, t.label.as_str()))
                .collect()
        });
        let ticks_layout = compute_3d_ticks_and_labels(
            &frame,
            &oct,
            &TickLabelInputs {
                x_ticks: &x_ticks,
                show_x: ax_layout.show_x_ticklabels,
                y_ticks: &y_ticks,
                show_y: ax_layout.show_y_ticklabels,
                z_ticks: z_ticks.as_deref(),
                xlabel: ax.config.xlabel.as_deref(),
                ylabel: ax.config.ylabel.as_deref(),
                zlabel: ax.config.zlabel.as_deref(),
            },
            theme,
        );
        for (mark, lbl) in &ticks_layout.ticks {
            stroke_line(
                surface,
                mark.a,
                mark.b,
                theme.tick_color,
                theme.tick_major_width,
                &[],
                LineCap::Butt,
            );
            draw_text_anchored(
                surface,
                fonts,
                &lbl.text,
                [lbl.x_pt, lbl.y_pt],
                AnchoredTextStyle {
                    font_size: lbl.font_size_pt,
                    weight: FontWeight::Normal,
                    color: lbl.color,
                    align: lbl.align,
                    rotation_deg: lbl.rotation_deg,
                },
            );
        }
        for lbl in [
            ticks_layout.x_axis_label.as_ref(),
            ticks_layout.y_axis_label.as_ref(),
            ticks_layout.z_axis_label.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            draw_text_anchored(
                surface,
                fonts,
                &lbl.text,
                [lbl.x_pt, lbl.y_pt],
                AnchoredTextStyle {
                    font_size: lbl.font_size_pt,
                    weight: FontWeight::Normal,
                    color: lbl.color,
                    align: lbl.align,
                    rotation_deg: lbl.rotation_deg,
                },
            );
        }
    }

    // 6. Axes-fraction annotations (e.g. ax3d.text(..., transform=ax3d.transAxes))
    for ann in &ax.annotations {
        if ann.text.is_empty() {
            continue;
        }
        if ann.in_axes_fraction {
            let ax_x = pb.x + ann.x * pb.width;
            let ax_y = pb.y + (1.0 - ann.y) * pb.height;
            draw_annotation(surface, fonts, ann, ax_x, ax_y, theme);
        }
    }

    if let Some(ref t) = ax_layout.title {
        draw_styled_positioned_text(
            surface,
            fonts,
            t,
            ax_layout.title_border,
            ax_layout.title_bbox,
        );
    }
    for t in &ax_layout.extra_titles {
        draw_styled_positioned_text(
            surface,
            fonts,
            t,
            ax_layout.title_border,
            ax_layout.title_bbox,
        );
    }
    if let Some(ref abc) = ax_layout.abc_label {
        let inside_plot =
            abc.x >= pb.x && abc.x <= pb.right() && abc.y >= pb.y && abc.y <= pb.bottom();
        draw_styled_positioned_text(
            surface,
            fonts,
            abc,
            ax_layout.abc_border || inside_plot,
            ax_layout.abc_bbox,
        );
    }

    Ok(())
}
