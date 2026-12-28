use super::paths::{append_closed_ring, append_mapped_polyline, render_geo_feature_lines};
use super::series::render_geo_series;
use crate::SvgError;
use crate::markers::{MarkerStyle, push_marker};
use crate::util::{DataMapper2D, push_opacity_attr};
use plotato_core::scene3d::painter_3d::{OrthoGlobe3dSink, try_lower_ortho_globe_3d_series};
use plotato_core::{AxesProjection, AxesSpec, FigureSpec, ScaleKind};
pub use plotato_geo::{ClippedOrthoPoly, orthographic_clip_polygon, orthographic_clip_polyline};
use plotato_geo::{
    GeoProjection, OrthoBasis, globe_disc_bounds, graticule_lines, world_borders, world_coastlines,
    world_rivers,
};
use plotato_layout::{AxesLayout, Rect};
use plotato_style::{Color, MarkerShape, Theme};
use std::collections::HashSet;
use std::fmt::Write as _;

pub(crate) fn globe_disc_rect(plot_box: Rect) -> Rect {
    let (x, y, w, h) = globe_disc_bounds(plot_box.x, plot_box.y, plot_box.width, plot_box.height);
    Rect::new(x, y, w, h)
}

struct SvgOrthoGlobeSink<'a> {
    out: &'a mut String,
    mapper: &'a DataMapper2D<'a>,
    theme: &'a Theme,
}

impl OrthoGlobe3dSink for SvgOrthoGlobeSink<'_> {
    fn map_ortho(&self, px: f64, py: f64) -> Option<[f64; 2]> {
        self.mapper.map_point(px, py).map(|(x, y)| [x, y])
    }

    fn emit_polyline_runs(
        &mut self,
        runs: &[Vec<[f64; 2]>],
        color: Color,
        linewidth: f64,
        alpha: f32,
    ) {
        let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
        if linewidth <= 0.0 || eff_alpha <= 0.0 {
            return;
        }
        let mut path_d = String::new();
        for run in runs {
            for (i, &[sx, sy]) in run.iter().enumerate() {
                if i == 0 {
                    if !path_d.is_empty() {
                        path_d.push(' ');
                    }
                    let _ = write!(path_d, "M {sx:.2} {sy:.2}");
                } else {
                    let _ = write!(path_d, " L {sx:.2} {sy:.2}");
                }
            }
        }
        if !path_d.is_empty() {
            let _ = write!(
                self.out,
                "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                color.to_svg_rgb()
            );
            push_opacity_attr(self.out, "stroke-opacity", eff_alpha);
            self.out.push_str("/>\n");
        }
    }

    fn emit_scatter_point(&mut self, pos: [f64; 2], radius_pt: f64, color: Color, alpha: f32) {
        push_marker(
            self.out,
            MarkerShape::Circle,
            (pos[0], pos[1]),
            MarkerStyle {
                size_pt: radius_pt * 2.0,
                fill: color,
                edgecolor: Some(self.theme.axes_edgecolor),
                edgewidth: 0.35,
                alpha,
            },
        );
    }
}

pub(crate) fn render_axes_globe_3d(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    clip_order: (&str, &[usize]),
) -> Result<(), SvgError> {
    let (clip_id, series_order) = clip_order;
    let AxesProjection::Globe3D {
        camera,
        show_coastlines,
        show_graticules,
        show_borders,
        show_rivers,
        ocean_color,
        land_color,
    } = &ax.projection
    else {
        return Ok(());
    };
    let (show_coastlines, show_graticules, show_borders, show_rivers, ocean_color, land_color) = (
        *show_coastlines,
        *show_graticules,
        *show_borders,
        *show_rivers,
        *ocean_color,
        *land_color,
    );
    let pb = al.plot_box;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if bg.a > 0.0 {
        let _ = write!(
            out,
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{}\"",
            pb.x,
            pb.y,
            pb.width,
            pb.height,
            bg.to_svg_rgb()
        );
        push_opacity_attr(out, "fill-opacity", bg.a);
        out.push_str("/>\n");
    }

    let disc_box = globe_disc_rect(pb);
    let radius_pt = 0.5 * disc_box.width;
    if !radius_pt.is_finite() || radius_pt <= 0.0 {
        return Ok(());
    }
    let cx = disc_box.center_x();
    let cy = disc_box.center_y();

    let projection = GeoProjection::Orthographic {
        center_lon: camera.azim_deg,
        center_lat: camera.elev_deg,
    };
    let mapper = DataMapper2D {
        plot_box: disc_box,
        x_bounds: (-1.0, 1.0),
        y_bounds: (-1.0, 1.0),
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
        color_norm: &ax.config.color_norm,
    };

    let globe_clip_id = format!("{clip_id}-globe");
    let grad_id = format!("{clip_id}-globe-ocean");
    let hi_col = ocean_color.lerp(Color::WHITE, 0.22);
    let mid_col = ocean_color;
    let rim_col = ocean_color.lerp(Color::from_rgba8(15, 23, 42, 255), 0.14);

    let _ = write!(
        out,
        "<defs>\n  <clipPath id=\"{globe_clip_id}\"><circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius_pt:.2}\"/></clipPath>\n  <radialGradient id=\"{grad_id}\" cx=\"38%\" cy=\"34%\" r=\"65%\">\n    <stop offset=\"0%\" stop-color=\"{}\"",
        hi_col.to_svg_rgb()
    );
    push_opacity_attr(out, "stop-opacity", ocean_color.a);
    let _ = write!(
        out,
        "/>\n    <stop offset=\"65%\" stop-color=\"{}\"",
        mid_col.to_svg_rgb()
    );
    push_opacity_attr(out, "stop-opacity", ocean_color.a);
    let _ = write!(
        out,
        "/>\n    <stop offset=\"100%\" stop-color=\"{}\"",
        rim_col.to_svg_rgb()
    );
    push_opacity_attr(out, "stop-opacity", ocean_color.a);
    out.push_str("/>\n  </radialGradient>\n</defs>\n");

    // 1. Ocean circular disc with subtle publication radial highlight
    if ocean_color.a > 0.0 {
        let _ = writeln!(
            out,
            "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius_pt:.2}\" fill=\"url(#{grad_id})\" stroke=\"none\"/>"
        );
    }

    // 2. Clipped globe interior: graticules, land polygons, coastlines, data overlays
    let _ = writeln!(out, "<g clip-path=\"url(#{globe_clip_id})\">");

    if show_graticules {
        let grat = graticule_lines(projection, 20.0, 20.0);
        let mut grat_d = String::new();
        for seg in &grat {
            append_mapped_polyline(&mut grat_d, seg, &mapper);
        }
        if !grat_d.is_empty() {
            let gcol = theme.grid_color;
            let _ = write!(
                out,
                "<path d=\"{grat_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.45\"",
                gcol.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", 0.22);
            out.push_str("/>\n");
        }
    }

    if show_coastlines {
        let mut land_d = String::new();
        let mut coast_d = String::new();
        for poly in world_coastlines() {
            let clipped = orthographic_clip_polygon(poly, camera.azim_deg, camera.elev_deg);
            if land_color.a > 0.0 {
                for ring in &clipped.fills {
                    append_closed_ring(&mut land_d, ring, &mapper);
                }
            }
            for seg in &clipped.arcs {
                append_mapped_polyline(&mut coast_d, seg, &mapper);
            }
        }
        if !land_d.is_empty() {
            let _ = write!(
                out,
                "<path d=\"{land_d}\" fill=\"{}\" stroke=\"none\"",
                land_color.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", land_color.a);
            out.push_str("/>\n");
        }
        if !coast_d.is_empty() {
            let coast_col = Color::from_rgba8(0x4A, 0x55, 0x68, 255);
            let _ = writeln!(
                out,
                "<path d=\"{coast_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.55\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>",
                coast_col.to_svg_rgb()
            );
        }
    }

    if show_rivers {
        render_geo_feature_lines(
            out,
            world_rivers(),
            projection,
            0.0,
            &mapper,
            Color::from_rgba8(0x4a, 0x90, 0xd9, 255),
            0.50,
        );
    }

    if show_borders {
        render_geo_feature_lines(
            out,
            world_borders(),
            projection,
            0.0,
            &mapper,
            Color::from_rgba8(0x64, 0x74, 0x8b, 255),
            0.40,
        );
    }

    // Data overlays projected onto the front hemisphere
    let basis = OrthoBasis::new(camera.azim_deg, camera.elev_deg);
    let mut globe_hatch_seen: HashSet<String> = HashSet::new();
    for &idx in series_order {
        let s = &ax.series[idx];
        let handled = {
            let mut sink = SvgOrthoGlobeSink {
                out,
                mapper: &mapper,
                theme,
            };
            try_lower_ortho_globe_3d_series(
                spec,
                s,
                basis.as_ref(),
                &ax.config.color_norm,
                theme,
                &mut sink,
            )?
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
                out,
                spec,
                s,
                geo,
                &mapper,
                (theme, ax.config.hatch, clip_id),
                &mut globe_hatch_seen,
            )?;
        }
    }

    out.push_str("</g>\n");

    // 3. Sharp outer circular horizon border
    let border_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(Color::from_rgba8(0x22, 0x25, 0x2A, 255));
    let _ = writeln!(
        out,
        "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius_pt:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.85\"/>",
        border_col.to_svg_rgb()
    );

    Ok(())
}
