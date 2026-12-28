//! Pure-Rust nearest-mark geometric hit-testing and inverse data-space coordinate mapping.
//!
//! Uses Plotato's exact solved [`LayoutResult`] axes plot rectangles, scales, and limits
//! to map between SVG screen coordinates `(px, py)` and data coordinates `(x, y)` and to
//! resolve nearest-mark [`MarkHit`] records across 2D, polar, geo, taylor, and pie marks.

mod linear;
mod resolve;
mod series;
#[cfg(test)]
mod tests;

pub use resolve::{data_to_screen, screen_to_data};

use plotato_core::{AxesProjection, FigureSpec, SeriesSpec};
use plotato_export_svg::taylor_diagram_rect;
use plotato_layout::{AxesLayout, LayoutResult};
use resolve::ResolvedAxis;
use serde::{Deserialize, Serialize};
use series::hit_test_series_on_axis;

/// Structured per-mark hit-test result in both data and screen coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarkHit {
    pub axes_id: usize,
    pub series_index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub series_label: Option<String>,
    pub series_kind: String,
    pub point_index: usize,
    pub data_x: f64,
    pub data_y: f64,
    pub screen_x: f64,
    pub screen_y: f64,
    pub distance_px: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
}

/// Canonical lowercase kind identifier for a [`SeriesSpec`].
pub fn series_kind_name(series: &SeriesSpec) -> &'static str {
    match series {
        SeriesSpec::Line { .. } => "line",
        SeriesSpec::Scatter { .. } => "scatter",
        SeriesSpec::Bar {
            horizontal: true, ..
        } => "barh",
        SeriesSpec::Bar {
            horizontal: false, ..
        } => "bar",
        SeriesSpec::Histogram { .. } => "histogram",
        SeriesSpec::BoxPlot { .. } => "boxplot",
        SeriesSpec::ViolinPlot { .. } => "violin",
        SeriesSpec::FillBetween { .. } => "area",
        SeriesSpec::ErrorBar { .. } => "errorbar",
        SeriesSpec::Image { .. } => "image",
        SeriesSpec::GeoRaster { .. } => "georaster",
        SeriesSpec::QuadMesh { .. } => "quadmesh",
        SeriesSpec::GeoMesh { .. } => "geomesh",
        SeriesSpec::Contour { .. } => "contour",
        SeriesSpec::Quiver { .. } => "quiver",
        SeriesSpec::Surface3D { .. } => "surface3d",
        SeriesSpec::Scatter3D { .. } => "scatter3d",
        SeriesSpec::Line3D { .. } => "line3d",
        SeriesSpec::Mesh3D { .. } => "mesh3d",
        SeriesSpec::HexBin { .. } => "hexbin",
        SeriesSpec::Stem { .. } => "stem",
        SeriesSpec::Pie { .. } => "pie",
        SeriesSpec::StreamPlot { .. } => "streamplot",
        SeriesSpec::Barbs { .. } => "barbs",
        SeriesSpec::TriColor { .. } => "tricolor",
        SeriesSpec::TriContour { .. } => "tricontour",
        SeriesSpec::DisplayList { .. } => "display_list",
        SeriesSpec::Layer(l) => l.kind_name(),
    }
}

fn collect_layout_axes_order<'a>(al: &'a AxesLayout, out: &mut Vec<&'a AxesLayout>) {
    out.push(al);
    for p in &al.panels {
        collect_layout_axes_order(&p.axes, out);
    }
    for ins in &al.insets {
        collect_layout_axes_order(&ins.axes, out);
    }
}

/// Find the nearest rendered mark to screen coordinates `(px, py)` within `radius_px`
/// across all axes (including twin axes, marginal panels, and insets).
pub fn hit_test(
    spec: &FigureSpec,
    layout: &LayoutResult,
    px: f64,
    py: f64,
    radius_px: f64,
) -> Option<MarkHit> {
    if !px.is_finite() || !py.is_finite() || !radius_px.is_finite() || radius_px < 0.0 {
        return None;
    }

    let mut flat = Vec::new();
    for al in &layout.axes {
        collect_layout_axes_order(al, &mut flat);
    }

    let mut best: Option<MarkHit> = None;

    for al in flat.into_iter().rev() {
        let Some(ax) = spec.axes_ref(al.axes_id) else {
            continue;
        };
        if matches!(
            ax.projection,
            AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. }
        ) {
            continue;
        }
        let pb = match &ax.projection {
            AxesProjection::Taylor { quadrant, .. } => taylor_diagram_rect(al.plot_box, *quadrant),
            _ => al.plot_box,
        };
        if px < pb.x - radius_px
            || px > pb.right() + radius_px
            || py < pb.y - radius_px
            || py > pb.bottom() + radius_px
        {
            continue;
        }

        let host_axis = ResolvedAxis {
            ax,
            plot_box: al.plot_box,
            x_bounds: al.x_bounds,
            y_bounds: al.y_bounds,
            xscale: &ax.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: ax.config.invert_y,
        };

        for (s_idx, series) in ax.series.iter().enumerate() {
            hit_test_series_on_axis(&host_axis, s_idx, series, px, py, radius_px, &mut best);
        }

        if let (Some(tx), Some(tx_l)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
            let twin_axis = ResolvedAxis {
                ax: tx,
                plot_box: al.plot_box,
                x_bounds: al.x_bounds,
                y_bounds: tx_l.bounds,
                xscale: &ax.config.xscale,
                yscale: &tx.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: tx.config.invert_y,
            };
            for (s_idx, series) in tx.series.iter().enumerate() {
                hit_test_series_on_axis(&twin_axis, s_idx, series, px, py, radius_px, &mut best);
            }
        }

        if let (Some(ty), Some(ty_l)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
            let twin_axis = ResolvedAxis {
                ax: ty,
                plot_box: al.plot_box,
                x_bounds: ty_l.bounds,
                y_bounds: al.y_bounds,
                xscale: &ty.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: ty.config.invert_x,
                invert_y: ax.config.invert_y,
            };
            for (s_idx, series) in ty.series.iter().enumerate() {
                hit_test_series_on_axis(&twin_axis, s_idx, series, px, py, radius_px, &mut best);
            }
        }
    }

    best
}
