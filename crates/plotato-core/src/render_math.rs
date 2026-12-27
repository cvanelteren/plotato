//! Shared renderer math helpers used across core, SVG, PDF, Typst, CPU-direct, and GPU backends.

use crate::SeriesSpec;

/// Return the 2D drawing z-order of a series (`0` for 3D series variants).
#[inline]
pub fn series_zorder(s: &SeriesSpec) -> i32 {
    match s {
        SeriesSpec::Line { zorder, .. }
        | SeriesSpec::Scatter { zorder, .. }
        | SeriesSpec::Bar { zorder, .. }
        | SeriesSpec::Histogram { zorder, .. }
        | SeriesSpec::BoxPlot { zorder, .. }
        | SeriesSpec::ViolinPlot { zorder, .. }
        | SeriesSpec::FillBetween { zorder, .. }
        | SeriesSpec::ErrorBar { zorder, .. }
        | SeriesSpec::Image { zorder, .. }
        | SeriesSpec::GeoRaster { zorder, .. }
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::GeoMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. }
        | SeriesSpec::Barbs { zorder, .. }
        | SeriesSpec::TriColor { zorder, .. }
        | SeriesSpec::TriContour { zorder, .. } => *zorder,
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StepMode;
    use plotato_style::{Color, LineStyle, MarkerShape};

    #[test]
    fn series_zorder_preserves_2d_and_zeroes_3d_variants() {
        let line = SeriesSpec::Line {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            label: None,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 7,
            bounds_override: None,
            exclude_from_bounds: false,
        };
        assert_eq!(series_zorder(&line), 7);

        let geo_mesh = SeriesSpec::GeoMesh {
            lons: vec![0.0, 1.0, 1.0],
            lats: vec![0.0, 0.0, 1.0],
            cell_offsets: vec![0, 3],
            values: vec![1.0],
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: -3,
        };
        assert_eq!(series_zorder(&geo_mesh), -3);

        let surface = SeriesSpec::Surface3D {
            x: vec![0.0, 1.0, 0.0, 1.0],
            y: vec![0.0, 0.0, 1.0, 1.0],
            z: vec![0.0, 1.0, 1.0, 2.0],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            wireframe: false,
            alpha: 1.0,
            label: None,
            vertex_colors: None,
        };
        assert_eq!(series_zorder(&surface), 0);
    }
}
