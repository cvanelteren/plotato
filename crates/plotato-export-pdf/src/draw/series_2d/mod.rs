//! 2D series rendering (1D, distributions, 2D grids/contours, vectors, triangles, pies).

mod contours;
mod distributions;
mod lines;
mod raster;
mod sink;
mod triangles;
mod vectors;

pub(super) use sink::PdfSink;

use super::axes_2d::*;
use super::prelude::*;

#[cfg(test)]
use lines::expand_step;
pub(super) use triangles::clip_tri_scalar_band;

pub(super) struct Series2DContext<'a, 'b> {
    pub(super) spec: &'a FigureSpec,
    pub(super) mapper: &'a DataMapper2D<'b>,
    pub(super) color_norm: &'a ColorNorm,
    pub(super) axes_hatch: HatchPattern,
    pub(super) theme: &'a Theme,
    pub(super) fonts: &'a FontPack,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_series_2d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    series: &SeriesSpec,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    axes_hatch: HatchPattern,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let mut sink = sink::PdfSink {
        surface,
        mapper,
        theme,
    };
    if plotato_core::marks::lower_series(series, axes_hatch, theme, &mut sink) {
        return Ok(());
    }
    let ctx = Series2DContext {
        spec,
        mapper,
        color_norm,
        axes_hatch,
        theme,
        fonts,
    };
    match series {
        SeriesSpec::Line { .. }
        | SeriesSpec::Scatter { .. }
        | SeriesSpec::FillBetween { .. }
        | SeriesSpec::ErrorBar { .. } => lines::render(surface, &ctx, series),
        SeriesSpec::Bar { .. }
        | SeriesSpec::Histogram { .. }
        | SeriesSpec::BoxPlot { .. }
        | SeriesSpec::ViolinPlot { .. } => distributions::render(surface, &ctx, series),
        SeriesSpec::Image { .. }
        | SeriesSpec::GeoRaster { .. }
        | SeriesSpec::QuadMesh { .. }
        | SeriesSpec::GeoMesh { .. } => raster::render(surface, &ctx, series),
        SeriesSpec::Contour { .. } => contours::render(surface, &ctx, series),
        SeriesSpec::Quiver { .. }
        | SeriesSpec::HexBin { .. }
        | SeriesSpec::Stem { .. }
        | SeriesSpec::Pie { .. }
        | SeriesSpec::StreamPlot { .. }
        | SeriesSpec::Barbs { .. } => vectors::render(surface, &ctx, series),
        SeriesSpec::TriColor { .. } | SeriesSpec::TriContour { .. } => {
            triangles::render(surface, &ctx, series)
        }
        SeriesSpec::DisplayList { display_list, .. } => super::display_list::paint_display_list(
            surface,
            display_list,
            mapper,
            axes_hatch,
            theme,
            fonts,
        ),
        SeriesSpec::Layer(l) => Err(PdfError::Generation(
            plotato_core::scene3d::unsupported_layer_error(l, "pdf").to_string(),
        )),
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::borrow::Cow;

    #[test]
    fn expand_step_borrows_unstepped_and_short_runs_and_expands_step_modes() {
        let pts = [[0.0, 1.0], [2.0, 3.0], [4.0, 0.0]];

        let none = expand_step(&pts, StepMode::None);
        assert!(matches!(none, Cow::Borrowed(_)));
        assert_eq!(none.as_ref(), &pts);

        let single = expand_step(&pts[..1], StepMode::Pre);
        assert!(matches!(single, Cow::Borrowed(_)));
        assert_eq!(single.as_ref(), &pts[..1]);

        let empty = expand_step(&[], StepMode::Mid);
        assert!(matches!(empty, Cow::Borrowed(_)));
        assert!(empty.is_empty());

        let pre = expand_step(&pts, StepMode::Pre);
        assert!(matches!(pre, Cow::Owned(_)));
        assert_eq!(
            pre.as_ref(),
            &[[0.0, 1.0], [0.0, 3.0], [2.0, 3.0], [2.0, 0.0], [4.0, 0.0]]
        );

        let post = expand_step(&pts, StepMode::Post);
        assert!(matches!(post, Cow::Owned(_)));
        assert_eq!(
            post.as_ref(),
            &[[0.0, 1.0], [2.0, 1.0], [2.0, 3.0], [4.0, 3.0], [4.0, 0.0]]
        );

        let mid = expand_step(&pts, StepMode::Mid);
        assert!(matches!(mid, Cow::Owned(_)));
        assert_eq!(
            mid.as_ref(),
            &[
                [0.0, 1.0],
                [1.0, 1.0],
                [1.0, 3.0],
                [2.0, 3.0],
                [3.0, 3.0],
                [3.0, 0.0],
                [4.0, 0.0]
            ]
        );
    }

    #[test]
    fn line_series_preserves_nan_gaps_singleton_markers_dashes_and_steps() {
        let mut spec = FigureSpec::subplots(1, 1);
        let ax = &mut spec.axes[0];
        // Line + markers with NaN gaps and an isolated singleton point at x = 2.0
        ax.series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0, f64::NAN, 2.0, f64::NAN, 3.0, 4.0],
            y: vec![0.0, 1.0, f64::NAN, 0.5, f64::NAN, 1.5, 2.0],
            label: None,
            color: Color::from_hex("#1f77b4").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::Circle,
            markersize: 5.0,
            markerfacecolor: None,
            markeredgecolor: Some(Color::BLACK),
            markeredgewidth: Some(0.5),
            alpha: 1.0,
            step: StepMode::None,
            zorder: 2,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        // Marker-only line (LineStyle::None, no custom dash)
        ax.series.push(SeriesSpec::Line {
            x: vec![0.5, 1.5, f64::NAN, 3.5],
            y: vec![1.5, 0.5, f64::NAN, 1.0],
            label: None,
            color: Color::from_hex("#d62728").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::Square,
            markersize: 4.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 3,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        // Custom dash pattern with LineStyle::None and step mode
        ax.series.push(SeriesSpec::Line {
            x: vec![0.0, 2.0, 4.0],
            y: vec![2.0, 1.0, 0.0],
            label: None,
            color: Color::from_hex("#2ca02c").unwrap(),
            linewidth: 1.2,
            linestyle: LineStyle::None,
            dash_pattern: Some(vec![4.0, 2.0]),
            dash_offset: Some(1.0),
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::Post,
            zorder: 4,
            bounds_override: None,
            exclude_from_bounds: false,
        });

        let pdf_a = crate::render_pdf_with_compression(&spec, false).unwrap();
        let pdf_b = crate::render_pdf_with_compression(&spec, false).unwrap();
        assert!(pdf_a.starts_with(b"%PDF-"));
        assert_eq!(pdf_a, pdf_b);
    }
}
