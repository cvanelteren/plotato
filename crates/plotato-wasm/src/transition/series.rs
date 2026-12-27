use super::{series_1d, series_2d_3d, series_dist};
use plotato_core::SeriesSpec;

pub(super) fn interpolate_series(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> SeriesSpec {
    let interpolated = match (from, to) {
        (SeriesSpec::Line { .. }, SeriesSpec::Line { .. }) => {
            series_1d::interpolate_line(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::Scatter { .. }, SeriesSpec::Scatter { .. }) => {
            series_1d::interpolate_scatter(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::Bar { .. }, SeriesSpec::Bar { .. }) => {
            series_1d::interpolate_bar(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::FillBetween { .. }, SeriesSpec::FillBetween { .. }) => {
            series_1d::interpolate_fill_between(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::ErrorBar { .. }, SeriesSpec::ErrorBar { .. }) => {
            series_1d::interpolate_error_bar(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::Stem { .. }, SeriesSpec::Stem { .. }) => {
            series_1d::interpolate_stem(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::Histogram { .. }, SeriesSpec::Histogram { .. }) => {
            series_dist::interpolate_histogram(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::Pie { .. }, SeriesSpec::Pie { .. }) => {
            series_dist::interpolate_pie(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::BoxPlot { .. }, SeriesSpec::BoxPlot { .. }) => {
            series_dist::interpolate_box_plot(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::ViolinPlot { .. }, SeriesSpec::ViolinPlot { .. }) => {
            series_dist::interpolate_violin_plot(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::Scatter3D { .. }, SeriesSpec::Scatter3D { .. }) => {
            series_2d_3d::interpolate_scatter3d(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::Line3D { .. }, SeriesSpec::Line3D { .. }) => {
            series_2d_3d::interpolate_line3d(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::Surface3D { .. }, SeriesSpec::Surface3D { .. }) => {
            series_2d_3d::interpolate_surface3d(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::Quiver { .. }, SeriesSpec::Quiver { .. }) => {
            series_2d_3d::interpolate_quiver(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::Image { .. }, SeriesSpec::Image { .. }) => {
            series_2d_3d::interpolate_image(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::Contour { .. }, SeriesSpec::Contour { .. }) => {
            series_2d_3d::interpolate_contour(from, to, raw_t, eased, unit_t)
        }
        (SeriesSpec::Mesh3D { .. }, SeriesSpec::Mesh3D { .. }) => {
            series_2d_3d::interpolate_mesh3d(from, to, raw_t, eased, unit_t)
        }
        _ => None,
    };
    interpolated.unwrap_or_else(|| {
        if raw_t < 0.5 {
            from.clone()
        } else {
            to.clone()
        }
    })
}
