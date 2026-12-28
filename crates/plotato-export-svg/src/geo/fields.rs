//! Unit tests verifying geographic image orientation and overflow guards through `GeoSink`.

#[cfg(test)]
mod tests {
    use crate::geo::series::render_geo_series;
    use crate::util::DataMapper2D;
    use plotato_core::geo_plots::marks::GeoCtx;
    use plotato_core::{ColorNorm, FigureSpec, ScaleKind, SeriesSpec};
    use plotato_geo::GeoProjection;
    use plotato_geo::geo_marks::orient_geo_grid;
    use plotato_layout::Rect;
    use plotato_style::{HatchPattern, Theme};
    use std::borrow::Cow;
    use std::collections::HashSet;

    #[test]
    fn orient_geo_grid_borrows_lower_origin_and_flips_upper_origin() {
        let grid = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let lower = orient_geo_grid(&grid, 2, 3, true);
        assert!(matches!(lower, Cow::Borrowed(_)));
        assert_eq!(lower.as_ref(), &grid);

        let upper = orient_geo_grid(&grid, 2, 3, false);
        assert!(matches!(upper, Cow::Owned(_)));
        assert_eq!(upper.as_ref(), &[4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn render_geo_image_lower_and_upper_origin_match_flipped_rows_and_guard_overflow() {
        let spec = FigureSpec::subplots(1, 1);
        let theme = Theme::default();
        let scale = ScaleKind::Linear;
        let norm = ColorNorm::Linear;
        let mapper = DataMapper2D {
            plot_box: Rect::new(0.0, 0.0, 200.0, 100.0),
            x_bounds: (-180.0, 180.0),
            y_bounds: (-90.0, 90.0),
            xscale: &scale,
            yscale: &scale,
            invert_x: false,
            invert_y: false,
            color_norm: &norm,
        };
        let lower_series = SeriesSpec::Image {
            data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            nrows: 2,
            ncols: 3,
            extent: Some([-90.0, 90.0, -45.0, 45.0]),
            colormap: "viridis".to_string(),
            vmin: None,
            vmax: None,
            origin_lower: true,
            interpolation: plotato_core::Interpolation::Nearest,
            alpha: 1.0,
            zorder: 0,
            label: None,
        };
        let upper_series = SeriesSpec::Image {
            data: vec![4.0, 5.0, 6.0, 1.0, 2.0, 3.0],
            nrows: 2,
            ncols: 3,
            extent: Some([-90.0, 90.0, -45.0, 45.0]),
            colormap: "viridis".to_string(),
            vmin: None,
            vmax: None,
            origin_lower: false,
            interpolation: plotato_core::Interpolation::Nearest,
            alpha: 1.0,
            zorder: 0,
            label: None,
        };

        let geo = GeoCtx {
            projection: GeoProjection::PlateCarree,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            round_boundary: true,
            extent_clip: false,
        };
        let mut seen = HashSet::new();
        let mut svg_lower = String::new();
        render_geo_series(
            &mut svg_lower,
            &spec,
            &lower_series,
            geo,
            &mapper,
            (&theme, HatchPattern::None, "c0"),
            &mut seen,
        )
        .unwrap();

        let mut svg_upper = String::new();
        render_geo_series(
            &mut svg_upper,
            &spec,
            &upper_series,
            geo,
            &mapper,
            (&theme, HatchPattern::None, "c0"),
            &mut seen,
        )
        .unwrap();

        assert!(!svg_lower.is_empty());
        assert_eq!(svg_lower, svg_upper);

        let half = 1usize << (usize::BITS / 2);
        let overflow_series = SeriesSpec::Image {
            data: Vec::new(),
            nrows: half,
            ncols: half,
            extent: None,
            colormap: "viridis".to_string(),
            vmin: None,
            vmax: None,
            origin_lower: true,
            interpolation: plotato_core::Interpolation::Nearest,
            alpha: 1.0,
            zorder: 0,
            label: None,
        };
        let mut svg_overflow = String::new();
        render_geo_series(
            &mut svg_overflow,
            &spec,
            &overflow_series,
            geo,
            &mapper,
            (&theme, HatchPattern::None, "c0"),
            &mut seen,
        )
        .unwrap();
        assert!(svg_overflow.is_empty());
    }
}
