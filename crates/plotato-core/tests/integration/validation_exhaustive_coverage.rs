use plotato_core::{
    AxesProjection, Camera3D, ColorNorm, ColorbarExtend, FigureSpec, GeoProjection, GuideTarget,
    Interpolation, SeriesSpec, Side, StepMode,
};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape};

fn expect_invalid(mut mutate: impl FnMut(&mut FigureSpec), label: &str) {
    let mut fig = FigureSpec::subplots(1, 1);
    mutate(&mut fig);
    assert!(
        fig.validate().is_err(),
        "expected validation error for {label}"
    );
}

#[test]
fn figure_spec_validation_rejects_malformed_grids_guides_and_all_series_variants() {
    // Grid / figure errors
    expect_invalid(|f| f.grid.nrows = 0, "nrows == 0");
    expect_invalid(|f| f.grid.ncols = 0, "ncols == 0");
    expect_invalid(
        |f| f.grid.width_ratios = vec![1.0, 2.0],
        "width_ratios mismatch",
    );
    expect_invalid(
        |f| f.grid.height_ratios = vec![-1.0],
        "negative height_ratio",
    );
    expect_invalid(|f| f.size_in = Some((5.0, f64::NAN)), "NaN height");
    expect_invalid(|f| f.dpi = f64::INFINITY, "Inf dpi");

    // Colorbar vmin >= vmax or non-finite
    expect_invalid(
        |f| {
            f.add_colorbar(
                GuideTarget::Axes(0),
                Side::Right,
                "Viridis",
                f64::NAN,
                1.0,
                None,
            );
        },
        "colorbar NaN vmin",
    );

    // Line length mismatch & negative linewidth & out-of-range alpha
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::Line {
                x: vec![0.0, 1.0],
                y: vec![0.0],
                color: Color::BLACK,
                linewidth: 1.0,
                linestyle: LineStyle::Solid,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                marker: MarkerShape::None,
                markersize: 4.0,
                markerfacecolor: None,
                markeredgecolor: None,
                markeredgewidth: None,
                alpha: 1.0,
                label: None,
                zorder: 0,
                step: StepMode::None,
                bounds_override: None,
                exclude_from_bounds: false,
            });
        },
        "Line x/y mismatch",
    );

    // Scatter c_values mismatch & sizes mismatch
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::Scatter {
                x: vec![0.0, 1.0],
                y: vec![0.0, 1.0],
                sizes: vec![10.0, 20.0, 30.0],
                color: Color::BLACK,
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Circle,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: 1.0,
                label: None,
                zorder: 0,
                source_len: None,
                source_indices: None,
            });
        },
        "Scatter sizes mismatch",
    );
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::Scatter {
                x: vec![0.0, 1.0],
                y: vec![0.0, 1.0],
                sizes: vec![10.0, 10.0],
                color: Color::BLACK,
                c_values: Some(vec![1.0]),
                colormap: Some("Viridis".into()),
                vmin: None,
                vmax: None,
                marker: MarkerShape::Circle,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: 1.0,
                label: None,
                zorder: 0,
                source_len: None,
                source_indices: None,
            });
        },
        "Scatter c_values mismatch",
    );

    // Bar positions/heights/bottoms mismatch
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::Bar {
                positions: vec![0.0, 1.0],
                heights: vec![1.0],
                bottoms: None,
                width: 0.5,
                horizontal: false,
                color: Color::BLACK,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: 1.0,
                label: None,
                category_labels: None,
                hatch: HatchPattern::None,
                zorder: 0,
            });
        },
        "Bar heights mismatch",
    );
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::Bar {
                positions: vec![0.0, 1.0],
                heights: vec![1.0, 2.0],
                bottoms: Some(vec![0.0]),
                width: 0.5,
                horizontal: false,
                color: Color::BLACK,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: 1.0,
                label: None,
                category_labels: None,
                hatch: HatchPattern::None,
                zorder: 0,
            });
        },
        "Bar bottoms mismatch",
    );

    // FillBetween & ErrorBar mismatches
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::FillBetween {
                x: vec![0.0, 1.0],
                y1: vec![0.0, 1.0],
                y2: vec![1.0],
                color: Color::BLACK,
                alpha: 0.5,
                edgecolor: None,
                edgewidth: 0.0,
                label: None,
                hatch: HatchPattern::None,
                zorder: 0,
            });
        },
        "FillBetween y2 mismatch",
    );
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::ErrorBar {
                x: vec![0.0, 1.0],
                y: vec![0.0, 1.0],
                xerr: Some(vec![0.1]),
                yerr: None,
                xerr_low: None,
                yerr_low: None,
                color: Color::BLACK,
                ecolor: None,
                linewidth: 1.0,
                elinewidth: None,
                capsize: 3.0,
                capthick: None,
                marker: MarkerShape::None,
                markersize: 4.0,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        },
        "ErrorBar xerr mismatch",
    );

    // Image data len != nrows*ncols, QuadMesh z mismatch, GeoMesh bad offsets (all 5 branches)
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::Image {
                data: vec![1.0, 2.0],
                nrows: 2,
                ncols: 2,
                extent: None,
                colormap: "Viridis".into(),
                vmin: None,
                vmax: None,
                origin_lower: false,
                interpolation: Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        },
        "Image data mismatch",
    );
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::QuadMesh {
                x_edges: vec![0.0, 1.0, 2.0],
                y_edges: vec![0.0, 1.0, 2.0],
                z: vec![1.0],
                nrows: 2,
                ncols: 2,
                colormap: "Viridis".into(),
                vmin: None,
                vmax: None,
                alpha: 1.0,
                edgecolor: None,
                linewidth: None,
                label: None,
                zorder: 0,
            });
        },
        "QuadMesh z mismatch",
    );
    for (lons, lats, offsets, vals, label) in [
        (
            vec![0.0, 1.0],
            vec![0.0],
            vec![0, 2],
            vec![1.0],
            "GeoMesh lons/lats",
        ),
        (
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            vec![0],
            vec![1.0],
            "GeoMesh offsets len",
        ),
        (
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            vec![1, 2],
            vec![1.0],
            "GeoMesh start != 0",
        ),
        (
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            vec![0, 1],
            vec![1.0],
            "GeoMesh end != len",
        ),
        (
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            vec![0, 2, 1, 2],
            vec![1.0, 2.0, 3.0],
            "GeoMesh decreasing",
        ),
    ] {
        expect_invalid(
            |f| {
                f.axes_mut(0).unwrap().series.push(SeriesSpec::GeoMesh {
                    lons: lons.clone(),
                    lats: lats.clone(),
                    cell_offsets: offsets.clone(),
                    values: vals.clone(),
                    colormap: "Viridis".into(),
                    vmin: None,
                    vmax: None,
                    alpha: 1.0,
                    edgecolor: None,
                    linewidth: None,
                    label: None,
                    zorder: 0,
                });
            },
            label,
        );
    }

    // GeoRaster bad rgba length, HexBin gridsize==0, Quiver/Barbs/Stem/TriColor/Surface3D/Scatter3D/Line3D mismatches
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::GeoRaster {
                values: vec![],
                rgba: Some(vec![0u8; 3]),
                nrows: 2,
                ncols: 2,
                x_bounds: (0.0, 1.0),
                y_bounds: (0.0, 1.0),
                colormap: "Viridis".into(),
                vmin: None,
                vmax: None,
                interpolation: Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
                source_crs: None,
                affine: None,
            });
        },
        "GeoRaster rgba length mismatch",
    );
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::HexBin {
                x: vec![0.0, 1.0],
                y: vec![0.0],
                gridsize: 5,
                colormap: "Viridis".into(),
                vmin: None,
                vmax: None,
                norm: ColorNorm::Linear,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        },
        "HexBin x/y mismatch",
    );
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::Quiver {
                x: vec![0.0, 1.0],
                y: vec![0.0, 1.0],
                u: vec![1.0],
                v: vec![1.0, 1.0],
                color: Color::BLACK,
                scale: None,
                linewidth: 1.0,
                head_length: 5.0,
                head_width: 3.0,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        },
        "Quiver u mismatch",
    );
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::Barbs {
                x: vec![0.0, 1.0],
                y: vec![0.0, 1.0],
                u: vec![1.0, 1.0],
                v: vec![1.0],
                color: Color::BLACK,
                length_pt: 12.0,
                linewidth: 1.0,
                alpha: 1.0,
                label: None,
                zorder: 0,
                increments: None,
                flip_barb: None,
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
            });
        },
        "Barbs v mismatch",
    );
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::Stem {
                x: vec![0.0, 1.0],
                y: vec![0.0],
                baseline: 0.0,
                line_color: Color::BLACK,
                marker_color: Color::BLACK,
                linewidth: 1.0,
                markersize: 4.0,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        },
        "Stem x/y mismatch",
    );
    expect_invalid(
        |f| {
            f.axes_mut(0).unwrap().series.push(SeriesSpec::TriColor {
                x: vec![0.0, 1.0],
                y: vec![0.0, 1.0],
                z: vec![0.0],
                triangles: None,
                colormap: "Viridis".into(),
                vmin: None,
                vmax: None,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        },
        "TriColor z mismatch",
    );
    expect_invalid(
        |f| {
            let ax = f.axes_mut(0).unwrap();
            ax.projection = AxesProjection::ThreeD(Camera3D::default());
            ax.series.push(SeriesSpec::Surface3D {
                x: vec![0.0, 1.0],
                y: vec![0.0, 1.0],
                z: vec![0.0],
                nrows: 2,
                ncols: 2,
                colormap: "Viridis".into(),
                vmin: None,
                vmax: None,
                wireframe: false,
                alpha: 1.0,
                label: None,
                vertex_colors: None,
            });
        },
        "Surface3D dim mismatch",
    );
    expect_invalid(
        |f| {
            let ax = f.axes_mut(0).unwrap();
            ax.projection = AxesProjection::ThreeD(Camera3D::default());
            ax.series.push(SeriesSpec::Scatter3D {
                x: vec![0.0, 1.0],
                y: vec![0.0, 1.0],
                z: vec![0.0],
                sizes: vec![10.0, 10.0],
                color: Color::BLACK,
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                alpha: 1.0,
                label: None,
            });
        },
        "Scatter3D z mismatch",
    );
    expect_invalid(
        |f| {
            let ax = f.axes_mut(0).unwrap();
            ax.projection = AxesProjection::ThreeD(Camera3D::default());
            ax.series.push(SeriesSpec::Line3D {
                x: vec![0.0, 1.0],
                y: vec![0.0, 1.0],
                z: vec![0.0],
                color: Color::BLACK,
                linewidth: 1.0,
                alpha: 1.0,
                label: None,
                linestyle: plotato_style::LineStyle::Solid,
                dash_pattern: None,
                dash_offset: None,
            });
        },
        "Line3D z mismatch",
    );
    let _ = (ColorbarExtend::Neither, GeoProjection::Robinson);
}
