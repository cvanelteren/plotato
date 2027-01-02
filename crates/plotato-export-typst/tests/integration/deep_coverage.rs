use plotato_core::{
    AnnotationSpec, AxesProjection, Camera3D, FigureSpec, GeoProjection, GuideTarget,
    LegendLocation, PatchSpec, PolarConfig, ScaleKind, SecondaryAxisSpec, SeriesSpec, Side,
    StepMode,
};
use plotato_export_typst::{TypstExportOptions, render_typst, render_typst_with_options};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape};

#[test]
fn typst_covers_taylor_quadrants_geo_edges_polar_twins_secondary_and_guides() {
    let mut fig = FigureSpec::subplots(3, 3);
    fig.size_in = Some((14.0, 10.0));
    fig.suptitle =
        Some(r"Typst Deep Suite: $\int_0^\infty e^{-x^2} dx = \frac{\sqrt{\pi}}{2}$".into());

    // 0: Cartesian with secondary axis, rotated ticks, scientific offset, halo boxed annotation
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.config.title = Some("Cartesian & Secondary".into());
        ax.config.xlabel = Some("Time ($t$)".into());
        ax.config.ylabel = Some("Signal ($V$)".into());
        ax.config.tick_rotation_x = 35.0;
        ax.config.minor_ticks_x = Some(true);
        ax.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Top,
            tick_values: vec![0.0, 2.0, 4.0],
            tick_labels: vec!["10".into(), "14".into(), "18".into()],
            label: Some("Period ($T$)".into()),
        });
        ax.series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            y: vec![1e5, 2e5, 1.5e5, 3e5, 2.5e5],
            color: Color::from_hex("#2563eb").unwrap(),
            linewidth: 1.4,
            linestyle: LineStyle::Dashed,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::Circle,
            markersize: 4.5,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            label: Some("Primary".into()),
            zorder: 1,
            step: StepMode::None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        ax.annotations.push(AnnotationSpec {
            text: "Halo Box".into(),
            x: 2.0,
            y: 2e5,
            color: Some(Color::from_hex("#0f172a").unwrap()),
            font_size: Some(8.5),
            align: plotato_style::TextAlign::Center,
            valign: plotato_style::TextVAlign::Center,
            font_weight: plotato_style::FontWeight::Bold,
            italic: true,
            linespacing: None,
            in_axes_fraction: false,
            rotation_deg: 20.0,
            border_color: Some(Color::WHITE),
            border_width: 1.5,
            bbox_facecolor: Some(Color::from_hex("#fef9c3").unwrap()),
            bbox_edgecolor: Some(Color::from_hex("#ca8a04").unwrap()),
            bbox_pad: 3.0,
            bbox_radius_pt: Some(2.5),
            bbox_linewidth: Some(0.8),
            clip_on: None,
            font_family: None,
        });
    }

    // 1: Taylor quadrant 1; 2: Taylor quadrant 2
    for (idx, quad) in [(1, 1u8), (2, 2u8)] {
        let ax = fig.axes_mut(idx).unwrap();
        ax.projection = AxesProjection::Taylor {
            quadrant: quad,
            std_max: Some(2.0),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![],
            theta_unit: None,
            corr_label: None,
        };
        ax.series.push(SeriesSpec::Scatter {
            x: vec![0.95, 0.7, -0.4],
            y: vec![1.1, 1.4, 0.9],
            sizes: vec![30.0; 3],
            color: Color::from_hex("#2563eb").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Diamond,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.9,
            label: Some("Models".into()),
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
    }

    // 3: Polar sector with custom ticks, bars, fill_between, patches
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.projection = AxesProjection::Polar;
        ax.config.polar = PolarConfig {
            theta0_deg: 90.0,
            theta_dir: -1.0,
            thetalim: Some((0.0, 270.0)),
            r0: Some(0.0),
            r_label_pos_deg: 45.0,
            ..PolarConfig::default()
        };
        ax.series.push(SeriesSpec::Bar {
            positions: vec![0.3, 1.0, 2.0, 3.0],
            heights: vec![4.0, 7.0, 5.5, 8.0],
            bottoms: None,
            width: 0.35,
            horizontal: false,
            color: Color::from_hex("#3b82f6").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 0.8,
            label: Some("Wind".into()),
            category_labels: None,
            hatch: HatchPattern::Slash,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y1: vec![1.0, 2.0, 1.5, 2.5],
            y2: vec![3.0, 4.0, 3.5, 4.5],
            color: Color::from_hex("#93c5fd").unwrap(),
            alpha: 0.35,
            edgecolor: None,
            edgewidth: 0.0,
            label: None,
            hatch: HatchPattern::None,
            zorder: 0,
        });
        ax.patches.push(PatchSpec::Circle {
            cx: 1.5,
            cy: 5.0,
            radius: 0.8,
            facecolor: Color::from_hex("#f59e0b").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.7,
            hatch: HatchPattern::None,
            zorder: Some(3),
        });
    }

    // 4: Geo Orthographic with borders, rivers, graticules, coastlines, labels
    {
        let ax = fig.axes_mut(4).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::Orthographic {
            center_lon: -15.0,
            center_lat: 35.0,
        });
        if let AxesProjection::Geo {
            show_borders,
            show_rivers,
            show_lakes,
            show_labels,
            ocean_color,
            land_color,
            ..
        } = &mut ax.projection
        {
            *show_borders = true;
            *show_rivers = true;
            *show_lakes = true;
            *show_labels = true;
            *ocean_color = Some(Color::from_hex("#e0f2fe").unwrap());
            *land_color = Some(Color::from_hex("#dcfce7").unwrap());
        }
    }

    // 5: Geo NorthPolarStereo with boundinglat & edge labels
    {
        let ax = fig.axes_mut(5).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::NorthPolarStereo { center_lon: 0.0 });
        if let AxesProjection::Geo {
            boundinglat,
            show_labels,
            show_minor_graticules,
            ..
        } = &mut ax.projection
        {
            *boundinglat = Some(50.0);
            *show_labels = true;
            *show_minor_graticules = Some(true);
        }
    }

    // 6: 3D axes with Surface3D + Line3D
    {
        let ax = fig.axes_mut(6).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.series.push(SeriesSpec::Surface3D {
            x: vec![0.0, 1.0, 0.0, 1.0],
            y: vec![0.0, 0.0, 1.0, 1.0],
            z: vec![0.1, 0.6, 0.4, 0.9],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            wireframe: false,
            alpha: 0.9,
            label: Some("S3D".into()),
            vertex_colors: None,
        });
        ax.series.push(SeriesSpec::Line3D {
            x: vec![0.0, 0.5, 1.0],
            y: vec![0.0, 0.5, 1.0],
            z: vec![0.2, 0.8, 0.9],
            color: Color::from_hex("#dc2626").unwrap(),
            linewidth: 1.5,
            alpha: 1.0,
            label: Some("L3D".into()),
            linestyle: plotato_style::LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
        });
    }

    // 7: Heatmap + Colorbar
    {
        let ax = fig.axes_mut(7).unwrap();
        ax.series.push(SeriesSpec::Image {
            data: vec![0.0, 0.5, 0.5, 1.0],
            nrows: 2,
            ncols: 2,
            extent: Some([0.0, 2.0, 0.0, 2.0]),
            colormap: "Plasma".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            origin_lower: true,
            interpolation: plotato_core::Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
    }

    // 8: Log + Symlog axes with Scatter c_values + Legend
    {
        let ax = fig.axes_mut(8).unwrap();
        ax.config.xscale = ScaleKind::Log { base: 10.0 };
        ax.config.yscale = ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        };
        ax.series.push(SeriesSpec::Scatter {
            x: vec![1.0, 10.0, 100.0, 1000.0],
            y: vec![-10.0, -0.5, 0.5, 50.0],
            sizes: vec![20.0, 30.0, 40.0, 50.0],
            color: Color::from_hex("#2563eb").unwrap(),
            c_values: Some(vec![0.1, 0.4, 0.7, 1.0]),
            colormap: Some("Viridis".into()),
            vmin: Some(0.0),
            vmax: Some(1.0),
            marker: MarkerShape::TriangleUp,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 0.9,
            label: Some("LogPts".into()),
            zorder: 1,
            source_len: None,
            source_indices: None,
        });
    }

    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::OuterTop,
        None,
        Some("Legend"),
    );
    fig.add_legend(GuideTarget::Axes(8), LegendLocation::LowerRight, None, None);
    fig.add_colorbar(
        GuideTarget::Axes(7),
        Side::Right,
        "Plasma",
        0.0,
        1.0,
        Some("Intensity ($I$)"),
    );

    let typ = render_typst(&fig).unwrap();
    assert!(typ.contains("#set page("));
    assert!(typ.contains("Cartesian & Secondary") && typ.contains("Halo Box"));
    // Validate the embedded SVG plot underlay actually contains real geometric marks (not an empty <svg/>).
    assert!(
        typ.contains("<path")
            && typ.contains("<rect")
            && (typ.contains("<circle") || typ.contains("<polygon")),
        "Typst embedded SVG plot underlay must contain real path/rect/marker geometry"
    );

    let frag = render_typst_with_options(
        &fig,
        TypstExportOptions {
            standalone: false,
            svg_passthrough: false,
        },
    )
    .unwrap();
    assert!(frag.contains("#box(") && !frag.contains("#set page("));
    assert!(
        frag.contains("<path") && frag.contains("<rect"),
        "Typst fragment embedded SVG underlay must contain real vector geometry"
    );
}
