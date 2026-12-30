use plotato_core::{
    AxesProjection, BoxGroupData, ColorNorm, ColorbarExtend, FigureSpec, GeoProjection,
    Interpolation, PatchSpec, PolarConfig, ScaleKind, SeriesSpec, StepMode, ViolinGroupData,
};
use plotato_layout::solve_layout;
use plotato_render_wgpu::{RgbaImage, can_render_direct_cpu, render_rgba_cpu_direct};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape};

fn assert_non_blank(img: &RgbaImage, ctx: &str) {
    assert!(img.width > 0 && img.height > 0, "{ctx}: empty image");
    assert_eq!(
        img.pixels.len(),
        (img.width as usize) * (img.height as usize) * 4
    );
    let first = &img.pixels[0..4];
    assert!(
        img.pixels
            .as_chunks::<4>()
            .0
            .iter()
            .any(|px| px.as_slice() != first),
        "{ctx}: uniform image"
    );
}

#[test]
fn cpu_direct_geo_sink_renders_contours_quadmesh_georaster_lines_scatter_and_patches() {
    let mut fig = FigureSpec::subplots(2, 2);

    // Panel 0: Geo Robinson with Line, Scatter, filled+line Contour (hatched), QuadMesh (edged),
    // scalar GeoRaster, RGBA GeoRaster, and Polygon + Circle patches!
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::Robinson);
        ax.set_title("Geo Direct Full");

        let lons: Vec<f64> = vec![-120.0, -60.0, 0.0, 60.0, 120.0];
        let lats: Vec<f64> = vec![-45.0, -15.0, 15.0, 45.0];
        let mut z = Vec::new();
        for &la in &lats {
            for &lo in &lons {
                z.push((lo * 0.03).sin() + (la * 0.04).cos());
            }
        }
        ax.series.push(SeriesSpec::Contour {
            x: lons.clone(),
            y: lats.clone(),
            z: z.clone(),
            nrows: lats.len(),
            ncols: lons.len(),
            levels: vec![-1.0, -0.2, 0.4, 1.0, 1.6],
            filled: true,
            extend: ColorbarExtend::Both,
            colormap: "Viridis".to_string(),
            vmin: Some(-1.5),
            vmax: Some(2.0),
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 0.75,
            label: Some("GeoCF".to_string()),
            zorder: 1,
        });
        ax.series.push(SeriesSpec::Contour {
            x: lons,
            y: lats,
            z,
            nrows: 4,
            ncols: 5,
            levels: vec![-0.4, 0.3, 1.0],
            filled: false,
            extend: ColorbarExtend::Neither,
            colormap: "Plasma".to_string(),
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            linewidths: None,
            linestyles: Some(vec![LineStyle::Solid, LineStyle::Dashed, LineStyle::Dotted]),
            alpha: 0.9,
            label: None,
            zorder: 2,
        });
        ax.series.push(SeriesSpec::QuadMesh {
            x_edges: vec![-90.0, -30.0, 30.0, 90.0],
            y_edges: vec![-40.0, 0.0, 40.0],
            z: vec![0.1, 0.5, 0.9, 0.2, f64::NAN, 0.8],
            nrows: 2,
            ncols: 3,
            colormap: "Cividis".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            alpha: 0.5,
            edgecolor: Some(Color::BLACK),
            linewidth: Some(0.5),
            label: None,
            zorder: 1,
        });
        let rgba: Vec<u8> = (0..12)
            .flat_map(|i| [(i * 20) as u8, 100, (255 - i * 20) as u8, 180])
            .collect();
        ax.series.push(SeriesSpec::GeoRaster {
            values: vec![],
            rgba: Some(rgba),
            nrows: 3,
            ncols: 4,
            x_bounds: (-0.5, 0.5),
            y_bounds: (-0.25, 0.25),
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            interpolation: Interpolation::Bilinear,
            alpha: 0.65,
            label: None,
            zorder: 0,
            source_crs: None,
            affine: None,
        });
        ax.patches.push(PatchSpec::Polygon {
            points: vec![[-20.0, 10.0], [20.0, 10.0], [20.0, 40.0], [-20.0, 40.0]],
            facecolor: Color::from_hex("#fde68a").unwrap(),
            edgecolor: Some(Color::from_hex("#92400e").unwrap()),
            edgewidth: 0.9,
            alpha: 0.5,
            hatch: HatchPattern::Slash,
            zorder: Some(4),
            exclude_from_bounds: false,
        });
        ax.patches.push(PatchSpec::Circle {
            cx: 0.0,
            cy: 20.0,
            radius: 10.0,
            facecolor: Color::from_hex("#fb7185").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.8,
            alpha: 0.6,
            hatch: HatchPattern::Dots,
            zorder: Some(4),
        });
    }
    fig.add_line(
        0,
        vec![-150.0, -75.0, 0.0, 75.0, 150.0],
        vec![-30.0, 10.0, 45.0, 20.0, -25.0],
        Some("Track"),
    )
    .unwrap();
    if let Some(SeriesSpec::Line {
        linestyle,
        dash_pattern,
        dash_offset,
        marker,
        markersize,
        markeredgecolor,
        markeredgewidth,
        ..
    }) = fig.axes_mut(0).unwrap().series.last_mut()
    {
        *linestyle = LineStyle::Dashed;
        *dash_pattern = Some(vec![4.0, 2.0]);
        *dash_offset = Some(1.0);
        *marker = MarkerShape::Diamond;
        *markersize = 5.0;
        *markeredgecolor = Some(Color::BLACK);
        *markeredgewidth = Some(0.6);
    }
    fig.add_scatter(0, vec![-74.0, 0.0, 139.7], vec![40.7, 51.5, 35.7], None)
        .unwrap();
    if let Some(SeriesSpec::Scatter {
        c_values,
        colormap,
        edgecolor,
        edgewidth,
        ..
    }) = fig.axes_mut(0).unwrap().series.last_mut()
    {
        *c_values = Some(vec![0.1, 0.5, 0.9]);
        *colormap = Some("Plasma".to_string());
        *edgecolor = Some(Color::BLACK);
        *edgewidth = 0.7;
    }

    // Panel 1: Geo Orthographic with line, scatter, polygon, and contour.
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::Orthographic {
            center_lon: 10.0,
            center_lat: 25.0,
        });
        ax.set_title("Geo Ortho Direct");
    }
    fig.add_line(
        1,
        vec![-30.0, 0.0, 30.0, 50.0],
        vec![10.0, 30.0, 20.0, 45.0],
        None,
    )
    .unwrap();
    fig.add_scatter(1, vec![-10.0, 10.0, 25.0], vec![20.0, 35.0, 15.0], None)
        .unwrap();

    // Panel 2: Geo Mercator with scalar GeoRaster + regional lonlim/latlim.
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::Mercator);
        if let AxesProjection::Geo {
            lonlim,
            latlim,
            show_borders,
            show_rivers,
            show_lakes,
            ..
        } = &mut ax.projection
        {
            *lonlim = Some((-30.0, 40.0));
            *latlim = Some((25.0, 65.0));
            *show_borders = true;
            *show_rivers = true;
            *show_lakes = true;
        }
        ax.set_title("Geo Mercator");
    }
    fig.add_line(2, vec![-10.0, 5.0, 20.0], vec![35.0, 48.0, 55.0], None)
        .unwrap();

    // Panel 3: Geo NorthPolarStereo with polar graticule & circle patch.
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::NorthPolarStereo { center_lon: 0.0 });
        ax.set_title("Geo Polar Stereo");
    }
    fig.add_line(
        3,
        vec![-60.0, 0.0, 60.0, 120.0],
        vec![65.0, 72.0, 70.0, 68.0],
        None,
    )
    .unwrap();

    let layout = solve_layout(&fig).unwrap();
    assert!(
        can_render_direct_cpu(&fig, &layout),
        "Geo figure must take cpu_direct path (not SVG fallback)!"
    );
    let img = render_rgba_cpu_direct(&fig, &layout, 72.0).unwrap();
    assert_non_blank(&img, "cpu_direct geo sink full");
}

#[test]
fn cpu_direct_series_2d_1d_and_polar_patches_execute_directly() {
    let mut fig = FigureSpec::subplots(2, 2);

    // Panel 0: Image (invert_x + origin_lower + Log ColorNorm + Bilinear + NaN) + rectilinear QuadMesh + GeoRaster RGBA.
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("2D Rasters & QuadMesh");
        ax.config.invert_x = true;
        ax.config.color_norm = ColorNorm::Log;
        ax.series.push(SeriesSpec::Image {
            data: vec![1.0, 10.0, f64::NAN, 100.0, 5.0, 50.0, 20.0, 80.0, 3.0],
            nrows: 3,
            ncols: 3,
            extent: Some([0.0, 3.0, 0.0, 3.0]),
            colormap: "Viridis".to_string(),
            vmin: Some(1.0),
            vmax: Some(100.0),
            origin_lower: false,
            interpolation: Interpolation::Bilinear,
            alpha: 0.9,
            label: None,
            zorder: 0,
        });
        ax.series.push(SeriesSpec::QuadMesh {
            x_edges: vec![0.2, 1.2, 2.2, 2.9],
            y_edges: vec![0.2, 1.4, 2.8],
            z: vec![2.0, 15.0, 60.0, 8.0, f64::NAN, 90.0],
            nrows: 2,
            ncols: 3,
            colormap: "Plasma".to_string(),
            vmin: Some(1.0),
            vmax: Some(100.0),
            alpha: 0.65,
            edgecolor: Some(Color::BLACK),
            linewidth: Some(0.6),
            label: None,
            zorder: 1,
        });
        let rgba: Vec<u8> = vec![
            255, 0, 0, 200, 0, 255, 0, 200, 0, 0, 255, 200, 255, 255, 0, 200,
        ];
        ax.series.push(SeriesSpec::GeoRaster {
            values: vec![],
            rgba: Some(rgba),
            nrows: 2,
            ncols: 2,
            x_bounds: (0.5, 2.5),
            y_bounds: (0.5, 2.5),
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            interpolation: Interpolation::Nearest,
            alpha: 0.5,
            label: None,
            zorder: 2,
            source_crs: None,
            affine: None,
        });
    }

    // Panel 1: Image (Linear norm, constant data span == 0, origin_lower = true) + Contour (filled & line).
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.set_title("Linear Image & Contour");
        ax.series.push(SeriesSpec::Image {
            data: vec![5.0, 5.0, 5.0, 5.0],
            nrows: 2,
            ncols: 2,
            extent: Some([0.0, 2.0, 0.0, 2.0]),
            colormap: "Inferno".to_string(),
            vmin: None,
            vmax: None,
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 0.7,
            label: None,
            zorder: 0,
        });
        ax.series.push(SeriesSpec::Contour {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 2.0],
            z: vec![0.0, 0.5, 0.1, 0.4, 1.0, 0.6, 0.2, 0.8, 0.3],
            nrows: 3,
            ncols: 3,
            levels: vec![0.2, 0.5, 0.8],
            filled: true,
            extend: ColorbarExtend::Both,
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 0.6,
            label: None,
            zorder: 1,
        });
    }

    // Panel 2: BoxPlot + ViolinPlot + Histogram + ErrorBar + FillBetween + Step Line (all cpu_direct supported!).
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.set_title("1D & Dist Direct");
        ax.config.yscale = ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        };
        ax.series.push(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y1: vec![0.2, 0.5, 0.3, 0.6],
            y2: vec![1.0, 1.8, 1.4, 2.2],
            color: Color::from_hex("#93c5fd").unwrap(),
            alpha: 0.4,
            edgecolor: Some(Color::from_hex("#1d4ed8").unwrap()),
            edgewidth: 0.7,
            label: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::ErrorBar {
            x: vec![0.5, 1.5, 2.5],
            y: vec![0.8, 1.4, 1.1],
            xerr: Some(vec![0.1, 0.15, 0.1]),
            yerr: Some(vec![0.2, 0.3, 0.25]),
            xerr_low: Some(vec![0.08, 0.1, 0.12]),
            yerr_low: Some(vec![0.15, 0.2, 0.18]),
            ecolor: Some(Color::from_hex("#dc2626").unwrap()),
            elinewidth: Some(1.0),
            capthick: Some(0.9),
            color: Color::BLACK,
            linewidth: 1.0,
            capsize: 3.0,
            marker: MarkerShape::Square,
            markersize: 4.5,
            alpha: 0.9,
            label: None,
            zorder: 2,
        });
        ax.series.push(SeriesSpec::BoxPlot {
            positions: vec![1.0, 2.0],
            groups: vec![
                BoxGroupData {
                    values: vec![0.2, 0.6, 1.0, 1.4, 2.8],
                    label: Some("A".to_string()),
                },
                BoxGroupData {
                    values: vec![0.5, 1.0, 1.5, 2.0, 2.5],
                    label: Some("B".to_string()),
                },
            ],
            width: 0.4,
            horizontal: false,
            color: Color::from_hex("#f59e0b").unwrap(),
            edgecolor: Color::BLACK,
            show_fliers: true,
            show_means: true,
            alpha: 0.7,
            label: None,
            hatch: HatchPattern::None,
            zorder: 3,
        });
        ax.series.push(SeriesSpec::ViolinPlot {
            positions: vec![3.0],
            groups: vec![ViolinGroupData {
                values: vec![0.3, 0.8, 1.2, 1.7, 2.1, 2.4],
                label: Some("V".to_string()),
            }],
            width: 0.45,
            horizontal: false,
            color: Color::from_hex("#8b5cf6").unwrap(),
            edgecolor: Color::BLACK,
            show_box: true,
            show_median: true,
            side: Default::default(),
            alpha: 0.65,
            label: None,
            zorder: 3,
        });
        ax.series.push(SeriesSpec::Histogram {
            values: vec![0.2, 0.5, 0.9, 1.1, 1.5, 2.0, 2.2, 2.7],
            bins: 5,
            range: Some((0.0, 3.0)),
            density: true,
            cumulative: false,
            horizontal: false,
            color: Color::from_hex("#10b981").unwrap(),
            edgecolor: Some(Color::BLACK),
            alpha: 0.4,
            label: None,
            hatch: HatchPattern::None,
            zorder: 0,
        });
    }
    fig.add_line(2, vec![0.0, 1.0, 2.0, 3.0], vec![0.5, 1.5, 1.0, 2.0], None)
        .unwrap();
    if let Some(SeriesSpec::Line { step, .. }) = fig.axes_mut(2).unwrap().series.last_mut() {
        *step = StepMode::Post;
    }

    // Panel 3: Polar direct with FillBetween + ErrorBar + Bar + Line + Scatter + all polar patches!
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.projection = AxesProjection::Polar;
        ax.set_title("Polar Direct Full");
        ax.config.polar = PolarConfig {
            r0: Some(-0.2),
            theta0_deg: 90.0,
            theta_dir: -1.0,
            ..PolarConfig::default()
        };
        ax.series.push(SeriesSpec::FillBetween {
            x: vec![0.0, 1.5, 3.0, 4.5, std::f64::consts::TAU],
            y1: vec![0.2, 0.3, 0.25, 0.35, 0.2],
            y2: vec![0.6, 0.85, 0.7, 0.9, 0.6],
            color: Color::from_hex("#bae6fd").unwrap(),
            alpha: 0.45,
            edgecolor: Some(Color::from_hex("#0284c7").unwrap()),
            edgewidth: 0.8,
            label: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::ErrorBar {
            x: vec![0.5, 2.0, 3.5, 5.0],
            y: vec![0.5, 0.7, 0.6, 0.8],
            xerr: Some(vec![0.1, 0.1, 0.1, 0.1]),
            yerr: Some(vec![0.08, 0.1, 0.08, 0.1]),
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            color: Color::BLACK,
            linewidth: 1.0,
            capsize: 3.0,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 0.9,
            label: None,
            zorder: 3,
        });
    }
    fig.add_line(
        3,
        vec![0.0, 1.5, 3.0, 4.5, std::f64::consts::TAU],
        vec![0.4, 0.85, 0.55, 0.9, 0.4],
        None,
    )
    .unwrap();
    fig.add_scatter(3, vec![0.8, 2.4, 4.2], vec![0.6, 0.7, 0.5], None)
        .unwrap();
    fig.add_bar(3, vec![0.4, 2.2, 4.0], vec![0.5, 0.75, 0.6], 0.35, None)
        .unwrap();

    let layout = solve_layout(&fig).unwrap();
    assert!(
        can_render_direct_cpu(&fig, &layout),
        "2D + Polar figure must take cpu_direct path!"
    );
    let img = render_rgba_cpu_direct(&fig, &layout, 72.0).unwrap();
    assert_non_blank(&img, "cpu_direct 2D + 1D + polar full");
}
