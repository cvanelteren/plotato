use super::*;

#[test]
fn tier2_regional_geo_polar_sector_taylor_q3_q4_and_locators_pdf() {
    use plotato_core::{
        AxesProjection, ColorbarExtend, FormatterSpec, GeoProjection, GuideSpec, GuideTarget,
        LocatorSpec, PolarConfig,
    };

    let mut fig = FigureSpec::subplots(2, 3).with_suptitle("Tier 2 PDF Suite");
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // 0: Regional Geo with labels, DMS, lakes, custom colors, rectangular boundary
    if let Some(ax0) = fig.axes_mut(0) {
        ax0.projection = AxesProjection::Geo {
            projection: GeoProjection::LambertConformal {
                center_lon: -95.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0),
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_rgba8(210, 230, 245, 255)),
            land_color: Some(Color::from_rgba8(240, 236, 224, 255)),
            show_borders: true,
            show_rivers: true,
            center_lon: -95.0,
            lonlim: Some((-130.0, -60.0)),
            latlim: Some((20.0, 55.0)),
            boundinglat: None,
            lon_step: Some(15.0),
            lat_step: Some(10.0),
            show_labels: true,
            show_lon_labels: Some(true),
            show_lat_labels: Some(true),
            dms: true,
            show_lakes: true,
            round_boundary: false,
            show_minor_graticules: Some(true),
            coast_color: Some(Color::BLACK),
            border_color: Some(Color::from_rgba8(120, 120, 120, 255)),
            river_color: Some(Color::from_rgba8(40, 110, 180, 255)),
            lake_color: Some(Color::from_rgba8(150, 195, 230, 255)),
            show_innerborders: false,
            innerborders_color: None,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        ax0.set_title("North America Regional + Lakes");
        ax0.add_series(SeriesSpec::Scatter {
            x: vec![-122.4, -87.6, -74.0],
            y: vec![37.8, 41.9, 40.7],
            sizes: vec![24.0; 3],
            color: Color::from_hex("#c85a32").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            zorder: 3,
            source_len: None,
            source_indices: None,
        });
    }

    // 1: NorthPolarStereo with boundinglat + round boundary + rim labels
    if let Some(ax1) = fig.axes_mut(1) {
        ax1.projection = AxesProjection::Geo {
            projection: GeoProjection::NorthPolarStereo { center_lon: 0.0 },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_rgba8(218, 235, 248, 255)),
            land_color: Some(Color::from_rgba8(232, 228, 218, 255)),
            show_borders: false,
            show_rivers: false,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: Some(60.0),
            lon_step: Some(45.0),
            lat_step: Some(10.0),
            show_labels: false,
            show_lon_labels: Some(true),
            show_lat_labels: Some(false),
            dms: false,
            show_lakes: true,
            round_boundary: true,
            show_minor_graticules: Some(false),
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        ax1.set_title("Arctic Round Polar");
    }

    // 2: Polar sector/compass with PolarConfig
    if let Some(ax2) = fig.axes_mut(2) {
        ax2.projection = AxesProjection::Polar;
        ax2.config.polar = PolarConfig {
            theta0_deg: 90.0,
            theta_dir: -1.0,
            thetalim: Some((0.0, 180.0)),
            r0: Some(-10.0),
            r_label_pos_deg: 45.0,
            show_r_border: false,
            r_scale_log: false,
            theta_step_deg: Some(30.0),
            theta_label: Some("Azimuth".to_string()),
            r_label: Some("Gain (dB)".to_string()),
        };
        ax2.set_title("Polar Compass Sector");
        ax2.add_series(SeriesSpec::Line {
            x: (0..=18).map(|k| (k as f64 * 10.0).to_radians()).collect(),
            y: (0..=18)
                .map(|k| -8.0 + 16.0 * (k as f64 * 10.0).to_radians().sin())
                .collect(),
            label: None,
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 2,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }

    // 3: Polar log-radius + annular offset (ylim > r0) + border
    if let Some(ax3) = fig.axes_mut(3) {
        ax3.projection = AxesProjection::Polar;
        ax3.config.ylim = Some((2.0, 100.0));
        ax3.config.polar = PolarConfig {
            theta0_deg: 0.0,
            theta_dir: 1.0,
            thetalim: None,
            r0: Some(1.0),
            r_label_pos_deg: 30.0,
            show_r_border: true,
            r_scale_log: true,
            theta_step_deg: Some(60.0),
            theta_label: Some("Theta".to_string()),
            r_label: Some("Log R".to_string()),
        };
        ax3.set_title("Polar Log Annulus");
        ax3.add_series(SeriesSpec::Line {
            x: (0..=24).map(|k| (k as f64 * 15.0).to_radians()).collect(),
            y: (0..=24).map(|k| 3.0 + 3.5 * k as f64).collect(),
            label: None,
            color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.4,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::Circle,
            markersize: 3.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 2,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }

    // 4: Taylor Q3 with theta_unit = "deg", custom corr_ticks & corr_label
    if let Some(ax4) = fig.axes_mut(4) {
        ax4.projection = AxesProjection::Taylor {
            quadrant: 3,
            std_max: Some(1.8),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![0.0, 0.5, 0.866, 1.0, -0.5, -1.0],
            theta_unit: Some("deg".to_string()),
            corr_label: Some("Phase Angle (deg)".to_string()),
        };
        ax4.set_title("Taylor Q3 (deg)");
        ax4.add_series(SeriesSpec::Scatter {
            x: vec![0.8, -0.6, -0.5],
            y: vec![0.6, 0.8, -0.7],
            sizes: vec![20.0; 3],
            color: Color::from_hex("#2a7b76").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
    }

    // 5: Taylor Q4 with theta_unit = "rad" + declarative Locator/Formatter on separate figure too
    if let Some(ax5) = fig.axes_mut(5) {
        ax5.projection = AxesProjection::Taylor {
            quadrant: 4,
            std_max: Some(2.0),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![0.0, 0.5, 0.8, 0.95],
            theta_unit: Some("rad".to_string()),
            corr_label: Some("Correlation (rad)".to_string()),
        };
        ax5.set_title("Taylor Q4 (rad)");
        ax5.add_series(SeriesSpec::Scatter {
            x: vec![1.0, -0.9, 0.7],
            y: vec![0.5, -0.6, -0.8],
            sizes: vec![22.0; 3],
            color: Color::from_hex("#7b3294").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Diamond,
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
    }

    let pdf = render_pdf(&fig).expect("Tier 2 Geo/Polar/Taylor PDF should render");
    assert_valid_pdf(&pdf);

    // Also test shifted Robinson (center_lon = 180) + declarative LocatorSpec/FormatterSpec
    let mut fig2 = FigureSpec::subplots(1, 2);
    fig2.grid.share_x = plotato_core::ShareMode::None;
    fig2.grid.share_y = plotato_core::ShareMode::None;
    fig2.axes[0].projection = AxesProjection::Geo {
        projection: GeoProjection::Robinson,
        show_coastlines: true,
        show_graticules: true,
        ocean_color: Some(Color::from_rgba8(218, 235, 248, 255)),
        land_color: Some(Color::from_rgba8(230, 224, 212, 255)),
        show_borders: false,
        show_rivers: false,
        center_lon: 180.0,
        lonlim: None,
        latlim: None,
        boundinglat: None,
        lon_step: Some(60.0),
        lat_step: Some(30.0),
        show_labels: true,
        show_lon_labels: None,
        show_lat_labels: None,
        dms: false,
        show_lakes: true,
        round_boundary: true,
        show_minor_graticules: None,
        coast_color: None,
        border_color: None,
        river_color: None,
        lake_color: None,
        show_innerborders: false,
        innerborders_color: None,
        lon_label_sides: None,
        lat_label_sides: None,
        rotate_labels: false,
        lon_lines: None,
        lat_lines: None,
    };
    fig2.add_line(1, vec![0.0, 0.5, 1.0], vec![0.0, 50.0, 100.0], None)
        .unwrap();
    fig2.axes[1].config.xlim = Some((0.0, 1.0));
    fig2.axes[1].config.ylim = Some((0.0, 100.0));
    fig2.axes[1].config.x_locator = Some(LocatorSpec::Multiple {
        base: 0.25,
        offset: 0.0,
    });
    fig2.axes[1].config.x_formatter = Some(FormatterSpec::Percent {
        xmax: 1.0,
        decimals: Some(0),
        symbol: "%".to_string(),
    });
    fig2.axes[1].config.y_locator = Some(LocatorSpec::Linear { numticks: 5 });
    fig2.axes[1].config.y_formatter = Some(FormatterSpec::Simple {
        precision: Some(1),
        zerotrim: false,
        prefix: String::new(),
        suffix: " K".to_string(),
    });
    fig2.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(1),
        side: Side::Right,
        colormap: "Viridis".to_string(),
        vmin: 0.0,
        vmax: 1.0,
        label: Some("Ratio".to_string()),
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Neither,
        inset: None,
        norm: None,
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: Some(LocatorSpec::Linear { numticks: 3 }),
        formatter: Some(FormatterSpec::Percent {
            xmax: 1.0,
            decimals: Some(0),
            symbol: "%".to_string(),
        }),
        align: plotato_core::GuideAlign::Center,
        tick_len_pt: None,
        tick_dir: None,
        minor_ticks: false,
        label_loc: None,
        label_weight: None,
        label_rotation: None,
        extend_size_pt: None,
        extend_rect: false,
        label_size: None,
        tick_label_size: None,
        id: None,
    });

    let pdf2 = render_pdf(&fig2).expect("Shifted Geo + Locator/Formatter PDF should render");
    assert_valid_pdf(&pdf2);
}

#[test]
fn visual_parity_five_fixes_pdf() {
    use plotato_core::{
        AbcConfig, AbcLocation, AxesProjection, AxesSpec, GridCell, InsetSpec, PolarConfig,
        SeriesSpec,
    };
    use plotato_geo::GeoProjection;
    use plotato_style::Theme;

    let theme = Theme::ultraplot();
    let mut fig = FigureSpec::subplots(2, 2);
    fig.size_in = Some((7.0, 5.0));
    fig.abc = Some(AbcConfig {
        style: "a.".into(),
        loc: AbcLocation::UpperLeftInner,
    });

    let accent = Color::from_hex("#1234aa").unwrap();
    let ind_fc = Color::from_rgba8(0xee, 0xdd, 0x33, 100);
    let geo_col = Color::from_hex("#aa2255").unwrap();
    let polar_col = Color::from_hex("#227744").unwrap();

    // 0: Cartesian 4-spine color= + inner abc white halo + styled inset
    {
        let cell = GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        };
        let mut inset_ax = AxesSpec::new(201, cell);
        inset_ax.add_line(vec![1.0, 2.0], vec![1.0, 2.0], None, &theme);

        let ax0 = fig.axes_mut(0).unwrap();
        ax0.config.x_color = Some(accent);
        ax0.config.y_color = Some(accent);
        ax0.add_line(vec![0.0, 3.0], vec![0.0, 3.0], None, &theme);
        ax0.insets.push(InsetSpec {
            bounds_frac: [0.55, 0.55, 0.35, 0.35],
            bounds_in_figure: false,
            is_figure_artist_overlay: false,
            is_positioned_axes: false,
            indicate_zoom: true,
            indicator_color: Color::from_hex("#cc4411").unwrap(),
            indicator_linewidth: Some(1.6),
            indicator_facecolor: Some(ind_fc),
            indicator_dashed: false,
            axes: Box::new(inset_ax),
        });
    }

    // 1: Geo border & tick labels honoring x_color/y_color
    {
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::Geo {
            projection: GeoProjection::PlateCarree,
            center_lon: 0.0,
            show_coastlines: true,
            ocean_color: None,
            land_color: None,
            show_graticules: true,
            show_borders: false,
            show_rivers: false,
            show_labels: true,
            lon_step: Some(60.0),
            lat_step: Some(30.0),
            lonlim: None,
            latlim: None,
            boundinglat: None,
            show_lon_labels: Some(true),
            show_lat_labels: Some(true),
            dms: false,
            show_lakes: false,
            round_boundary: true,
            show_minor_graticules: None,
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        ax1.config.x_color = Some(geo_col);
        ax1.config.y_color = Some(geo_col);
    }

    // 2: Polar annular hole (r0 < r_min) + x_color/y_color + small-radius thinning
    {
        let ax2 = fig.axes_mut(2).unwrap();
        ax2.projection = AxesProjection::Polar;
        ax2.config.ylim = Some((0.0, 20.0));
        ax2.config.x_color = Some(polar_col);
        ax2.config.y_color = Some(polar_col);
        ax2.config.polar = PolarConfig {
            r0: Some(-10.0),
            r_label: Some("R".into()),
            ..PolarConfig::default()
        };
        ax2.add_line(
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.0, 5.0, 10.0, 15.0, 18.0, 20.0],
            None,
            &theme,
        );
    }

    // 3: contourf out-of-range band fill clamping
    {
        let ax3 = fig.axes_mut(3).unwrap();
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 1.0, 2.0, 3.0];
        let mut z = Vec::with_capacity(16);
        for r in 0..4 {
            for c in 0..4 {
                z.push(-1.0 + (r * 4 + c) as f64 * (3.0 / 15.0));
            }
        }
        ax3.add_series(SeriesSpec::Contour {
            x,
            y,
            z,
            nrows: 4,
            ncols: 4,
            levels: vec![0.25, 0.5, 0.75],
            filled: true,
            extend: plotato_core::ColorbarExtend::Both,
            colormap: "Viridis".into(),
            vmin: Some(0.25),
            vmax: Some(0.75),
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
    }

    let pdf = render_pdf(&fig).expect("visual parity 5-fix PDF should render");
    assert_valid_pdf(&pdf);
}
