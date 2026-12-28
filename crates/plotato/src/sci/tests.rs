use super::*;
use crate::subplots;

#[test]
fn sci_geo_named_and_projections_smoke() {
    assert!(builtin_geo_projections().len() >= 51);
    assert!(builtin_geo_projections().contains(&"spilhaus"));
    assert!(builtin_geo_projections().contains(&"healpix"));

    let mut fig = subplots(2, 2);
    fig.size_in(10.0, 8.0);

    fig.axes(0)
        .geo_named("natural_earth", Some(10.0), None)
        .expect("natural_earth")
        .title("Natural Earth");

    fig.axes(1)
        .stereonet_grid(&StereonetConfig::default())
        .stereonet_planes(
            [30.0, 145.0],
            [45.0, 60.0],
            &StereonetPlanesConfig::default(),
        )
        .stereonet_poles(
            [120.0, 235.0],
            [45.0, 30.0],
            &StereonetPolesConfig::default(),
        )
        .title("Stereonet");

    fig.axes(2)
        .smith_grid(&SmithConfig::default())
        .smith_impedance(
            [25.0, 50.0, 75.0],
            [-25.0, 0.0, 30.0],
            50.0,
            &SmithImpedanceConfig::default(),
        )
        .expect("smith");

    fig.axes(3)
        .poincare_grid(&PoincareConfig::default())
        .poincare_geodesics(
            &[([-0.4, 0.0], [0.4, 0.3])],
            &PoincareGeodesicConfig::default(),
        )
        .poincare_nodes(
            &[[-0.4, 0.0], [0.4, 0.3]],
            &["A".to_string(), "B".to_string()],
            &PoincareNodesConfig::default(),
        )
        .title("Poincare");

    // Error handling on invalid inputs
    assert!(
        fig.axes(0)
            .geo_named("not_a_projection", None, None)
            .is_err()
    );
    assert!(
        fig.axes(0)
            .geo_named("robinson", Some(f64::NAN), None)
            .is_err()
    );
    assert!(fig.axes(0).logicle_x_with(0.0, 0.5, 4.5, 0.0).is_err());

    let svg = fig.to_svg().expect("svg");
    assert!(svg.contains("<svg"));
    let png = fig.to_png_cpu(72.0).expect("png");
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn sci_chemistry_and_biosciences_wrappers_smoke() {
    assert_eq!(format_chem_formula("H2SO4"), "H₂SO₄");
    assert_eq!(format_chem_formula("Fe^3+"), "Fe³⁺");

    let mut fig = subplots(2, 2);
    fig.size_in(11.0, 8.0);

    // NMR
    let ppm: Vec<f64> = (0..120).map(|i| 0.0 + (i as f64) * 0.1).collect();
    let inten: Vec<f64> = ppm
        .iter()
        .map(|&p| (-(p - 7.2).powi(2) / 0.04).exp() + 0.5 * (-(p - 2.1).powi(2) / 0.03).exp())
        .collect();
    let nmr = fig
        .axes(0)
        .nmr_spectrum(&ppm, &inten, &NmrSpectrumConfig::default())
        .expect("nmr");
    assert!(!nmr.peak_indices.is_empty());

    // Cyclic voltammetry
    let pot = [-0.4, -0.1, 0.2, 0.4, 0.2, -0.1, -0.4];
    let cur = [-1.0, 0.5, 5.0, 2.0, -3.5, -2.0, -1.2];
    let cv = fig
        .axes(1)
        .cyclic_voltammetry(pot, cur, &CyclicVoltammetryConfig::default())
        .expect("cv");
    assert!(cv.anodic_peak.is_some());

    // Kaplan-Meier
    let km = fig
        .axes(2)
        .kaplan_meier(
            &[
                KmGroupInput::new(
                    "Control",
                    vec![2.0, 4.0, 6.0, 8.0],
                    vec![true, false, true, true],
                ),
                KmGroupInput::new(
                    "Treated",
                    vec![3.0, 6.0, 9.0, 12.0],
                    vec![true, false, false, true],
                ),
            ],
            &KmConfig::default(),
        )
        .expect("km");
    assert_eq!(km.curves.len(), 2);

    // Molecule2D + stat brackets
    fig.axes(3)
        .molecule2d(&Molecule2D::benzene(), &Molecule2DConfig::default())
        .expect("benzene")
        .stat_brackets(
            &[StatBracket::with_pvalue(0.0, 1.0, 0.004)],
            &StatBracketConfig::default(),
        );

    let svg = fig.to_svg().expect("svg");
    assert!(svg.contains("<svg"));
    let pdf = fig.to_pdf().expect("pdf");
    assert!(pdf.starts_with(b"%PDF-"));
}

#[test]
fn sci_broken_axis_wrapper_smoke() {
    let mut fig = subplots(1, 2);
    let segs = [AxisSegment::new(0.0, 10.0), AxisSegment::new(90.0, 100.0)];
    let ratios = fig.broken_x_row(0, &segs, 8.0).expect("broken_x_row");
    assert_eq!(ratios.len(), 2);
    assert_eq!(fig[0].config.xlim, Some((0.0, 10.0)));
    assert_eq!(fig[1].config.xlim, Some((90.0, 100.0)));

    let split = split_xy_into_segments(&[1.0, 5.0, 50.0, 95.0], &[2.0, 4.0, 6.0, 8.0], &segs);
    assert_eq!(split.len(), 2);
    assert_eq!(split[0].0, vec![1.0, 5.0, 10.0]);
    assert_eq!(split[1].0, vec![90.0, 95.0]);

    let svg = fig.to_svg().expect("svg");
    assert!(svg.contains("<svg"));
}

#[test]
fn sci_adjust_text_and_journal_preset_smoke() {
    assert_eq!(available_journals().len(), 8);

    let mut fig = subplots(1, 2);
    fig.journal_preset("nature", 2.0, Some(2.2))
        .expect("nature 2-col");
    let (w_in, h_in) = fig.spec().size_in.expect("size_in set");
    assert!((w_in - 183.0 / 25.4).abs() < 1e-12);
    assert!((h_in - w_in / 2.2).abs() < 1e-12);
    assert!((fig.spec().dpi - 300.0).abs() < 1e-12);

    let xs: Vec<f64> = (0..12).map(|i| 0.4 + 0.02 * (i as f64)).collect();
    let ys: Vec<f64> = (0..12).map(|i| 0.5 + 0.015 * ((i % 4) as f64)).collect();
    let inputs: Vec<LabelPlacementInput> = xs
        .iter()
        .zip(ys.iter())
        .enumerate()
        .map(|(i, (&x, &y))| LabelPlacementInput::new(x, y, format!("G{i}")))
        .collect();

    let placed = fig
        .axes(0)
        .scatter(&xs, &ys, Some("Hits"))
        .xlim(0.0, 1.0)
        .ylim(0.0, 1.0)
        .adjust_text(&inputs, None, &LabelPlacementConfig::default())
        .expect("adjust_text");
    assert_eq!(placed.len(), 12);

    assert!(fig.journal_preset("nonexistent", 1.0, None).is_err());
    assert!(fig.journal_preset("nature", 0.0, None).is_err());
    let before_size = fig.spec().size_in;
    assert!(fig.journal_preset("nature", 1e308, None).is_err());
    assert!(fig.journal_preset("nature", 1.0, Some(1e308)).is_err());
    assert_eq!(
        fig.spec().size_in,
        before_size,
        "failed journal_preset must not mutate FigureSpec"
    );

    // Bare 5x3 axes: 6 coincident labels at (0.5, 0.5) separate cleanly across [0, 1],
    // and out-of-frame (10, 20) label clamps strictly inside [0, 1].
    let mut bare = subplots(1, 1);
    bare.size_in(5.0, 3.0);
    let bare_inputs: Vec<LabelPlacementInput> = (0..6)
        .map(|i| LabelPlacementInput::new(0.5, 0.5, format!("B{i}")))
        .collect();
    let bare_placed = bare
        .axes(0)
        .adjust_text(&bare_inputs, None, &LabelPlacementConfig::default())
        .expect("bare coincident");
    assert_eq!(bare_placed.len(), 6);
    let spread_x = bare_placed
        .iter()
        .map(|p| p.label_x)
        .fold(f64::NEG_INFINITY, f64::max)
        - bare_placed
            .iter()
            .map(|p| p.label_x)
            .fold(f64::INFINITY, f64::min);
    let spread_y = bare_placed
        .iter()
        .map(|p| p.label_y)
        .fold(f64::NEG_INFINITY, f64::max)
        - bare_placed
            .iter()
            .map(|p| p.label_y)
            .fold(f64::INFINITY, f64::min);
    assert!(
        spread_x.hypot(spread_y) > 0.05,
        "bare axes coincident labels must separate across solved [0, 1] bounds"
    );
    for p in &bare_placed {
        assert!((0.0..=1.0).contains(&p.label_x) && (0.0..=1.0).contains(&p.label_y));
    }

    let mut bare_oob = subplots(1, 1);
    bare_oob.size_in(5.0, 3.0);
    let oob_placed = bare_oob
        .axes(0)
        .adjust_text(
            &[LabelPlacementInput::new(10.0, 20.0, "Out")],
            None,
            &LabelPlacementConfig::default(),
        )
        .expect("bare oob");
    assert_eq!(oob_placed.len(), 1);
    assert!(
        (0.0..=1.0).contains(&oob_placed[0].label_x)
            && (0.0..=1.0).contains(&oob_placed[0].label_y),
        "bare axes out-of-frame label must clamp inside [0, 1], got ({}, {})",
        oob_placed[0].label_x,
        oob_placed[0].label_y
    );

    let svg = fig.to_svg().expect("svg");
    assert!(svg.contains("<svg"));
    assert!(svg.contains("G0"));
    let pdf = fig.to_pdf().expect("pdf");
    assert!(pdf.starts_with(b"%PDF-"));
}

#[test]
fn sci_geo_raster_reprojection_renders_transparent_across_backends() {
    let rows = 36;
    let cols = 72;
    let mut field = vec![0.0; rows * cols];
    for r in 0..rows {
        let lat = 90.0 - ((r as f64 + 0.5) / rows as f64) * 180.0;
        for c in 0..cols {
            let lon = -180.0 + ((c as f64 + 0.5) / cols as f64) * 360.0;
            field[r * cols + c] = lat.to_radians().cos() * lon.to_radians().cos();
        }
    }
    field[5 * cols + 10] = -9999.0;

    let mut fig = subplots(1, 2);
    fig.size_in(10.0, 4.5);
    let cfg = GeoRasterConfig {
        colormap: "Viridis".to_string(),
        interp: plotato_core::RasterInterp::Bilinear,
        nodata: Some(-9999.0),
        out_rows: 64,
        out_cols: 128,
        ..GeoRasterConfig::default()
    };

    let (lo, hi) = fig
        .axes(0)
        .geo_named("robinson", None, None)
        .expect("robinson")
        .geo_raster(&field, rows, cols, GeoRasterExtent::global(), &cfg)
        .expect("robinson geo_raster");
    assert!(lo < hi);
    fig.axes(0)
        .colorbar(plotato_core::Side::Bottom, "Viridis", lo, hi, Some("Field"));

    fig.axes(1)
        .geo_named("orthographic", Some(0.0), Some(20.0))
        .expect("ortho")
        .geo_raster(&field, rows, cols, GeoRasterExtent::global(), &cfg)
        .expect("ortho geo_raster");

    let svg = fig.to_svg().expect("svg");
    assert!(svg.contains("<image href=\"data:image/png;base64,"));
    let pdf = fig.to_pdf().expect("pdf");
    assert!(pdf.starts_with(b"%PDF-"));
    let png = fig.to_png_cpu(96.0).expect("cpu png");
    assert!(png.starts_with(&[0x89, 0x50, 0x4E, 0x47]));

    // Verify WGPU scene cache builds cleanly with BatchImage quads
    #[cfg(feature = "wgpu")]
    {
        let layout = plotato_layout::solve_layout(fig.spec()).expect("layout");
        let scene = plotato_render_wgpu::SceneCache::build(fig.spec(), &layout).expect("scene");
        assert!(!scene.items.is_empty());
    }
}

#[test]
fn sci_datashade_points_lines_and_categorical_roundtrip() {
    let xs: Vec<f64> = (0..1000).map(|i| (i as f64) * 0.01).collect();
    let ys: Vec<f64> = xs.iter().map(|&v| v.sin()).collect();
    let cats: Vec<u32> = (0..1000).map(|i| (i % 3) as u32).collect();
    let colors = [[230, 25, 75, 255], [0, 130, 200, 255], [60, 180, 75, 255]];

    let mut fig = subplots(1, 3);
    fig.size_in(10.0, 3.5);

    let cfg = DatashadeConfig {
        nx: 120,
        ny: 80,
        cmap: "fire".to_string(),
        ..DatashadeConfig::default()
    };
    let r0 = fig.axes(0).datashade(&xs, &ys, None, &cfg).expect("points");
    assert_eq!(r0.total_binned, 1000);
    let r1 = fig
        .axes(1)
        .datashade_lines(&xs, &ys, None, &cfg)
        .expect("lines");
    assert!(r1.total_binned > 100);
    let r2 = fig
        .axes(2)
        .datashade_categorical(&xs, &ys, &cats, &colors, &cfg)
        .expect("categorical");
    assert_eq!(r2.total_binned, 1000);

    let layout = plotato_layout::solve_layout(fig.spec()).expect("layout");
    assert!(
        plotato_render_wgpu::can_render_direct_cpu(fig.spec(), &layout),
        "datashaded Cartesian figure should take fast direct CPU raster path"
    );
    assert!(
        fig.to_svg()
            .expect("svg")
            .contains("data:image/png;base64,")
    );
    assert!(fig.to_pdf().expect("pdf").starts_with(b"%PDF-"));
    assert!(
        fig.to_png_cpu(96.0)
            .expect("cpu png")
            .starts_with(b"\x89PNG\r\n\x1a\n")
    );
}
