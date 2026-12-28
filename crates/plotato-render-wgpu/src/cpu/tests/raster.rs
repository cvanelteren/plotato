use super::*;

#[test]
fn cpu_raster_png_header_dimensions_and_2d_pixels() {
    let fig = make_2x2_benchmark_figure();
    let dpi = 150.0;
    let layout = solve_layout(&fig).unwrap();
    let expected_w = pt_to_px(layout.figure_width_pt, dpi).round().max(1.0) as u32;
    let expected_h = pt_to_px(layout.figure_height_pt, dpi).round().max(1.0) as u32;

    let t_cold = Instant::now();
    let png = render_png_cpu(&fig, dpi).unwrap();
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    let t_warm = Instant::now();
    let png_warm = render_png_cpu(&fig, dpi).unwrap();
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

    let img = render_rgba_cpu(&fig, dpi).unwrap();
    eprintln!(
        "[plotato-cpu-raster] 2x2 {expected_w}x{expected_h} PNG: cold={cold_ms:.2} ms, warm={warm_ms:.2} ms ({} bytes)",
        png.len()
    );

    assert!(png.len() > 256);
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&png_warm[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(img.width, expected_w);
    assert_eq!(img.height, expected_h);
    assert_eq!(img.pixels.len(), (expected_w * expected_h * 4) as usize);

    let non_bg = count_non_bg_pixels(&img, [255, 255, 255, 255]);
    assert!(
        non_bg > 2000,
        "2x2 CPU render looks blank (non_bg={non_bg})"
    );
}

#[test]
fn cpu_raster_single_plot_latency_and_themes() {
    let mut fig = FigureSpec::subplots(1, 1).with_suptitle("CPU 1x1 Single Plot");
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0, 4.0],
        vec![0.2, 1.4, 0.8, 2.2, 1.9],
        Some("Signal"),
    )
    .unwrap();
    fig.axes_mut(0)
        .unwrap()
        .set_title("Wave")
        .set_xlabel("Time (s)")
        .set_ylabel("Amplitude");

    let t0 = Instant::now();
    let png_first = render_png_cpu(&fig, 150.0).unwrap();
    let first_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let png_second = render_png_cpu(&fig, 150.0).unwrap();
    let second_ms = t1.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "[plotato-cpu-raster] 1x1 @150 DPI PNG: first={first_ms:.2} ms, second={second_ms:.2} ms"
    );

    assert_eq!(&png_first[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&png_second[..8], b"\x89PNG\r\n\x1a\n");

    // Dark theme
    let mut dark_fig = fig.clone();
    dark_fig.theme = Theme::dark();
    let dark_img = render_rgba_cpu(&dark_fig, 120.0).unwrap();
    let dark_bg = dark_fig.theme.figure_facecolor.to_rgba8();
    assert!(count_non_bg_pixels(&dark_img, dark_bg) > 400);

    // Transparent figure background exercises un-premultiplication path
    let mut trans_fig = fig.clone();
    trans_fig.theme.figure_facecolor = Color::rgba(0.0, 0.0, 0.0, 0.0);
    let trans_img = render_rgba_cpu(&trans_fig, 100.0).unwrap();
    assert_eq!(
        trans_img.pixels[3], 0,
        "corner pixel should stay transparent"
    );
    let opaque_pixels = trans_img
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[3] > 200)
        .count();
    assert!(opaque_pixels > 500, "plot content should remain visible");
}

#[test]
fn cpu_raster_3d_geo_and_card_plots_render_non_blank() {
    // 3D surface plot
    let mut fig3d = FigureSpec::subplots(1, 1).with_suptitle("CPU 3D Surface");
    {
        let ax = fig3d.axes_mut(0).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.set_title("3D Wave");
        let n = 8usize;
        let xs: Vec<f64> = (0..n)
            .map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64)
            .collect();
        let ys = xs.clone();
        let mut zs = Vec::with_capacity(n * n);
        for &y in &ys {
            for &x in &xs {
                zs.push((x * x + y * y).cos());
            }
        }
        ax.add_series(SeriesSpec::Surface3D {
            x: xs,
            y: ys,
            z: zs,
            nrows: n,
            ncols: n,
            colormap: "Fire".into(),
            vmin: None,
            vmax: None,
            wireframe: true,
            alpha: 1.0,
            label: None,
            vertex_colors: None,
        });
    }
    let img3d = render_rgba_cpu(&fig3d, 120.0).unwrap();
    assert!(count_non_bg_pixels(&img3d, [255, 255, 255, 255]) > 1000);
    let png3d = encode_png(&img3d).unwrap();
    assert_eq!(&png3d[..8], b"\x89PNG\r\n\x1a\n");

    // Geo map plot
    let mut fig_geo = FigureSpec::subplots(1, 1).with_suptitle("CPU Geo Map");
    {
        let ax = fig_geo.axes_mut(0).unwrap();
        ax.projection = AxesProjection::Geo {
            projection: GeoProjection::Robinson,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_hex("#d8ebf7").unwrap()),
            land_color: Some(Color::from_hex("#d9d5c8").unwrap()),
            show_borders: false,
            show_rivers: false,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: None,
            lat_step: None,
            show_labels: false,
            show_lon_labels: None,
            show_lat_labels: None,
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
        ax.set_title("World");
    }
    let img_geo = render_rgba_cpu(&fig_geo, 120.0).unwrap();
    assert!(count_non_bg_pixels(&img_geo, [255, 255, 255, 255]) > 1500);

    // Callout card plot
    let mut fig_card = FigureSpec::subplots(1, 1).with_suptitle("CPU Card");
    {
        let ax = fig_card.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        let mut card = CardSpec::new(1.0, 2.0, 8.0, 6.0);
        card.title = Some("Latency".to_string());
        card.body = Some("CPU raster < 30 ms".to_string());
        apply_card(ax, &card, false);
    }
    let img_card = render_rgba_cpu(&fig_card, 120.0).unwrap();
    assert!(count_non_bg_pixels(&img_card, [255, 255, 255, 255]) > 1000);
}

#[test]
fn cpu_raster_backend_trait_and_dpi_validation() {
    let fig = make_2x2_benchmark_figure();
    let backend = CpuRasterBackend;
    assert_eq!(backend.kind(), BackendKind::Cpu);
    assert_eq!(backend.name(), "cpu");

    let out = backend.render(&fig, &RenderOptions::fast(100.0)).unwrap();
    match out {
        RenderOutput::Png(bytes) => {
            assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        }
        other => panic!("expected RenderOutput::Png, got {other:?}"),
    }

    assert!(render_rgba_cpu(&fig, 0.0).is_err());
    assert!(render_rgba_cpu(&fig, -72.0).is_err());
    assert!(render_rgba_cpu(&fig, f64::NAN).is_err());
}

struct CpuFontRegistryGuard;

impl Drop for CpuFontRegistryGuard {
    fn drop(&mut self) {
        plotato_style::clear_registered_fonts();
    }
}

fn find_system_ttf_for_test() -> Option<std::path::PathBuf> {
    let candidates = [
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ];
    candidates
        .iter()
        .map(std::path::PathBuf::from)
        .find(|p| p.is_file())
}

#[test]
fn cpu_select_font_db_tracks_runtime_font_registration_and_invalidation() {
    let _lock = TEST_FONT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    plotato_style::clear_registered_fonts();
    let _guard = CpuFontRegistryGuard;

    // Invalid path and empty bytes are handled cleanly without breaking CPU rendering.
    assert!(plotato_style::register_font_file("/nonexistent/plotato_font.ttf").is_err());
    assert_eq!(plotato_style::register_font_bytes("Empty", Vec::new()), 0);

    // Registering unparseable bytes bumps generation but safely falls back to fast system fonts.
    let gen_before = plotato_style::font_registry_generation();
    assert_eq!(
        plotato_style::register_font_bytes("BogusFont", b"not-a-valid-sfnt".to_vec()),
        1
    );
    let gen_bogus = plotato_style::font_registry_generation();
    assert!(gen_bogus > gen_before);
    let db_bogus = select_font_db(&[]);
    assert!(!db_bogus.db.is_empty());

    // Clear and test with a real system font file + temp dir + bytes if available on host.
    plotato_style::clear_registered_fonts();
    let gen_cleared = plotato_style::font_registry_generation();
    assert!(gen_cleared > gen_bogus);

    if let Some(sys_ttf) = find_system_ttf_for_test() {
        let db_before = select_font_db(&[]);
        assert_eq!(plotato_style::register_font_file(&sys_ttf).unwrap(), 1);
        let gen_file = plotato_style::font_registry_generation();
        assert!(gen_file > gen_cleared);

        let db_after_file = select_font_db(&[]);
        assert!(!Arc::ptr_eq(&db_before, &db_after_file));
        assert!(!db_after_file.db.is_empty());

        // Cache hit at the same generation returns the exact same Arc<CachedFontDb>.
        let db_cached = select_font_db(&[]);
        assert!(Arc::ptr_eq(&db_after_file, &db_cached));

        // Also verify register_font_bytes with real font bytes triggers invalidation and renders cleanly.
        let raw_bytes = std::fs::read(&sys_ttf).unwrap();
        plotato_style::clear_registered_fonts();
        assert_eq!(
            plotato_style::register_font_bytes("RuntimeTestSans", raw_bytes),
            1
        );
        let db_after_bytes = select_font_db(&[]);
        assert!(!Arc::ptr_eq(&db_after_file, &db_after_bytes));

        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Runtime Registered Font");
        fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], Some("A"))
            .unwrap();
        let png = render_png_cpu(&fig, 100.0).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }
}

#[test]
fn encode_png_is_bit_identical_lossless_rgba8() {
    let cases = [
        (1u32, 1u32, vec![12u8, 34, 56, 255]),
        (
            7u32,
            5u32,
            (0..35u8)
                .flat_map(|i| [i.wrapping_mul(7), i.wrapping_mul(13), 255 - i, 255])
                .collect(),
        ),
        (
            16u32,
            12u32,
            (0..192u16)
                .flat_map(|i| {
                    [
                        (i * 3) as u8,
                        (i * 5) as u8,
                        (i * 11) as u8,
                        if i % 4 == 0 { 0 } else { (i % 256) as u8 },
                    ]
                })
                .collect(),
        ),
    ];
    for (width, height, pixels) in cases {
        let img = RgbaImage {
            width,
            height,
            pixels: pixels.clone(),
        };
        let encoded = encode_png(&img).unwrap();
        let decoder = png::Decoder::new(std::io::Cursor::new(&encoded));
        let mut reader = decoder.read_info().unwrap();
        let mut decoded = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut decoded).unwrap();
        assert_eq!(info.color_type, png::ColorType::Rgba);
        assert_eq!(info.bit_depth, png::BitDepth::Eight);
        assert_eq!((info.width, info.height), (width, height));
        assert_eq!(&decoded[..info.buffer_size()], pixels.as_slice());
    }
}

#[test]
fn dense_colored_scatter_fastpath_matches_svg_fallback() {
    let n = 128usize;
    let xs: Vec<f64> = (0..n).map(|i| (i as f64) * 0.1).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| (x * 0.7).sin()).collect();
    let cs: Vec<f64> = xs.iter().zip(&ys).map(|(x, y)| x * 0.2 + y).collect();
    let mut fig = FigureSpec::subplots(1, 1).with_size_in(4.0, 3.0);
    fig.axes_mut(0).unwrap().series.push(SeriesSpec::Scatter {
        x: xs,
        y: ys,
        sizes: vec![9.0],
        color: Color::BLACK,
        c_values: Some(cs),
        colormap: Some("Viridis".into()),
        vmin: None,
        vmax: None,
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.4,
        marker: plotato_style::MarkerShape::Circle,
        alpha: 0.9,
        label: None,
        zorder: 2,
        source_len: None,
        source_indices: None,
    });
    let layout = solve_layout(&fig).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
    let direct = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, 120.0).unwrap();
    let svg_ref = render_rgba_cpu_svg_fallback(&fig, &layout, 120.0).unwrap();
    let (ssim, mad) = compute_luminance_ssim(&direct, &svg_ref);
    assert!(
        ssim > 0.98 && mad < 3.0,
        "dense colored scatter fastpath drifted: SSIM={ssim:.4}, MAD={mad:.2}"
    );
}
