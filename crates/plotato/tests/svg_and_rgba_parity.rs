//! Multi-backend integration tests for vector SVG overlays, Bezier `PaintCmd::Path`,
//! rotated RGBA `PaintCmd::Raster`, and `clip_on = false` `DisplayList` layers.

use plotato::{
    CoordSpace, DisplayList, DisplayRect, Interpolation, PaintCmd, SeriesSpec, SvgAnchor,
    SvgAnchorSpace, SvgOptions, SvgPlacement, compile_svg_to_display_list,
};
use plotato_core::FigureSpec;
use plotato_export_pdf::render_pdf;
use plotato_export_svg::render_svg;
use plotato_render_wgpu::render_png_cpu;
use plotato_style::Color;
use plotato_wasm::render_embed_html;

#[test]
fn svg_overlay_renders_true_vector_across_svg_pdf_cpu_and_html() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].config.axis_on = false;

    let sun_svg = r##"
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none"
             stroke="currentColor" stroke-width="2" stroke-linecap="round">
            <circle cx="12" cy="12" r="5"/>
            <path d="M12 2V5 M12 19V22 M2 12H5 M19 12H22"/>
        </svg>
    "##;
    let tint = Color::from_hex("#C83E2B").expect("valid hex");
    let opts = SvgOptions {
        placement: SvgPlacement::Anchored {
            x: 0.5,
            y: 0.5,
            space: SvgAnchorSpace::AxesFraction,
            size_pt: Some(28.0),
            width_pt: None,
            height_pt: None,
            anchor: SvgAnchor::Center,
        },
        color: Some(tint),
        alpha: 0.95,
        rotation_deg: 22.5,
        clip_on: false,
        exclude_from_bounds: true,
    };
    let dl = compile_svg_to_display_list(sun_svg, &opts).expect("compile svg");
    fig.axes[0].add_series(SeriesSpec::DisplayList {
        display_list: dl,
        label: None,
        legend_color: Some(tint),
        zorder: 5,
    });

    let svg = render_svg(&fig).expect("render svg");
    assert!(svg.contains("<path "));
    assert!(!svg.contains("<image "));
    assert!(svg.to_ascii_lowercase().contains("#c83e2b"));

    let pdf = render_pdf(&fig).expect("render pdf");
    assert!(pdf.starts_with(b"%PDF-"));
    assert!(
        !pdf.windows(b"/Subtype /Image".len())
            .any(|w| w == b"/Subtype /Image"),
        "SVG vector overlay must not emit raster PDF Image XObjects"
    );

    let png = render_png_cpu(&fig, 96.0).expect("render cpu png");
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

    let html = render_embed_html(&fig).expect("render embed html");
    assert!(html.contains("<path "));
}

#[test]
fn rotated_rgba_raster_and_tight_bounds_render_across_all_backends() {
    let mut fig = FigureSpec::subplots(1, 1);
    let mut rgba = vec![0u8; 8 * 8 * 4];
    for r in 0..8 {
        for c in 0..8 {
            let idx = (r * 8 + c) * 4;
            rgba[idx] = 30;
            rgba[idx + 1] = 78;
            rgba[idx + 2] = 121;
            rgba[idx + 3] = if r < 4 { 255 } else { 128 };
        }
    }
    let dl = DisplayList {
        commands: vec![PaintCmd::Raster {
            rect: DisplayRect::new(0.0, 0.0, 4.0, 4.0),
            width: 8,
            height: 8,
            rgba,
            alpha: 0.9,
            interpolation: Interpolation::Bilinear,
            rotation_deg: 30.0,
            space: CoordSpace::Data,
        }],
        bounds_override: None,
        exclude_from_bounds: false,
        clip_on: true,
        tight_bounds: true,
    };
    fig.axes[0].add_series(SeriesSpec::DisplayList {
        display_list: dl,
        label: None,
        legend_color: None,
        zorder: 1,
    });

    let svg = render_svg(&fig).expect("render svg");
    assert!(svg.contains("<image "));
    assert!(svg.contains("rotate(-30.00"));

    let pdf = render_pdf(&fig).expect("render pdf");
    assert!(pdf.starts_with(b"%PDF-"));

    let png = render_png_cpu(&fig, 96.0).expect("render cpu png");
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

    let html = render_embed_html(&fig).expect("render embed html");
    assert!(html.contains("<image "));
}

fn decode_png_rgb(png_bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    let mut reader = decoder.read_info().expect("read png info");
    let mut buf = vec![0u8; reader.output_buffer_size().expect("buf size")];
    let info = reader.next_frame(&mut buf).expect("decode png frame");
    let raw = &buf[..info.buffer_size()];
    let mut rgb = Vec::with_capacity((info.width * info.height * 3) as usize);
    match info.color_type {
        png::ColorType::Rgb => rgb.extend_from_slice(raw),
        png::ColorType::Rgba => {
            for px in raw.as_chunks::<4>().0 {
                rgb.extend_from_slice(&px[..3]);
            }
        }
        other => panic!("unexpected png color type: {other:?}"),
    }
    (info.width, info.height, rgb)
}

fn rgb_at(rgb: &[u8], w: u32, x: u32, y: u32) -> [u8; 3] {
    let idx = ((y * w + x) * 3) as usize;
    [rgb[idx], rgb[idx + 1], rgb[idx + 2]]
}

#[test]
fn log_axis_raster_resamples_at_data_boundary() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((2.0, 2.0));
    fig.axes[0].config.axis_on = false;
    fig.axes[0].config.xscale = plotato_core::ScaleKind::Log { base: 10.0 };
    fig.axes[0].config.yscale = plotato_core::ScaleKind::Log { base: 10.0 };
    fig.axes[0].config.xlim = Some((1.0, 101.0));
    fig.axes[0].config.ylim = Some((1.0, 101.0));

    let quad = vec![
        255, 0, 0, 255, 0, 255, 0, 255, // top: red, green
        0, 0, 255, 255, 255, 255, 0, 255, // bottom: blue, yellow
    ];
    fig.axes[0].add_series(SeriesSpec::DisplayList {
        display_list: DisplayList {
            commands: vec![PaintCmd::Raster {
                rect: DisplayRect::new(1.0, 1.0, 100.0, 100.0),
                width: 2,
                height: 2,
                rgba: quad,
                alpha: 1.0,
                interpolation: Interpolation::Nearest,
                rotation_deg: 0.0,
                space: CoordSpace::Data,
            }],
            bounds_override: None,
            exclude_from_bounds: false,
            clip_on: true,
            tight_bounds: true,
        },
        label: None,
        legend_color: None,
        zorder: 0,
    });

    let png = render_png_cpu(&fig, 72.0).expect("render log raster");
    let (w, h, rgb) = decode_png_rgb(&png);
    // Data (51, 51) sits at ~85.2% right and ~14.8% down from top.
    let split_x = (w as f64 * 0.85) as u32;
    let split_y = (h as f64 * 0.15) as u32;
    // Above split_y, left of split_x must be RED; right of split_x must be GREEN.
    assert_eq!(rgb_at(&rgb, w, split_x - 10, split_y / 2), [255, 0, 0]);
    assert_eq!(
        rgb_at(&rgb, w, (split_x + 10).min(w - 2), split_y / 2),
        [0, 255, 0]
    );
    // Below split_y, left of split_x must be BLUE; right must be YELLOW.
    assert_eq!(rgb_at(&rgb, w, split_x - 10, split_y + 15), [0, 0, 255]);
    assert_eq!(
        rgb_at(&rgb, w, (split_x + 10).min(w - 2), split_y + 15),
        [255, 255, 0]
    );
}

#[test]
fn unclipped_zorder_and_twin_axis_media_parity() {
    // M1: unclipped zorder=1 must stay behind clipped zorder=10
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((2.0, 2.0));
    fig.axes[0].config.axis_on = false;
    let red_dl = DisplayList {
        commands: vec![PaintCmd::Raster {
            rect: DisplayRect::new(-30.0, -30.0, 60.0, 60.0),
            width: 1,
            height: 1,
            rgba: vec![255, 0, 0, 255],
            alpha: 1.0,
            interpolation: Interpolation::Nearest,
            rotation_deg: 0.0,
            space: CoordSpace::PointsOffsetFromAxesFraction { x: 0.5, y: 0.5 },
        }],
        clip_on: false,
        exclude_from_bounds: true,
        ..DisplayList::default()
    };
    let blue_dl = DisplayList {
        commands: vec![PaintCmd::Raster {
            rect: DisplayRect::new(-20.0, -20.0, 40.0, 40.0),
            width: 1,
            height: 1,
            rgba: vec![0, 0, 255, 255],
            alpha: 1.0,
            interpolation: Interpolation::Nearest,
            rotation_deg: 0.0,
            space: CoordSpace::PointsOffsetFromAxesFraction { x: 0.5, y: 0.5 },
        }],
        clip_on: true,
        exclude_from_bounds: true,
        ..DisplayList::default()
    };
    fig.axes[0].add_series(SeriesSpec::DisplayList {
        display_list: red_dl,
        label: None,
        legend_color: None,
        zorder: 1,
    });
    fig.axes[0].add_series(SeriesSpec::DisplayList {
        display_list: blue_dl,
        label: None,
        legend_color: None,
        zorder: 10,
    });
    let png = render_png_cpu(&fig, 72.0).expect("render zorder cpu");
    let (w, h, rgb) = decode_png_rgb(&png);
    assert_eq!(rgb_at(&rgb, w, w / 2, h / 2), [0, 0, 255]);

    // B2: twin_x with clip_on=false must emit in SVG, PDF, and CPU
    let mut fig2 = FigureSpec::subplots(1, 1);
    fig2.size_in = Some((2.0, 2.0));
    fig2.axes[0].config.axis_on = false;
    let mut twin = plotato_core::AxesSpec::new(99, fig2.axes[0].cell);
    twin.add_series(SeriesSpec::DisplayList {
        display_list: DisplayList {
            commands: vec![PaintCmd::Raster {
                rect: DisplayRect::new(-15.0, -15.0, 30.0, 30.0),
                width: 1,
                height: 1,
                rgba: vec![255, 0, 0, 255],
                alpha: 1.0,
                interpolation: Interpolation::Nearest,
                rotation_deg: 0.0,
                space: CoordSpace::PointsOffsetFromAxesFraction { x: 0.5, y: 0.5 },
            }],
            clip_on: false,
            exclude_from_bounds: true,
            ..DisplayList::default()
        },
        label: None,
        legend_color: None,
        zorder: 2,
    });
    fig2.axes[0].twin_x = Some(Box::new(twin));
    let svg2 = render_svg(&fig2).expect("render twin svg");
    assert_eq!(svg2.matches("<image ").count(), 1);
    assert!(svg2.contains("style=\"image-rendering:pixelated\""));
    let pdf2 = render_pdf(&fig2).expect("render twin pdf");
    assert!(pdf2.starts_with(b"%PDF-"));
    let png2 = render_png_cpu(&fig2, 72.0).expect("render twin cpu");
    let (w2, h2, rgb2) = decode_png_rgb(&png2);
    assert_eq!(rgb_at(&rgb2, w2, w2 / 2, h2 / 2), [255, 0, 0]);
}

#[test]
fn isolated_group_opacity_prevents_overlap_darkening_in_svg_pdf_and_cpu() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((2.0, 2.0));
    fig.axes[0].config.axis_on = false;
    let g_svg = r#"<svg viewBox="0 0 10 5"><g opacity="0.5" fill="red"><rect width="7" height="5"/><rect x="3" width="7" height="5"/></g></svg>"#;
    let opts = SvgOptions::anchored(0.5, 0.5, SvgAnchorSpace::AxesFraction, 100.0);
    let dl = compile_svg_to_display_list(g_svg, &opts).expect("compile group opacity");
    fig.axes[0].add_series(SeriesSpec::DisplayList {
        display_list: dl,
        label: None,
        legend_color: None,
        zorder: 2,
    });

    let svg = render_svg(&fig).expect("render opacity svg");
    assert!(svg.contains("opacity=\"0.500\""));
    let pdf = render_pdf(&fig).expect("render opacity pdf");
    assert!(pdf.starts_with(b"%PDF-"));
    let png = render_png_cpu(&fig, 72.0).expect("render opacity cpu");
    let (w, h, rgb) = decode_png_rgb(&png);
    let left = rgb_at(&rgb, w, w / 2 - 35, h / 2);
    let mid = rgb_at(&rgb, w, w / 2, h / 2);
    assert_eq!(left, mid, "overlap must match non-overlap color");
    assert_eq!(mid[0], 255);
    assert!((mid[1] as i32 - 128).abs() <= 2);
    assert!((mid[2] as i32 - 128).abs() <= 2);
}

#[test]
fn large_nonlinear_raster_and_nonpositive_log_extent_render_without_panic() {
    // B1a: dimensions > 1024 on log axes must never panic across SVG, PDF, and CPU
    for (w_src, h_src) in [(1025u32, 2u32), (2u32, 1025u32)] {
        for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.size_in = Some((2.0, 2.0));
            fig.axes[0].config.axis_on = false;
            fig.axes[0].config.xscale = plotato_core::ScaleKind::Log { base: 10.0 };
            fig.axes[0].config.xlim = Some((1.0, 101.0));
            fig.axes[0].config.ylim = Some((1.0, 101.0));
            let mut rgba = Vec::with_capacity((w_src * h_src * 4) as usize);
            for _ in 0..(w_src * h_src) {
                rgba.extend_from_slice(&[255, 0, 0, 255]);
            }
            fig.axes[0].add_series(SeriesSpec::DisplayList {
                display_list: DisplayList {
                    commands: vec![PaintCmd::Raster {
                        rect: DisplayRect::new(1.0, 1.0, 100.0, 100.0),
                        width: w_src,
                        height: h_src,
                        rgba,
                        alpha: 1.0,
                        interpolation: interp,
                        rotation_deg: 0.0,
                        space: CoordSpace::Data,
                    }],
                    clip_on: true,
                    tight_bounds: true,
                    ..DisplayList::default()
                },
                label: None,
                legend_color: None,
                zorder: 0,
            });
            assert!(render_svg(&fig).expect("svg").contains("<image "));
            assert!(render_pdf(&fig).expect("pdf").starts_with(b"%PDF-"));
            let png = render_png_cpu(&fig, 72.0).expect("cpu");
            let (w, h, rgb) = decode_png_rgb(&png);
            assert_eq!(rgb_at(&rgb, w, w / 2, h / 2), [255, 0, 0]);
        }
    }

    // B1b: nonpositive log extent endpoint must preserve visible positive region
    for lo in [-10.0, 0.0] {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.size_in = Some((2.0, 2.0));
        fig.axes[0].config.axis_on = false;
        fig.axes[0].config.xscale = plotato_core::ScaleKind::Log { base: 10.0 };
        fig.axes[0].config.xlim = Some((1.0, 101.0));
        fig.axes[0].config.ylim = Some((1.0, 101.0));
        fig.axes[0].add_series(SeriesSpec::DisplayList {
            display_list: DisplayList {
                commands: vec![PaintCmd::Raster {
                    rect: DisplayRect::new(lo, 1.0, 101.0 - lo, 100.0),
                    width: 1,
                    height: 1,
                    rgba: vec![255, 0, 0, 255],
                    alpha: 1.0,
                    interpolation: Interpolation::Nearest,
                    rotation_deg: 0.0,
                    space: CoordSpace::Data,
                }],
                clip_on: true,
                tight_bounds: true,
                ..DisplayList::default()
            },
            label: None,
            legend_color: None,
            zorder: 0,
        });
        let png = render_png_cpu(&fig, 72.0).expect("cpu nonpositive log");
        let (w, h, rgb) = decode_png_rgb(&png);
        assert_eq!(rgb_at(&rgb, w, w / 2, h / 2), [255, 0, 0]);
        assert!(
            render_pdf(&fig)
                .expect("pdf nonpositive log")
                .starts_with(b"%PDF-")
        );
    }
}

#[test]
fn zoomed_log_and_zoomed_varying_alpha_and_svg_smooth_hint_parity() {
    // B3.1: zoomed 2048-col narrow red strip on log axis must appear in CPU, SVG, and PDF
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((2.0, 2.0));
    fig.axes[0].config.axis_on = false;
    fig.axes[0].config.xscale = plotato_core::ScaleKind::Log { base: 10.0 };
    fig.axes[0].config.xlim = Some((50.0, 52.0));
    fig.axes[0].config.ylim = Some((1.0, 101.0));
    let mut rgba = vec![255u8; 2 * 2048 * 4];
    for row in 0..2 {
        for col in 1021..1024 {
            let idx = (row * 2048 + col) * 4;
            rgba[idx] = 255;
            rgba[idx + 1] = 0;
            rgba[idx + 2] = 0;
            rgba[idx + 3] = 255;
        }
    }
    fig.axes[0].add_series(SeriesSpec::DisplayList {
        display_list: DisplayList {
            commands: vec![PaintCmd::Raster {
                rect: DisplayRect::new(1.0, 1.0, 100.0, 100.0),
                width: 2048,
                height: 2,
                rgba,
                alpha: 1.0,
                interpolation: Interpolation::Nearest,
                rotation_deg: 0.0,
                space: CoordSpace::Data,
            }],
            clip_on: true,
            ..DisplayList::default()
        },
        label: None,
        legend_color: None,
        zorder: 0,
    });
    let png = render_png_cpu(&fig, 72.0).expect("zoomed log cpu");
    let (w, h, rgb) = decode_png_rgb(&png);
    let min_g = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| p[1])
        .min()
        .unwrap_or(255);
    assert_eq!(
        min_g, 0,
        "zoomed log red strip must survive in CPU output ({w}x{h})"
    );
    assert!(
        render_pdf(&fig)
            .expect("zoomed log pdf")
            .starts_with(b"%PDF-")
    );

    // B3.2 + M3.1: zoomed 4096-col transparent-bg narrow opaque red strip on bilinear linear axis
    let mut fig2 = FigureSpec::subplots(1, 1);
    fig2.size_in = Some((2.0, 2.0));
    fig2.axes[0].config.axis_on = false;
    fig2.axes[0].config.xlim = Some((50.0, 52.0));
    fig2.axes[0].config.ylim = Some((1.0, 101.0));
    let mut rgba2 = vec![0u8; 2 * 4096 * 4];
    for px in rgba2.as_chunks_mut::<4>().0 {
        px[0] = 255;
        px[1] = 255;
        px[2] = 255;
        px[3] = 0;
    }
    for row in 0..2 {
        for col in 2047..2049 {
            let idx = (row * 4096 + col) * 4;
            rgba2[idx] = 255;
            rgba2[idx + 1] = 0;
            rgba2[idx + 2] = 0;
            rgba2[idx + 3] = 255;
        }
    }
    fig2.axes[0].add_series(SeriesSpec::DisplayList {
        display_list: DisplayList {
            commands: vec![PaintCmd::Raster {
                rect: DisplayRect::new(1.0, 1.0, 100.0, 100.0),
                width: 4096,
                height: 2,
                rgba: rgba2,
                alpha: 1.0,
                interpolation: Interpolation::Bilinear,
                rotation_deg: 0.0,
                space: CoordSpace::Data,
            }],
            clip_on: true,
            ..DisplayList::default()
        },
        label: None,
        legend_color: None,
        zorder: 0,
    });
    let svg2 = render_svg(&fig2).expect("bilinear svg");
    assert!(
        svg2.contains("style=\"image-rendering:smooth\""),
        "bilinear SVG image must emit smooth rendering hint"
    );
    assert!(
        render_pdf(&fig2)
            .expect("zoomed varying alpha pdf")
            .starts_with(b"%PDF-")
    );
}
