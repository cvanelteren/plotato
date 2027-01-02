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
