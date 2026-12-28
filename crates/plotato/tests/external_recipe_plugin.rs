//! External-crate integration test verifying public `plotato::*` [`PlotRecipe`]
//! and [`DisplayList`] extensibility across SVG, PDF, Typst, direct CPU PNG,
//! HTML, and JSON round-trip without relying on any internal crate imports.

use plotato::{
    Color, CoordSpace, DisplayList, DisplayListBuilder, DisplayRect, Figure, FillStyle,
    HatchPattern, Interpolation, LegendLocation, LineJoin, PlotRecipe, RecipeContext, StrokeStyle,
    TextAlign, TextStyle, subplots,
};

/// External scientific plot recipe combining a holed hatched polygon, swept arc,
/// filled/annular wedges, circle anchor in point-offset space, dashed polyline
/// with NaN pen-up break, clipped rectangle, text labels, and RGBA8 rasters.
struct SeismicPhaseEnvelopeRecipe {
    strike_deg: f64,
    magnitude: f64,
}

impl PlotRecipe for SeismicPhaseEnvelopeRecipe {
    fn label(&self) -> Option<&str> {
        Some("Seismic Envelope")
    }

    fn legend_color(&self, _ctx: &RecipeContext<'_>) -> Option<Color> {
        Some(Color::from_rgba8(198, 46, 46, 255))
    }

    fn zorder(&self) -> Option<i32> {
        Some(3)
    }

    fn emit(&self, ctx: &RecipeContext<'_>) -> DisplayList {
        let mut b = DisplayListBuilder::new();
        let primary = ctx.cycle_color();
        let secondary = ctx.cycle_color_offset(1);
        let accent = Color::from_rgba8(198, 46, 46, 255);
        let ink = Color::from_rgba8(24, 28, 36, 255);

        // 1. AxesFraction RGBA8 raster inset
        let mut frac_rgba = Vec::with_capacity(4 * 4 * 4);
        for row in 0..4u8 {
            for col in 0..4u8 {
                frac_rgba.extend_from_slice(&[230 - row * 12, 238 - col * 10, 248, 120]);
            }
        }
        b.group(Some("inset_backdrop"), Some(-2), true, |g| {
            g.raster_in(
                CoordSpace::AxesFraction,
                DisplayRect::new(0.04, 0.04, 0.24, 0.24),
                4,
                4,
                frac_rgba,
                0.9,
                Interpolation::Nearest,
            );
        });

        // 2. Data-space RGBA8 raster patch
        let data_rgba = vec![
            225, 165, 55, 220, 55, 165, 225, 220, // row 0
            55, 165, 225, 220, 225, 165, 55, 220, // row 1
        ];
        b.raster(DisplayRect::new(0.6, 0.6, 1.8, 1.8), 2, 2, data_rgba);

        // 3. Polygon with interior hole and diagonal hatch
        b.polygon_with_holes(
            vec![[0.6, 5.2], [3.8, 5.2], [3.8, 8.6], [0.6, 8.6]],
            vec![vec![[1.5, 6.1], [2.9, 6.1], [2.9, 7.7], [1.5, 7.7]]],
            Some(
                FillStyle::solid(secondary)
                    .with_alpha(0.6)
                    .with_hatch(HatchPattern::Slash),
            ),
            Some(StrokeStyle::solid(ink, 1.0)),
        );

        // 4. Focal mechanism glyph anchored in PointsOffsetFromData space
        let anchor = CoordSpace::PointsOffsetFromData { x: 5.0, y: 5.0 };
        let s0 = self.strike_deg;
        b.group(Some("focal_glyph"), Some(6), true, |g| {
            g.circle_in(
                anchor,
                0.0,
                0.0,
                20.0,
                Some(FillStyle::solid(Color::WHITE)),
                Some(StrokeStyle::solid(ink, 1.3)),
            )
            .wedge_in(
                anchor,
                0.0,
                0.0,
                20.0,
                0.0,
                s0,
                s0 + 90.0,
                Some(FillStyle::solid(accent)),
                None,
            )
            .wedge_in(
                anchor,
                0.0,
                0.0,
                20.0,
                6.0,
                s0 + 180.0,
                s0 + 270.0,
                Some(FillStyle::solid(accent).with_alpha(0.85)),
                Some(StrokeStyle::solid(ink, 0.7)),
            )
            .arc_in(
                anchor,
                0.0,
                0.0,
                26.0,
                s0 - 30.0,
                s0 + 30.0,
                StrokeStyle::solid(primary, 1.2).with_join(LineJoin::Round),
            )
            .text_in(
                anchor,
                0.0,
                31.0,
                format!("Mw {:.1}", self.magnitude),
                TextStyle::new(8.5, ink).with_bold(true),
            );
        });

        // 5. Dashed polyline with NaN pen-up break
        b.polyline(
            vec![
                [1.0, 2.8],
                [3.8, 4.2],
                [f64::NAN, f64::NAN],
                [6.2, 5.8],
                [9.1, 7.6],
            ],
            StrokeStyle::solid(primary, 1.6).with_dashes(vec![5.0, 3.0]),
        );

        // 6. Clipped rectangle and AxesFraction annotation
        let mut note_style = TextStyle::new(8.0, ink).with_italic(true);
        note_style.ha = TextAlign::Right;
        b.push_clip(DisplayRect::new(6.4, 1.1, 2.6, 2.4))
            .rect(
                5.9,
                0.6,
                3.6,
                3.4,
                Some(FillStyle::solid(accent).with_alpha(0.45)),
                Some(StrokeStyle::solid(ink, 0.9)),
            )
            .pop_clip()
            .text_in(
                CoordSpace::AxesFraction,
                0.95,
                0.92,
                "External Recipe",
                note_style,
            );

        b.bounds_override([0.0, 10.0], [0.0, 10.0]);
        b.build()
    }
}

#[test]
fn external_recipe_renders_consistently_across_backends_and_json_roundtrip() {
    let recipe = SeismicPhaseEnvelopeRecipe {
        strike_deg: 15.0,
        magnitude: 6.7,
    };

    let mut fig = subplots(1, 1);
    fig.size_in(5.6, 4.2);
    fig.axes(0)
        .add_recipe(&recipe)
        .title("External PlotRecipe Integration")
        .xlabel("Distance ($x$, km)")
        .ylabel("Depth ($z$, km)")
        .legend(LegendLocation::UpperRight);

    // JSON round-trip preserves identical SVG output.
    let spec_json = fig.to_json().expect("serialize figure spec");
    let restored = Figure::from_json(&spec_json).expect("deserialize figure spec");

    let svg = fig.to_svg().expect("svg export");
    let rt_svg = restored.to_svg().expect("round-trip svg export");
    assert_eq!(
        svg, rt_svg,
        "JSON round-trip altered DisplayList SVG output"
    );
    assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
    assert!(svg.contains("<circle "), "missing circle primitive in SVG");
    assert!(
        svg.contains("<image "),
        "missing raster image primitive in SVG"
    );
    assert!(svg.contains("dl-clip-"), "missing PushClip region in SVG");
    assert!(
        svg.contains("data-dl-group=\"focal_glyph\""),
        "missing named group in SVG"
    );
    assert!(svg.contains("Mw 6.7"), "missing PointsOffset text in SVG");
    assert!(
        svg.contains("External Recipe"),
        "missing AxesFraction text in SVG"
    );
    assert!(
        svg.contains("Seismic Envelope"),
        "missing recipe legend label in SVG"
    );

    // PDF backend
    let pdf = fig.to_pdf().expect("pdf export");
    assert!(pdf.starts_with(b"%PDF-"), "invalid PDF signature");
    assert!(pdf.len() > 1_000, "unexpectedly small PDF: {}", pdf.len());

    // Typst backend
    let typst = fig.to_typst().expect("typst export");
    assert!(typst.contains("#set page("), "invalid Typst header");
    assert!(typst.contains("Mw 6.7"), "missing recipe text in Typst");
    assert!(
        typst.contains("External Recipe"),
        "missing AxesFraction text in Typst"
    );

    // Direct CPU raster PNG + non-blank RGBA verification
    let png = fig.to_png_cpu(120.0).expect("cpu png export");
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "invalid PNG signature");
    assert!(png.len() > 1_000, "unexpectedly small PNG: {}", png.len());

    let rgba = fig.to_rgba_cpu(120.0).expect("cpu rgba export");
    let rt_rgba = restored.to_rgba_cpu(120.0).expect("round-trip cpu rgba");
    assert_eq!(rgba.width, rt_rgba.width);
    assert_eq!(rgba.height, rt_rgba.height);
    assert_eq!(rgba.pixels, rt_rgba.pixels);
    let total_px = (rgba.width * rgba.height) as usize;
    let non_white = rgba
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] < 245 || px[1] < 245 || px[2] < 245)
        .count();
    assert!(
        non_white > total_px / 50,
        "CPU raster appears blank ({non_white}/{total_px} colored pixels)"
    );

    // Interactive HTML backend
    let html = fig.to_html().expect("html export");
    assert!(html.starts_with("<!doctype html>"));
    assert!(html.contains("Mw 6.7"));
}

#[test]
fn external_display_list_direct_attachment_and_validation() {
    let mut b = DisplayListBuilder::new();
    b.rect(
        1.0,
        1.0,
        3.0,
        2.0,
        Some(FillStyle::solid(Color::from_rgba8(43, 91, 132, 255))),
        Some(StrokeStyle::solid(Color::BLACK, 1.0)),
    );
    let dl = b.build();
    dl.validate().expect("valid display list");

    let mut fig = subplots(1, 1);
    fig.axes(0).add_display_list(dl, Some("Custom Box"));
    let svg = fig.to_svg().expect("svg export");
    assert!(svg.contains("<svg"));

    // Unbalanced PopClip fails validation cleanly.
    let mut bad_builder = DisplayListBuilder::new();
    bad_builder.pop_clip();
    assert!(
        bad_builder.build().validate().is_err(),
        "unbalanced PopClip must fail DisplayList::validate()"
    );
}
