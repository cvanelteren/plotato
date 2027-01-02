//! Unit tests for [`super::DisplayList`], geometry sampling, and the shared command walker.

use super::*;
use crate::spec::Interpolation;
use plotato_style::{Color, HatchPattern};

#[test]
fn display_list_builder_and_bounds() {
    let mut b = DisplayList::builder();
    b.polyline(
        vec![[0.0, 1.0], [2.0, 3.0], [f64::NAN, f64::NAN], [4.0, -1.0]],
        StrokeStyle::solid(Color::BLACK, 1.5).with_dashes(vec![4.0, 2.0]),
    )
    .circle(
        5.0,
        2.0,
        1.0,
        Some(FillStyle::solid(Color::from_rgba8(200, 40, 40, 255))),
        Some(StrokeStyle::solid(Color::BLACK, 1.0)),
    )
    .text_in(
        CoordSpace::AxesFraction,
        0.5,
        0.95,
        "Header",
        TextStyle::new(10.0, Color::BLACK).with_bold(true),
    )
    .circle_in(
        CoordSpace::PointsOffsetFromData { x: -2.0, y: 5.0 },
        0.0,
        0.0,
        8.0,
        Some(FillStyle::solid(Color::WHITE)),
        None,
    );
    let dl = b.build();
    dl.validate().expect("display list should be valid");
    let (xb, yb) = dl.data_bounds().expect("should compute data bounds");
    assert_eq!(xb, [-2.0, 6.0]);
    assert_eq!(yb, [-1.0, 5.0]);
}

#[test]
fn display_list_json_roundtrip_preserves_nan_breaks() {
    let mut b = DisplayList::builder();
    b.polyline(
        vec![[0.0, 0.0], [f64::NAN, f64::NAN], [1.0, 1.0]],
        StrokeStyle::solid(Color::BLACK, 1.0),
    )
    .polygon_with_holes(
        vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
        vec![vec![[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]]],
        Some(
            FillStyle::solid(Color::from_rgba8(30, 120, 200, 255)).with_hatch(HatchPattern::Slash),
        ),
        Some(StrokeStyle::solid(Color::BLACK, 0.8)),
    )
    .wedge(
        2.0,
        2.0,
        1.0,
        0.0,
        180.0,
        Some(FillStyle::solid(Color::BLACK)),
        None,
    )
    .raster_in(
        CoordSpace::AxesFraction,
        DisplayRect::unit(),
        2,
        2,
        vec![255; 16],
        0.9,
        Interpolation::Nearest,
    )
    .push_clip(DisplayRect::new(0.0, 0.0, 4.0, 4.0))
    .rect(
        0.5,
        0.5,
        1.0,
        1.0,
        Some(FillStyle::solid(Color::WHITE)),
        None,
    )
    .pop_clip()
    .group(Some("overlay"), Some(5), true, |g| {
        g.text(2.0, 2.0, "$\\alpha$", TextStyle::new(9.0, Color::BLACK));
    });

    let dl = b.build();
    dl.validate().expect("valid display list");
    let json = serde_json::to_string(&dl).expect("serialize");
    let rt: DisplayList = serde_json::from_str(&json).expect("deserialize");
    rt.validate().expect("round-tripped display list valid");
    assert_eq!(rt.commands.len(), dl.commands.len());
    match &rt.commands[0] {
        PaintCmd::Polyline { points, .. } => {
            assert!(points[1][0].is_nan() && points[1][1].is_nan());
            assert_eq!(points[2], [1.0, 1.0]);
        }
        other => panic!("expected Polyline, got {other:?}"),
    }
}

#[test]
fn validation_catches_unbalanced_clips_and_bad_raster() {
    let unclosed = DisplayList {
        commands: vec![PaintCmd::PushClip {
            rect: DisplayRect::unit(),
            space: CoordSpace::AxesFraction,
        }],
        ..DisplayList::default()
    };
    assert!(unclosed.validate().is_err());

    let extra_pop = DisplayList {
        commands: vec![PaintCmd::PopClip],
        ..DisplayList::default()
    };
    assert!(extra_pop.validate().is_err());

    let bad_raster = DisplayList {
        commands: vec![PaintCmd::Raster {
            rect: DisplayRect::unit(),
            width: 2,
            height: 2,
            rgba: vec![0; 12],
            alpha: 1.0,
            interpolation: Interpolation::Nearest,
            rotation_deg: 0.0,
            space: CoordSpace::AxesFraction,
        }],
        ..DisplayList::default()
    };
    assert!(bad_raster.validate().is_err());
}

#[test]
fn ordered_command_indices_sorts_groups_stably() {
    let mut b = DisplayList::builder();
    b.group(Some("top"), Some(10), true, |g| {
        g.disc(0.0, 0.0, 1.0, FillStyle::solid(Color::BLACK));
    })
    .disc(0.0, 0.0, 1.0, FillStyle::solid(Color::WHITE))
    .group(Some("bottom"), Some(-5), true, |g| {
        g.disc(0.0, 0.0, 1.0, FillStyle::solid(Color::BLACK));
    });
    let dl = b.build();
    assert_eq!(ordered_command_indices(&dl.commands), vec![2, 1, 0]);
}

#[derive(Default)]
struct RecordingVisitor {
    events: Vec<String>,
    fail_on_text: Option<&'static str>,
}

impl<'a> DisplayListVisitor<'a> for RecordingVisitor {
    type Error = &'static str;

    fn polyline(
        &mut self,
        points: &[[f64; 2]],
        _stroke: &'a StrokeStyle,
        closed: bool,
    ) -> Result<(), Self::Error> {
        self.events
            .push(format!("polyline:{}:{closed}", points.len()));
        Ok(())
    }

    fn polygon(
        &mut self,
        rings: PolygonRings<'_>,
        _fill: Option<&'a FillStyle>,
        _stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        self.events.push(format!(
            "polygon:{}:{}",
            rings.exterior.len(),
            rings.hole_count()
        ));
        Ok(())
    }

    fn circle(
        &mut self,
        center: [f64; 2],
        radii: [f64; 2],
        _fill: Option<&'a FillStyle>,
        _stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        self.events.push(format!(
            "circle:{:.1},{:.1}:{:.1},{:.1}",
            center[0], center[1], radii[0], radii[1]
        ));
        Ok(())
    }

    fn rect(
        &mut self,
        rect: MappedRect,
        _fill: Option<&'a FillStyle>,
        _stroke: Option<&'a StrokeStyle>,
    ) -> Result<(), Self::Error> {
        self.events.push(format!(
            "rect:{:.1},{:.1},{:.1},{:.1}",
            rect.x, rect.y, rect.width, rect.height
        ));
        Ok(())
    }

    fn text(&mut self, text: ResolvedText<'a>) -> Result<(), Self::Error> {
        if self.fail_on_text == Some(text.text) {
            return Err("boom");
        }
        self.events
            .push(format!("text:{}:{:.1},{:.1}", text.text, text.x, text.y));
        Ok(())
    }

    fn push_clip(&mut self, rect: Option<MappedRect>) -> Result<bool, Self::Error> {
        self.events.push(format!("push_clip:{}", rect.is_some()));
        Ok(true)
    }

    fn pop_clip(&mut self) {
        self.events.push("pop_clip".to_string());
    }

    fn enter_group(
        &mut self,
        id: Option<&'a str>,
        zorder: Option<i32>,
        clip_on: bool,
        _opacity: f32,
    ) -> Result<(), Self::Error> {
        self.events
            .push(format!("enter:{}:{zorder:?}:{clip_on}", id.unwrap_or("")));
        Ok(())
    }

    fn leave_group(
        &mut self,
        id: Option<&'a str>,
        _zorder: Option<i32>,
        _clip_on: bool,
        _opacity: f32,
    ) -> Result<(), Self::Error> {
        self.events.push(format!("leave:{}", id.unwrap_or("")));
        Ok(())
    }
}

#[test]
fn walker_handles_zorder_coord_spaces_and_clip_unwinding() {
    let mut b = DisplayList::builder();
    b.group(Some("hi"), Some(5), false, |g| {
        g.push_clip_in(CoordSpace::AxesFraction, DisplayRect::unit())
            .text_in(
                CoordSpace::PointsOffsetFromData { x: 2.0, y: 3.0 },
                4.0,
                5.0,
                "offset",
                TextStyle::new(8.0, Color::BLACK),
            );
        // Intentionally leave clip unclosed inside group to verify walker auto-unwind.
    })
    .group(Some("lo"), Some(-2), true, |g| {
        g.polyline(
            vec![
                [0.0, 0.0],
                [1.0, 1.0],
                [f64::NAN, f64::NAN],
                [2.0, 2.0],
                [3.0, 3.0],
            ],
            StrokeStyle::solid(Color::BLACK, 1.0),
        )
        .arc(
            1.0,
            1.0,
            0.5,
            0.0,
            90.0,
            StrokeStyle::solid(Color::BLACK, 1.0),
        )
        .wedge(
            1.0,
            1.0,
            0.5,
            0.0,
            90.0,
            Some(FillStyle::solid(Color::BLACK)),
            None,
        );
    });
    let dl = b.build();

    let vp = DisplayListViewport::new(10.0, 20.0, 100.0, 200.0, |x, y| {
        Some([10.0 + x * 10.0, 220.0 - y * 10.0])
    });
    let mut rec = RecordingVisitor::default();
    walk_display_list(&dl, &vp, &mut rec).expect("walk succeeds");

    assert_eq!(rec.events[0], "enter:lo:Some(-2):true");
    assert_eq!(rec.events[1], "polyline:2:false");
    assert_eq!(rec.events[2], "polyline:2:false");
    assert!(rec.events[3].starts_with("polyline:")); // Arc delegates to polyline
    assert!(rec.events[4].starts_with("polygon:")); // Wedge delegates to polygon
    assert_eq!(rec.events[5], "leave:lo");
    assert_eq!(rec.events[6], "enter:hi:Some(5):false");
    assert_eq!(rec.events[7], "push_clip:true");
    assert_eq!(rec.events[8], "text:offset:34.0,185.0");
    assert_eq!(rec.events[9], "pop_clip");
    assert_eq!(rec.events[10], "leave:hi");
}

#[test]
fn walker_unwinds_clips_on_visitor_error() {
    let mut b = DisplayList::builder();
    b.push_clip_in(CoordSpace::AxesFraction, DisplayRect::unit())
        .text_in(
            CoordSpace::AxesFraction,
            0.5,
            0.5,
            "fail",
            TextStyle::new(8.0, Color::BLACK),
        )
        .pop_clip();
    let dl = b.build();
    let vp = DisplayListViewport::plot_rect_only(0.0, 0.0, 100.0, 100.0);
    let mut rec = RecordingVisitor {
        events: Vec::new(),
        fail_on_text: Some("fail"),
    };
    assert_eq!(walk_display_list(&dl, &vp, &mut rec), Err("boom"));
    assert_eq!(rec.events, vec!["push_clip:true", "pop_clip"]);
}

#[test]
fn text_only_visitor_skips_geometry_and_honors_zorder() {
    struct TextOnly<'a>(Vec<&'a str>);
    impl<'a> DisplayListVisitor<'a> for TextOnly<'a> {
        type Error = std::convert::Infallible;
        const TEXT_ONLY: bool = true;

        fn polyline(
            &mut self,
            _: &[[f64; 2]],
            _: &'a StrokeStyle,
            _: bool,
        ) -> Result<(), Self::Error> {
            panic!("TEXT_ONLY visitor must not receive polyline");
        }

        fn text(&mut self, text: ResolvedText<'a>) -> Result<(), Self::Error> {
            self.0.push(text.text);
            Ok(())
        }
    }

    let mut b = DisplayList::builder();
    b.group(Some("second"), Some(2), true, |g| {
        g.text_in(
            CoordSpace::AxesFraction,
            0.5,
            0.5,
            "B",
            TextStyle::new(8.0, Color::BLACK),
        );
    })
    .polyline_in(
        CoordSpace::AxesFraction,
        vec![[0.0, 0.0], [1.0, 1.0]],
        StrokeStyle::solid(Color::BLACK, 1.0),
        false,
    )
    .group(Some("first"), Some(-1), true, |g| {
        g.text_in(
            CoordSpace::AxesFraction,
            0.2,
            0.2,
            "A",
            TextStyle::new(8.0, Color::BLACK),
        );
    });
    let dl = b.build();
    let vp = DisplayListViewport::plot_rect_only(0.0, 0.0, 100.0, 100.0);
    let mut v = TextOnly(Vec::new());
    let _ = walk_display_list(&dl, &vp, &mut v);
    assert_eq!(v.0, vec!["A", "B"]);
}

struct RasterCapture {
    rect: Option<MappedRect>,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl<'a> DisplayListVisitor<'a> for RasterCapture {
    type Error = std::convert::Infallible;
    fn raster(&mut self, r: ResolvedRaster<'_>) -> Result<(), Self::Error> {
        self.rect = Some(r.rect);
        self.width = r.width;
        self.height = r.height;
        self.rgba = r.rgba.to_vec();
        Ok(())
    }
}

#[test]
fn walker_zoomed_log_raster_clips_resampling_to_visible_plot_box() {
    let mut rgba = vec![255u8; 2 * 2048 * 4];
    for row in 0..2 {
        for col in 1021..1024 {
            let i = (row * 2048 + col) * 4;
            rgba[i] = 255;
            rgba[i + 1] = 0;
            rgba[i + 2] = 0;
            rgba[i + 3] = 255;
        }
    }
    let dl = DisplayList {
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
    };

    let xscale = crate::scale::ScaleKind::Log { base: 10.0 };
    let yscale = crate::scale::ScaleKind::Linear;
    let x_bounds = (50.0, 52.0);
    let y_bounds = (1.0, 101.0);
    let vp = DisplayListViewport::new(0.0, 0.0, 144.0, 144.0, |x, y| {
        let tx = crate::scale::scale_normalize(x, x_bounds.0, x_bounds.1, &xscale);
        let ty = crate::scale::scale_normalize(y, y_bounds.0, y_bounds.1, &yscale);
        (tx.is_finite() && ty.is_finite()).then_some([tx * 144.0, (1.0 - ty) * 144.0])
    })
    .with_scales(AxisScaleTransform {
        xscale: &xscale,
        yscale: &yscale,
        x_bounds,
        y_bounds,
        invert_x: false,
        invert_y: false,
    });

    let mut cap = RasterCapture {
        rect: None,
        width: 0,
        height: 0,
        rgba: Vec::new(),
    };
    let _ = walk_display_list(&dl, &vp, &mut cap);
    let emitted = cap.rect.expect("resampled raster emitted");
    assert!(
        (emitted.width - 144.0).abs() < 1e-6,
        "emitted rect must be clipped to visible plot_box width, got {}",
        emitted.width
    );
    let red_cols = (0..cap.width as usize)
        .filter(|&c| {
            let idx = c * 4;
            cap.rgba[idx] == 255 && cap.rgba[idx + 1] == 0 && cap.rgba[idx + 2] == 0
        })
        .count();
    assert!(
        red_cols >= 40,
        "narrow red strip must survive zoom with high resolution, got {red_cols} cols"
    );
}

#[test]
fn walker_unclipped_zoomed_log_raster_uses_full_canvas_bounds() {
    let mut rgba = vec![0u8; 2048 * 2 * 4];
    for r in 0..2 {
        for c in 1122..1130 {
            let i = (r * 2048 + c) * 4;
            rgba[i] = 255;
            rgba[i + 3] = 255;
        }
    }
    let dl = DisplayList {
        commands: vec![PaintCmd::Raster {
            rect: DisplayRect::new(1.0, 1.0, 100.0, 100.0),
            width: 2048,
            height: 2,
            rgba,
            alpha: 1.0,
            interpolation: Interpolation::Bilinear,
            rotation_deg: 0.0,
            space: CoordSpace::Data,
        }],
        clip_on: false,
        ..DisplayList::default()
    };

    let xscale = crate::scale::ScaleKind::Log { base: 10.0 };
    let yscale = crate::scale::ScaleKind::Linear;
    let x_bounds = (50.0, 52.0);
    let y_bounds = (1.0, 101.0);
    let plot_x = 43.2;
    let plot_y = 21.6;
    let plot_w = 86.4;
    let plot_h = 100.8;
    let vp = DisplayListViewport::new(plot_x, plot_y, plot_w, plot_h, |x, y| {
        let tx = crate::scale::scale_normalize(x, x_bounds.0, x_bounds.1, &xscale);
        let ty = crate::scale::scale_normalize(y, y_bounds.0, y_bounds.1, &yscale);
        (tx.is_finite() && ty.is_finite())
            .then_some([plot_x + tx * plot_w, plot_y + (1.0 - ty) * plot_h])
    })
    .with_scales(AxisScaleTransform {
        xscale: &xscale,
        yscale: &yscale,
        x_bounds,
        y_bounds,
        invert_x: false,
        invert_y: false,
    })
    .with_canvas_bounds(0.0, 0.0, 432.0, 144.0);

    let mut cap = RasterCapture {
        rect: None,
        width: 0,
        height: 0,
        rgba: Vec::new(),
    };
    let _ = walk_display_list(&dl, &vp, &mut cap);
    let emitted = cap.rect.expect("unclipped resampled raster emitted");
    assert!(
        emitted.x.abs() < 1e-6 && (emitted.width - 432.0).abs() < 1e-6,
        "unclipped raster must span full canvas width 0..432, got x={} w={}",
        emitted.x,
        emitted.width
    );
    let red_xs: Vec<f64> = (0..cap.width as usize)
        .filter_map(|c| {
            let idx = c * 4;
            (cap.rgba[idx] > 200 && cap.rgba[idx + 3] > 200)
                .then_some(emitted.x + ((c as f64) + 0.5) / (cap.width as f64) * emitted.width)
        })
        .collect();
    assert!(
        !red_xs.is_empty(),
        "off-axes red strip must survive inside full canvas bounds"
    );
    let min_x = red_xs[0];
    let max_x = *red_xs.last().expect("non-empty red_xs");
    assert!(
        (min_x - 284.4).abs() < 1.5 && (max_x - 299.8).abs() < 1.5,
        "expected off-axes strip near 284.4..299.8 pt, got {min_x:.2}..{max_x:.2}"
    );
}
