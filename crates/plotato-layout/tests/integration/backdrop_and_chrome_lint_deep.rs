use plotato_core::{
    AnnotationSpec, ColorbarExtend, FigureSpec, Interpolation, PatchSpec, SeriesSpec, StepMode,
};
use plotato_layout::check_figure;
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextVAlign,
};

fn make_ann(text: &str, x: f64, y: f64, color: Color) -> AnnotationSpec {
    AnnotationSpec {
        text: text.into(),
        x,
        y,
        color: Some(color),
        font_size: Some(9.0),
        align: TextAlign::Center,
        valign: TextVAlign::Center,
        font_weight: FontWeight::Normal,
        italic: false,
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 2.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        clip_on: None,
        font_family: None,
    }
}

#[test]
fn lint_backdrop_samples_all_patch_and_series_fills_under_annotations() {
    let mut fig = FigureSpec::subplots(2, 3);
    fig.size_in = Some((12.0, 8.0));

    let dark_navy = Color::from_hex("#0f172a").unwrap();
    let dark_ink = Color::from_hex("#1e293b").unwrap();

    // 0: Annotations directly over Rect, Circle, Polygon, HSpan, VSpan (exercises sample_patch_fill_at)
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.config.xlim = Some((0.0, 10.0));
        ax.config.ylim = Some((0.0, 10.0));
        ax.patches.push(PatchSpec::Rect {
            x: 0.5,
            y: 0.5,
            width: 3.0,
            height: 3.0,
            facecolor: dark_navy,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: Some(1),
        });
        ax.patches.push(PatchSpec::Circle {
            cx: 7.0,
            cy: 2.0,
            radius: 1.5,
            facecolor: dark_navy,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 0.9,
            hatch: HatchPattern::None,
            zorder: Some(1),
        });
        ax.patches.push(PatchSpec::Polygon {
            points: vec![[1.0, 5.0], [4.0, 5.0], [2.5, 9.0]],
            facecolor: dark_navy,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: Some(1),
            exclude_from_bounds: false,
        });
        ax.patches.push(PatchSpec::HSpan {
            ymin: 7.5,
            ymax: 9.5,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: dark_navy,
            alpha: 0.85,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: Some(0),
        });
        ax.patches.push(PatchSpec::VSpan {
            xmin: 8.0,
            xmax: 9.8,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: dark_navy,
            alpha: 0.85,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: Some(0),
        });
        // Low-contrast dark text on dark patches -> triggers contrast check + backdrop sampling!
        ax.annotations.push(make_ann("OnRect", 2.0, 2.0, dark_ink));
        ax.annotations
            .push(make_ann("OnCircle", 7.0, 2.0, dark_ink));
        ax.annotations.push(make_ann("OnPoly", 2.5, 6.5, dark_ink));
        ax.annotations.push(make_ann("OnHSpan", 5.5, 8.5, dark_ink));
        ax.annotations.push(make_ann("OnVSpan", 9.0, 5.0, dark_ink));
    }

    // 1: Annotations over vertical Bar & horizontal Bar & FillBetween (exercises sample_series_fill_at)
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.series.push(SeriesSpec::Bar {
            positions: vec![1.0, 2.0],
            heights: vec![5.0, 6.0],
            bottoms: None,
            width: 0.8,
            horizontal: false,
            color: dark_navy,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            category_labels: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::FillBetween {
            x: vec![3.0, 4.0, 5.0],
            y1: vec![1.0, 1.0, 1.0],
            y2: vec![5.0, 5.0, 5.0],
            color: dark_navy,
            alpha: 0.9,
            edgecolor: None,
            edgewidth: 0.0,
            label: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.annotations.push(make_ann("OnBar", 1.0, 3.0, dark_ink));
        ax.annotations.push(make_ann("OnBand", 4.0, 3.0, dark_ink));
    }

    // 2: Annotation over Image + QuadMesh
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.series.push(SeriesSpec::Image {
            data: vec![0.0, 0.1, 0.2, 0.3],
            nrows: 2,
            ncols: 2,
            extent: Some([0.0, 2.0, 0.0, 2.0]),
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        ax.annotations.push(make_ann("OnImg", 0.5, 0.5, dark_ink));
    }

    // 3: Annotation over QuadMesh + Histogram
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.series.push(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0, 2.0],
            y_edges: vec![0.0, 1.0, 2.0],
            z: vec![0.05, 0.1, 0.15, 0.2],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            edgecolor: None,
            linewidth: None,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        ax.annotations.push(make_ann("OnQuad", 0.5, 0.5, dark_ink));
    }

    // 4: Annotation over Histogram + Filled Contour
    {
        let ax = fig.axes_mut(4).unwrap();
        ax.series.push(SeriesSpec::Histogram {
            values: vec![0.5, 0.6, 0.7, 0.8, 0.9, 1.5, 1.6],
            bins: 2,
            range: Some((0.0, 2.0)),
            density: false,
            cumulative: false,
            horizontal: false,
            color: dark_navy,
            edgecolor: None,
            alpha: 1.0,
            label: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.annotations.push(make_ann("OnHist", 0.5, 2.0, dark_ink));
    }

    // 5: Filled Contour + Scatter + Line with rainbow colormap & dense points
    {
        let ax = fig.axes_mut(5).unwrap();
        ax.series.push(SeriesSpec::Contour {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 2.0],
            z: vec![0.0, 0.1, 0.2, 0.1, 0.15, 0.25, 0.2, 0.3, 0.4],
            nrows: 3,
            ncols: 3,
            levels: vec![0.0, 0.2, 0.5],
            filled: true,
            extend: ColorbarExtend::Neither,
            colormap: "jet".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        ax.series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.5, 1.0, 1.5],
            color: Color::WHITE,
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
            zorder: 1,
            step: StepMode::None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        ax.annotations
            .push(make_ann("OnContour", 1.0, 1.0, dark_ink));
    }

    let report = check_figure(&fig);
    let has_onrect_contrast = report.findings.iter().any(|f| {
        f.code == "low_text_contrast"
            && f.message.contains("axes[0].annotation[0]")
            && f.message.contains("#1e293b")
            && f.message.contains("#0f172a")
    });
    assert!(
        has_onrect_contrast,
        "expected specific low_text_contrast warning for dark-on-dark axes[0].annotation[0] (OnRect), got: {:?}",
        report
            .findings
            .iter()
            .map(|f| (&f.code, &f.message))
            .collect::<Vec<_>>()
    );

    // Negative control: bright white annotation over the exact same dark navy Rect must NOT trigger contrast warning.
    let mut ctrl = FigureSpec::subplots(1, 1);
    {
        let ax = ctrl.axes_mut(0).unwrap();
        ax.config.xlim = Some((0.0, 10.0));
        ax.config.ylim = Some((0.0, 10.0));
        ax.patches.push(PatchSpec::Rect {
            x: 0.5,
            y: 0.5,
            width: 3.0,
            height: 3.0,
            facecolor: dark_navy,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: Some(1),
        });
        ax.annotations
            .push(make_ann("HighContrast", 2.0, 2.0, Color::WHITE));
    }
    let ctrl_report = check_figure(&ctrl);
    assert!(
        !ctrl_report.findings.iter().any(|f| {
            f.code == "low_text_contrast" && f.element.as_deref() == Some("axes[0].annotation[0]")
        }),
        "white text on dark navy rect must not trigger contrast warning: {:?}",
        ctrl_report.findings
    );
}
