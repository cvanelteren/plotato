use super::*;
use plotato_core::{
    AbcConfig, AbcLocation, AxesProjection, AxesSpec, BoxGroupData, Camera3D, ColorbarExtend,
    FigureSpec, GridCell, GuideSpec, GuideTarget, InsetSpec, Interpolation, LegendEntry,
    LegendLocation, LegendSwatchKind, PanelSpec, ScaleKind, SecondaryAxisSpec, SeriesSpec,
    ShareMode, Side, StepMode, ViolinGroupData,
};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, TextAlign, inches_to_pt};

fn rects_overlap(a: Rect, b: Rect) -> bool {
    let eps = 1e-6;
    a.x + eps < b.right()
        && b.x + eps < a.right()
        && a.y + eps < b.bottom()
        && b.y + eps < a.bottom()
}

fn rect_contains(outer: Rect, inner: Rect) -> bool {
    let eps = 1e-6;
    inner.x + eps >= outer.x
        && inner.y + eps >= outer.y
        && inner.right() <= outer.right() + eps
        && inner.bottom() <= outer.bottom() + eps
}

fn line_series(x: Vec<f64>, y: Vec<f64>, label: Option<&str>) -> SeriesSpec {
    SeriesSpec::Line {
        x,
        y,
        label: label.map(ToOwned::to_owned),
        color: Color::BLACK,
        linewidth: 1.45,
        linestyle: LineStyle::Solid,
        marker: MarkerShape::None,
        markersize: 4.0,
        alpha: 1.0,
        step: StepMode::None,
        zorder: 1,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        bounds_override: None,
        exclude_from_bounds: false,
    }
}

fn make_outer_legend(target: GuideTarget, loc: LegendLocation, labels: &[&str]) -> GuideSpec {
    GuideSpec::Legend {
        target,
        loc,
        entries: labels
            .iter()
            .map(|lbl| LegendEntry {
                label: (*lbl).to_string(),
                color: Color::rgb(0.2, 0.4, 0.8),
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            })
            .collect(),
        title: Some("Legend".to_string()),
        ncols: None,
        frameon: Some(true),
        fontsize: None,
        order: None,
        center: false,
        alphabetize: false,
        reverse: false,
        facecolor: None,
        edgecolor: None,
        frame_alpha: None,
        align: plotato_core::GuideAlign::Center,
        fancybox: None,
        shadow: false,
        columnspacing_pt: None,
        pad_pt: None,
        borderpad_pt: None,
        handlelength_pt: None,
        handletextpad_pt: None,
        labelspacing_pt: None,
        bbox_to_anchor: None,
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    }
}

fn assert_layout_strictly_inside_canvas(layout: &LayoutResult) {
    let fw = layout.figure_width_pt;
    let fh = layout.figure_height_pt;
    assert!(fw.is_finite() && fw > 0.0, "invalid figure_width_pt={fw}");
    assert!(fh.is_finite() && fh > 0.0, "invalid figure_height_pt={fh}");
    let fig_rect = Rect::new(0.0, 0.0, fw, fh);

    for ax in &layout.axes {
        let pb = ax.plot_box;
        assert!(
            pb.x.is_finite() && pb.y.is_finite() && pb.width.is_finite() && pb.height.is_finite(),
            "non-finite plot_box for axes {}: {pb:?}",
            ax.axes_id
        );
        assert!(
            pb.width > 0.0 && pb.height > 0.0,
            "non-positive plot_box for axes {}: {pb:?}",
            ax.axes_id
        );
        assert!(
            pb.x >= -1e-9 && pb.y >= -1e-9 && pb.right() <= fw + 1e-9 && pb.bottom() <= fh + 1e-9,
            "plot_box overflows canvas [0, {fw}] x [0, {fh}] for axes {}: {pb:?}",
            ax.axes_id
        );
        assert!(
            rect_contains(fig_rect, ax.outer_box),
            "outer_box overflows canvas [0, {fw}] x [0, {fh}] for axes {}: {:?}",
            ax.axes_id,
            ax.outer_box
        );
    }

    if let Some(st) = &layout.suptitle {
        assert!(
            st.x.is_finite() && st.y.is_finite(),
            "non-finite suptitle: {st:?}"
        );
        assert!(
            st.x >= 0.0 && st.x <= fw && st.y >= 0.0 && st.y <= fh,
            "suptitle outside canvas [0, {fw}] x [0, {fh}]: ({}, {})",
            st.x,
            st.y
        );
    }

    for sl in &layout.span_labels {
        assert!(
            sl.x.is_finite() && sl.y.is_finite(),
            "non-finite span_label {}: {sl:?}",
            sl.text
        );
        assert!(
            sl.x >= 0.0 && sl.x <= fw && sl.y >= 0.0 && sl.y <= fh,
            "span_label '{}' outside canvas [0, {fw}] x [0, {fh}]: ({}, {})",
            sl.text,
            sl.x,
            sl.y
        );
    }

    for (i, cb) in layout.colorbars.iter().enumerate() {
        let br = cb.bar_rect;
        assert!(
            br.x.is_finite() && br.y.is_finite() && br.width.is_finite() && br.height.is_finite(),
            "non-finite colorbar {i} bar_rect: {br:?}"
        );
        assert!(
            br.width > 0.0 && br.height > 0.0,
            "non-positive colorbar {i} bar_rect: {br:?}"
        );
        assert!(
            rect_contains(fig_rect, br),
            "colorbar {i} bar_rect overflows canvas [0, {fw}] x [0, {fh}]: {br:?}"
        );
        if let Some(lbl) = &cb.label {
            assert!(
                lbl.x.is_finite() && lbl.y.is_finite(),
                "non-finite colorbar {i} label: {lbl:?}"
            );
            assert!(
                lbl.x >= 0.0 && lbl.x <= fw && lbl.y >= 0.0 && lbl.y <= fh,
                "colorbar {i} label outside canvas [0, {fw}] x [0, {fh}]: ({}, {})",
                lbl.x,
                lbl.y
            );
        }
    }

    for (i, leg) in layout.legends.iter().enumerate() {
        let lr = leg.box_rect;
        assert!(
            lr.x.is_finite() && lr.y.is_finite() && lr.width.is_finite() && lr.height.is_finite(),
            "non-finite legend {i} box_rect: {lr:?}"
        );
        assert!(
            lr.width > 0.0 && lr.height > 0.0,
            "non-positive legend {i} box_rect: {lr:?}"
        );
        assert!(
            rect_contains(fig_rect, lr),
            "legend {i} box_rect overflows canvas [0, {fw}] x [0, {fh}]: {lr:?}"
        );
    }
}

fn text_bbox(t: &PositionedText) -> Rect {
    let (tw, th) = plotato_style::measure_text_size_for_family(
        &t.text,
        t.font_size,
        t.weight == plotato_style::FontWeight::Bold,
        "",
    );
    let theta = t.rotation_deg.to_radians().abs();
    let proj_w = tw * theta.cos() + th * theta.sin();
    let proj_h = tw * theta.sin() + th * theta.cos();
    let x0 = match t.align {
        TextAlign::Left => t.x,
        TextAlign::Center => t.x - 0.5 * proj_w,
        TextAlign::Right => t.x - proj_w,
    };
    let y0 = t.y - 0.5 * proj_h;
    Rect::new(x0, y0, proj_w, proj_h)
}

fn union_rect(a: Rect, b: Rect) -> Rect {
    let x0 = a.x.min(b.x);
    let y0 = a.y.min(b.y);
    let x1 = a.right().max(b.right());
    let y1 = a.bottom().max(b.bottom());
    Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
}

fn collect_axes_and_inset_chrome_bboxes(
    al: &AxesLayout,
    theme: &plotato_style::Theme,
    out: &mut Vec<(String, Rect)>,
) {
    let pb = al.plot_box;
    out.push((format!("ax{}.plot_box", al.axes_id), pb));
    if let Some(t) = &al.title {
        out.push((format!("ax{}.title({})", al.axes_id, t.text), text_bbox(t)));
    }
    for et in &al.extra_titles {
        out.push((
            format!("ax{}.extra_title({})", al.axes_id, et.text),
            text_bbox(et),
        ));
    }
    if let Some(abc) = &al.abc_label {
        out.push((
            format!("ax{}.abc({})", al.axes_id, abc.text),
            text_bbox(abc),
        ));
    }
    if let Some(xl) = &al.xlabel {
        out.push((
            format!("ax{}.xlabel({})", al.axes_id, xl.text),
            text_bbox(xl),
        ));
    }
    if let Some(yl) = &al.ylabel {
        out.push((
            format!("ax{}.ylabel({})", al.axes_id, yl.text),
            text_bbox(yl),
        ));
    }

    let dir_x = al.tick_dir_x.unwrap_or(theme.tick_direction);
    let dir_y = al.tick_dir_y.unwrap_or(theme.tick_direction);
    let len_x = al.xtick_len_pt.unwrap_or(theme.tick_major_size);
    let len_y = al.ytick_len_pt.unwrap_or(theme.tick_major_size);
    let out_x = match dir_x {
        plotato_style::TickDirection::Out | plotato_style::TickDirection::InOut => len_x,
        plotato_style::TickDirection::In => 0.0,
    };
    let out_y = match dir_y {
        plotato_style::TickDirection::Out | plotato_style::TickDirection::InOut => len_y,
        plotato_style::TickDirection::In => 0.0,
    };
    let fs_x = al.tick_label_size_x.unwrap_or(theme.tick_label_size);
    let fs_y = al.tick_label_size_y.unwrap_or(theme.tick_label_size);

    if al.show_x_ticklabels {
        let x_span = (al.x_bounds.1 - al.x_bounds.0).abs().max(1e-12);
        let x_on_top = al.x_tick_loc == Some(Side::Top);
        for t in &al.x_ticks.major {
            if t.label.is_empty() {
                continue;
            }
            let frac = (t.value - al.x_bounds.0) / x_span;
            let px = pb.x + frac * pb.width;
            if px < pb.x - 0.5 || px > pb.right() + 0.5 {
                continue;
            }
            let (tw, th) = plotato_style::measure_text_size_for_family(
                &t.label,
                fs_x,
                false,
                theme.primary_font_family(),
            );
            let y0 = if x_on_top {
                pb.y - out_x - theme.tick_major_pad - th
            } else {
                pb.bottom() + out_x + theme.tick_major_pad
            };
            out.push((
                format!("ax{}.xtick({})", al.axes_id, t.label),
                Rect::new(px - 0.5 * tw, y0, tw, th),
            ));
        }
    }
    if al.show_y_ticklabels {
        let y_span = (al.y_bounds.1 - al.y_bounds.0).abs().max(1e-12);
        let y_on_right = al.y_tick_loc == Some(Side::Right);
        for t in &al.y_ticks.major {
            if t.label.is_empty() {
                continue;
            }
            let frac = (t.value - al.y_bounds.0) / y_span;
            let py = pb.y + (1.0 - frac) * pb.height;
            if py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                continue;
            }
            let (tw, th) = plotato_style::measure_text_size_for_family(
                &t.label,
                fs_y,
                false,
                theme.primary_font_family(),
            );
            let x0 = if y_on_right {
                pb.right() + out_y + theme.tick_major_pad
            } else {
                pb.x - out_y - theme.tick_major_pad - tw
            };
            out.push((
                format!("ax{}.ytick({})", al.axes_id, t.label),
                Rect::new(x0, py - 0.5 * th, tw, th),
            ));
        }
    }

    for ins in &al.insets {
        collect_axes_and_inset_chrome_bboxes(&ins.axes, theme, out);
    }
}

fn assert_all_axes_and_insets_strictly_inside_page(layout: &LayoutResult) {
    let canvas = Rect::new(0.0, 0.0, layout.figure_width_pt, layout.figure_height_pt);
    for ax in &layout.axes {
        let mut boxes = Vec::new();
        collect_axes_and_inset_chrome_bboxes(ax, &layout.theme, &mut boxes);
        for (tag, r) in boxes {
            assert!(
                rect_contains(canvas, r),
                "{tag} rect {r:?} overflows page canvas [0, {:.2}] x [0, {:.2}]",
                layout.figure_width_pt,
                layout.figure_height_pt
            );
        }
    }
}

fn make_hidden_host_spec(ax: &mut AxesSpec, title: Option<&str>) {
    ax.config.spines = Some(plotato_style::SpineVisibility {
        left: false,
        right: false,
        top: false,
        bottom: false,
    });
    ax.config.xticks = Some(Vec::new());
    ax.config.yticks = Some(Vec::new());
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.title = title.map(ToOwned::to_owned);
}

fn make_inset(id: usize, cell: GridCell, bounds_frac: [f64; 4], ax: AxesSpec) -> InsetSpec {
    let mut ax = ax;
    ax.id = id;
    ax.cell = cell;
    InsetSpec {
        bounds_frac,
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: false,
        indicator_color: Color::BLACK,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(ax),
    }
}

mod axes_kinds;
mod basics;
mod guides_sizing;
mod insets_text;
mod parity_layout;
