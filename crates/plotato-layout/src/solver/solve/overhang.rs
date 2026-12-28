use super::super::*;

struct OverhangAxisCtx<'a> {
    projection: &'a AxesProjection,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    xscale: &'a ScaleKind,
    yscale: &'a ScaleKind,
    invert_x: bool,
    invert_y: bool,
    est_w: f64,
    est_h: f64,
    theme: &'a Theme,
}

pub(super) fn measure_axes_annotation_overhang(
    ax: &AxesSpec,
    rb: &ResolvedAxesBounds,
    est_w: f64,
    est_h: f64,
    theme: &Theme,
) -> SideReservation {
    let mut ov = SideReservation::default();
    accumulate_annotation_overhang(
        &ax.annotations,
        &OverhangAxisCtx {
            projection: &ax.projection,
            x_bounds: rb.x_bounds,
            y_bounds: rb.y_bounds,
            xscale: &ax.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: ax.config.invert_y,
            est_w,
            est_h,
            theme,
        },
        &mut ov,
    );
    if let (Some(tx), Some(tb)) = (ax.twin_x.as_deref(), rb.twin_x_bounds) {
        accumulate_annotation_overhang(
            &tx.annotations,
            &OverhangAxisCtx {
                projection: &ax.projection,
                x_bounds: rb.x_bounds,
                y_bounds: tb,
                xscale: &ax.config.xscale,
                yscale: &tx.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: tx.config.invert_y,
                est_w,
                est_h,
                theme,
            },
            &mut ov,
        );
    }
    if let (Some(ty), Some(tb)) = (ax.twin_y.as_deref(), rb.twin_y_bounds) {
        accumulate_annotation_overhang(
            &ty.annotations,
            &OverhangAxisCtx {
                projection: &ax.projection,
                x_bounds: tb,
                y_bounds: rb.y_bounds,
                xscale: &ty.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: ty.config.invert_x,
                invert_y: ax.config.invert_y,
                est_w,
                est_h,
                theme,
            },
            &mut ov,
        );
    }
    for (twin, &(kind, tb)) in ax.extra_twins.iter().zip(rb.extra_twin_bounds.iter()) {
        match kind {
            TwinKind::TwinX => accumulate_annotation_overhang(
                &twin.annotations,
                &OverhangAxisCtx {
                    projection: &ax.projection,
                    x_bounds: rb.x_bounds,
                    y_bounds: tb,
                    xscale: &ax.config.xscale,
                    yscale: &twin.config.yscale,
                    invert_x: ax.config.invert_x,
                    invert_y: twin.config.invert_y,
                    est_w,
                    est_h,
                    theme,
                },
                &mut ov,
            ),
            TwinKind::TwinY => accumulate_annotation_overhang(
                &twin.annotations,
                &OverhangAxisCtx {
                    projection: &ax.projection,
                    x_bounds: tb,
                    y_bounds: rb.y_bounds,
                    xscale: &twin.config.xscale,
                    yscale: &ax.config.yscale,
                    invert_x: twin.config.invert_x,
                    invert_y: ax.config.invert_y,
                    est_w,
                    est_h,
                    theme,
                },
                &mut ov,
            ),
        }
    }
    ov
}

fn accumulate_annotation_overhang(
    annotations: &[plotato_core::AnnotationSpec],
    ctx: &OverhangAxisCtx<'_>,
    ov: &mut SideReservation,
) {
    let OverhangAxisCtx {
        projection,
        x_bounds,
        y_bounds,
        xscale,
        yscale,
        invert_x,
        invert_y,
        est_w,
        est_h,
        theme,
    } = *ctx;
    if annotations.is_empty()
        || !est_w.is_finite()
        || !est_h.is_finite()
        || est_w <= 0.0
        || est_h <= 0.0
    {
        return;
    }
    let stack = theme.font_family_stack();
    let mode = crate::active_layout_text_mode();
    for ann in annotations {
        if ann.text.is_empty() || ann.effective_clip_on() {
            continue;
        }
        let norm_pos = if ann.in_axes_fraction {
            if ann.x.is_finite() && ann.y.is_finite() {
                Some((ann.x, ann.y))
            } else {
                None
            }
        } else if matches!(
            projection,
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
        ) {
            let tx = plotato_core::scale_normalize(ann.x, x_bounds.0, x_bounds.1, xscale);
            let ty = plotato_core::scale_normalize(ann.y, y_bounds.0, y_bounds.1, yscale);
            if tx.is_finite() && ty.is_finite() {
                let nx = if invert_x { 1.0 - tx } else { tx };
                let ny = if invert_y { 1.0 - ty } else { ty };
                Some((nx, ny))
            } else {
                None
            }
        } else {
            None
        };
        let Some((nx, ny)) = norm_pos else {
            continue;
        };
        let anchor_outside = !(0.0..=1.0).contains(&nx) || !(0.0..=1.0).contains(&ny);
        // Reserve layout overhang whenever clip_on=False is explicitly requested, or when
        // an axes-fraction annotation is placed strictly outside [0, 1] x [0, 1].
        if ann.clip_on != Some(false) && !(ann.in_axes_fraction && anchor_outside) {
            continue;
        }
        let px = nx * est_w;
        let py = (1.0 - ny) * est_h;
        let fs = ann
            .font_size
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(theme.font_size);
        let bold = matches!(ann.font_weight, FontWeight::Bold);
        let ls = ann
            .linespacing
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(plotato_style::DEFAULT_LINESPACING);
        let (tw, th) = plotato_style::measure_text_size_for_mode_styled(
            &ann.text,
            fs,
            bold,
            ann.italic,
            ls,
            stack.as_ref(),
            mode.into(),
        );
        let n_lines = ann.text.split('\n').count().max(1);
        let cy_offset =
            plotato_style::valign_center_y_with_linespacing(0.0, ann.valign, fs, n_lines, ls);
        let box_pad = if ann.bbox_facecolor.is_some() || ann.bbox_edgecolor.is_some() {
            let p = if ann.bbox_pad.is_finite() && ann.bbox_pad > 0.0 {
                ann.bbox_pad
            } else {
                0.0
            };
            let lw = ann
                .bbox_linewidth
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(0.75);
            p + 0.5 * lw
        } else {
            0.0
        };
        let (lx0, lx1) = match ann.align {
            TextAlign::Left => (-box_pad, tw + box_pad),
            TextAlign::Center => (-0.5 * tw - box_pad, 0.5 * tw + box_pad),
            TextAlign::Right => (-tw - box_pad, box_pad),
        };
        let ly0 = cy_offset - 0.5 * th - box_pad;
        let ly1 = cy_offset + 0.5 * th + box_pad;
        let rot = if ann.rotation_deg.is_finite() {
            ann.rotation_deg
        } else {
            0.0
        };
        let (sin_t, cos_t) = rot.to_radians().sin_cos();
        let corners = [(lx0, ly0), (lx1, ly0), (lx1, ly1), (lx0, ly1)];
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for (lx, ly) in corners {
            let rx = px + lx * cos_t - ly * sin_t;
            let ry = py + lx * sin_t + ly * cos_t;
            min_x = min_x.min(rx);
            max_x = max_x.max(rx);
            min_y = min_y.min(ry);
            max_y = max_y.max(ry);
        }
        const SAFETY_PT: f64 = 2.0;
        if min_x < 0.0 {
            ov.left = ov.left.max(-min_x + SAFETY_PT);
        }
        if max_x > est_w {
            ov.right = ov.right.max(max_x - est_w + SAFETY_PT);
        }
        if min_y < 0.0 {
            ov.top = ov.top.max(-min_y + SAFETY_PT);
        }
        if max_y > est_h {
            ov.bottom = ov.bottom.max(max_y - est_h + SAFETY_PT);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::AnnotationSpec;
    use plotato_style::Color;

    fn make_annotation(
        x: f64,
        y: f64,
        align: TextAlign,
        in_axes_fraction: bool,
        clip_on: Option<bool>,
    ) -> AnnotationSpec {
        AnnotationSpec {
            text: "OVERHANG_LABEL".to_string(),
            x,
            y,
            color: Some(Color::BLACK),
            font_size: Some(9.0),
            align,
            valign: Default::default(),
            font_weight: Default::default(),
            italic: false,
            linespacing: None,
            in_axes_fraction,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            clip_on,
            font_family: None,
        }
    }

    #[test]
    fn measure_axes_annotation_overhang_respects_clip_twin_and_invalid_dims() {
        let mut spec = FigureSpec::subplots(1, 1);
        spec.axes[0].config.xlim = Some((0.0, 10.0));
        spec.axes[0].config.ylim = Some((0.0, 10.0));

        // Clipped annotation outside plot box must reserve zero overhang
        spec.axes[0].annotations.push(make_annotation(
            12.0,
            5.0,
            TextAlign::Left,
            false,
            Some(true),
        ));
        let theme = spec.effective_theme();
        let rb = resolve_all_bounds(&spec);
        let clipped_ov =
            measure_axes_annotation_overhang(&spec.axes[0], &rb[0], 200.0, 120.0, &theme);
        assert_eq!(clipped_ov.left, 0.0);
        assert_eq!(clipped_ov.right, 0.0);
        assert_eq!(clipped_ov.top, 0.0);
        assert_eq!(clipped_ov.bottom, 0.0);

        // Unclipped data-space annotation to the right + axes-fraction outside top
        spec.axes[0].annotations.push(make_annotation(
            11.0,
            5.0,
            TextAlign::Left,
            false,
            Some(false),
        ));
        spec.axes[0]
            .annotations
            .push(make_annotation(0.5, 1.15, TextAlign::Center, true, None));

        // Twin-x unclipped annotation extending below the bottom edge
        let mut tx = AxesSpec::new(100, spec.axes[0].cell);
        tx.config.ylim = Some((0.0, 100.0));
        tx.annotations.push(make_annotation(
            5.0,
            -20.0,
            TextAlign::Center,
            false,
            Some(false),
        ));
        spec.axes[0].twin_x = Some(Box::new(tx));

        let rb2 = resolve_all_bounds(&spec);
        let ov = measure_axes_annotation_overhang(&spec.axes[0], &rb2[0], 200.0, 120.0, &theme);
        assert!(ov.right > 20.0, "expected right overhang, got {}", ov.right);
        assert!(ov.top > 10.0, "expected top overhang, got {}", ov.top);
        assert!(
            ov.bottom > 10.0,
            "expected bottom overhang from twin_x, got {}",
            ov.bottom
        );
        assert_eq!(ov.left, 0.0);

        // Non-positive or non-finite dimensions produce zero overhang
        let zero_ov =
            measure_axes_annotation_overhang(&spec.axes[0], &rb2[0], 0.0, f64::NAN, &theme);
        assert_eq!(zero_ov.left, 0.0);
        assert_eq!(zero_ov.right, 0.0);
        assert_eq!(zero_ov.top, 0.0);
        assert_eq!(zero_ov.bottom, 0.0);
    }
}
