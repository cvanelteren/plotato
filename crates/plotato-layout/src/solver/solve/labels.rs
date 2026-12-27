use super::super::*;
use super::dimensions::SolvedDimensions;

pub(super) fn build_figure_labels(
    spec: &FigureSpec,
    dims: &SolvedDimensions,
    suptitle_clean: Option<&str>,
    span_x_text: Option<(String, f64)>,
    span_y_text: Option<(String, f64)>,
    theme: &Theme,
) -> (Option<PositionedText>, Vec<PositionedText>) {
    let nrows = spec.grid.nrows;
    let ncols = spec.grid.ncols;
    let bands = &dims.bands;

    let suptitle = suptitle_clean.map(|text| {
        let align = spec.suptitle_ha.unwrap_or(TextAlign::Center);
        let sx = if let Some(fx) = spec.suptitle_x.filter(|v| v.is_finite()) {
            fx * dims.figure_width_pt
        } else {
            match align {
                TextAlign::Left => dims.left_pad,
                TextAlign::Right => dims.figure_width_pt - dims.right_pad,
                TextAlign::Center => {
                    let min_x = dims.left_pad + 0.5 * bands.suptitle_w;
                    let max_x = dims.figure_width_pt - dims.right_pad - 0.5 * bands.suptitle_w;
                    let cx = if min_x <= max_x {
                        dims.grid_rect.center_x().clamp(min_x, max_x)
                    } else {
                        0.5 * dims.figure_width_pt
                    };
                    cx.clamp(0.0, dims.figure_width_pt)
                }
            }
        };
        let sy = if let Some(fy) = spec.suptitle_y.filter(|v| v.is_finite()) {
            let anchor_y = (1.0 - fy) * dims.figure_height_pt;
            let va = spec.suptitle_va.unwrap_or(plotato_style::TextVAlign::Top);
            match va {
                plotato_style::TextVAlign::Top => anchor_y + 0.5 * bands.suptitle_h,
                plotato_style::TextVAlign::Center => anchor_y,
                plotato_style::TextVAlign::Bottom => anchor_y - 0.5 * bands.suptitle_h,
                plotato_style::TextVAlign::Baseline => anchor_y - 0.34 * theme.suptitle_size,
            }
        } else {
            let raw_sy = match spec.suptitle_va {
                None | Some(plotato_style::TextVAlign::Top) => {
                    dims.top_pad + dims.scale_y(0.5 * bands.suptitle_h)
                }
                Some(plotato_style::TextVAlign::Center) => {
                    dims.top_pad + dims.scale_y(0.5 * bands.suptitle_band)
                }
                Some(plotato_style::TextVAlign::Bottom | plotato_style::TextVAlign::Baseline) => {
                    dims.top_pad
                        + dims.scale_y(
                            (bands.suptitle_band - 0.5 * bands.suptitle_h)
                                .max(0.5 * bands.suptitle_h),
                        )
                }
            };
            raw_sy.clamp(0.0, dims.figure_height_pt)
        };
        let color = spec
            .suptitle_color
            .or_else(|| spec.theme_override.as_ref().and_then(|o| o.suptitle_color))
            .unwrap_or(theme.title_color);
        PositionedText {
            text: text.to_string(),
            x: sx,
            y: sy,
            font_size: theme.suptitle_size,
            weight: theme.suptitle_weight,
            color,
            align,
            rotation_deg: 0.0,
        }
    });

    let label_pad_x = dims.scale_x(theme.label_pad);
    let label_pad_y = dims.scale_y(theme.label_pad);

    let mut span_labels = Vec::new();
    if let Some((sx, sx_rot)) = span_x_text {
        span_labels.push(PositionedText {
            text: sx,
            x: dims.grid_rect.center_x().clamp(0.0, dims.figure_width_pt),
            y: (dims.grid_y1
                + dims.row_bottom_pad[nrows - 1]
                + label_pad_y
                + dims.scale_y(0.5 * bands.span_x_h))
            .clamp(0.0, dims.figure_height_pt),
            font_size: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: sx_rot,
        });
    }
    if let Some((sy, sy_rot)) = span_y_text {
        span_labels.push(PositionedText {
            text: sy,
            x: (dims.grid_x0
                - dims.col_left_pad[0]
                - label_pad_x
                - dims.scale_x(0.5 * bands.span_y_h))
            .clamp(0.0, dims.figure_width_pt),
            y: dims.grid_rect.center_y().clamp(0.0, dims.figure_height_pt),
            font_size: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: sy_rot,
        });
    }

    // Grid row/column super-labels (left_labels, right_labels, top_labels, bottom_labels)
    for (r, raw_lbl) in spec.grid.left_labels.iter().take(nrows).enumerate() {
        let t = raw_lbl.trim();
        if !t.is_empty() {
            span_labels.push(PositionedText {
                text: t.to_string(),
                x: (dims.grid_x0
                    - dims.col_left_pad[0]
                    - bands.span_y_band
                    - label_pad_x
                    - dims.scale_x(0.5 * bands.left_labels_h))
                .clamp(0.0, dims.figure_width_pt),
                y: (dims.row_y[r] + 0.5 * dims.row_h[r]).clamp(0.0, dims.figure_height_pt),
                font_size: theme.label_size,
                weight: FontWeight::Bold,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            });
        }
    }
    for (r, raw_lbl) in spec.grid.right_labels.iter().take(nrows).enumerate() {
        let t = raw_lbl.trim();
        if !t.is_empty() {
            span_labels.push(PositionedText {
                text: t.to_string(),
                x: (dims.grid_x1
                    + dims.col_right_pad[ncols - 1]
                    + label_pad_x
                    + dims.scale_x(0.5 * bands.right_labels_h))
                .clamp(0.0, dims.figure_width_pt),
                y: (dims.row_y[r] + 0.5 * dims.row_h[r]).clamp(0.0, dims.figure_height_pt),
                font_size: theme.label_size,
                weight: FontWeight::Bold,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            });
        }
    }
    for (c, raw_lbl) in spec.grid.top_labels.iter().take(ncols).enumerate() {
        let t = raw_lbl.trim();
        if !t.is_empty() {
            span_labels.push(PositionedText {
                text: t.to_string(),
                x: (dims.col_x[c] + 0.5 * dims.col_w[c]).clamp(0.0, dims.figure_width_pt),
                y: (dims.grid_y0
                    - dims.row_top_pad[0]
                    - label_pad_y
                    - dims.scale_y(0.5 * bands.top_labels_h))
                .clamp(0.0, dims.figure_height_pt),
                font_size: theme.label_size,
                weight: FontWeight::Bold,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            });
        }
    }
    for (c, raw_lbl) in spec.grid.bottom_labels.iter().take(ncols).enumerate() {
        let t = raw_lbl.trim();
        if !t.is_empty() {
            span_labels.push(PositionedText {
                text: t.to_string(),
                x: (dims.col_x[c] + 0.5 * dims.col_w[c]).clamp(0.0, dims.figure_width_pt),
                y: (dims.grid_y1
                    + dims.row_bottom_pad[nrows - 1]
                    + bands.span_x_band
                    + label_pad_y
                    + dims.scale_y(0.5 * bands.bottom_labels_h))
                .clamp(0.0, dims.figure_height_pt),
                font_size: theme.label_size,
                weight: FontWeight::Bold,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            });
        }
    }

    (suptitle, span_labels)
}
