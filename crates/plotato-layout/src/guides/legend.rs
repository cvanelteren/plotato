use crate::types::{LegendItemLayout, LegendLayout, PositionedText, Rect};
use plotato_core::{GuideAlign, LegendEntry, LegendLocation};
use plotato_style::{Color, DEFAULT_LINESPACING, FontWeight, TextAlign, Theme, em_to_pt};

/// Optional per-legend spacing overrides in typographic points (`None` = theme em default).
#[derive(Debug, Clone, Copy, Default)]
pub struct LegendSpacingPt {
    pub borderpad_pt: Option<f64>,
    pub handlelength_pt: Option<f64>,
    pub handletextpad_pt: Option<f64>,
    pub labelspacing_pt: Option<f64>,
    pub columnspacing_pt: Option<f64>,
    pub pad_pt: Option<f64>,
}

/// Visual height of a legend text label without redundant outer inter-line leading.
#[inline]
fn tight_legend_text_height(text: &str, measured_h: f64, fs: f64) -> f64 {
    let std_line = fs * DEFAULT_LINESPACING;
    if text.contains('\n') {
        (measured_h - (std_line - fs)).max(fs)
    } else if measured_h <= std_line + 1e-6 {
        fs
    } else {
        measured_h
    }
}

#[inline]
pub fn is_outer_legend(loc: LegendLocation) -> bool {
    matches!(
        loc,
        LegendLocation::OuterTop
            | LegendLocation::OuterBottom
            | LegendLocation::OuterLeft
            | LegendLocation::OuterRight
    )
}

#[derive(Debug, Clone)]
pub struct MeasuredLegend {
    pub loc: LegendLocation,
    pub align: GuideAlign,
    pub entries: Vec<LegendEntry>,
    pub title: Option<String>,
    pub ncols: usize,
    pub nrows: usize,
    pub col_major: bool,
    pub center: bool,
    pub frameon: bool,
    pub facecolor: Color,
    pub edgecolor: Color,
    /// `true` when the legend spec set `facecolor` explicitly (not the theme default).
    pub explicit_facecolor: bool,
    /// `true` when the legend spec set `edgecolor` explicitly (not the theme default).
    pub explicit_edgecolor: bool,
    pub framealpha: f32,
    pub fontsize: f64,
    pub fancybox: bool,
    pub shadow: bool,
    pub col_widths: Vec<f64>,
    pub item_widths: Vec<f64>,
    pub row_heights: Vec<f64>,
    pub swatch_width_pt: f64,
    pub swatch_gap_pt: f64,
    pub swatch_height: f64,
    pub row_gap_pt: f64,
    pub title_h: f64,
    pub title_total_h: f64,
    pub box_width: f64,
    pub box_height: f64,
    pub pad_pt: f64,
    pub col_gap_pt: f64,
    pub box_pad_x_pt: f64,
    pub box_pad_y_pt: f64,
    pub columnspacing_pt: Option<f64>,
    pub custom_pad_pt: Option<f64>,
    pub bbox_to_anchor: Option<[f64; 2]>,
    pub bbox_to_anchor_size: Option<[f64; 2]>,
    /// Legend-wide label text color override (`None` = theme `label_color`).
    pub label_color: Option<Color>,
    /// Legend title color override (`None` = `label_color`, then theme).
    pub title_color: Option<Color>,
}

#[allow(clippy::too_many_arguments)]
pub fn measure_legend(
    loc: LegendLocation,
    align: GuideAlign,
    entries: &[LegendEntry],
    title: Option<&str>,
    ncols: Option<usize>,
    frameon: Option<bool>,
    fontsize: Option<f64>,
    order: Option<&str>,
    center: bool,
    alphabetize: bool,
    reverse: bool,
    facecolor: Option<Color>,
    edgecolor: Option<Color>,
    frame_alpha: Option<f32>,
    fancybox: Option<bool>,
    shadow: bool,
    spacing: LegendSpacingPt,
    bbox_to_anchor: Option<[f64; 2]>,
    bbox_to_anchor_size: Option<[f64; 2]>,
    label_color: Option<Color>,
    title_color: Option<Color>,
    theme: &Theme,
) -> MeasuredLegend {
    let fs = fontsize
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.legend_fontsize);
    let frameon_val = frameon.unwrap_or(theme.legend_frameon);
    let valid_non_neg = |v: Option<f64>| v.filter(|x| x.is_finite() && *x >= 0.0);
    let valid_col_gap = valid_non_neg(spacing.columnspacing_pt);
    let valid_pad = valid_non_neg(spacing.pad_pt);
    let valid_borderpad = valid_non_neg(spacing.borderpad_pt);
    let valid_handlelength = valid_non_neg(spacing.handlelength_pt);
    let valid_handletextpad = valid_non_neg(spacing.handletextpad_pt);
    let valid_labelspacing = valid_non_neg(spacing.labelspacing_pt);

    let col_gap_pt = valid_col_gap.unwrap_or_else(|| em_to_pt(theme.legend_columnspacing_em, fs));
    let box_pad_x_pt = valid_borderpad.unwrap_or_else(|| em_to_pt(theme.legend_borderpad_em, fs));
    let box_pad_y_pt = box_pad_x_pt;
    let swatch_width_pt =
        valid_handlelength.unwrap_or_else(|| em_to_pt(theme.legend_handlelength_em, fs));
    let swatch_gap_pt =
        valid_handletextpad.unwrap_or_else(|| em_to_pt(theme.legend_handletextpad_em, fs));
    let row_gap_pt =
        valid_labelspacing.unwrap_or_else(|| em_to_pt(theme.legend_labelspacing_em, fs));
    let title_gap_pt = em_to_pt(0.35, fs);
    let pad_pt = valid_pad.unwrap_or_else(|| em_to_pt(theme.panel_pad_em, theme.font_size));
    let valid_anchor = bbox_to_anchor.filter(|[ax, ay]| ax.is_finite() && ay.is_finite());
    let valid_anchor_size = bbox_to_anchor_size.filter(|[aw, ah]| aw.is_finite() && ah.is_finite());

    let ordered_entries: Vec<LegendEntry> =
        plotato_core::legend_display_order(entries, alphabetize, reverse)
            .into_iter()
            .map(|i| entries[i].clone())
            .collect();

    let n = ordered_entries.len();
    let cols = match ncols {
        Some(c) if n > 0 => c.max(1).min(n),
        Some(c) => c.max(1),
        None => match loc {
            LegendLocation::OuterTop | LegendLocation::OuterBottom => n.clamp(1, 6),
            _ => 1,
        },
    };
    let nrows = if n == 0 { 0 } else { n.div_ceil(cols) };
    let col_major = order.is_some_and(|o| o.trim().eq_ignore_ascii_case("F"));

    let swatch_height = (fs * 0.78).min(fs).max(4.0);
    let mut col_label_widths = vec![0.0_f64; cols];
    let mut item_widths = Vec::with_capacity(n);
    let mut row_heights = vec![swatch_height; nrows];

    let font_stack = theme.font_family_stack();
    let text_mode = crate::active_layout_text_mode();
    for (i, entry) in ordered_entries.iter().enumerate() {
        let (r, c) = if col_major && nrows > 0 {
            (i % nrows, (i / nrows).min(cols.saturating_sub(1)))
        } else {
            (i / cols.max(1), i % cols.max(1))
        };
        let (lw, lh) =
            crate::measure_text_for_mode(&entry.label, fs, false, font_stack.as_ref(), text_mode);
        let item_h = tight_legend_text_height(&entry.label, lh, fs);
        col_label_widths[c] = col_label_widths[c].max(lw);
        item_widths.push(swatch_width_pt + swatch_gap_pt + lw);
        if r < row_heights.len() {
            row_heights[r] = row_heights[r].max(item_h);
        }
    }

    let col_widths: Vec<f64> = if n == 0 {
        Vec::new()
    } else {
        col_label_widths
            .into_iter()
            .map(|lw| swatch_width_pt + swatch_gap_pt + lw)
            .collect()
    };

    let entries_w = if col_widths.is_empty() {
        0.0
    } else {
        col_widths.iter().sum::<f64>() + (col_widths.len().saturating_sub(1) as f64) * col_gap_pt
    };
    let entries_h = if nrows == 0 {
        0.0
    } else {
        row_heights.iter().sum::<f64>() + (nrows.saturating_sub(1) as f64) * row_gap_pt
    };

    let clean_title = title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let (title_w, title_h) = clean_title
        .as_deref()
        .map(|t| {
            let (tw, th) =
                crate::measure_text_for_mode(t, fs, true, font_stack.as_ref(), text_mode);
            (tw, tight_legend_text_height(t, th, fs))
        })
        .unwrap_or((0.0, 0.0));
    let title_total_h = if clean_title.is_some() {
        title_h + if nrows > 0 { title_gap_pt } else { 0.0 }
    } else {
        0.0
    };

    let content_w = entries_w.max(title_w);
    let content_h = title_total_h + entries_h;
    let (box_width, box_height) = if n == 0 && clean_title.is_none() {
        (0.0, 0.0)
    } else {
        (
            2.0 * box_pad_x_pt + content_w,
            2.0 * box_pad_y_pt + content_h,
        )
    };

    MeasuredLegend {
        loc,
        align,
        entries: ordered_entries,
        title: clean_title,
        ncols: cols,
        nrows,
        col_major,
        center,
        frameon: frameon_val,
        facecolor: facecolor.unwrap_or(theme.legend_facecolor),
        edgecolor: edgecolor.unwrap_or(theme.legend_edgecolor),
        explicit_facecolor: facecolor.is_some(),
        explicit_edgecolor: edgecolor.is_some(),
        framealpha: frame_alpha
            .map(|a| a.clamp(0.0, 1.0))
            .unwrap_or(theme.legend_framealpha),
        fontsize: fs,
        fancybox: fancybox.unwrap_or(false),
        shadow,
        col_widths,
        item_widths,
        row_heights,
        swatch_width_pt,
        swatch_gap_pt,
        swatch_height,
        row_gap_pt,
        title_h,
        title_total_h,
        box_width,
        box_height,
        pad_pt,
        col_gap_pt,
        box_pad_x_pt,
        box_pad_y_pt,
        columnspacing_pt: valid_col_gap,
        custom_pad_pt: valid_pad,
        bbox_to_anchor: valid_anchor,
        bbox_to_anchor_size: valid_anchor_size,
        label_color,
        title_color,
    }
}

pub fn layout_legend(measured: &MeasuredLegend, anchor_rect: Rect, theme: &Theme) -> LegendLayout {
    let w = measured.box_width;
    let h = measured.box_height;
    let inset = measured
        .custom_pad_pt
        .unwrap_or_else(|| em_to_pt(0.5, measured.fontsize).max(3.5));

    let (x, y) = if let Some([ax_x, ax_y]) = measured.bbox_to_anchor {
        let [aw, ah] = measured.bbox_to_anchor_size.unwrap_or([0.0, 0.0]);
        let tx = anchor_rect.x + ax_x * anchor_rect.width;
        let tw = aw * anchor_rect.width;
        let th = ah * anchor_rect.height;
        let ty = anchor_rect.bottom() - (ax_y + ah) * anchor_rect.height;
        match measured.loc {
            LegendLocation::UpperLeft => (tx, ty),
            LegendLocation::UpperCenter | LegendLocation::OuterBottom => (tx + 0.5 * (tw - w), ty),
            LegendLocation::UpperRight => (tx + tw - w, ty),
            LegendLocation::CenterLeft | LegendLocation::OuterRight => (tx, ty + 0.5 * (th - h)),
            LegendLocation::Center => (tx + 0.5 * (tw - w), ty + 0.5 * (th - h)),
            LegendLocation::CenterRight | LegendLocation::OuterLeft => {
                (tx + tw - w, ty + 0.5 * (th - h))
            }
            LegendLocation::LowerLeft => (tx, ty + th - h),
            LegendLocation::LowerCenter | LegendLocation::OuterTop => {
                (tx + 0.5 * (tw - w), ty + th - h)
            }
            LegendLocation::LowerRight => (tx + tw - w, ty + th - h),
        }
    } else {
        match measured.loc {
            LegendLocation::UpperRight => (anchor_rect.right() - inset - w, anchor_rect.y + inset),
            LegendLocation::UpperLeft => (anchor_rect.x + inset, anchor_rect.y + inset),
            LegendLocation::LowerLeft => (anchor_rect.x + inset, anchor_rect.bottom() - inset - h),
            LegendLocation::LowerRight => (
                anchor_rect.right() - inset - w,
                anchor_rect.bottom() - inset - h,
            ),
            LegendLocation::UpperCenter => {
                (anchor_rect.center_x() - 0.5 * w, anchor_rect.y + inset)
            }
            LegendLocation::LowerCenter => (
                anchor_rect.center_x() - 0.5 * w,
                anchor_rect.bottom() - inset - h,
            ),
            LegendLocation::CenterLeft => (anchor_rect.x + inset, anchor_rect.center_y() - 0.5 * h),
            LegendLocation::CenterRight => (
                anchor_rect.right() - inset - w,
                anchor_rect.center_y() - 0.5 * h,
            ),
            LegendLocation::Center => (
                anchor_rect.center_x() - 0.5 * w,
                anchor_rect.center_y() - 0.5 * h,
            ),
            LegendLocation::OuterTop => {
                let x = match measured.align {
                    GuideAlign::Start => anchor_rect.x,
                    GuideAlign::Center => anchor_rect.center_x() - 0.5 * w,
                    GuideAlign::End => anchor_rect.right() - w,
                };
                (x, anchor_rect.y - measured.pad_pt - h)
            }
            LegendLocation::OuterBottom => {
                let x = match measured.align {
                    GuideAlign::Start => anchor_rect.x,
                    GuideAlign::Center => anchor_rect.center_x() - 0.5 * w,
                    GuideAlign::End => anchor_rect.right() - w,
                };
                (x, anchor_rect.bottom() + measured.pad_pt)
            }
            LegendLocation::OuterLeft => {
                let y = match measured.align {
                    GuideAlign::Start => anchor_rect.y,
                    GuideAlign::Center => anchor_rect.center_y() - 0.5 * h,
                    GuideAlign::End => anchor_rect.bottom() - h,
                };
                (anchor_rect.x - measured.pad_pt - w, y)
            }
            LegendLocation::OuterRight => {
                let y = match measured.align {
                    GuideAlign::Start => anchor_rect.y,
                    GuideAlign::Center => anchor_rect.center_y() - 0.5 * h,
                    GuideAlign::End => anchor_rect.bottom() - h,
                };
                (anchor_rect.right() + measured.pad_pt, y)
            }
        }
    };

    let box_rect = Rect::new(x, y, w, h);
    layout_legend_in_box(measured, box_rect, theme)
}

pub fn layout_legend_in_box(
    measured: &MeasuredLegend,
    box_rect: Rect,
    theme: &Theme,
) -> LegendLayout {
    let pad_x = measured.box_pad_x_pt;
    let pad_y = measured.box_pad_y_pt;
    let col_gap = measured.col_gap_pt;

    let title = measured.title.as_ref().map(|t| PositionedText {
        text: t.clone(),
        x: box_rect.center_x(),
        y: box_rect.y + pad_y + 0.5 * measured.title_h,
        font_size: measured.fontsize,
        weight: FontWeight::Bold,
        color: measured
            .title_color
            .or(measured.label_color)
            .unwrap_or(theme.label_color),
        align: TextAlign::Center,
        rotation_deg: 0.0,
    });

    let cols = measured.ncols.max(1);
    let nrows = measured.nrows.max(1);
    let mut col_offsets = Vec::with_capacity(measured.col_widths.len());
    let mut cur_x = box_rect.x + pad_x;
    for &cw in &measured.col_widths {
        col_offsets.push(cur_x);
        cur_x += cw + col_gap;
    }

    // Group entry indices by row to support centered ragged rows
    let mut rows_entries: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nrows];
    for i in 0..measured.entries.len() {
        let (r, c) = if measured.col_major {
            (i % nrows, (i / nrows).min(cols.saturating_sub(1)))
        } else {
            (i / cols, i % cols)
        };
        if r < rows_entries.len() {
            rows_entries[r].push((i, c));
        }
    }

    let content_w = (box_rect.width - 2.0 * pad_x).max(0.0);
    let swatch_w = measured.swatch_width_pt;
    let swatch_gap = measured.swatch_gap_pt;
    let mut items = Vec::with_capacity(measured.entries.len());
    let mut cur_y = box_rect.y + pad_y + measured.title_total_h;
    for (r, row_list) in rows_entries.iter().enumerate() {
        let is_ragged = row_list.len() < cols;
        let row_h = measured
            .row_heights
            .get(r)
            .copied()
            .unwrap_or(measured.swatch_height);
        let item_y = cur_y;

        if measured.center && is_ragged && !row_list.is_empty() {
            let row_w: f64 = row_list
                .iter()
                .map(|&(idx, _)| measured.item_widths.get(idx).copied().unwrap_or(0.0))
                .sum::<f64>()
                + (row_list.len().saturating_sub(1) as f64) * col_gap;
            let mut rx = box_rect.x + pad_x + 0.5 * (content_w - row_w).max(0.0);
            for &(idx, _) in row_list {
                let entry = &measured.entries[idx];
                let swatch_rect = Rect::new(
                    rx,
                    item_y + 0.5 * (row_h - measured.swatch_height),
                    swatch_w,
                    measured.swatch_height,
                );
                let label_x = rx + swatch_w + swatch_gap;
                let label_y = item_y + 0.5 * row_h;
                items.push(LegendItemLayout {
                    entry: entry.clone(),
                    swatch_rect,
                    label_x,
                    label_y,
                    markersize: entry.markersize,
                    edgecolor: entry.edgecolor,
                    hatch: entry.hatch,
                    text_color: entry.text_color.or(measured.label_color),
                });
                rx += measured.item_widths.get(idx).copied().unwrap_or(0.0) + col_gap;
            }
        } else {
            for &(idx, c) in row_list {
                let entry = &measured.entries[idx];
                let item_x = col_offsets.get(c).copied().unwrap_or(box_rect.x + pad_x);
                let swatch_rect = Rect::new(
                    item_x,
                    item_y + 0.5 * (row_h - measured.swatch_height),
                    swatch_w,
                    measured.swatch_height,
                );
                let label_x = item_x + swatch_w + swatch_gap;
                let label_y = item_y + 0.5 * row_h;
                items.push(LegendItemLayout {
                    entry: entry.clone(),
                    swatch_rect,
                    label_x,
                    label_y,
                    markersize: entry.markersize,
                    edgecolor: entry.edgecolor,
                    hatch: entry.hatch,
                    text_color: entry.text_color.or(measured.label_color),
                });
            }
        }
        cur_y += row_h + measured.row_gap_pt;
    }

    LegendLayout {
        box_rect,
        title,
        items,
        frameon: measured.frameon,
        facecolor: measured.facecolor,
        edgecolor: measured.edgecolor,
        explicit_facecolor: measured.explicit_facecolor,
        explicit_edgecolor: measured.explicit_edgecolor,
        framealpha: measured.framealpha,
        fontsize: measured.fontsize,
        fancybox: measured.fancybox,
        shadow: measured.shadow,
        columnspacing_pt: measured.columnspacing_pt,
        pad_pt: measured.custom_pad_pt,
        bbox_to_anchor: measured.bbox_to_anchor,
        bbox_to_anchor_size: measured.bbox_to_anchor_size,
        label_color: measured.label_color,
        title_color: measured.title_color,
    }
}
