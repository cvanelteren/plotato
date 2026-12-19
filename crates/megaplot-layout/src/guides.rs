use crate::types::{
    ColorbarLayout, LegendItemLayout, LegendLayout, PositionedText, Rect,
};
use megaplot_core::{
    ColorNorm, LegendEntry, LegendLocation, ScaleKind, Side, Tick, TickResult, compute_ticks,
    format_tick,
};
use megaplot_style::{FontWeight, TextAlign, Theme, em_to_pt, estimate_text_size, inches_to_pt};

pub const LEGEND_SWATCH_WIDTH_PT: f64 = 14.0;
const LEGEND_SWATCH_GAP_PT: f64 = 5.0;
const LEGEND_COL_GAP_PT: f64 = 10.0;
const LEGEND_ROW_GAP_PT: f64 = 2.5;
const LEGEND_PAD_X_PT: f64 = 6.0;
const LEGEND_PAD_Y_PT: f64 = 5.0;
const LEGEND_TITLE_GAP_PT: f64 = 3.0;
const LEGEND_INNER_INSET_PT: f64 = 5.0;

#[derive(Debug, Clone)]
pub struct MeasuredColorbar {
    pub side: Side,
    pub horizontal: bool,
    pub colormap: String,
    pub vmin: f64,
    pub vmax: f64,
    pub norm: ColorNorm,
    pub ticks: TickResult,
    pub label: Option<String>,
    pub bar_thickness_pt: f64,
    pub pad_pt: f64,
    pub tick_gap_pt: f64,
    pub tick_max_w: f64,
    pub tick_max_h: f64,
    pub label_w: f64,
    pub label_h: f64,
    pub total_extent_pt: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn measure_colorbar(
    side: Side,
    colormap: &str,
    vmin: f64,
    vmax: f64,
    norm: ColorNorm,
    label: Option<&str>,
    custom_ticks: Option<&[f64]>,
    width_pt: Option<f64>,
    pad_pt: Option<f64>,
    theme: &Theme,
) -> MeasuredColorbar {
    let horizontal = matches!(side, Side::Top | Side::Bottom);
    let (v0, v1) = if vmin.is_finite() && vmax.is_finite() {
        (vmin, vmax)
    } else {
        (0.0, 1.0)
    };
    let bar_thickness_pt = width_pt
        .filter(|w| w.is_finite() && *w > 0.0)
        .unwrap_or_else(|| inches_to_pt(theme.colorbar_width_in));
    let pad = pad_pt
        .filter(|p| p.is_finite() && *p >= 0.0)
        .unwrap_or_else(|| em_to_pt(theme.panel_pad_em, theme.font_size));

    let tick_scale = match &norm {
        ColorNorm::Log if v0 > 0.0 && v1 > 0.0 => ScaleKind::Log { base: 10.0 },
        _ => ScaleKind::Linear,
    };

    let ticks = if let Some(vals) = custom_ticks.filter(|t| !t.is_empty()) {
        let mut sorted: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.is_empty() {
            compute_ticks(v0, v1, &tick_scale, 5)
        } else {
            let step = if sorted.len() >= 2 {
                (sorted[sorted.len() - 1] - sorted[0]).abs() / (sorted.len() - 1) as f64
            } else {
                1.0
            };
            let major = sorted
                .drain(..)
                .map(|v| Tick {
                    value: v,
                    label: format_tick(v, &tick_scale, step),
                    is_major: true,
                })
                .collect();
            TickResult {
                major,
                minor: Vec::new(),
                step,
            }
        }
    } else {
        compute_ticks(v0, v1, &tick_scale, 5)
    };

    let mut tick_max_w = 0.0_f64;
    let mut tick_max_h = 0.0_f64;
    for t in &ticks.major {
        let (tw, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
        tick_max_w = tick_max_w.max(tw);
        tick_max_h = tick_max_h.max(th);
    }

    let clean_label = label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let (label_w, label_h) = clean_label
        .as_deref()
        .map(|s| estimate_text_size(s, theme.label_size, false))
        .unwrap_or((0.0, 0.0));

    let tick_gap_pt = theme.tick_major_size + theme.tick_major_pad;
    let label_extra = if clean_label.is_some() {
        theme.label_pad + label_h
    } else {
        0.0
    };
    let total_extent_pt = if horizontal {
        bar_thickness_pt + tick_gap_pt + tick_max_h + label_extra
    } else {
        bar_thickness_pt + tick_gap_pt + tick_max_w + label_extra
    };

    MeasuredColorbar {
        side,
        horizontal,
        colormap: colormap.to_string(),
        vmin: v0,
        vmax: v1,
        norm,
        ticks,
        label: clean_label,
        bar_thickness_pt,
        pad_pt: pad,
        tick_gap_pt,
        tick_max_w,
        tick_max_h,
        label_w,
        label_h,
        total_extent_pt,
    }
}

/// Lay out a colorbar immediately outside `anchor_rect` on `measured.side`.
pub fn layout_colorbar(
    measured: &MeasuredColorbar,
    anchor_rect: Rect,
    theme: &Theme,
) -> ColorbarLayout {
    let bar_rect = match measured.side {
        Side::Right => Rect::new(
            anchor_rect.right() + measured.pad_pt,
            anchor_rect.y,
            measured.bar_thickness_pt,
            anchor_rect.height.max(1.0),
        ),
        Side::Left => Rect::new(
            anchor_rect.x - measured.pad_pt - measured.bar_thickness_pt,
            anchor_rect.y,
            measured.bar_thickness_pt,
            anchor_rect.height.max(1.0),
        ),
        Side::Bottom => Rect::new(
            anchor_rect.x,
            anchor_rect.bottom() + measured.pad_pt,
            anchor_rect.width.max(1.0),
            measured.bar_thickness_pt,
        ),
        Side::Top => Rect::new(
            anchor_rect.x,
            anchor_rect.y - measured.pad_pt - measured.bar_thickness_pt,
            anchor_rect.width.max(1.0),
            measured.bar_thickness_pt,
        ),
    };

    let label = measured.label.as_ref().map(|text| {
        let (x, y, rotation_deg) = match measured.side {
            Side::Right => (
                bar_rect.right()
                    + measured.tick_gap_pt
                    + measured.tick_max_w
                    + theme.label_pad
                    + 0.5 * measured.label_h,
                bar_rect.center_y(),
                -90.0,
            ),
            Side::Left => (
                bar_rect.x
                    - measured.tick_gap_pt
                    - measured.tick_max_w
                    - theme.label_pad
                    - 0.5 * measured.label_h,
                bar_rect.center_y(),
                -90.0,
            ),
            Side::Bottom => (
                bar_rect.center_x(),
                bar_rect.bottom()
                    + measured.tick_gap_pt
                    + measured.tick_max_h
                    + theme.label_pad
                    + 0.5 * measured.label_h,
                0.0,
            ),
            Side::Top => (
                bar_rect.center_x(),
                bar_rect.y
                    - measured.tick_gap_pt
                    - measured.tick_max_h
                    - theme.label_pad
                    - 0.5 * measured.label_h,
                0.0,
            ),
        };
        PositionedText {
            text: text.clone(),
            x,
            y,
            font_size: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg,
        }
    });

    ColorbarLayout {
        bar_rect,
        side: measured.side,
        horizontal: measured.horizontal,
        colormap: measured.colormap.clone(),
        vmin: measured.vmin,
        vmax: measured.vmax,
        norm: measured.norm.clone(),
        ticks: measured.ticks.clone(),
        label,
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
    pub entries: Vec<LegendEntry>,
    pub title: Option<String>,
    pub ncols: usize,
    pub frameon: bool,
    pub fontsize: f64,
    pub col_widths: Vec<f64>,
    pub row_height: f64,
    pub swatch_height: f64,
    pub title_h: f64,
    pub title_total_h: f64,
    pub box_width: f64,
    pub box_height: f64,
    pub pad_pt: f64,
}

pub fn measure_legend(
    loc: LegendLocation,
    entries: &[LegendEntry],
    title: Option<&str>,
    ncols: Option<usize>,
    frameon: Option<bool>,
    fontsize: Option<f64>,
    theme: &Theme,
) -> MeasuredLegend {
    let fs = fontsize
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.legend_fontsize);
    let frameon_val = frameon.unwrap_or(theme.legend_frameon);
    let pad_pt = em_to_pt(theme.panel_pad_em, theme.font_size);

    let n = entries.len();
    let cols = match ncols {
        Some(c) if n > 0 => c.max(1).min(n),
        Some(c) => c.max(1),
        None => match loc {
            LegendLocation::OuterTop | LegendLocation::OuterBottom => n.clamp(1, 6),
            _ => 1,
        },
    };
    let nrows = if n == 0 { 0 } else { n.div_ceil(cols) };

    let swatch_height = (fs * 0.85).max(6.0);
    let mut col_label_widths = vec![0.0_f64; cols];
    let mut max_label_h = fs * 1.22;

    for (i, entry) in entries.iter().enumerate() {
        let c = i % cols;
        let (lw, lh) = estimate_text_size(&entry.label, fs, false);
        col_label_widths[c] = col_label_widths[c].max(lw);
        max_label_h = max_label_h.max(lh);
    }

    let col_widths: Vec<f64> = if n == 0 {
        Vec::new()
    } else {
        col_label_widths
            .into_iter()
            .map(|lw| LEGEND_SWATCH_WIDTH_PT + LEGEND_SWATCH_GAP_PT + lw)
            .collect()
    };

    let row_height = max_label_h.max(swatch_height);
    let entries_w = if col_widths.is_empty() {
        0.0
    } else {
        col_widths.iter().sum::<f64>() + (col_widths.len().saturating_sub(1) as f64) * LEGEND_COL_GAP_PT
    };
    let entries_h = if nrows == 0 {
        0.0
    } else {
        nrows as f64 * row_height + (nrows.saturating_sub(1) as f64) * LEGEND_ROW_GAP_PT
    };

    let clean_title = title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let (title_w, title_h) = clean_title
        .as_deref()
        .map(|t| estimate_text_size(t, fs, true))
        .unwrap_or((0.0, 0.0));
    let title_total_h = if clean_title.is_some() {
        title_h + if nrows > 0 { LEGEND_TITLE_GAP_PT } else { 0.0 }
    } else {
        0.0
    };

    let content_w = entries_w.max(title_w);
    let content_h = title_total_h + entries_h;
    let (box_width, box_height) = if n == 0 && clean_title.is_none() {
        (0.0, 0.0)
    } else {
        (2.0 * LEGEND_PAD_X_PT + content_w, 2.0 * LEGEND_PAD_Y_PT + content_h)
    };

    MeasuredLegend {
        loc,
        entries: entries.to_vec(),
        title: clean_title,
        ncols: cols,
        frameon: frameon_val,
        fontsize: fs,
        col_widths,
        row_height,
        swatch_height,
        title_h,
        title_total_h,
        box_width,
        box_height,
        pad_pt,
    }
}

pub fn layout_legend(
    measured: &MeasuredLegend,
    anchor_rect: Rect,
    theme: &Theme,
) -> LegendLayout {
    let w = measured.box_width;
    let h = measured.box_height;
    let inset = LEGEND_INNER_INSET_PT;

    let (x, y) = match measured.loc {
        LegendLocation::UpperRight => (anchor_rect.right() - inset - w, anchor_rect.y + inset),
        LegendLocation::UpperLeft => (anchor_rect.x + inset, anchor_rect.y + inset),
        LegendLocation::LowerLeft => (anchor_rect.x + inset, anchor_rect.bottom() - inset - h),
        LegendLocation::LowerRight => (
            anchor_rect.right() - inset - w,
            anchor_rect.bottom() - inset - h,
        ),
        LegendLocation::UpperCenter => (anchor_rect.center_x() - 0.5 * w, anchor_rect.y + inset),
        LegendLocation::LowerCenter => (
            anchor_rect.center_x() - 0.5 * w,
            anchor_rect.bottom() - inset - h,
        ),
        LegendLocation::OuterTop => (
            anchor_rect.center_x() - 0.5 * w,
            anchor_rect.y - measured.pad_pt - h,
        ),
        LegendLocation::OuterBottom => (
            anchor_rect.center_x() - 0.5 * w,
            anchor_rect.bottom() + measured.pad_pt,
        ),
        LegendLocation::OuterLeft => (
            anchor_rect.x - measured.pad_pt - w,
            anchor_rect.center_y() - 0.5 * h,
        ),
        LegendLocation::OuterRight => (
            anchor_rect.right() + measured.pad_pt,
            anchor_rect.center_y() - 0.5 * h,
        ),
    };

    let box_rect = Rect::new(x, y, w, h);
    layout_legend_in_box(measured, box_rect, theme)
}

pub fn layout_legend_in_box(
    measured: &MeasuredLegend,
    box_rect: Rect,
    theme: &Theme,
) -> LegendLayout {
    let title = measured.title.as_ref().map(|t| PositionedText {
        text: t.clone(),
        x: box_rect.center_x(),
        y: box_rect.y + LEGEND_PAD_Y_PT + 0.5 * measured.title_h,
        font_size: measured.fontsize,
        weight: FontWeight::Bold,
        color: theme.label_color,
        align: TextAlign::Center,
        rotation_deg: 0.0,
    });

    let mut col_offsets = Vec::with_capacity(measured.col_widths.len());
    let mut cur_x = box_rect.x + LEGEND_PAD_X_PT;
    for &cw in &measured.col_widths {
        col_offsets.push(cur_x);
        cur_x += cw + LEGEND_COL_GAP_PT;
    }

    let mut items = Vec::with_capacity(measured.entries.len());
    for (i, entry) in measured.entries.iter().enumerate() {
        let r = i / measured.ncols.max(1);
        let c = i % measured.ncols.max(1);
        let item_x = col_offsets
            .get(c)
            .copied()
            .unwrap_or(box_rect.x + LEGEND_PAD_X_PT);
        let item_y = box_rect.y
            + LEGEND_PAD_Y_PT
            + measured.title_total_h
            + r as f64 * (measured.row_height + LEGEND_ROW_GAP_PT);
        let swatch_rect = Rect::new(
            item_x,
            item_y + 0.5 * (measured.row_height - measured.swatch_height),
            LEGEND_SWATCH_WIDTH_PT,
            measured.swatch_height,
        );
        let label_x = item_x + LEGEND_SWATCH_WIDTH_PT + LEGEND_SWATCH_GAP_PT;
        let label_y = item_y + 0.5 * measured.row_height;
        items.push(LegendItemLayout {
            entry: entry.clone(),
            swatch_rect,
            label_x,
            label_y,
        });
    }

    LegendLayout {
        box_rect,
        title,
        items,
        frameon: measured.frameon,
        facecolor: theme.legend_facecolor,
        edgecolor: theme.legend_edgecolor,
        framealpha: theme.legend_framealpha,
        fontsize: measured.fontsize,
    }
}
