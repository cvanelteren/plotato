use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesSpec, PatchSpec};
use plotato_style::{Color, HatchPattern, SpineVisibility, TextAlign, Theme};
use serde::{Deserialize, Serialize};

// ===========================================================================
// 1. Squarified Treemap (Bruls-Huizing-van Wijk)
// ===========================================================================

/// A single laid-out rectangle produced by [`squarify_treemap`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TreemapRect {
    /// Original index of this item in the input `values` slice.
    pub index: usize,
    /// Bottom-left x coordinate of the tile.
    pub x: f64,
    /// Bottom-left y coordinate of the tile.
    pub y: f64,
    /// Tile width.
    pub width: f64,
    /// Tile height.
    pub height: f64,
    /// Positive data value associated with this tile.
    pub value: f64,
}

/// Configuration for [`apply_treemap`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreemapConfig {
    /// Bounding box origin x (default `0.0`).
    pub x: f64,
    /// Bounding box origin y (default `0.0`).
    pub y: f64,
    /// Bounding box width (default `1.0`).
    pub width: f64,
    /// Bounding box height (default `1.0`).
    pub height: f64,
    /// Gap padding between neighboring tiles in data units (default `0.015`).
    pub pad: f64,
    /// Tile fill opacity in `[0.0, 1.0]` (default `0.9`).
    pub alpha: f32,
    /// Optional tile border stroke color (default `Some(Color::WHITE)`).
    pub edgecolor: Option<Color>,
    /// Tile border stroke width in pt (default `1.2`).
    pub edgewidth: f64,
    /// Label font size in pt (default `8.0`).
    pub fontsize: f64,
    /// Whether to append the numeric value below each label (default `false`).
    pub show_values: bool,
    /// Optional explicit tile palette (indexed modulo length by original item index).
    pub colors: Option<Vec<Color>>,
}

impl Default for TreemapConfig {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
            pad: 0.015,
            alpha: 0.9,
            edgecolor: Some(Color::WHITE),
            edgewidth: 1.2,
            fontsize: 8.0,
            show_values: false,
            colors: None,
        }
    }
}

#[inline]
fn worst_aspect_ratio(row_areas: &[f64], short_side: f64) -> f64 {
    if row_areas.is_empty() || short_side <= 0.0 {
        return f64::INFINITY;
    }
    let mut sum = 0.0;
    let mut min_a = f64::INFINITY;
    let mut max_a = 0.0_f64;
    for &a in row_areas {
        sum += a;
        if a < min_a {
            min_a = a;
        }
        if a > max_a {
            max_a = a;
        }
    }
    if sum <= 0.0 || min_a <= 0.0 {
        return f64::INFINITY;
    }
    let s2 = sum * sum;
    let w2 = short_side * short_side;
    ((w2 * max_a) / s2).max(s2 / (w2 * min_a))
}

/// Compute a Bruls-Huizing-van Wijk squarified treemap tiling inside `[x, x + w] x [y, y + h]`.
///
/// Non-positive and non-finite entries in `values` are skipped. Positive entries are sorted
/// in descending order before squarification, and each returned [`TreemapRect`] retains its
/// original `index` in `values`. The areas of the returned tiles sum exactly to `w * h`.
pub fn squarify_treemap(values: &[f64], x: f64, y: f64, w: f64, h: f64) -> Vec<TreemapRect> {
    if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0
    {
        return Vec::new();
    }

    let mut pos_items: Vec<(usize, f64)> = values
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v.is_finite() && v > 0.0).then_some((i, v)))
        .collect();
    if pos_items.is_empty() {
        return Vec::new();
    }
    pos_items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let total: f64 = pos_items.iter().map(|&(_, v)| v).sum();
    if total <= 0.0 || !total.is_finite() {
        return Vec::new();
    }

    let area_scale = (w * h) / total;
    let scaled: Vec<(usize, f64, f64)> = pos_items
        .into_iter()
        .map(|(idx, v)| (idx, v, v * area_scale))
        .collect();

    let mut out = Vec::with_capacity(scaled.len());
    let (mut rx, mut ry, mut rw, mut rh) = (x, y, w, h);
    let mut start = 0usize;
    let mut row_areas = Vec::with_capacity(scaled.len());

    while start < scaled.len() {
        let horizontal_strip = rw >= rh;
        let short_side = if horizontal_strip { rh } else { rw };

        row_areas.clear();
        row_areas.push(scaled[start].2);
        let mut best_ratio = worst_aspect_ratio(&row_areas, short_side);
        let mut end = start + 1;

        while end < scaled.len() {
            row_areas.push(scaled[end].2);
            let cand_ratio = worst_aspect_ratio(&row_areas, short_side);
            if cand_ratio <= best_ratio {
                best_ratio = cand_ratio;
                end += 1;
            } else {
                row_areas.pop();
                break;
            }
        }

        let row_sum: f64 = row_areas.iter().sum();
        let thickness = if short_side > 0.0 {
            row_sum / short_side
        } else {
            0.0
        };

        if horizontal_strip {
            let mut cur_y = ry;
            for &(idx, orig_val, area) in &scaled[start..end] {
                let tile_h = if thickness > 0.0 {
                    area / thickness
                } else {
                    0.0
                };
                out.push(TreemapRect {
                    index: idx,
                    x: rx,
                    y: cur_y,
                    width: thickness,
                    height: tile_h,
                    value: orig_val,
                });
                cur_y += tile_h;
            }
            rx += thickness;
            rw = (rw - thickness).max(0.0);
        } else {
            let mut cur_x = rx;
            for &(idx, orig_val, area) in &scaled[start..end] {
                let tile_w = if thickness > 0.0 {
                    area / thickness
                } else {
                    0.0
                };
                out.push(TreemapRect {
                    index: idx,
                    x: cur_x,
                    y: ry,
                    width: tile_w,
                    height: thickness,
                    value: orig_val,
                });
                cur_x += tile_w;
            }
            ry += thickness;
            rh = (rh - thickness).max(0.0);
        }

        start = end;
    }

    out
}

fn tile_fits_label(w0: f64, h0: f64, box_w: f64, box_h: f64, text: &str, fontsize: f64) -> bool {
    let max_chars = text.lines().map(|ln| ln.chars().count()).max().unwrap_or(0);
    let n_lines = text.lines().count().max(1);
    let fs_scale = (fontsize / 8.0).max(0.25);
    let min_w = 0.055_f64.max(0.011 * (max_chars as f64) * fs_scale);
    let min_h = 0.050_f64.max(0.028 * (n_lines as f64) * fs_scale);
    let w_frac = w0 / box_w.max(1e-12);
    let h_frac = h0 / box_h.max(1e-12);
    w_frac >= min_w && h_frac >= min_h
}

/// Emit a native squarified treemap into `ax` as [`PatchSpec::Rect`] tiles and centered
/// [`AnnotationSpec`] labels (auto-hidden when a tile is too small to fit its text).
pub fn apply_treemap(
    ax: &mut AxesSpec,
    labels: &[&str],
    values: &[f64],
    cfg: &TreemapConfig,
    theme: &Theme,
) -> Result<Vec<TreemapRect>, CoreError> {
    if !cfg.x.is_finite()
        || !cfg.y.is_finite()
        || !cfg.width.is_finite()
        || !cfg.height.is_finite()
        || cfg.width <= 0.0
        || cfg.height <= 0.0
    {
        return Err(CoreError::InvalidSpec(
            "treemap bounding box dimensions must be positive and finite".to_string(),
        ));
    }
    if values.iter().any(|&v| v.is_finite() && v < 0.0) {
        return Err(CoreError::InvalidSpec(
            "treemap values must be non-negative".to_string(),
        ));
    }

    let rects = squarify_treemap(values, cfg.x, cfg.y, cfg.width, cfg.height);
    if rects.is_empty() {
        return Err(CoreError::InvalidSpec(
            "treemap requires at least one positive finite value".to_string(),
        ));
    }

    let cycle = ax
        .config
        .cycle
        .clone()
        .unwrap_or_else(|| theme.cycle.clone());
    let pad = if cfg.pad.is_finite() && cfg.pad >= 0.0 {
        cfg.pad
    } else {
        0.0
    };
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let edgewidth = if cfg.edgewidth.is_finite() && cfg.edgewidth >= 0.0 {
        cfg.edgewidth
    } else {
        1.2
    };
    let fontsize = if cfg.fontsize.is_finite() && cfg.fontsize > 0.0 {
        cfg.fontsize
    } else {
        8.0
    };

    for rect in &rects {
        let ix = (pad * 0.5).min(rect.width * 0.25);
        let iy = (pad * 0.5).min(rect.height * 0.25);
        let x0 = rect.x + ix;
        let y0 = rect.y + iy;
        let w0 = (rect.width - 2.0 * ix).max(1e-6);
        let h0 = (rect.height - 2.0 * iy).max(1e-6);

        let facecolor = match cfg.colors.as_deref() {
            Some(pal) if !pal.is_empty() => pal[rect.index % pal.len()],
            _ => cycle.color_at(rect.index),
        };

        ax.patches.push(PatchSpec::Rect {
            x: x0,
            y: y0,
            width: w0,
            height: h0,
            facecolor,
            edgecolor: cfg.edgecolor,
            edgewidth,
            alpha,
            hatch: HatchPattern::None,
            zorder: None,
        });

        let lbl_part = labels.get(rect.index).copied().unwrap_or("");
        let txt = match (!lbl_part.is_empty(), cfg.show_values) {
            (true, true) => format!("{lbl_part}\n{:.1}", rect.value),
            (true, false) => lbl_part.to_string(),
            (false, true) => format!("{:.1}", rect.value),
            (false, false) => String::new(),
        };

        if !txt.is_empty() && tile_fits_label(w0, h0, cfg.width, cfg.height, &txt, fontsize) {
            ax.annotations.push(AnnotationSpec {
                text: txt,
                x: x0 + 0.5 * w0,
                y: y0 + 0.5 * h0,
                color: Some(facecolor.contrasting_text_color()),
                font_size: Some(fontsize),
                align: TextAlign::Center,
                valign: Default::default(),
                font_weight: Default::default(),
                linespacing: None,
                in_axes_fraction: false,
                rotation_deg: 0.0,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: None,
                bbox_edgecolor: None,
                bbox_pad: 0.0,
                bbox_radius_pt: None,
                bbox_linewidth: None,
                italic: false,
                clip_on: None,
                font_family: None,
            });
        }
    }

    ax.config.xlim = Some((cfg.x, cfg.x + cfg.width));
    ax.config.ylim = Some((cfg.y, cfg.y + cfg.height));
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.spines = Some(SpineVisibility {
        left: false,
        right: false,
        top: false,
        bottom: false,
    });
    ax.config.xticks = Some(Vec::new());
    ax.config.yticks = Some(Vec::new());
    ax.config.xticklabels = Some(Vec::new());
    ax.config.yticklabels = Some(Vec::new());
    ax.config.margin_x = Some(0.0);
    ax.config.margin_y = Some(0.0);

    Ok(rects)
}
