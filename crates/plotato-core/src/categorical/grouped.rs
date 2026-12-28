use crate::spec::{AxesSpec, BoxGroupData, SeriesSpec, ViolinGroupData, ViolinSide};
use crate::stats::compute_dodged_offsets;
use plotato_style::{Color, HatchPattern, Theme};
use serde::{Deserialize, Serialize};

/// Computed dodged geometry for a grouped categorical plot with `n_categories`
/// categories and `n_hues` hue subgroups per category.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupedSeriesLayout {
    /// Base tick coordinate for each category (length `n_categories`).
    pub category_centers: Vec<f64>,
    /// Per-hue offset relative to each category center (length `n_hues`).
    pub hue_offsets: Vec<f64>,
    /// Dodged center coordinates indexed as `positions[hue_idx][cat_idx]`
    /// (`n_hues` vectors, each of length `n_categories`).
    pub positions: Vec<Vec<f64>>,
    /// Width of each individual dodged box, violin, or bar.
    pub item_width: f64,
}

impl GroupedSeriesLayout {
    /// Build a dodged layout centered at `0.0, 1.0, ..., (n_categories - 1) as f64`.
    pub fn new(n_categories: usize, n_hues: usize, group_width: f64) -> Self {
        let centers = (0..n_categories).map(|i| i as f64).collect();
        Self::with_centers(centers, n_hues, group_width)
    }

    /// Build a dodged layout using explicit `category_centers`.
    pub fn with_centers(category_centers: Vec<f64>, n_hues: usize, group_width: f64) -> Self {
        let width = if group_width.is_finite() && group_width > 0.0 {
            group_width
        } else {
            0.8
        };
        if category_centers.is_empty() || n_hues == 0 {
            return Self {
                category_centers,
                hue_offsets: Vec::new(),
                positions: Vec::new(),
                item_width: width * 0.9,
            };
        }
        let (hue_offsets, item_width) = compute_dodged_offsets(n_hues, width);
        let positions = hue_offsets
            .iter()
            .map(|&off| category_centers.iter().map(|&c| c + off).collect())
            .collect();
        Self {
            category_centers,
            hue_offsets,
            positions,
            item_width,
        }
    }
}

/// Configuration for a native grouped (dodged) boxplot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupedBoxConfig {
    /// Total width occupied by all hue boxes within a single category (default `0.78`).
    pub group_width: f64,
    /// Draw horizontal boxes when `true` (default `false`).
    pub horizontal: bool,
    /// Show outlier flier markers (default `true`).
    pub show_fliers: bool,
    /// Show mean markers (default `false`).
    pub show_means: bool,
    /// Box fill opacity in `[0.0, 1.0]` (default `0.8`).
    pub alpha: f32,
    /// Optional explicit category center coordinates (defaults to `0.0, 1.0, ...`).
    pub category_centers: Option<Vec<f64>>,
    /// Optional per-hue fill colors (defaults to axes/theme color cycle).
    pub colors: Option<Vec<Color>>,
    /// Optional box border color (defaults to `theme.axes_edgecolor`).
    pub edgecolor: Option<Color>,
    /// Hatch pattern applied to each box (default [`HatchPattern::None`]).
    pub hatch: HatchPattern,
    /// Optional explicit z-order for emitted series (`None` appends sequentially).
    pub zorder: Option<i32>,
}

impl Default for GroupedBoxConfig {
    fn default() -> Self {
        Self {
            group_width: 0.78,
            horizontal: false,
            show_fliers: true,
            show_means: false,
            alpha: 0.8,
            category_centers: None,
            colors: None,
            edgecolor: None,
            hatch: HatchPattern::None,
            zorder: None,
        }
    }
}

/// Configuration for a native grouped (dodged) violin plot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupedViolinConfig {
    /// Total width occupied by all hue violins within a single category (default `0.80`).
    pub group_width: f64,
    /// Draw horizontal violins when `true` (default `false`).
    pub horizontal: bool,
    /// Which side(s) of each violin KDE body to draw (default [`ViolinSide::Both`]).
    #[serde(default)]
    pub side: ViolinSide,
    /// When `true` and there are exactly 2 hue groups, draw paired back-to-back
    /// half-violins (`Low` + `High`) sharing each category center (default `false`).
    #[serde(default)]
    pub split: bool,
    /// Show inner quartile/whisker box inside each violin (default `true`).
    pub show_box: bool,
    /// Show median indicator inside each violin (default `true`).
    pub show_median: bool,
    /// Violin fill opacity in `[0.0, 1.0]` (default `0.75`).
    pub alpha: f32,
    /// Optional explicit category center coordinates (defaults to `0.0, 1.0, ...`).
    pub category_centers: Option<Vec<f64>>,
    /// Optional per-hue fill colors (defaults to axes/theme color cycle).
    pub colors: Option<Vec<Color>>,
    /// Optional violin border color (defaults to `theme.axes_edgecolor`).
    pub edgecolor: Option<Color>,
    /// Optional explicit z-order for emitted series (`None` appends sequentially).
    pub zorder: Option<i32>,
}

impl Default for GroupedViolinConfig {
    fn default() -> Self {
        Self {
            group_width: 0.80,
            horizontal: false,
            side: ViolinSide::Both,
            split: false,
            show_box: true,
            show_median: true,
            alpha: 0.75,
            category_centers: None,
            colors: None,
            edgecolor: None,
            zorder: None,
        }
    }
}

/// Compute dodged positions for `n_categories` categories and `n_hues` hue series
/// occupying `group_width` per category.
///
/// Returns `positions[hue_idx][cat_idx]` (`n_hues` vectors, each of length `n_categories`),
/// centered symmetrically around `0.0, 1.0, ..., (n_categories - 1) as f64`.
pub fn compute_dodged_positions(
    n_categories: usize,
    n_hues: usize,
    group_width: f64,
) -> Vec<Vec<f64>> {
    GroupedSeriesLayout::new(n_categories, n_hues, group_width).positions
}

fn resolve_category_centers(n_categories: usize, custom: Option<&[f64]>) -> Vec<f64> {
    match custom {
        Some(c) if c.len() == n_categories => c.to_vec(),
        _ => (0..n_categories).map(|i| i as f64).collect(),
    }
}

fn apply_category_ticks(
    ax: &mut AxesSpec,
    centers: Vec<f64>,
    categories: &[&str],
    horizontal: bool,
) {
    if centers.is_empty() {
        return;
    }
    let labels: Vec<String> = categories.iter().map(|&c| c.to_string()).collect();
    if horizontal {
        ax.config.yticks = Some(centers);
        ax.config.yticklabels = Some(labels);
    } else {
        ax.config.xticks = Some(centers);
        ax.config.xticklabels = Some(labels);
    }
}

/// Emit native dodged [`SeriesSpec::BoxPlot`] series (one per hue) and category ticks into `ax`.
///
/// `hue_groups` contains `(hue_label, per_category_samples)` pairs where each inner slice
/// corresponds to `categories[cat_idx]`. Empty category slices are skipped gracefully while
/// preserving exact dodged alignment across all hues.
pub fn apply_grouped_boxplot(
    ax: &mut AxesSpec,
    categories: &[&str],
    hue_groups: &[(&str, &[&[f64]])],
    cfg: &GroupedBoxConfig,
    theme: &Theme,
) -> GroupedSeriesLayout {
    let n_categories = categories.len();
    let n_hues = hue_groups.len();
    let centers = resolve_category_centers(n_categories, cfg.category_centers.as_deref());
    let layout = GroupedSeriesLayout::with_centers(centers, n_hues, cfg.group_width);

    if n_categories == 0 || n_hues == 0 {
        return layout;
    }

    let edgecolor = cfg.edgecolor.unwrap_or(theme.axes_edgecolor);
    let alpha = cfg.alpha.clamp(0.0, 1.0);

    for (h_idx, &(hue_label, cat_slices)) in hue_groups.iter().enumerate() {
        let mut sub_groups: Vec<BoxGroupData> = Vec::new();
        let mut sub_positions: Vec<f64> = Vec::new();
        let limit = n_categories.min(cat_slices.len());

        for (c_idx, &samples) in cat_slices.iter().enumerate().take(limit) {
            if !samples.is_empty() {
                sub_groups.push(BoxGroupData {
                    label: None,
                    values: samples.to_vec(),
                });
                sub_positions.push(layout.positions[h_idx][c_idx]);
            }
        }

        if sub_groups.is_empty() {
            continue;
        }

        let color = match &cfg.colors {
            Some(cols) if !cols.is_empty() => cols[h_idx % cols.len()],
            _ => ax.next_cycle_color(theme),
        };
        let label = (!hue_label.is_empty()).then(|| hue_label.to_string());
        let zorder = cfg.zorder.unwrap_or(ax.series.len() as i32);

        ax.series.push(SeriesSpec::BoxPlot {
            groups: sub_groups,
            positions: sub_positions,
            width: layout.item_width,
            horizontal: cfg.horizontal,
            show_fliers: cfg.show_fliers,
            show_means: cfg.show_means,
            color,
            edgecolor,
            alpha,
            label,
            hatch: cfg.hatch,
            zorder,
        });
    }

    apply_category_ticks(
        ax,
        layout.category_centers.clone(),
        categories,
        cfg.horizontal,
    );
    layout
}

/// Emit native dodged [`SeriesSpec::ViolinPlot`] series (one per hue) and category ticks into `ax`.
///
/// `hue_groups` contains `(hue_label, per_category_samples)` pairs where each inner slice
/// corresponds to `categories[cat_idx]`. Empty category slices are skipped gracefully while
/// preserving exact dodged alignment across all hues.
pub fn apply_grouped_violin(
    ax: &mut AxesSpec,
    categories: &[&str],
    hue_groups: &[(&str, &[&[f64]])],
    cfg: &GroupedViolinConfig,
    theme: &Theme,
) -> GroupedSeriesLayout {
    let n_categories = categories.len();
    let n_hues = hue_groups.len();
    let centers = resolve_category_centers(n_categories, cfg.category_centers.as_deref());
    let layout = GroupedSeriesLayout::with_centers(centers, n_hues, cfg.group_width);

    if n_categories == 0 || n_hues == 0 {
        return layout;
    }

    let edgecolor = cfg.edgecolor.unwrap_or(theme.axes_edgecolor);
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let split_pair = cfg.split && n_hues == 2;
    let eff_width = if split_pair {
        cfg.group_width.abs().max(0.05)
    } else {
        layout.item_width
    };

    for (h_idx, &(hue_label, cat_slices)) in hue_groups.iter().enumerate() {
        let mut sub_groups: Vec<ViolinGroupData> = Vec::new();
        let mut sub_positions: Vec<f64> = Vec::new();
        let limit = n_categories.min(cat_slices.len());

        for (c_idx, &samples) in cat_slices.iter().enumerate().take(limit) {
            if !samples.is_empty() {
                sub_groups.push(ViolinGroupData {
                    label: None,
                    values: samples.to_vec(),
                });
                let pos = if split_pair {
                    layout.category_centers[c_idx]
                } else {
                    layout.positions[h_idx][c_idx]
                };
                sub_positions.push(pos);
            }
        }

        if sub_groups.is_empty() {
            continue;
        }

        let color = match &cfg.colors {
            Some(cols) if !cols.is_empty() => cols[h_idx % cols.len()],
            _ => ax.next_cycle_color(theme),
        };
        let label = (!hue_label.is_empty()).then(|| hue_label.to_string());
        let zorder = cfg.zorder.unwrap_or(ax.series.len() as i32);
        let eff_side = if split_pair {
            if h_idx == 0 {
                ViolinSide::Low
            } else {
                ViolinSide::High
            }
        } else {
            cfg.side
        };

        ax.series.push(SeriesSpec::ViolinPlot {
            groups: sub_groups,
            positions: sub_positions,
            width: eff_width,
            horizontal: cfg.horizontal,
            side: eff_side,
            show_box: cfg.show_box,
            show_median: cfg.show_median,
            color,
            edgecolor,
            alpha,
            label,
            zorder,
        });
    }

    apply_category_ticks(
        ax,
        layout.category_centers.clone(),
        categories,
        cfg.horizontal,
    );
    layout
}
