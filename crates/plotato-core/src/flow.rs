//! Native layout and geometry engines for flow and vector-field plots:
//!
//! - **Treemap**: Bruls-Huizing-van Wijk squarified tiling emitting [`PatchSpec::Rect`]
//!   and auto-fitted centered [`AnnotationSpec`] labels.
//! - **Sankey**: Topological column assignment, vertical node stacking, and cubic-Bezier
//!   flow ribbons emitting [`PatchSpec::Polygon`], [`PatchSpec::Rect`], and [`AnnotationSpec`].
//! - **Curved Quiver**: Bilinear grid interpolation + RK2 / RK4 streamline integration
//!   with tangent-aligned arrowhead triangles emitting [`SeriesSpec::Line`] and
//!   [`PatchSpec::Polygon`].
//!
//! All primitives populate [`AxesSpec`] natively so every Plotato backend (`wgpu`, SVG,
//! PDF, Typst, HTML) renders identical geometry.

use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesSpec, PatchSpec, SeriesSpec, StepMode};
use plotato_style::{
    Color, Colormap, HatchPattern, LineStyle, MarkerShape, SpineVisibility, TextAlign, Theme,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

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

// ===========================================================================
// 2. Layered Sankey Diagram (Topological Columns + Cubic Bezier Ribbons)
// ===========================================================================

/// A directed flow edge for [`compute_sankey_layout`] and [`apply_sankey`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SankeyFlow {
    pub source: String,
    pub target: String,
    pub value: f64,
    #[serde(default)]
    pub color: Option<Color>,
    #[serde(default)]
    pub label: Option<String>,
}

impl SankeyFlow {
    /// Create a directed flow from `source` to `target` with magnitude `value`.
    pub fn new(source: impl Into<String>, target: impl Into<String>, value: f64) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
            value,
            color: None,
            label: None,
        }
    }

    /// Override the fill color of this flow ribbon.
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = Some(color);
        self
    }

    /// Attach a custom text label displayed at the midpoint of this ribbon.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

/// Vertical alignment mode for nodes within each Sankey layer column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SankeyAlign {
    #[default]
    Center,
    Top,
    Bottom,
}

/// Configuration for [`compute_sankey_layout`] and [`apply_sankey`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SankeyConfig {
    /// Horizontal width of each node bar in normalized `[0, 1]` coordinates (default `0.035`).
    pub node_width: f64,
    /// Vertical gap between stacked nodes in the same column (default `0.04`).
    pub node_pad: f64,
    /// Outer vertical/horizontal margin inside `[0, 1]` (default `0.06`).
    pub margin: f64,
    /// Vertical alignment of nodes within each column (default [`SankeyAlign::Center`]).
    pub align: SankeyAlign,
    /// Fill opacity for Bezier flow ribbons in `[0.0, 1.0]` (default `0.72`).
    pub flow_alpha: f32,
    /// Cubic-Bezier horizontal handle tension in `[0.05, 0.9]` (default `0.5`).
    pub flow_curvature: f64,
    /// Number of samples along each top/bottom Bezier boundary (default `32`).
    pub smooth_steps: usize,
    /// Default fill color for node rectangles (default `#bfbfbf`).
    pub node_facecolor: Color,
    /// Border color for node rectangles (default `#1e2025`).
    pub node_edgecolor: Color,
    /// Border stroke width for node rectangles in pt (default `0.75`).
    pub node_edgewidth: f64,
    /// Whether to draw node labels (default `true`).
    pub show_node_labels: bool,
    /// Whether to draw midpoint flow value/text labels (default `false`).
    pub show_flow_labels: bool,
    /// Whether to append `(value)` to node labels (default `false`).
    pub show_values: bool,
    /// Horizontal offset between a node rectangle and its label (default `0.015`).
    pub node_label_offset: f64,
    /// Label font size in pt (default `8.0`).
    pub fontsize: f64,
    /// Optional flow ribbon palette (indexed by source node order).
    pub flow_colors: Option<Vec<Color>>,
    /// Optional per-node rectangle fill color overrides.
    pub node_colors: HashMap<String, Color>,
}

impl Default for SankeyConfig {
    fn default() -> Self {
        Self {
            node_width: 0.035,
            node_pad: 0.04,
            margin: 0.06,
            align: SankeyAlign::Center,
            flow_alpha: 0.72,
            flow_curvature: 0.5,
            smooth_steps: 32,
            node_facecolor: Color::from_srgb_u8(0xbf, 0xbf, 0xbf),
            node_edgecolor: Color::from_srgb_u8(0x1e, 0x20, 0x25),
            node_edgewidth: 0.75,
            show_node_labels: true,
            show_flow_labels: false,
            show_values: false,
            node_label_offset: 0.015,
            fontsize: 8.0,
            flow_colors: None,
            node_colors: HashMap::new(),
        }
    }
}

/// Geometry of a single laid-out node bar in a Sankey diagram.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SankeyNodeLayout {
    pub id: String,
    pub layer: usize,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub value: f64,
}

/// Geometry of a single cubic-Bezier flow ribbon in a Sankey diagram.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SankeyRibbonLayout {
    pub flow_index: usize,
    pub source: String,
    pub target: String,
    pub value: f64,
    pub polygon: Vec<[f64; 2]>,
    pub label_pos: [f64; 2],
}

/// Complete layout output returned by [`compute_sankey_layout`] and [`apply_sankey`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SankeyLayout {
    pub nodes: Vec<SankeyNodeLayout>,
    pub ribbons: Vec<SankeyRibbonLayout>,
    pub scale: f64,
    pub num_layers: usize,
}

#[inline]
fn cubic_bezier(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    let omt = 1.0 - t;
    omt * omt * omt * p0 + 3.0 * omt * omt * t * p1 + 3.0 * omt * t * t * p2 + t * t * t * p3
}

/// Compute topological column assignment, vertical node stacking, and cubic-Bezier flow
/// ribbon polygons for a directed acyclic Sankey graph.
pub fn compute_sankey_layout(
    flows: &[SankeyFlow],
    cfg: &SankeyConfig,
    explicit_nodes: Option<&[&str]>,
    explicit_layers: Option<&HashMap<String, usize>>,
) -> Result<SankeyLayout, CoreError> {
    let mut active_flows: Vec<(usize, &SankeyFlow)> = Vec::with_capacity(flows.len());
    for (idx, fl) in flows.iter().enumerate() {
        if !fl.value.is_finite() || fl.value < 0.0 {
            return Err(CoreError::InvalidSpec(format!(
                "Sankey flow values must be finite and non-negative, got {}",
                fl.value
            )));
        }
        if fl.value > 0.0 {
            active_flows.push((idx, fl));
        }
    }
    if active_flows.is_empty() {
        return Err(CoreError::InvalidSpec(
            "Sankey flows must include at least one positive value".to_string(),
        ));
    }

    // Collect ordered unique node IDs
    let mut node_ids: Vec<String> = Vec::new();
    let mut node_index: HashMap<String, usize> = HashMap::new();
    let mut register_node = |name: &str| -> usize {
        if let Some(&id) = node_index.get(name) {
            id
        } else {
            let id = node_ids.len();
            node_ids.push(name.to_string());
            node_index.insert(name.to_string(), id);
            id
        }
    };

    if let Some(en) = explicit_nodes {
        for &name in en {
            register_node(name);
        }
    }
    for &(_, fl) in &active_flows {
        register_node(&fl.source);
        register_node(&fl.target);
    }

    let n_nodes = node_ids.len();

    // Assign layers (explicit or longest-path topological sort via Kahn's algorithm)
    let raw_layers: Vec<usize> = if let Some(lmap) = explicit_layers {
        let mut out = Vec::with_capacity(n_nodes);
        for name in &node_ids {
            match lmap.get(name) {
                Some(&l) => out.push(l),
                None => {
                    return Err(CoreError::InvalidSpec(format!(
                        "missing layer assignment for Sankey node `{name}`"
                    )));
                }
            }
        }
        out
    } else {
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
        let mut edge_seen: HashSet<(usize, usize)> = HashSet::new();
        let mut indeg = vec![0usize; n_nodes];
        for &(_, fl) in &active_flows {
            let u = node_index[&fl.source];
            let v = node_index[&fl.target];
            if u == v {
                return Err(CoreError::InvalidSpec(
                    "Sankey nodes must form a directed acyclic graph (self-loop detected)"
                        .to_string(),
                ));
            }
            if edge_seen.insert((u, v)) {
                succs[u].push(v);
                indeg[v] += 1;
            }
        }

        let mut layers = vec![0usize; n_nodes];
        let mut queue: VecDeque<usize> = (0..n_nodes).filter(|&i| indeg[i] == 0).collect();
        let mut visited = 0usize;
        while let Some(u) = queue.pop_front() {
            visited += 1;
            for &v in &succs[u] {
                if layers[u] + 1 > layers[v] {
                    layers[v] = layers[u] + 1;
                }
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    queue.push_back(v);
                }
            }
        }
        if visited != n_nodes {
            return Err(CoreError::InvalidSpec(
                "Sankey nodes must form a directed acyclic graph".to_string(),
            ));
        }
        layers
    };

    // Compress unique layer IDs to contiguous ranks 0..num_layers
    let mut unique_layers: Vec<usize> = raw_layers.clone();
    unique_layers.sort_unstable();
    unique_layers.dedup();
    let num_layers = unique_layers.len().max(1);
    let layer_rank_map: HashMap<usize, usize> = unique_layers
        .iter()
        .enumerate()
        .map(|(rank, &val)| (val, rank))
        .collect();

    let mut layer_groups: Vec<Vec<usize>> = vec![Vec::new(); num_layers];
    for (nid, &raw_l) in raw_layers.iter().enumerate() {
        let rank = layer_rank_map[&raw_l];
        layer_groups[rank].push(nid);
    }

    // Node flow magnitudes
    let mut in_sum = vec![0.0_f64; n_nodes];
    let mut out_sum = vec![0.0_f64; n_nodes];
    for &(_, fl) in &active_flows {
        let u = node_index[&fl.source];
        let v = node_index[&fl.target];
        out_sum[u] += fl.value;
        in_sum[v] += fl.value;
    }
    let node_val: Vec<f64> = (0..n_nodes).map(|i| in_sum[i].max(out_sum[i])).collect();

    let margin = if cfg.margin.is_finite() {
        cfg.margin.clamp(0.0, 0.35)
    } else {
        0.06
    };
    let nw = if cfg.node_width.is_finite() && cfg.node_width > 0.0 {
        cfg.node_width.clamp(0.005, 0.35)
    } else {
        0.035
    };
    let node_pad = if cfg.node_pad.is_finite() && cfg.node_pad >= 0.0 {
        cfg.node_pad
    } else {
        0.04
    };

    let tallest = layer_groups
        .iter()
        .map(|grp| grp.iter().map(|&nid| node_val[nid]).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let max_nodes = layer_groups.iter().map(Vec::len).max().unwrap_or(1);
    let usable_h =
        ((1.0 - 2.0 * margin) - node_pad * (max_nodes.saturating_sub(1) as f64)).max(0.15);
    let scale = if tallest > 0.0 {
        usable_h / tallest
    } else {
        1.0
    };

    let x_positions: Vec<f64> = if num_layers > 1 {
        let x_span = (1.0 - 2.0 * margin - nw).max(0.0);
        (0..num_layers)
            .map(|l| margin + x_span * (l as f64 / (num_layers - 1) as f64))
            .collect()
    } else {
        vec![0.5 - 0.5 * nw]
    };

    // Position nodes vertically in each layer
    let mut node_rects: Vec<SankeyNodeLayout> = vec![
        SankeyNodeLayout {
            id: String::new(),
            layer: 0,
            x: 0.0,
            y: 0.0,
            width: nw,
            height: 0.0,
            value: 0.0,
        };
        n_nodes
    ];

    for (l_idx, grp) in layer_groups.iter().enumerate() {
        let grp_h: Vec<f64> = grp.iter().map(|&nid| node_val[nid] * scale).collect();
        let total_h: f64 =
            grp_h.iter().sum::<f64>() + node_pad * (grp.len().saturating_sub(1) as f64);
        let mut y_top = match cfg.align {
            SankeyAlign::Top => 1.0 - margin,
            SankeyAlign::Bottom => margin + total_h,
            SankeyAlign::Center => 0.5 + 0.5 * total_h,
        };
        let x0 = x_positions[l_idx];
        for (&nid, &h) in grp.iter().zip(&grp_h) {
            let y0 = y_top - h;
            node_rects[nid] = SankeyNodeLayout {
                id: node_ids[nid].clone(),
                layer: l_idx,
                x: x0,
                y: y0,
                width: nw,
                height: h,
                value: node_val[nid],
            };
            y_top = y0 - node_pad;
        }
    }

    // Build cubic-Bezier ribbon polygons
    let mut out_cur: Vec<f64> = node_rects.iter().map(|n| n.y + n.height).collect();
    let mut in_cur: Vec<f64> = node_rects.iter().map(|n| n.y + n.height).collect();
    let steps = cfg.smooth_steps.max(4);
    let curv = if cfg.flow_curvature.is_finite() {
        cfg.flow_curvature.clamp(0.05, 0.9)
    } else {
        0.5
    };

    let mut ribbons = Vec::with_capacity(active_flows.len());
    for &(flow_idx, fl) in &active_flows {
        let u = node_index[&fl.source];
        let v = node_index[&fl.target];
        let h = fl.value * scale;
        let sp = &node_rects[u];
        let dp = &node_rects[v];

        let x_start = sp.x + sp.width;
        let x_end = dp.x;
        let y_s_top = out_cur[u];
        let y_s_bot = y_s_top - h;
        out_cur[u] = y_s_bot;
        let y_d_top = in_cur[v];
        let y_d_bot = y_d_top - h;
        in_cur[v] = y_d_bot;

        let cx = curv * (x_end - x_start);
        let denom = (steps - 1) as f64;
        let mut poly = Vec::with_capacity(2 * steps);
        for i in 0..steps {
            let t = i as f64 / denom;
            let px = cubic_bezier(x_start, x_start + cx, x_end - cx, x_end, t);
            let py = cubic_bezier(y_s_top, y_s_top, y_d_top, y_d_top, t);
            poly.push([px, py]);
        }
        for i in (0..steps).rev() {
            let t = i as f64 / denom;
            let px = cubic_bezier(x_start, x_start + cx, x_end - cx, x_end, t);
            let py = cubic_bezier(y_s_bot, y_s_bot, y_d_bot, y_d_bot, t);
            poly.push([px, py]);
        }

        let label_pos = [
            0.5 * (x_start + x_end),
            0.25 * (y_s_top + y_s_bot + y_d_top + y_d_bot),
        ];

        ribbons.push(SankeyRibbonLayout {
            flow_index: flow_idx,
            source: fl.source.clone(),
            target: fl.target.clone(),
            value: fl.value,
            polygon: poly,
            label_pos,
        });
    }

    Ok(SankeyLayout {
        nodes: node_rects,
        ribbons,
        scale,
        num_layers,
    })
}

/// Emit a native layered Sankey diagram into `ax` as cubic-Bezier [`PatchSpec::Polygon`]
/// flow ribbons, [`PatchSpec::Rect`] node bars, and [`AnnotationSpec`] labels.
pub fn apply_sankey(
    ax: &mut AxesSpec,
    flows: &[SankeyFlow],
    cfg: &SankeyConfig,
    theme: &Theme,
) -> Result<SankeyLayout, CoreError> {
    let layout = compute_sankey_layout(flows, cfg, None, None)?;
    let cycle = ax
        .config
        .cycle
        .clone()
        .unwrap_or_else(|| theme.cycle.clone());
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let bg_luma = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    let dark = bg_luma < 0.45;
    let label_color = ax.config.facecolor.map(|_| {
        if dark {
            Color::from_srgb_u8(0xf6, 0xef, 0xe7)
        } else {
            Color::from_srgb_u8(0x1e, 0x20, 0x25)
        }
    });
    let default_node_edge = Color::from_srgb_u8(0x1e, 0x20, 0x25);
    let node_edgecolor = if dark && cfg.node_edgecolor == default_node_edge {
        Color::from_srgb_u8(0xd0, 0xd5, 0xdd)
    } else {
        cfg.node_edgecolor
    };
    let flow_alpha = cfg.flow_alpha.clamp(0.0, 1.0);
    let fontsize = if cfg.fontsize.is_finite() && cfg.fontsize > 0.0 {
        cfg.fontsize
    } else {
        8.0
    };

    let node_idx_map: HashMap<&str, usize> = layout
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.as_str(), i))
        .collect();

    // 1. Emit cubic-Bezier ribbon polygons
    for ribbon in &layout.ribbons {
        let orig_flow = &flows[ribbon.flow_index];
        let src_idx = node_idx_map
            .get(ribbon.source.as_str())
            .copied()
            .unwrap_or(0);
        let ribbon_color = orig_flow
            .color
            .unwrap_or_else(|| match cfg.flow_colors.as_deref() {
                Some(pal) if !pal.is_empty() => pal[src_idx % pal.len()],
                _ => cycle.color_at(src_idx),
            });

        ax.patches.push(PatchSpec::Polygon {
            points: ribbon.polygon.clone(),
            facecolor: ribbon_color,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: flow_alpha,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });

        if cfg.show_flow_labels {
            let txt = orig_flow
                .label
                .clone()
                .unwrap_or_else(|| format!("{:.1}", ribbon.value));
            ax.annotations.push(AnnotationSpec {
                text: txt,
                x: ribbon.label_pos[0],
                y: ribbon.label_pos[1],
                color: label_color,
                font_size: Some((fontsize * 0.85).max(5.5)),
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
            });
        }
    }

    // 2. Emit node bar rectangles and labels
    let label_offset = if cfg.node_label_offset.is_finite() && cfg.node_label_offset >= 0.0 {
        cfg.node_label_offset
    } else {
        0.015
    };
    let node_ew = if cfg.node_edgewidth.is_finite() && cfg.node_edgewidth >= 0.0 {
        cfg.node_edgewidth
    } else {
        0.75
    };

    for node in &layout.nodes {
        let fc = cfg
            .node_colors
            .get(&node.id)
            .copied()
            .unwrap_or(cfg.node_facecolor);
        ax.patches.push(PatchSpec::Rect {
            x: node.x,
            y: node.y,
            width: node.width,
            height: node.height,
            facecolor: fc,
            edgecolor: Some(node_edgecolor),
            edgewidth: node_ew,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: None,
        });

        if cfg.show_node_labels {
            let txt = if cfg.show_values {
                format!("{} ({:.1})", node.id, node.value)
            } else {
                node.id.clone()
            };
            let (lx, align) = if node.layer == 0 {
                (node.x - label_offset, TextAlign::Right)
            } else {
                (node.x + node.width + label_offset, TextAlign::Left)
            };
            let ly = node.y + 0.5 * node.height;
            ax.annotations.push(AnnotationSpec {
                text: txt,
                x: lx,
                y: ly,
                color: label_color,
                font_size: Some(fontsize),
                align,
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
            });
        }
    }

    let pad_x = if cfg.show_node_labels { 0.14 } else { 0.04 };
    ax.config.xlim = Some((-pad_x, 1.0 + pad_x));
    ax.config.ylim = Some((-0.03, 1.03));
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

    Ok(layout)
}

// ===========================================================================
// 3. Curved Quiver (Bilinear Interpolation + RK2 / RK4 Streamlines + Arrows)
// ===========================================================================

/// ODE integration scheme for [`compute_curved_quiver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum IntegratorKind {
    /// 2nd-order Runge-Kutta (midpoint method).
    Rk2,
    /// 4th-order classical Runge-Kutta (default).
    #[default]
    Rk4,
}

/// Configuration for [`compute_curved_quiver`] and [`apply_curved_quiver`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurvedQuiverConfig {
    /// Approximate seed density (used when `grains` is `None`; default `1.2`).
    pub density: f64,
    /// Optional explicit seed grid `(nx, ny)`.
    pub grains: Option<(usize, usize)>,
    /// Optional explicit seed points `[[x, y], ...]`.
    pub start_points: Option<Vec<[f64; 2]>>,
    /// Arc-length scaling multiplier (default `1.0`).
    pub scale: f64,
    /// When `true`, every arrow shares the same length; otherwise length scales with local speed.
    pub uniform_length: bool,
    /// Number of integration steps per arrow (clamped to `>= 4`; default `16`).
    pub n_steps: usize,
    /// Runge-Kutta scheme (`Rk2` or `Rk4`; default `Rk4`).
    pub integrator: IntegratorKind,
    /// Whether to emit filled arrowhead triangles at trajectory endpoints (default `true`).
    pub arrow_at_end: bool,
    /// Relative arrowhead size factor (default `6.5`).
    pub arrow_size: f64,
    /// Curve stroke width in pt (default `1.6`).
    pub linewidth: f64,
    /// Opacity in `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Optional fixed color (used when `colormap` is `None`).
    pub color: Option<Color>,
    /// Optional colormap name used to color trajectories by local seed speed.
    pub colormap: Option<String>,
    /// Optional legend label attached to the first emitted streamline.
    pub label: Option<String>,
}

impl Default for CurvedQuiverConfig {
    fn default() -> Self {
        Self {
            density: 1.2,
            grains: None,
            start_points: None,
            scale: 1.0,
            uniform_length: false,
            n_steps: 16,
            integrator: IntegratorKind::Rk4,
            arrow_at_end: true,
            arrow_size: 6.5,
            linewidth: 1.6,
            alpha: 1.0,
            color: None,
            colormap: None,
            label: None,
        }
    }
}

/// A single integrated curved quiver trajectory and its tangent-aligned arrowhead triangle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurvedQuiverTrajectory {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Unit tangent `(tx, ty)` at the trajectory endpoint.
    pub end_tangent: [f64; 2],
    /// Local vector magnitude at the trajectory seed point.
    pub seed_speed: f64,
    /// Filled arrowhead triangle vertices `[tip, left_barb, right_barb]`.
    pub arrowhead: [[f64; 2]; 3],
}

/// Result returned by [`compute_curved_quiver`] and [`apply_curved_quiver`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurvedQuiverResult {
    pub trajectories: Vec<CurvedQuiverTrajectory>,
    pub cell_len: f64,
    pub xmin: f64,
    pub xmax: f64,
    pub ymin: f64,
    pub ymax: f64,
}

/// Bilinearly sample a row-major 2D field `field[iy * ncols + ix]` defined on ascending
/// 1D coordinate axes `xg` (length `ncols`) and `yg` (length `nrows`) at `(px, py)`.
///
/// Returns `f64::NAN` if `(px, py)` falls outside the grid domain or if any surrounding
/// grid corner is non-finite.
pub fn bilinear_sample(
    xg: &[f64],
    yg: &[f64],
    field: &[f64],
    nrows: usize,
    ncols: usize,
    px: f64,
    py: f64,
) -> f64 {
    if ncols < 2
        || nrows < 2
        || xg.len() != ncols
        || yg.len() != nrows
        || field.len() != nrows * ncols
        || !px.is_finite()
        || !py.is_finite()
    {
        return f64::NAN;
    }
    if px < xg[0] || px > xg[ncols - 1] || py < yg[0] || py > yg[nrows - 1] {
        return f64::NAN;
    }

    let ix = xg
        .partition_point(|&v| v <= px)
        .saturating_sub(1)
        .min(ncols - 2);
    let iy = yg
        .partition_point(|&v| v <= py)
        .saturating_sub(1)
        .min(nrows - 2);

    let dx = xg[ix + 1] - xg[ix];
    let dy = yg[iy + 1] - yg[iy];
    let tx = if dx > 1e-15 { (px - xg[ix]) / dx } else { 0.0 };
    let ty = if dy > 1e-15 { (py - yg[iy]) / dy } else { 0.0 };

    let v00 = field[iy * ncols + ix];
    let v10 = field[iy * ncols + ix + 1];
    let v01 = field[(iy + 1) * ncols + ix];
    let v11 = field[(iy + 1) * ncols + ix + 1];
    if !(v00.is_finite() && v10.is_finite() && v01.is_finite() && v11.is_finite()) {
        return f64::NAN;
    }

    (1.0 - tx) * (1.0 - ty) * v00 + tx * (1.0 - ty) * v10 + (1.0 - tx) * ty * v01 + tx * ty * v11
}

fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (pct / 100.0).clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Integrate curved vector arrows across a 2D gridded field `(xg, yg, u, v)` using bilinear
/// interpolation and RK2 or RK4 streamline integration.
///
/// `u` and `v` are row-major slices of length `yg.len() * xg.len()`.
pub fn compute_curved_quiver(
    xg: &[f64],
    yg: &[f64],
    u: &[f64],
    v: &[f64],
    cfg: &CurvedQuiverConfig,
) -> Result<CurvedQuiverResult, CoreError> {
    let ncols = xg.len();
    let nrows = yg.len();
    if ncols < 2 || nrows < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "curved_quiver requires grid axes of length >= 2, got ({ncols}, {nrows})"
        )));
    }
    let expected = nrows.checked_mul(ncols).ok_or_else(|| {
        CoreError::InvalidSpec("curved_quiver grid dimensions overflow".to_string())
    })?;
    if u.len() != expected || v.len() != expected {
        return Err(CoreError::DataLengthMismatch(format!(
            "curved_quiver u ({}) and v ({}) must match nrows*ncols ({expected})",
            u.len(),
            v.len()
        )));
    }

    // Ensure ascending coordinate axes by flipping rows/columns if needed
    let flip_x = xg[0] > xg[ncols - 1];
    let flip_y = yg[0] > yg[nrows - 1];

    let xg_asc: Vec<f64> = if flip_x {
        xg.iter().rev().copied().collect()
    } else {
        xg.to_vec()
    };
    let yg_asc: Vec<f64> = if flip_y {
        yg.iter().rev().copied().collect()
    } else {
        yg.to_vec()
    };

    let mut u_grid = vec![0.0_f64; expected];
    let mut v_grid = vec![0.0_f64; expected];
    for r in 0..nrows {
        let src_r = if flip_y { nrows - 1 - r } else { r };
        for c in 0..ncols {
            let src_c = if flip_x { ncols - 1 - c } else { c };
            let dst = r * ncols + c;
            let src = src_r * ncols + src_c;
            u_grid[dst] = u[src];
            v_grid[dst] = v[src];
        }
    }

    let xmin = xg_asc[0];
    let xmax = xg_asc[ncols - 1];
    let ymin = yg_asc[0];
    let ymax = yg_asc[nrows - 1];
    let dx_dom = (xmax - xmin).max(1e-12);
    let dy_dom = (ymax - ymin).max(1e-12);

    let (gx_n, gy_n) = match cfg.grains {
        Some((gx, gy)) => (gx.max(2), gy.max(2)),
        None => {
            let dens = if cfg.density.is_finite() {
                cfg.density.max(0.2)
            } else {
                1.2
            };
            let g = (11.0 * (dens / 1.2).sqrt()).round().max(5.0) as usize;
            (g, g)
        }
    };

    let cell_len = (dx_dom / (gx_n as f64)).min(dy_dom / (gy_n as f64));

    let seeds: Vec<[f64; 2]> = if let Some(ref pts) = cfg.start_points {
        pts.clone()
    } else {
        let pad_x = 0.25 * dx_dom / (gx_n as f64);
        let pad_y = 0.25 * dy_dom / (gy_n as f64);
        let mut out = Vec::with_capacity(gx_n * gy_n);
        for iy in 0..gy_n {
            let fy = if gy_n > 1 {
                iy as f64 / (gy_n - 1) as f64
            } else {
                0.5
            };
            let sy = (ymin + pad_y) + fy * ((ymax - pad_y) - (ymin + pad_y));
            for ix in 0..gx_n {
                let fx = if gx_n > 1 {
                    ix as f64 / (gx_n - 1) as f64
                } else {
                    0.5
                };
                let sx = (xmin + pad_x) + fx * ((xmax - pad_x) - (xmin + pad_x));
                out.push([sx, sy]);
            }
        }
        out
    };

    let mut finite_speeds: Vec<f64> = u_grid
        .iter()
        .zip(&v_grid)
        .filter_map(|(&uu, &vv)| {
            let sp = uu.hypot(vv);
            sp.is_finite().then_some(sp)
        })
        .collect();
    if finite_speeds.is_empty() {
        return Ok(CurvedQuiverResult {
            trajectories: Vec::new(),
            cell_len,
            xmin,
            xmax,
            ymin,
            ymax,
        });
    }
    finite_speeds.sort_by(f64::total_cmp);
    let max_speed = *finite_speeds.last().unwrap_or(&0.0);
    if max_speed <= 1e-15 {
        return Ok(CurvedQuiverResult {
            trajectories: Vec::new(),
            cell_len,
            xmin,
            xmax,
            ymin,
            ymax,
        });
    }
    let p95 = percentile_sorted(&finite_speeds, 95.0);
    let v_ref = if p95 > 1e-15 { p95 } else { max_speed };

    let sample_dir = |px: f64, py: f64| -> (f64, f64, f64) {
        let uu = bilinear_sample(&xg_asc, &yg_asc, &u_grid, nrows, ncols, px, py);
        let vv = bilinear_sample(&xg_asc, &yg_asc, &v_grid, nrows, ncols, px, py);
        if !(uu.is_finite() && vv.is_finite()) {
            return (0.0, 0.0, 0.0);
        }
        let sp = uu.hypot(vv);
        if sp <= 1e-15 {
            return (0.0, 0.0, 0.0);
        }
        (uu / sp, vv / sp, sp)
    };

    let scale = if cfg.scale.is_finite() && cfg.scale > 0.0 {
        cfg.scale
    } else {
        1.0
    };
    let steps = cfg.n_steps.max(4);
    let arrow_size = if cfg.arrow_size.is_finite() && cfg.arrow_size > 0.0 {
        cfg.arrow_size
    } else {
        6.5
    };
    let head_len = 0.30 * cell_len * (arrow_size / 4.5);
    let head_half_w = 0.48 * head_len;

    let mut trajectories = Vec::with_capacity(seeds.len());

    for [x0, y0] in seeds {
        let (d0x, d0y, sp0) = sample_dir(x0, y0);
        if sp0 <= 1e-12 * v_ref {
            continue;
        }
        let target_len = if cfg.uniform_length {
            scale * cell_len * 0.9
        } else {
            scale * cell_len * 1.15 * (sp0 / v_ref)
        };
        if target_len <= 1e-12 {
            continue;
        }

        let ds = target_len / (steps as f64);
        let mut xs = Vec::with_capacity(steps + 1);
        let mut ys = Vec::with_capacity(steps + 1);
        xs.push(x0);
        ys.push(y0);
        let mut px = x0;
        let mut py = y0;

        for _ in 0..steps {
            let (nx, ny) = match cfg.integrator {
                IntegratorKind::Rk2 => {
                    let (k1x, k1y, sp1) = sample_dir(px, py);
                    if sp1 <= 1e-12 * v_ref {
                        break;
                    }
                    let (k2x, k2y, sp2) = sample_dir(px + 0.5 * ds * k1x, py + 0.5 * ds * k1y);
                    if sp2 <= 1e-12 * v_ref {
                        break;
                    }
                    (px + ds * k2x, py + ds * k2y)
                }
                IntegratorKind::Rk4 => {
                    let (k1x, k1y, sp1) = sample_dir(px, py);
                    if sp1 <= 1e-12 * v_ref {
                        break;
                    }
                    let (k2x, k2y, sp2) = sample_dir(px + 0.5 * ds * k1x, py + 0.5 * ds * k1y);
                    if sp2 <= 1e-12 * v_ref {
                        break;
                    }
                    let (k3x, k3y, sp3) = sample_dir(px + 0.5 * ds * k2x, py + 0.5 * ds * k2y);
                    if sp3 <= 1e-12 * v_ref {
                        break;
                    }
                    let (k4x, k4y, sp4) = sample_dir(px + ds * k3x, py + ds * k3y);
                    if sp4 <= 1e-12 * v_ref {
                        break;
                    }
                    (
                        px + (ds / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x),
                        py + (ds / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y),
                    )
                }
            };

            if nx < xmin || nx > xmax || ny < ymin || ny > ymax {
                break;
            }
            if (nx - px).hypot(ny - py) <= 1e-15 {
                break;
            }
            px = nx;
            py = ny;
            xs.push(px);
            ys.push(py);
        }

        if xs.len() < 2 {
            continue;
        }

        let last = xs.len() - 1;
        let (tx_f, ty_f, sp_f) = sample_dir(xs[last], ys[last]);
        let (ux, uy) = if sp_f > 1e-12 * v_ref {
            (tx_f, ty_f)
        } else {
            let dx_c = xs[last] - xs[last - 1];
            let dy_c = ys[last] - ys[last - 1];
            let seg_c = dx_c.hypot(dy_c);
            if seg_c > 1e-15 {
                (dx_c / seg_c, dy_c / seg_c)
            } else {
                (d0x, d0y)
            }
        };

        let px_n = -uy;
        let py_n = ux;
        let tip = [
            xs[last] + 0.35 * head_len * ux,
            ys[last] + 0.35 * head_len * uy,
        ];
        let base = [tip[0] - head_len * ux, tip[1] - head_len * uy];
        let p1 = [base[0] + head_half_w * px_n, base[1] + head_half_w * py_n];
        let p2 = [base[0] - head_half_w * px_n, base[1] - head_half_w * py_n];

        trajectories.push(CurvedQuiverTrajectory {
            x: xs,
            y: ys,
            end_tangent: [ux, uy],
            seed_speed: sp0,
            arrowhead: [tip, p1, p2],
        });
    }

    Ok(CurvedQuiverResult {
        trajectories,
        cell_len,
        xmin,
        xmax,
        ymin,
        ymax,
    })
}

/// Integrate a curved quiver vector field and emit streamline [`SeriesSpec::Line`] paths
/// plus optional [`PatchSpec::Polygon`] arrowheads natively into `ax`.
pub fn apply_curved_quiver(
    ax: &mut AxesSpec,
    xg: &[f64],
    yg: &[f64],
    u: &[f64],
    v: &[f64],
    cfg: &CurvedQuiverConfig,
    theme: &Theme,
) -> Result<CurvedQuiverResult, CoreError> {
    let result = compute_curved_quiver(xg, yg, u, v, cfg)?;
    if result.trajectories.is_empty() {
        return Ok(result);
    }

    let lw = if cfg.linewidth.is_finite() && cfg.linewidth > 0.0 {
        cfg.linewidth
    } else {
        1.6
    };
    let alpha = cfg.alpha.clamp(0.0, 1.0);

    let colors: Vec<Color> = if let Some(ref cmap_name) = cfg.colormap {
        let cm = Colormap::by_name(cmap_name)?;
        let mut s_min = f64::INFINITY;
        let mut s_max = f64::NEG_INFINITY;
        for traj in &result.trajectories {
            if traj.seed_speed < s_min {
                s_min = traj.seed_speed;
            }
            if traj.seed_speed > s_max {
                s_max = traj.seed_speed;
            }
        }
        let span = s_max - s_min;
        result
            .trajectories
            .iter()
            .map(|traj| {
                let t = if span > 1e-12 {
                    ((traj.seed_speed - s_min) / span).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                cm.sample(t)
            })
            .collect()
    } else {
        let fixed = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
        vec![fixed; result.trajectories.len()]
    };

    let base_zorder = ax.series.len() as i32;
    for (idx, (traj, &col)) in result.trajectories.iter().zip(&colors).enumerate() {
        ax.series.push(SeriesSpec::Line {
            x: traj.x.clone(),
            y: traj.y.clone(),
            label: if idx == 0 { cfg.label.clone() } else { None },
            color: col,
            linewidth: lw,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha,
            step: StepMode::None,
            zorder: base_zorder + (idx as i32),
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });

        if cfg.arrow_at_end {
            ax.patches.push(PatchSpec::Polygon {
                points: traj.arrowhead.to_vec(),
                facecolor: col,
                edgecolor: Some(col),
                edgewidth: 0.0,
                alpha,
                hatch: HatchPattern::None,
                zorder: None,
                exclude_from_bounds: false,
            });
        }
    }

    if ax.config.xlim.is_none() && result.xmax > result.xmin {
        ax.config.xlim = Some((result.xmin, result.xmax));
    }
    if ax.config.ylim.is_none() && result.ymax > result.ymin {
        ax.config.ylim = Some((result.ymin, result.ymax));
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::GridCell;

    fn test_axes() -> AxesSpec {
        AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        )
    }

    #[test]
    fn squarify_treemap_conserves_area_and_keeps_low_aspect_ratios() {
        let vals = [60.0, 30.0, 10.0];
        let rects = squarify_treemap(&vals, 0.0, 0.0, 1.0, 1.0);
        assert_eq!(rects.len(), 3);
        let total_area: f64 = rects.iter().map(|r| r.width * r.height).sum();
        assert!((total_area - 1.0).abs() < 1e-12, "area={total_area}");
        for r in &rects {
            assert!(r.x >= -1e-12 && r.x + r.width <= 1.0 + 1e-12);
            assert!(r.y >= -1e-12 && r.y + r.height <= 1.0 + 1e-12);
            let ratio = (r.width / r.height).max(r.height / r.width);
            assert!(ratio < 4.0, "unexpected aspect ratio {ratio}");
        }
    }

    #[test]
    fn apply_treemap_emits_rects_and_auto_hides_tiny_label() {
        let mut ax = test_axes();
        let theme = Theme::ultraplot();
        let cfg = TreemapConfig {
            pad: 0.0,
            show_values: true,
            ..TreemapConfig::default()
        };
        let rects = apply_treemap(
            &mut ax,
            &["Core", "Cache", "IO", "VeryTinyHiddenLabel"],
            &[60.0, 28.0, 11.5, 0.5],
            &cfg,
            &theme,
        )
        .expect("apply_treemap");
        assert_eq!(rects.len(), 4);
        assert_eq!(ax.patches.len(), 4);
        assert!(ax.annotations.iter().any(|a| a.text.contains("Core")));
        assert!(
            !ax.annotations
                .iter()
                .any(|a| a.text.contains("VeryTinyHiddenLabel"))
        );

        // Negative values must be rejected
        let err = apply_treemap(&mut ax, &["A", "B"], &[1.0, -2.0], &cfg, &theme);
        assert!(err.is_err());
    }

    #[test]
    fn sankey_layout_assigns_layers_and_rejects_cycles() {
        let flows = vec![
            SankeyFlow::new("Source", "MidA", 6.0),
            SankeyFlow::new("Source", "MidB", 4.0),
            SankeyFlow::new("MidA", "Sink", 5.0),
            SankeyFlow::new("MidB", "Sink", 4.0),
        ];
        let mut ax = test_axes();
        let theme = Theme::ultraplot();
        let cfg = SankeyConfig {
            show_flow_labels: true,
            show_values: true,
            ..SankeyConfig::default()
        };
        let layout = apply_sankey(&mut ax, &flows, &cfg, &theme).expect("apply_sankey");
        assert_eq!(layout.num_layers, 3);
        assert_eq!(layout.nodes.len(), 4);
        assert_eq!(layout.ribbons.len(), 4);
        // 4 ribbon polygons + 4 node rects = 8 patches
        assert_eq!(ax.patches.len(), 8);
        // 4 flow labels + 4 node labels = 8 annotations
        assert_eq!(ax.annotations.len(), 8);
        assert!(ax.annotations.iter().any(|a| a.text.contains("Source")));

        // Verify ribbon polygon has 2 * smooth_steps vertices
        assert_eq!(layout.ribbons[0].polygon.len(), 2 * cfg.smooth_steps);

        // Cycle must be rejected
        let cyclic = vec![
            SankeyFlow::new("A", "B", 1.0),
            SankeyFlow::new("B", "A", 1.0),
        ];
        assert!(compute_sankey_layout(&cyclic, &cfg, None, None).is_err());
    }

    #[test]
    fn sankey_dark_theme_and_explicit_facecolor_label_contrast() {
        let flows = vec![
            SankeyFlow::new("Solar", "Grid", 6.0),
            SankeyFlow::new("Wind", "Grid", 4.0),
        ];
        let cfg = SankeyConfig {
            show_flow_labels: true,
            show_node_labels: true,
            ..SankeyConfig::default()
        };
        let dark_ink = Color::from_srgb_u8(0x1e, 0x20, 0x25);
        let light_ink = Color::from_srgb_u8(0xf6, 0xef, 0xe7);

        // 1. Default facecolor (None) on dark theme: annotations leave color=None so backends
        //    dynamically render using theme.label_color (never hardcoded dark #1e2025), and
        //    default node_edgecolor switches to a subtle light stroke.
        let mut ax_dark = test_axes();
        let dark_theme = Theme::dark();
        apply_sankey(&mut ax_dark, &flows, &cfg, &dark_theme).expect("dark sankey");
        assert!(!ax_dark.annotations.is_empty());
        for ann in &ax_dark.annotations {
            assert_eq!(ann.color, None);
            let resolved = ann.color.unwrap_or(dark_theme.label_color);
            assert_ne!(resolved, dark_ink);
            let luma = 0.2126 * resolved.r + 0.7152 * resolved.g + 0.0722 * resolved.b;
            assert!(
                luma > 0.6,
                "expected bright label on dark theme, luma={luma}"
            );
        }
        let node_edges: Vec<Color> = ax_dark
            .patches
            .iter()
            .filter_map(|p| match p {
                PatchSpec::Rect { edgecolor, .. } => *edgecolor,
                _ => None,
            })
            .collect();
        assert!(!node_edges.is_empty());
        for ec in node_edges {
            assert_ne!(ec, dark_ink);
            let luma = 0.2126 * ec.r + 0.7152 * ec.g + 0.0722 * ec.b;
            assert!(luma > 0.6, "expected light node stroke on dark theme");
        }

        // 2. Even if applied with a light theme first and switched to dark later, color=None
        //    resolves dynamically to dark_theme.label_color.
        let mut ax_deferred = test_axes();
        apply_sankey(&mut ax_deferred, &flows, &cfg, &Theme::ultraplot()).expect("light sankey");
        for ann in &ax_deferred.annotations {
            assert_eq!(ann.color, None);
            assert_eq!(
                ann.color.unwrap_or(dark_theme.label_color),
                dark_theme.label_color
            );
        }

        // 3. Explicit dark axes facecolor overrides theme and emits crisp light ink (#f6efe7).
        let mut ax_explicit_dark = test_axes();
        ax_explicit_dark.config.facecolor = Some(Color::from_srgb_u8(0x10, 0x12, 0x18));
        apply_sankey(&mut ax_explicit_dark, &flows, &cfg, &Theme::ultraplot())
            .expect("explicit dark bg");
        for ann in &ax_explicit_dark.annotations {
            assert_eq!(ann.color, Some(light_ink));
        }

        // 4. Explicit light axes facecolor on dark theme emits crisp dark ink (#1e2025).
        let mut ax_explicit_light = test_axes();
        ax_explicit_light.config.facecolor = Some(Color::WHITE);
        apply_sankey(&mut ax_explicit_light, &flows, &cfg, &dark_theme).expect("explicit light bg");
        for ann in &ax_explicit_light.annotations {
            assert_eq!(ann.color, Some(dark_ink));
        }
    }

    #[test]
    fn curved_quiver_rk2_and_rk4_handle_rotation_field_and_nans() {
        let n = 12usize;
        let xg: Vec<f64> = (0..n)
            .map(|i| -2.0 + 4.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        let yg = xg.clone();
        let mut u = vec![0.0; n * n];
        let mut v = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                u[r * n + c] = -yg[r];
                v[r * n + c] = xg[c];
            }
        }
        // Inject a NaN hole in the center
        u[6 * n + 6] = f64::NAN;
        v[6 * n + 6] = f64::NAN;

        let cfg_rk4 = CurvedQuiverConfig {
            grains: Some((6, 6)),
            integrator: IntegratorKind::Rk4,
            colormap: Some("Viridis".to_string()),
            ..CurvedQuiverConfig::default()
        };
        let mut ax = test_axes();
        let theme = Theme::ultraplot();
        let res4 = apply_curved_quiver(&mut ax, &xg, &yg, &u, &v, &cfg_rk4, &theme)
            .expect("RK4 curved_quiver");
        assert!(!res4.trajectories.is_empty());
        assert_eq!(ax.series.len(), res4.trajectories.len());
        assert_eq!(ax.patches.len(), res4.trajectories.len());
        for traj in &res4.trajectories {
            assert!(traj.x.len() >= 2);
            assert!(traj.x.iter().all(|v| v.is_finite()));
            assert!(traj.y.iter().all(|v| v.is_finite()));
        }

        // RK2 mode also produces finite smooth trajectories
        let cfg_rk2 = CurvedQuiverConfig {
            grains: Some((5, 5)),
            integrator: IntegratorKind::Rk2,
            uniform_length: true,
            ..CurvedQuiverConfig::default()
        };
        let res2 = compute_curved_quiver(&xg, &yg, &u, &v, &cfg_rk2).expect("RK2 curved_quiver");
        assert!(!res2.trajectories.is_empty());
        for traj in &res2.trajectories {
            assert!(traj.x.len() >= 2);
            assert!(traj.x.iter().all(|v| v.is_finite()));
        }
    }
}
