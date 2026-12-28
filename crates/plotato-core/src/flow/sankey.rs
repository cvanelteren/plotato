use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesSpec, PatchSpec};
use plotato_style::{Color, HatchPattern, SpineVisibility, TextAlign, Theme};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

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
                font_family: None,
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
                font_family: None,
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
