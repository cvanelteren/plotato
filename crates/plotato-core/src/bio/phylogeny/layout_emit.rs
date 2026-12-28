use super::newick::{CladeHighlight, PhyloConfig, PhyloLayoutKind, PhyloTree};
use super::topology::{
    PhyloPainter, annular_wedge_polygon, arc_xy, compute_tree_topology_and_depths, coord_bounds,
    emit_curved_arc_label, finite_or, format_compact_length, nice_scale_bar_length,
    radial_text_alignment, resolve_clade_root,
};
use crate::CoreError;
use crate::spec::{AxesSpec, PatchSpec};
use plotato_style::{
    FontWeight, HatchPattern, LineStyle, TextAlign, TextVAlign, Theme, estimate_text_size,
};
use std::collections::HashMap;
use std::f64::consts::PI;

// Public rendering entry point
// ===========================================================================

/// Render a phylogenetic tree into `ax` and return `(tip_name, x, y)` for every terminal tip
/// in tidy plotted order.
///
/// The returned tip coordinates match the exact data coordinates of each leaf tip on `ax`
/// (with integer `y` spacing `0, 1, ..., n_tips - 1` in `Rectangular` and `Cladogram` modes),
/// allowing callers to align heatmaps, bar charts, or metadata strips directly beside the tree.
pub fn apply_phylo_tree(
    ax: &mut AxesSpec,
    tree: &PhyloTree,
    cfg: &PhyloConfig,
    theme: &Theme,
) -> Result<Vec<(String, f64, f64)>, CoreError> {
    if !cfg.branch_width.is_finite() || cfg.branch_width <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "phylo branch_width must be finite and > 0, got {}",
            cfg.branch_width
        )));
    }
    if !cfg.highlight_alpha.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "phylo highlight_alpha must be finite, got {}",
            cfg.highlight_alpha
        )));
    }

    let topo = compute_tree_topology_and_depths(tree, cfg)?;
    let (n, n_leaves) = (tree.nodes.len(), topo.ordered_leaves.len());
    let mut p = PhyloPainter::new(ax, cfg, theme);

    let max_tip_pt = if cfg.show_tip_labels {
        topo.ordered_leaves
            .iter()
            .filter_map(|&u| tree.nodes[u].name.as_deref())
            .map(|s| estimate_text_size(s, p.tip_fs, false).0)
            .fold(0.0_f64, f64::max)
    } else {
        0.0
    };

    let mut name_to_node: HashMap<&str, usize> = HashMap::new();
    for &u in &topo.postorder {
        if let Some(ref nm) = tree.nodes[u].name
            && !nm.is_empty()
        {
            name_to_node.entry(nm.as_str()).or_insert(u);
        }
    }

    let resolved_highlights: Vec<(&CladeHighlight, usize)> = cfg
        .clade_highlights
        .iter()
        .filter_map(|hl| {
            let root = resolve_clade_root(tree, &name_to_node, hl)?;
            (!topo.descendant_leaves[root].is_empty()).then_some((hl, root))
        })
        .collect();

    match cfg.layout {
        PhyloLayoutKind::Rectangular | PhyloLayoutKind::Cladogram => {
            let (mut node_x, mut node_y) = (vec![0.0_f64; n], vec![0.0_f64; n]);
            for (rank, &leaf_id) in topo.ordered_leaves.iter().enumerate() {
                node_x[leaf_id] = topo.depth[leaf_id];
                node_y[leaf_id] = (n_leaves.saturating_sub(1) - rank) as f64;
            }
            for &u in &topo.postorder {
                let kids = &topo.ordered_children[u];
                if !kids.is_empty() {
                    node_x[u] = topo.depth[u];
                    let (ymin, ymax) = coord_bounds(kids, &node_y);
                    node_y[u] = 0.5 * (ymin + ymax);
                }
            }

            let max_x = topo.max_depth;
            let tip_pad = 0.025 * max_x;
            let tip_label_span_x = if max_tip_pt > 0.0 {
                max_x * (max_tip_pt / 210.0).clamp(0.08, 0.52)
            } else {
                0.04 * max_x
            };

            // 1. Clade highlight boxes (behind branches).
            let (mut has_clade_labels, mut max_clade_label_pt) = (false, 0.0_f64);
            let clade_bar_x = max_x + tip_pad + tip_label_span_x + 0.03 * max_x;
            for &(hl, clade_root) in &resolved_highlights {
                let (mut y_lo, mut y_hi) =
                    coord_bounds(&topo.descendant_leaves[clade_root], &node_y);
                y_lo -= 0.42;
                y_hi += 0.42;
                let x_lo = topo.parent_of[clade_root].map_or_else(
                    || (node_x[clade_root] - 0.03 * max_x).max(0.0),
                    |par| 0.5 * (node_x[par] + node_x[clade_root]),
                );
                let x_hi = max_x + tip_pad * 0.65;
                p.ax.patches.push(PatchSpec::Rect {
                    x: x_lo,
                    y: y_lo,
                    width: (x_hi - x_lo).max(1e-6),
                    height: (y_hi - y_lo).max(1e-6),
                    facecolor: hl.color,
                    edgecolor: Some(hl.color.with_alpha(0.65)),
                    edgewidth: 0.7,
                    alpha: p.hl_alpha,
                    hatch: HatchPattern::None,
                    zorder: None,
                });

                if let Some(ref lbl) = hl.label
                    && !lbl.trim().is_empty()
                {
                    has_clade_labels = true;
                    max_clade_label_pt =
                        max_clade_label_pt.max(estimate_text_size(lbl, p.tip_fs, true).0);
                    p.accent(
                        vec![clade_bar_x, clade_bar_x],
                        vec![y_lo + 0.08, y_hi - 0.08],
                        hl.color,
                    );
                    let fs = p.tip_fs;
                    p.label(
                        lbl.clone(),
                        (clade_bar_x + 0.02 * max_x, 0.5 * (y_lo + y_hi)),
                        hl.color,
                        fs,
                        TextAlign::Left,
                        TextVAlign::Center,
                    )
                    .font_weight = FontWeight::Bold;
                }
            }

            // 2. Orthogonal tree branches (zero-NaN continuous polylines for crisp corners).
            if node_x[tree.root] > 0.0 {
                let ry = node_y[tree.root];
                p.branch(vec![0.0, node_x[tree.root]], vec![ry, ry]);
            }
            for &u in &topo.postorder {
                let kids = &topo.ordered_children[u];
                if kids.len() == 1 {
                    let c = kids[0];
                    p.branch(vec![node_x[u], node_x[c]], vec![node_y[c], node_y[c]]);
                } else if kids.len() >= 2 {
                    let (first, last) = (kids[0], kids[kids.len() - 1]);
                    p.branch(
                        vec![node_x[first], node_x[u], node_x[u], node_x[last]],
                        vec![node_y[first], node_y[first], node_y[last], node_y[last]],
                    );
                    for &c in &kids[1..kids.len() - 1] {
                        p.branch(vec![node_x[u], node_x[c]], vec![node_y[c], node_y[c]]);
                    }
                }
            }

            // 3. Internal node bootstrap / posterior support badges.
            let dx_sup = 0.015 * max_x;
            p.support_badges(tree, &topo, false, |u| {
                (node_x[u] - dx_sup, node_y[u] + 0.12)
            });

            // 4. Tip labels and optional aligned leader lines.
            let (tip_col, tip_fs) = (p.tip_color, p.tip_fs);
            let mut tip_coords = Vec::with_capacity(n_leaves);
            for &leaf_id in &topo.ordered_leaves {
                let (lx, ly) = (node_x[leaf_id], node_y[leaf_id]);
                let tip_name = tree.nodes[leaf_id].name.clone().unwrap_or_default();
                tip_coords.push((tip_name.clone(), lx, ly));

                if cfg.align_tip_labels && max_x > lx + 0.005 * max_x {
                    p.leader(vec![lx + 0.005 * max_x, max_x], vec![ly, ly]);
                }
                if cfg.show_tip_labels && !tip_name.is_empty() {
                    let label_x = if cfg.align_tip_labels { max_x } else { lx } + tip_pad;
                    p.label(
                        tip_name,
                        (label_x, ly),
                        tip_col,
                        tip_fs,
                        TextAlign::Left,
                        TextVAlign::Center,
                    );
                }
            }

            // 5. Optional branch-length scale bar in Rectangular mode.
            let draw_scale_bar = cfg.layout == PhyloLayoutKind::Rectangular
                && cfg.show_scale_bar
                && topo.used_branch_lengths;
            if draw_scale_bar {
                let bar_len = nice_scale_bar_length(max_x);
                let (bar_y, tick_h) = (-0.82, 0.08);
                let (bc, sup_c, sup_fs) = (p.branch_color, p.support_color, p.support_fs.max(7.2));
                p.line(
                    vec![0.0, bar_len],
                    vec![bar_y, bar_y],
                    bc,
                    (cfg.branch_width * 0.95).max(0.8),
                    LineStyle::Solid,
                    0.95,
                    cfg.zorder + 1,
                );
                let tick_lw = (cfg.branch_width * 0.8).max(0.6);
                for x_end in [0.0, bar_len] {
                    p.line(
                        vec![x_end, x_end],
                        vec![bar_y - tick_h, bar_y + tick_h],
                        bc,
                        tick_lw,
                        LineStyle::Solid,
                        0.95,
                        cfg.zorder + 1,
                    );
                }
                p.label(
                    format_compact_length(bar_len),
                    (0.5 * bar_len, bar_y - 0.18),
                    sup_c,
                    sup_fs,
                    TextAlign::Center,
                    TextVAlign::Top,
                );
            }

            // 6. Clean frameless axes styling.
            let clade_extra_x = if has_clade_labels {
                0.08 * max_x + max_x * (max_clade_label_pt / 210.0).clamp(0.08, 0.45)
            } else {
                0.0
            };
            p.finish_axes(
                (
                    -0.04 * max_x,
                    max_x + tip_pad + tip_label_span_x + clade_extra_x,
                ),
                (
                    if draw_scale_bar { -1.35 } else { -0.7 },
                    (n_leaves.saturating_sub(1) as f64) + 0.7,
                ),
                None,
            );
            Ok(tip_coords)
        }

        PhyloLayoutKind::Circular => {
            let r_outer = 1.0_f64;
            let r_inner = finite_or(cfg.circular_inner_radius, 0.06).clamp(0.0, 0.5);
            let start_rad = finite_or(cfg.circular_start_deg, 90.0).to_radians();
            let span_deg = finite_or(cfg.circular_span_deg, 345.0).clamp(10.0, 360.0);
            let step = if n_leaves <= 1 {
                0.0
            } else if span_deg >= 359.999 {
                (2.0 * PI) / (n_leaves as f64)
            } else {
                span_deg.to_radians() / ((n_leaves - 1) as f64)
            };

            let (mut node_r, mut node_theta, mut node_x, mut node_y) = (
                vec![0.0_f64; n],
                vec![0.0_f64; n],
                vec![0.0_f64; n],
                vec![0.0_f64; n],
            );
            let depth_to_r = |d: f64| r_inner + (d / topo.max_depth) * (r_outer - r_inner);

            for (rank, &leaf_id) in topo.ordered_leaves.iter().enumerate() {
                let (r, th) = (
                    depth_to_r(topo.depth[leaf_id]),
                    start_rad - (rank as f64) * step,
                );
                (node_r[leaf_id], node_theta[leaf_id]) = (r, th);
                (node_x[leaf_id], node_y[leaf_id]) = (r * th.cos(), r * th.sin());
            }
            for &u in &topo.postorder {
                let kids = &topo.ordered_children[u];
                if !kids.is_empty() {
                    let r = depth_to_r(topo.depth[u]);
                    let (th_min, th_max) = coord_bounds(kids, &node_theta);
                    let th = 0.5 * (th_min + th_max);
                    (node_r[u], node_theta[u]) = (r, th);
                    (node_x[u], node_y[u]) = (r * th.cos(), r * th.sin());
                }
            }

            let tip_r_pad = 0.045;
            let tip_label_r_span = if max_tip_pt > 0.0 {
                (max_tip_pt / 135.0).clamp(0.16, 0.60)
            } else {
                0.06
            };

            // 1. Clade highlight annular wedges (behind branches).
            let half_step = if n_leaves > 1 { 0.44 * step } else { 0.14 };
            let mut has_clade_labels = false;
            let r_clade_arc = r_outer + tip_r_pad + tip_label_r_span + 0.04;
            for &(hl, clade_root) in &resolved_highlights {
                let (mut th_lo, mut th_hi) =
                    coord_bounds(&topo.descendant_leaves[clade_root], &node_theta);
                th_lo -= half_step;
                th_hi += half_step;
                let r_in_w = topo.parent_of[clade_root].map_or_else(
                    || (node_r[clade_root] - 0.03).max(r_inner * 0.7),
                    |par| 0.5 * (node_r[par] + node_r[clade_root]),
                );
                p.ax.patches.push(PatchSpec::Polygon {
                    points: annular_wedge_polygon(r_in_w, r_outer + 0.025, th_hi, th_lo, 8),
                    facecolor: hl.color,
                    edgecolor: Some(hl.color.with_alpha(0.65)),
                    edgewidth: 0.7,
                    alpha: p.hl_alpha,
                    hatch: HatchPattern::None,
                    zorder: None,
                    exclude_from_bounds: false,
                });

                if let Some(ref lbl) = hl.label
                    && !lbl.trim().is_empty()
                {
                    has_clade_labels = true;
                    let (ax_xs, ax_ys) = arc_xy(r_clade_arc, th_hi, th_lo, 8);
                    p.accent(ax_xs, ax_ys, hl.color);
                    let th_mid = 0.5 * (th_lo + th_hi);
                    let r_lbl = r_clade_arc + 0.085;
                    let fs = p.tip_fs;
                    emit_curved_arc_label(&mut p, lbl.trim(), r_lbl, th_mid, hl.color, fs);
                }
            }

            // 2. Radial arcs (concentric clade connectors) + radial spokes.
            if node_r[tree.root] > r_inner + 1e-9 {
                let th = node_theta[tree.root];
                p.branch(
                    vec![r_inner * th.cos(), node_x[tree.root]],
                    vec![r_inner * th.sin(), node_y[tree.root]],
                );
            }
            for &u in &topo.postorder {
                let kids = &topo.ordered_children[u];
                if kids.is_empty() {
                    continue;
                }
                if kids.len() >= 2 && node_r[u] > 1e-9 {
                    let (th_min, th_max) = coord_bounds(kids, &node_theta);
                    let (arc_x, arc_y) = arc_xy(node_r[u], th_min, th_max, 8);
                    p.branch(arc_x, arc_y);
                }
                for &c in kids {
                    let th = node_theta[c];
                    p.branch(
                        vec![node_r[u] * th.cos(), node_x[c]],
                        vec![node_r[u] * th.sin(), node_y[c]],
                    );
                }
            }

            // 3. Internal node bootstrap / posterior support badges.
            p.support_badges(tree, &topo, true, |u| (node_x[u], node_y[u]));

            // 4. Radially rotated upright tip labels + optional radial alignment leaders.
            let (tip_col, tip_fs) = (p.tip_color, p.tip_fs);
            let mut tip_coords = Vec::with_capacity(n_leaves);
            for &leaf_id in &topo.ordered_leaves {
                let (lx, ly, lr, th) = (
                    node_x[leaf_id],
                    node_y[leaf_id],
                    node_r[leaf_id],
                    node_theta[leaf_id],
                );
                let tip_name = tree.nodes[leaf_id].name.clone().unwrap_or_default();
                tip_coords.push((tip_name.clone(), lx, ly));

                if cfg.align_tip_labels && r_outer > lr + 0.01 {
                    p.leader(
                        vec![(lr + 0.01) * th.cos(), r_outer * th.cos()],
                        vec![(lr + 0.01) * th.sin(), r_outer * th.sin()],
                    );
                }
                if cfg.show_tip_labels && !tip_name.is_empty() {
                    let r_lbl = if cfg.align_tip_labels { r_outer } else { lr } + tip_r_pad;
                    let (align, rot_deg) = radial_text_alignment(th);
                    p.label(
                        tip_name,
                        (r_lbl * th.cos(), r_lbl * th.sin()),
                        tip_col,
                        tip_fs,
                        align,
                        TextVAlign::Center,
                    )
                    .rotation_deg = rot_deg;
                }
            }

            // 5. Equal-aspect symmetric frameless circular axes (tight margin around curved labels).
            let pad = if has_clade_labels {
                r_clade_arc + 0.18
            } else {
                r_outer + tip_r_pad + tip_label_r_span + 0.05
            };
            p.finish_axes((-pad, pad), (-pad, pad), Some(1.0));
            Ok(tip_coords)
        }
    }
}

// ===========================================================================
