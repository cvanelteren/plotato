use super::newick::{CladeHighlight, PhyloConfig, PhyloLayoutKind, PhyloTree};
use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesSpec, SeriesSpec, StepMode};
use crate::ternary::is_dark_theme;
use plotato_style::{
    Color, FontWeight, LineStyle, MarkerShape, SpineVisibility, TextAlign, TextVAlign, Theme,
    estimate_text_size,
};
use std::collections::HashMap;

// ===========================================================================
// Formatting & geometry helpers
// ===========================================================================

#[inline]
pub(super) fn pick_rgb(dark: bool, dark_rgb: [u8; 3], light_rgb: [u8; 3]) -> Color {
    let [r, g, b] = if dark { dark_rgb } else { light_rgb };
    Color::from_srgb_u8(r, g, b)
}

#[inline]
pub(super) fn finite_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
pub(super) fn finite_pos_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        fallback
    }
}

pub(super) fn trim_decimal(s: String) -> String {
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

pub(super) fn format_support(val: f64) -> String {
    if !val.is_finite() {
        return String::new();
    }
    let clean = if val.abs() < 1e-12 { 0.0 } else { val };
    if (clean - clean.round()).abs() < 1e-6 {
        format!("{:.0}", clean.round())
    } else if clean.abs() < 1.0 {
        trim_decimal(format!("{clean:.2}"))
    } else {
        trim_decimal(format!("{clean:.1}"))
    }
}

pub(super) fn format_compact_length(val: f64) -> String {
    if !val.is_finite() || val <= 0.0 {
        return "0".to_string();
    }
    if !(1e-3..1e5).contains(&val) {
        format!("{val:.1e}")
    } else if (val - val.round()).abs() < 1e-9 {
        format!("{:.0}", val.round())
    } else {
        trim_decimal(format!("{val:.4}"))
    }
}

pub(super) fn nice_scale_bar_length(max_depth: f64) -> f64 {
    if !max_depth.is_finite() || max_depth <= 0.0 {
        return 0.1;
    }
    let target = max_depth * 0.22;
    let base = 10.0_f64.powf(target.log10().floor());
    let frac = target / base;
    let nice = if frac < 1.5 {
        1.0
    } else if frac < 3.5 {
        2.0
    } else if frac < 7.5 {
        5.0
    } else {
        10.0
    };
    nice * base
}

pub(super) struct PhyloPainter<'a> {
    pub(super) ax: &'a mut AxesSpec,
    pub(super) cfg: &'a PhyloConfig,
    pub(super) branch_color: Color,
    pub(super) tip_color: Color,
    pub(super) support_color: Color,
    pub(super) bg: Color,
    pub(super) tip_fs: f64,
    pub(super) support_fs: f64,
    pub(super) min_support: f64,
    pub(super) hl_alpha: f32,
}

impl<'a> PhyloPainter<'a> {
    pub(super) fn new(ax: &'a mut AxesSpec, cfg: &'a PhyloConfig, theme: &Theme) -> Self {
        let dark = is_dark_theme(theme);
        let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
        Self {
            ax,
            cfg,
            branch_color: cfg
                .branch_color
                .unwrap_or_else(|| pick_rgb(dark, [0xd0, 0xd7, 0xde], [0x2c, 0x34, 0x3e])),
            tip_color: cfg
                .tip_color
                .unwrap_or_else(|| pick_rgb(dark, [0xe6, 0xed, 0xf3], [0x1f, 0x24, 0x2b])),
            support_color: cfg
                .support_color
                .unwrap_or_else(|| pick_rgb(dark, [0x9b, 0xa7, 0xb4], [0x52, 0x5c, 0x68])),
            bg,
            tip_fs: finite_pos_or(cfg.tip_fontsize, 8.5),
            support_fs: finite_pos_or(cfg.support_fontsize, 6.8),
            min_support: finite_or(cfg.min_support, 0.0),
            hl_alpha: cfg.highlight_alpha.clamp(0.0, 1.0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn line(
        &mut self,
        x: Vec<f64>,
        y: Vec<f64>,
        color: Color,
        linewidth: f64,
        linestyle: LineStyle,
        alpha: f32,
        zorder: i32,
    ) {
        self.ax.series.push(SeriesSpec::Line {
            x,
            y,
            label: None,
            color,
            linewidth,
            linestyle,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            alpha,
            step: StepMode::None,
            zorder,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }

    pub(super) fn branch(&mut self, x: Vec<f64>, y: Vec<f64>) {
        self.line(
            x,
            y,
            self.branch_color,
            self.cfg.branch_width,
            LineStyle::Solid,
            1.0,
            self.cfg.zorder,
        );
    }

    pub(super) fn leader(&mut self, x: Vec<f64>, y: Vec<f64>) {
        let lw = (self.cfg.branch_width * 0.65).max(0.5);
        self.line(
            x,
            y,
            self.branch_color,
            lw,
            LineStyle::Dotted,
            0.45,
            self.cfg.zorder - 1,
        );
    }

    pub(super) fn accent(&mut self, x: Vec<f64>, y: Vec<f64>, color: Color) {
        self.line(
            x,
            y,
            color,
            2.0,
            LineStyle::Solid,
            0.95,
            self.cfg.zorder + 1,
        );
    }

    pub(super) fn label(
        &mut self,
        text: String,
        (x, y): (f64, f64),
        color: Color,
        font_size: f64,
        align: TextAlign,
        valign: TextVAlign,
    ) -> &mut AnnotationSpec {
        let idx = self.ax.annotations.len();
        self.ax.annotations.push(AnnotationSpec {
            text,
            x,
            y,
            color: Some(color),
            font_size: Some(font_size),
            align,
            valign,
            font_weight: FontWeight::Normal,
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
        &mut self.ax.annotations[idx]
    }
    pub(super) fn support_badges(
        &mut self,
        tree: &PhyloTree,
        topo: &ComputedTreeLayout,
        circular: bool,
        pos_fn: impl Fn(usize) -> (f64, f64),
    ) {
        if !self.cfg.show_support {
            return;
        }
        let (align, valign, bg_a, pad) = if circular {
            (TextAlign::Center, TextVAlign::Center, 0.84, 1.1)
        } else {
            (TextAlign::Right, TextVAlign::Bottom, 0.82, 1.0)
        };
        let (col, fs, bbox) = (
            self.support_color,
            self.support_fs,
            self.bg.with_alpha(bg_a),
        );
        for &u in &topo.postorder {
            if topo.ordered_children[u].is_empty() {
                continue;
            }
            if let Some(sup) = tree.nodes[u].support
                && sup.is_finite()
                && sup >= self.min_support
            {
                let txt = format_support(sup);
                if !txt.is_empty() {
                    let ann = self.label(txt, pos_fn(u), col, fs, align, valign);
                    ann.font_weight = FontWeight::Medium;
                    ann.bbox_facecolor = Some(bbox);
                    ann.bbox_pad = pad;
                }
            }
        }
    }

    pub(super) fn finish_axes(&mut self, xlim: (f64, f64), ylim: (f64, f64), aspect: Option<f64>) {
        self.ax.config.xlim.get_or_insert(xlim);
        self.ax.config.ylim.get_or_insert(ylim);
        if let Some(a) = aspect {
            self.ax.config.aspect = Some(a);
        }
        self.ax.config.spines = Some(SpineVisibility {
            top: false,
            right: false,
            bottom: false,
            left: false,
        });
        self.ax.config.grid_x = Some(false);
        self.ax.config.grid_y = Some(false);
        self.ax.config.xticks = Some(Vec::new());
        self.ax.config.yticks = Some(Vec::new());
    }
}

pub(super) fn arc_points(
    radius: f64,
    theta0: f64,
    theta1: f64,
    min_steps: usize,
    step_rad: f64,
) -> impl Iterator<Item = [f64; 2]> {
    let steps = min_steps
        .max(2)
        .max(((theta1 - theta0).abs() / step_rad).ceil() as usize + 1);
    (0..steps).map(move |i| {
        let th = theta0 + (i as f64 / (steps - 1) as f64) * (theta1 - theta0);
        [radius * th.cos(), radius * th.sin()]
    })
}

pub(super) fn arc_xy(
    radius: f64,
    theta0: f64,
    theta1: f64,
    min_steps: usize,
) -> (Vec<f64>, Vec<f64>) {
    arc_points(radius, theta0, theta1, min_steps, 0.04)
        .map(|[x, y]| (x, y))
        .unzip()
}

pub(super) fn annular_wedge_polygon(
    r_inner: f64,
    r_outer: f64,
    theta0: f64,
    theta1: f64,
    min_steps: usize,
) -> Vec<[f64; 2]> {
    let min_s = min_steps.max(4);
    arc_points(r_outer, theta0, theta1, min_s, 0.05)
        .chain(arc_points(r_inner, theta1, theta0, min_s, 0.05))
        .collect()
}

/// Convert a polar angle (radians) to an upright radial `(TextAlign, rotation_deg)` pair.
///
/// Left-hemisphere angles `(90°, 270°)` flip cleanly by 180° (`deg - 180°`) with `TextAlign::Right`
/// so tip labels always read upright in `[-90°, 90°]` and grow radially outward from branch tips.
pub(super) fn radial_text_alignment(theta_rad: f64) -> (TextAlign, f64) {
    if !theta_rad.is_finite() {
        return (TextAlign::Left, 0.0);
    }
    // Plotato `rotation_deg` is clockwise in screen Y-down coordinates (matching SVG `rotate`).
    let deg = theta_rad.to_degrees().rem_euclid(360.0);
    if deg > 90.0 && deg < 270.0 {
        // Left hemisphere: anchor right edge at tip, point radially outward.
        (TextAlign::Right, 180.0 - deg)
    } else {
        // Right hemisphere: anchor left edge at tip, point radially outward.
        let rot = if deg >= 270.0 { 360.0 - deg } else { -deg };
        (TextAlign::Left, rot)
    }
}

pub(super) fn wrap_upright_deg(deg: f64) -> f64 {
    let mut r = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if r > 90.0 {
        r -= 180.0;
    } else if r < -90.0 {
        r += 180.0;
    }
    r
}

pub(super) fn emit_curved_arc_label(
    p: &mut PhyloPainter<'_>,
    text: &str,
    r_lbl: f64,
    th_mid: f64,
    color: Color,
    fs: f64,
) {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return;
    }
    // Convert glyph widths (pt) into angular steps around `r_lbl`.
    // Use generous tracking (~1.06x) so bold letters follow the arc cleanly without touching.
    let pt_per_unit = 128.0_f64;
    let adv_rads: Vec<f64> = chars
        .iter()
        .map(|&ch| {
            let s = ch.to_string();
            let w_pt = if ch.is_whitespace() {
                fs * 0.36
            } else {
                estimate_text_size(&s, fs, true).0.max(fs * 0.30)
            };
            (w_pt * 1.06) / (r_lbl.max(0.25) * pt_per_unit)
        })
        .collect();
    let total_span: f64 = adv_rads.iter().sum();
    // Upper hemisphere reads clockwise (decreasing theta); lower hemisphere reads CCW (increasing theta).
    let upper = th_mid.sin() >= 0.0;
    let mut cursor = if upper {
        th_mid + 0.5 * total_span
    } else {
        th_mid - 0.5 * total_span
    };

    for (ch, step_rad) in chars.into_iter().zip(adv_rads) {
        let th_ch = if upper {
            cursor - 0.5 * step_rad
        } else {
            cursor + 0.5 * step_rad
        };
        cursor = if upper {
            cursor - step_rad
        } else {
            cursor + step_rad
        };
        if ch.is_whitespace() {
            continue;
        }
        let th_deg = th_ch.to_degrees();
        // Tangent CW rotation in screen Y-down coordinates:
        // upper (CW walk): 90 - th_deg; lower (CCW walk): 270 - th_deg.
        let raw_rot = if upper { 90.0 - th_deg } else { 270.0 - th_deg };
        let rot_deg = wrap_upright_deg(raw_rot);
        let ann = p.label(
            ch.to_string(),
            (r_lbl * th_ch.cos(), r_lbl * th_ch.sin()),
            color,
            fs,
            TextAlign::Center,
            TextVAlign::Center,
        );
        ann.font_weight = FontWeight::Bold;
        ann.rotation_deg = rot_deg;
    }
}

pub(super) fn coord_bounds(ids: &[usize], coords: &[f64]) -> (f64, f64) {
    ids.iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &id| {
            let v = coords[id];
            (lo.min(v), hi.max(v))
        })
}

// ===========================================================================
// Tidy layout computation
// ===========================================================================

pub(super) struct ComputedTreeLayout {
    pub(super) ordered_children: Vec<Vec<usize>>,
    pub(super) ordered_leaves: Vec<usize>,
    pub(super) postorder: Vec<usize>,
    pub(super) parent_of: Vec<Option<usize>>,
    pub(super) depth: Vec<f64>,
    pub(super) max_depth: f64,
    pub(super) used_branch_lengths: bool,
    pub(super) descendant_leaves: Vec<Vec<usize>>,
}

pub(super) fn compute_tree_topology_and_depths(
    tree: &PhyloTree,
    cfg: &PhyloConfig,
) -> Result<ComputedTreeLayout, CoreError> {
    let (preorder, parent_of) = tree.dfs_preorder()?;
    let n = tree.nodes.len();
    let mut postorder = preorder.clone();
    postorder.reverse();

    let (mut leaf_counts, mut heights) = (vec![0usize; n], vec![0usize; n]);
    for &u in &postorder {
        let children = &tree.nodes[u].children;
        if children.is_empty() {
            leaf_counts[u] = 1;
        } else {
            for &c in children {
                leaf_counts[u] += leaf_counts[c];
                heights[u] = heights[u].max(heights[c] + 1);
            }
        }
    }

    let mut ordered_children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &u in &preorder {
        let mut kids: Vec<(usize, usize)> =
            tree.nodes[u].children.iter().copied().enumerate().collect();
        if cfg.ladderize {
            kids.sort_by_key(|&(orig_idx, c)| (leaf_counts[c], orig_idx));
        }
        ordered_children[u] = kids.into_iter().map(|(_, c)| c).collect();
    }

    let mut descendant_leaves: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &u in &postorder {
        if ordered_children[u].is_empty() {
            descendant_leaves[u].push(u);
        } else {
            let mut leaves = Vec::with_capacity(leaf_counts[u]);
            for &c in &ordered_children[u] {
                leaves.extend_from_slice(&descendant_leaves[c]);
            }
            descendant_leaves[u] = leaves;
        }
    }
    let ordered_leaves = descendant_leaves[tree.root].clone();

    let pos_bl = |u: usize| {
        tree.nodes[u]
            .branch_length
            .filter(|b| b.is_finite() && *b > 0.0)
            .unwrap_or(0.0)
    };
    let used_branch_lengths = cfg.layout != PhyloLayoutKind::Cladogram
        && cfg.use_branch_lengths
        && preorder.iter().any(|&u| pos_bl(u) > 0.0);

    let mut depth = vec![0.0_f64; n];
    if used_branch_lengths {
        depth[tree.root] = pos_bl(tree.root);
        for &u in &preorder {
            for &c in &ordered_children[u] {
                depth[c] = depth[u] + pos_bl(c);
            }
        }
    } else {
        let max_h = heights[tree.root].max(1) as f64;
        let single_root = ordered_children[tree.root].is_empty();
        for &u in &preorder {
            depth[u] = if single_root {
                1.0
            } else {
                max_h - (heights[u] as f64)
            };
        }
    }

    let max_depth = preorder
        .iter()
        .map(|&u| depth[u])
        .fold(0.0_f64, f64::max)
        .max(1e-9);
    Ok(ComputedTreeLayout {
        ordered_children,
        ordered_leaves,
        postorder,
        parent_of,
        depth,
        max_depth,
        used_branch_lengths,
        descendant_leaves,
    })
}

pub(super) fn resolve_clade_root(
    tree: &PhyloTree,
    name_to_node: &HashMap<&str, usize>,
    hl: &CladeHighlight,
) -> Option<usize> {
    let queries: Vec<&str> = hl
        .node_name_or_tips
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    match queries.as_slice() {
        [] => None,
        [only] => name_to_node.get(only).copied(),
        many => {
            let matched: Vec<usize> = many
                .iter()
                .map(|q| name_to_node.get(q).copied())
                .collect::<Option<_>>()?;
            tree.mrca(&matched)
        }
    }
}

// ===========================================================================
