//! Pure-Rust Newick parser and phylogenetic tree visualization primitives.
//!
//! All rendering emits standard [`SeriesSpec`], [`PatchSpec`], and [`AnnotationSpec`]
//! nodes into [`AxesSpec`] so SVG, PDF, WGPU, CPU raster, Typst, and interactive HTML
//! backends produce identical geometry:
//! - [`parse_newick`] parses standard Newick strings including quoted labels, escaped
//!   quotes, branch lengths (including scientific notation), internal node bootstrap or
//!   posterior support values (such as `)95:0.12` or `)0.98:0.04`), polytomies, comments,
//!   arbitrary whitespace, and trailing semicolons.
//! - [`apply_phylo_tree`] computes tidy (optionally ladderized) leaf ordering and node
//!   coordinates for [`PhyloLayoutKind::Rectangular`], [`PhyloLayoutKind::Cladogram`],
//!   and [`PhyloLayoutKind::Circular`] trees, renders orthogonal branches or radial arcs
//!   plus spokes, internal support badges, clade highlight boxes or wedges, and crisp
//!   tip labels, and returns `(tip_name, x, y)` coordinates so callers can align tip
//!   heatmaps or bar charts directly beside the tree.

use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesSpec, PatchSpec, SeriesSpec, StepMode};
use crate::ternary::is_dark_theme;
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, SpineVisibility, TextAlign,
    TextVAlign, Theme, estimate_text_size,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::fmt::Display;

/// Maximum nesting depth permitted by [`parse_newick`].
const MAX_NEWICK_DEPTH: usize = 4096;

// ===========================================================================
// Core tree data structures
// ===========================================================================

/// A single node (root, internal split, or terminal tip) in a [`PhyloTree`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhyloNode {
    pub id: usize,
    pub name: Option<String>,
    pub branch_length: Option<f64>,
    pub support: Option<f64>,
    pub children: Vec<usize>,
    pub parent: Option<usize>,
}

impl PhyloNode {
    /// Returns `true` when this node has no children (a terminal tip / leaf).
    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    /// Returns `true` when this node has no parent.
    #[inline]
    pub fn is_root(&self) -> bool {
        self.parent.is_none()
    }
}

/// Arena-indexed rooted phylogenetic tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhyloTree {
    pub nodes: Vec<PhyloNode>,
    pub root: usize,
}

impl PhyloTree {
    /// Convenience alias for [`parse_newick`].
    pub fn from_newick(input: &str) -> Result<Self, CoreError> {
        parse_newick(input)
    }

    /// Validate topology and return `(dfs_preorder, parent_of)` in a single iterative pass.
    fn dfs_preorder(&self) -> Result<(Vec<usize>, Vec<Option<usize>>), CoreError> {
        let n = self.nodes.len();
        if n == 0 {
            return Err(CoreError::InvalidSpec(
                "phylogenetic tree has no nodes".to_string(),
            ));
        }
        if self.root >= n {
            return Err(CoreError::InvalidSpec(format!(
                "phylogenetic tree root index {} is out of bounds for {n} nodes",
                self.root
            )));
        }
        let mut visited = vec![false; n];
        let mut parent_of = vec![None; n];
        let mut preorder = Vec::with_capacity(n);
        let mut stack = vec![self.root];
        while let Some(u) = stack.pop() {
            if visited[u] {
                return Err(CoreError::InvalidSpec(format!(
                    "phylogenetic tree contains a cycle or shared child at node {u}"
                )));
            }
            visited[u] = true;
            preorder.push(u);
            for &c in self.nodes[u].children.iter().rev() {
                if c >= n {
                    return Err(CoreError::InvalidSpec(format!(
                        "phylogenetic tree node {u} references out-of-bounds child {c}"
                    )));
                }
                parent_of[c] = Some(u);
                stack.push(c);
            }
        }
        Ok((preorder, parent_of))
    }

    /// Verify structural invariants: non-empty node arena, valid root index, valid child
    /// references, and acyclic tree topology reachable from `self.root`.
    pub fn validate(&self) -> Result<(), CoreError> {
        self.dfs_preorder().map(|_| ())
    }

    /// Return all reachable leaf node indices in depth-first order.
    pub fn leaf_ids(&self) -> Vec<usize> {
        self.dfs_preorder()
            .map(|(pre, _)| {
                pre.into_iter()
                    .filter(|&u| self.nodes[u].is_leaf())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Return the total number of reachable leaves (tips).
    pub fn leaf_count(&self) -> usize {
        self.dfs_preorder()
            .map(|(pre, _)| pre.into_iter().filter(|&u| self.nodes[u].is_leaf()).count())
            .unwrap_or(0)
    }

    /// Look up the first reachable node whose `name` matches `name` exactly.
    pub fn node_by_name(&self, name: &str) -> Option<usize> {
        let (pre, _) = self.dfs_preorder().ok()?;
        pre.into_iter()
            .find(|&u| self.nodes[u].name.as_deref() == Some(name))
    }

    /// Compute the Most Recent Common Ancestor (MRCA) of a non-empty slice of node IDs.
    ///
    /// Returns `None` if `node_ids` is empty or contains an invalid / unreachable index.
    pub fn mrca(&self, node_ids: &[usize]) -> Option<usize> {
        if node_ids.is_empty() {
            return None;
        }
        let (_, parent_of) = self.dfs_preorder().ok()?;
        let is_reachable =
            |id: usize| id < self.nodes.len() && (id == self.root || parent_of[id].is_some());
        if !node_ids.iter().copied().all(is_reachable) {
            return None;
        }
        let path_to_root = |mut cur: usize| -> Vec<usize> {
            let mut path = Vec::new();
            loop {
                path.push(cur);
                match parent_of[cur] {
                    Some(p) => cur = p,
                    None => break,
                }
            }
            path.reverse();
            path
        };
        let mut common = path_to_root(node_ids[0]);
        for &id in &node_ids[1..] {
            let p = path_to_root(id);
            let k = common.iter().zip(&p).take_while(|(a, b)| a == b).count();
            common.truncate(k);
            if common.is_empty() {
                return None;
            }
        }
        common.last().copied()
    }
}

// ===========================================================================
// Newick parser
// ===========================================================================

#[inline]
fn is_newick_delim(b: u8) -> bool {
    matches!(b, b'(' | b')' | b',' | b':' | b';' | b'[' | b']')
}

struct NewickParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    nodes: Vec<PhyloNode>,
}

impl<'a> NewickParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            nodes: Vec::new(),
        }
    }

    fn err_at(&self, pos: usize, msg: impl Display) -> CoreError {
        CoreError::InvalidSpec(format!("invalid Newick at byte {pos}: {msg}"))
    }

    fn err(&self, msg: impl Display) -> CoreError {
        self.err_at(self.pos, msg)
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    /// Skip ASCII whitespace and Newick `[...]` comments (nested brackets allowed).
    fn skip_ws_and_comments(&mut self) -> Result<(), CoreError> {
        loop {
            while self.peek().is_some_and(|b| b.is_ascii_whitespace()) {
                self.pos += 1;
            }
            if self.peek() != Some(b'[') {
                return Ok(());
            }
            let start = self.pos;
            self.pos += 1;
            let mut depth = 1usize;
            while let Some(b) = self.peek() {
                self.pos += 1;
                if b == b'[' {
                    depth += 1;
                } else if b == b']' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
            }
            if depth != 0 {
                return Err(self.err_at(start, "unterminated '[' comment"));
            }
        }
    }

    /// Parse a single- or double-quoted label.
    fn parse_quoted_label(&mut self, quote: u8) -> Result<String, CoreError> {
        let start = self.pos;
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == quote {
                if self.bytes.get(self.pos + 1) == Some(&quote) {
                    out.push(quote as char);
                    self.pos += 2;
                    continue;
                }
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\'
                && let Some(&next) = self.bytes.get(self.pos + 1)
                && (next == quote || next == b'\\')
            {
                out.push(next as char);
                self.pos += 2;
                continue;
            }
            let ch = self.src[self.pos..]
                .chars()
                .next()
                .ok_or_else(|| self.err("invalid UTF-8"))?;
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err(self.err_at(start, "unterminated quoted label"))
    }

    /// Parse an optional node label. Returns `Ok(Some((text, was_quoted)))` or `Ok(None)`.
    fn parse_label(&mut self) -> Result<Option<(String, bool)>, CoreError> {
        self.skip_ws_and_comments()?;
        let Some(b) = self.peek() else {
            return Ok(None);
        };
        if is_newick_delim(b) {
            return Ok(None);
        }
        if b == b'\'' || b == b'"' {
            return Ok(Some((self.parse_quoted_label(b)?, true)));
        }
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_whitespace() || is_newick_delim(c) {
                break;
            }
            if c == b'\'' || c == b'"' {
                return Err(self.err("unexpected quote inside unquoted label"));
            }
            self.pos += 1;
        }
        let raw = &self.src[start..self.pos];
        if raw.chars().any(char::is_whitespace) {
            return Err(self.err_at(start, "unquoted label cannot contain whitespace"));
        }
        Ok((!raw.is_empty()).then(|| (raw.to_string(), false)))
    }

    /// Parse an optional `:branch_length` clause.
    fn parse_branch_length(&mut self) -> Result<Option<f64>, CoreError> {
        self.skip_ws_and_comments()?;
        if self.peek() != Some(b':') {
            return Ok(None);
        }
        self.pos += 1;
        self.skip_ws_and_comments()?;
        let start = self.pos;
        while self.peek().is_some_and(|c| !is_newick_delim(c)) {
            self.pos += 1;
        }
        let token = self.src[start..self.pos].trim();
        if token.is_empty() {
            return Err(self.err_at(start, "expected numeric branch length after ':'"));
        }
        let val = token
            .parse::<f64>()
            .map_err(|_| self.err_at(start, format!("invalid branch length {token:?}")))?;
        if !val.is_finite() {
            return Err(self.err_at(
                start,
                format!("branch length must be finite, got {token:?}"),
            ));
        }
        if val < 0.0 {
            return Err(self.err_at(
                start,
                format!("branch length must be non-negative, got {token:?}"),
            ));
        }
        Ok(Some(if val == 0.0 { 0.0 } else { val }))
    }

    fn alloc_node(&mut self, parent: Option<usize>) -> usize {
        let id = self.nodes.len();
        self.nodes.push(PhyloNode {
            id,
            name: None,
            branch_length: None,
            support: None,
            children: Vec::new(),
            parent,
        });
        id
    }

    fn parse_node_suffix(&mut self, id: usize, is_internal: bool) -> Result<(), CoreError> {
        let label = self.parse_label()?;
        let branch_length = self.parse_branch_length()?;

        if !is_internal && label.is_none() && branch_length.is_none() {
            return Err(self.err("expected a taxon label, branch length, or '(' to start a clade"));
        }
        self.skip_ws_and_comments()?;
        if self.peek() == Some(b':') {
            return Err(self.err("unexpected extra ':' after branch length"));
        }

        if let Some((text, was_quoted)) = label {
            if is_internal
                && !was_quoted
                && let Ok(val) = text.parse::<f64>()
                && val.is_finite()
                && val >= 0.0
            {
                self.nodes[id].support = Some(val);
            } else {
                self.nodes[id].name = Some(text);
            }
        }
        self.nodes[id].branch_length = branch_length;
        Ok(())
    }

    /// Iteratively parse a full Newick tree using an explicit heap stack so deeply
    /// nested trees up to [`MAX_NEWICK_DEPTH`] never overflow the call stack.
    fn parse_tree(&mut self) -> Result<usize, CoreError> {
        let mut open_parents: Vec<usize> = Vec::new();
        loop {
            if open_parents.len() > MAX_NEWICK_DEPTH {
                return Err(self.err(format!(
                    "tree exceeds maximum nesting depth of {MAX_NEWICK_DEPTH}"
                )));
            }
            self.skip_ws_and_comments()?;
            let Some(b) = self.peek() else {
                return Err(self.err("unexpected end of input while expecting a node"));
            };

            let id = self.alloc_node(open_parents.last().copied());
            if b == b'(' {
                self.pos += 1;
                self.skip_ws_and_comments()?;
                if self.peek() == Some(b')') {
                    return Err(self.err("empty parentheses '()' are not a valid clade"));
                }
                open_parents.push(id);
                continue;
            }

            self.parse_node_suffix(id, false)?;
            let mut finished_id = id;
            loop {
                let Some(&parent_id) = open_parents.last() else {
                    return Ok(finished_id);
                };
                self.nodes[parent_id].children.push(finished_id);
                self.skip_ws_and_comments()?;
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                        break;
                    }
                    Some(b')') => {
                        self.pos += 1;
                        let closed_id = open_parents
                            .pop()
                            .ok_or_else(|| self.err("unmatched ')' in Newick tree"))?;
                        self.parse_node_suffix(closed_id, true)?;
                        finished_id = closed_id;
                    }
                    Some(other) => {
                        return Err(self.err(format!(
                            "expected ',' or ')' after child node, found '{}'",
                            other as char
                        )));
                    }
                    None => {
                        return Err(self.err("unclosed '('; expected ')' before end of input"));
                    }
                }
            }
        }
    }
}

/// Parse a Newick-format phylogenetic tree into a [`PhyloTree`].
///
/// Supports:
/// - Quoted labels (`'Homo sapiens'`, `"Pan troglodytes"`, doubled-quote escapes `''` / `""`,
///   and backslash escapes `\'` / `\"` / `\\`).
/// - Branch lengths (`:0.12`, `:1.5e-3`).
/// - Internal node bootstrap or posterior support values (`)95:0.12`, `)0.98:0.05`).
/// - Named internal clades (`)Primates:0.2`) and quoted numeric internal names (`)'95':0.1`).
/// - Arbitrary polytomies (`(A,B,C,D);`).
/// - Newick `[...]` comments, arbitrary whitespace, and optional trailing `;`.
///
/// Returns an informative [`CoreError::InvalidSpec`] on empty or malformed input.
pub fn parse_newick(input: &str) -> Result<PhyloTree, CoreError> {
    let mut parser = NewickParser::new(input);
    parser.skip_ws_and_comments()?;
    if parser.peek().is_none() {
        return Err(CoreError::InvalidSpec(
            "empty Newick string: expected a phylogenetic tree".to_string(),
        ));
    }
    if parser.peek() == Some(b';') {
        return Err(parser.err("unexpected ';' before any tree content"));
    }

    let root = parser.parse_tree()?;
    parser.skip_ws_and_comments()?;

    if parser.peek() == Some(b';') {
        parser.pos += 1;
        parser.skip_ws_and_comments()?;
    }

    if let Some(extra) = parser.peek() {
        return Err(parser.err(format!(
            "unexpected trailing character '{}' after tree end",
            extra as char
        )));
    }

    let tree = PhyloTree {
        nodes: parser.nodes,
        root,
    };
    tree.validate()?;
    Ok(tree)
}

// ===========================================================================
// Layout & visualization configuration
// ===========================================================================

/// Phylogenetic tree geometry layout style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PhyloLayoutKind {
    /// Horizontal phylogram with orthogonal branches scaled by branch lengths.
    #[default]
    Rectangular,
    /// Horizontal cladogram with orthogonal branches and all tips aligned at equal depth.
    Cladogram,
    /// Circular / radial phylogram with concentric arcs and radial spokes.
    Circular,
}

impl PhyloLayoutKind {
    /// Parse a layout kind from a human-friendly name.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "rectangular" | "rect" | "phylogram" | "phylo" => Ok(Self::Rectangular),
            "cladogram" | "clado" => Ok(Self::Cladogram),
            "circular" | "radial" | "fan" | "polar" => Ok(Self::Circular),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid phylogenetic layout {other:?}; expected 'rectangular', 'cladogram', or 'circular'"
            ))),
        }
    }
}

/// Visual highlight region covering a target clade (identified either by an internal
/// clade name or by one or more descendant tip names whose MRCA defines the clade).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CladeHighlight {
    pub node_name_or_tips: Vec<String>,
    pub color: Color,
    pub label: Option<String>,
}

impl CladeHighlight {
    /// Create a clade highlight without a text label.
    pub fn new(node_name_or_tips: Vec<String>, color: Color) -> Self {
        Self {
            node_name_or_tips,
            color,
            label: None,
        }
    }

    /// Attach a clade label to this highlight.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        if !s.trim().is_empty() {
            self.label = Some(s);
        }
        self
    }
}

/// Configuration for [`apply_phylo_tree`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhyloConfig {
    /// Tree geometry mode (default: [`PhyloLayoutKind::Rectangular`]).
    pub layout: PhyloLayoutKind,
    /// Sort children at each internal node by ascending subtree leaf count (default: `true`).
    pub ladderize: bool,
    /// Use branch lengths when present in `Rectangular` and `Circular` modes (default: `true`).
    pub use_branch_lengths: bool,
    /// Branch stroke color (`None` uses theme-aware foreground contrast).
    pub branch_color: Option<Color>,
    /// Branch line width in pt (default: `1.25`).
    pub branch_width: f64,
    /// Whether to draw tip labels (default: `true`).
    pub show_tip_labels: bool,
    /// Tip label font size in pt (default: `8.5`).
    pub tip_fontsize: f64,
    /// Tip label text color (`None` uses theme-aware text color).
    pub tip_color: Option<Color>,
    /// Whether to draw internal node bootstrap / posterior support badges (default: `true`).
    pub show_support: bool,
    /// Minimum support threshold required to draw a support badge (default: `0.0`,
    /// supporting both `0..=1` posterior probabilities and `0..=100` bootstrap percentages).
    pub min_support: f64,
    /// Font size in pt for internal support badges (default: `6.8`).
    pub support_fontsize: f64,
    /// Text color for support badges (`None` uses theme-aware muted contrast).
    pub support_color: Option<Color>,
    /// Clade highlight boxes (`Rectangular`/`Cladogram`) or wedges (`Circular`).
    pub clade_highlights: Vec<CladeHighlight>,
    /// Fill opacity for clade highlight boxes/wedges in `[0.0, 1.0]` (default: `0.18`).
    pub highlight_alpha: f32,
    /// Align tip labels to the outermost tree depth with dotted leader lines (default: `false`).
    pub align_tip_labels: bool,
    /// Show a branch-length scale bar in `Rectangular` mode when branch lengths are used (default: `true`).
    pub show_scale_bar: bool,
    /// Starting angle in degrees for `Circular` mode (default: `90.0` = 12 o'clock, clockwise).
    pub circular_start_deg: f64,
    /// Total angular sweep in degrees for `Circular` mode (default: `345.0`, clamped to `(10.0, 360.0]`).
    pub circular_span_deg: f64,
    /// Inner root radius in `[0.0, 0.5]` for `Circular` mode (default: `0.06`, outer tip radius `1.0`).
    pub circular_inner_radius: f64,
    /// Base z-order for branch lines (default: `4`).
    pub zorder: i32,
}

impl Default for PhyloConfig {
    fn default() -> Self {
        Self {
            layout: PhyloLayoutKind::Rectangular,
            ladderize: true,
            use_branch_lengths: true,
            branch_color: None,
            branch_width: 1.25,
            show_tip_labels: true,
            tip_fontsize: 8.5,
            tip_color: None,
            show_support: true,
            min_support: 0.0,
            support_fontsize: 6.8,
            support_color: None,
            clade_highlights: Vec::new(),
            highlight_alpha: 0.18,
            align_tip_labels: false,
            show_scale_bar: true,
            circular_start_deg: 90.0,
            circular_span_deg: 345.0,
            circular_inner_radius: 0.06,
            zorder: 4,
        }
    }
}

// ===========================================================================
// Formatting & geometry helpers
// ===========================================================================

#[inline]
fn pick_rgb(dark: bool, dark_rgb: [u8; 3], light_rgb: [u8; 3]) -> Color {
    let [r, g, b] = if dark { dark_rgb } else { light_rgb };
    Color::from_srgb_u8(r, g, b)
}

#[inline]
fn finite_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn finite_pos_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        fallback
    }
}

fn trim_decimal(s: String) -> String {
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn format_support(val: f64) -> String {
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

fn format_compact_length(val: f64) -> String {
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

fn nice_scale_bar_length(max_depth: f64) -> f64 {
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

struct PhyloPainter<'a> {
    ax: &'a mut AxesSpec,
    cfg: &'a PhyloConfig,
    branch_color: Color,
    tip_color: Color,
    support_color: Color,
    bg: Color,
    tip_fs: f64,
    support_fs: f64,
    min_support: f64,
    hl_alpha: f32,
}

impl<'a> PhyloPainter<'a> {
    fn new(ax: &'a mut AxesSpec, cfg: &'a PhyloConfig, theme: &Theme) -> Self {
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
    fn line(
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

    fn branch(&mut self, x: Vec<f64>, y: Vec<f64>) {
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

    fn leader(&mut self, x: Vec<f64>, y: Vec<f64>) {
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

    fn accent(&mut self, x: Vec<f64>, y: Vec<f64>, color: Color) {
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

    fn label(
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
    fn support_badges(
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

    fn finish_axes(&mut self, xlim: (f64, f64), ylim: (f64, f64), aspect: Option<f64>) {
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

fn arc_points(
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

fn arc_xy(radius: f64, theta0: f64, theta1: f64, min_steps: usize) -> (Vec<f64>, Vec<f64>) {
    arc_points(radius, theta0, theta1, min_steps, 0.04)
        .map(|[x, y]| (x, y))
        .unzip()
}

fn annular_wedge_polygon(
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
fn radial_text_alignment(theta_rad: f64) -> (TextAlign, f64) {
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

fn wrap_upright_deg(deg: f64) -> f64 {
    let mut r = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if r > 90.0 {
        r -= 180.0;
    } else if r < -90.0 {
        r += 180.0;
    }
    r
}

fn emit_curved_arc_label(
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

fn coord_bounds(ids: &[usize], coords: &[f64]) -> (f64, f64) {
    ids.iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &id| {
            let v = coords[id];
            (lo.min(v), hi.max(v))
        })
}

// ===========================================================================
// Tidy layout computation
// ===========================================================================

struct ComputedTreeLayout {
    ordered_children: Vec<Vec<usize>>,
    ordered_leaves: Vec<usize>,
    postorder: Vec<usize>,
    parent_of: Vec<Option<usize>>,
    depth: Vec<f64>,
    max_depth: f64,
    used_branch_lengths: bool,
    descendant_leaves: Vec<Vec<usize>>,
}

fn compute_tree_topology_and_depths(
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

fn resolve_clade_root(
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
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::FigureSpec;

    fn make_axes() -> (AxesSpec, Theme) {
        let fig = FigureSpec::subplots(1, 1);
        let theme = fig.theme.clone();
        (fig.axes.into_iter().next().unwrap(), theme)
    }

    #[test]
    fn parse_nested_newick_with_branch_lengths() {
        let nwk = "((Human:0.12, Chimp:0.10):0.08, (Gorilla:0.14, Orangutan:0.25):0.05);";
        let tree = parse_newick(nwk).expect("valid nested Newick");
        assert_eq!(tree.leaf_count(), 4);
        assert_eq!(tree.nodes[tree.root].children.len(), 2);
        assert!(tree.nodes[tree.root].parent.is_none());

        let human_id = tree.node_by_name("Human").expect("Human tip");
        assert!(tree.nodes[human_id].is_leaf());
        assert!((tree.nodes[human_id].branch_length.unwrap() - 0.12).abs() < 1e-12);
        let parent_id = tree.nodes[human_id].parent.expect("parent of Human");
        assert!((tree.nodes[parent_id].branch_length.unwrap() - 0.08).abs() < 1e-12);
    }

    #[test]
    fn parse_polytomy_and_scientific_notation() {
        let nwk = "(A:1e-3, B:2.5E-2, C:0.04, (D:0.01, E:0.02, F:0.03):0.05);";
        let tree = parse_newick(nwk).expect("valid polytomy");
        assert_eq!(tree.nodes[tree.root].children.len(), 4);
        assert_eq!(tree.leaf_count(), 6);

        let a_id = tree.node_by_name("A").unwrap();
        assert!((tree.nodes[a_id].branch_length.unwrap() - 1e-3).abs() < 1e-12);

        let d_id = tree.node_by_name("D").unwrap();
        let inner = tree.nodes[d_id].parent.unwrap();
        assert_eq!(tree.nodes[inner].children.len(), 3);
    }

    #[test]
    fn parse_bootstrap_support_and_named_internal_clades() {
        let nwk = "((A:0.1,B:0.2)95:0.12, (C:0.15,D:0.18)0.92:0.09, (E:0.1,F:0.1)CladeX:0.05)100;";
        let tree = parse_newick(nwk).expect("valid bootstrap Newick");
        assert_eq!(tree.nodes[tree.root].support, Some(100.0));
        assert!(tree.nodes[tree.root].name.is_none());

        let a_parent = tree.nodes[tree.node_by_name("A").unwrap()].parent.unwrap();
        assert_eq!(tree.nodes[a_parent].support, Some(95.0));
        assert!((tree.nodes[a_parent].branch_length.unwrap() - 0.12).abs() < 1e-12);

        let c_parent = tree.nodes[tree.node_by_name("C").unwrap()].parent.unwrap();
        assert!((tree.nodes[c_parent].support.unwrap() - 0.92).abs() < 1e-12);

        let clade_x = tree.node_by_name("CladeX").expect("named internal clade");
        assert!(!tree.nodes[clade_x].is_leaf());
        assert!(tree.nodes[clade_x].support.is_none());
    }

    #[test]
    fn parse_quoted_labels_comments_whitespace_and_numeric_leaves() {
        let nwk = "  \n [root comment] ( 'Homo sapiens' : 0.12 , 'Pan ''chimp'' troglodytes' : 0.10 , \"Gorilla gorilla\" : 0.15 , 42 : 0.20 ) '95' : 0.05 ; \n ";
        let tree = parse_newick(nwk).expect("valid quoted Newick");
        assert!(tree.node_by_name("Homo sapiens").is_some());
        assert!(tree.node_by_name("Pan 'chimp' troglodytes").is_some());
        assert!(tree.node_by_name("Gorilla gorilla").is_some());

        // Numeric leaf label stays a leaf name (never bootstrap support).
        let leaf_42 = tree.node_by_name("42").expect("numeric leaf name");
        assert!(tree.nodes[leaf_42].is_leaf());
        assert!(tree.nodes[leaf_42].support.is_none());

        // Quoted numeric internal label stays an explicit clade name.
        assert_eq!(tree.nodes[tree.root].name.as_deref(), Some("95"));
        assert!(tree.nodes[tree.root].support.is_none());

        // Optional trailing semicolon works too.
        let no_semi = parse_newick("(A:0.1, B:0.2)").expect("optional semicolon");
        assert_eq!(no_semi.leaf_count(), 2);
    }

    #[test]
    fn parse_newick_rejects_malformed_inputs() {
        let bad_cases = [
            "",
            "   \t\n ",
            ";",
            "();",
            "(A,B;",
            "(A,B));",
            "A,B;",
            "(A,,B);",
            "(A,);",
            "(,A);",
            "('unclosed:0.1,B:0.2);",
            "(\"unclosed:0.1,B:0.2);",
            "(A:abc,B:0.2);",
            "(A:,B:0.2);",
            "(A:NaN,B:0.2);",
            "(A:inf,B:0.2);",
            "(A:0.1:0.2,B:0.3);",
            "(A,B);(C,D);",
            "(A,B) [unclosed comment;",
        ];
        for bad in bad_cases {
            let res = parse_newick(bad);
            assert!(
                res.is_err(),
                "expected error for malformed Newick {bad:?}, got {res:?}"
            );
        }
    }

    #[test]
    fn apply_rectangular_layout_with_support_and_highlights() {
        let nwk = "((A:0.2, B:0.3)95:0.25, ((C:0.15, D:0.20)40:0.15, E:0.35)88:0.20);";
        let tree = parse_newick(nwk).unwrap();
        let (mut ax, theme) = make_axes();

        let cfg = PhyloConfig {
            layout: PhyloLayoutKind::Rectangular,
            min_support: 70.0,
            clade_highlights: vec![
                CladeHighlight::new(
                    vec!["C".to_string(), "D".to_string(), "E".to_string()],
                    Color::from_srgb_u8(0x2a, 0x9d, 0x8f),
                )
                .with_label("Clade II"),
            ],
            ..PhyloConfig::default()
        };

        let tips = apply_phylo_tree(&mut ax, &tree, &cfg, &theme).expect("rectangular layout");
        assert_eq!(tips.len(), 5);
        ax.validate().expect("axes valid");

        // All tip y-coordinates should be distinct integers in 0..5.
        let mut ys: Vec<i64> = tips.iter().map(|(_, _, y)| y.round() as i64).collect();
        ys.sort_unstable();
        assert_eq!(ys, vec![0, 1, 2, 3, 4]);

        // Tip x-coordinates reflect cumulative branch lengths.
        let tip_map: HashMap<&str, (f64, f64)> = tips
            .iter()
            .map(|(n, x, y)| (n.as_str(), (*x, *y)))
            .collect();
        assert!((tip_map["A"].0 - 0.45).abs() < 1e-9);
        assert!((tip_map["B"].0 - 0.55).abs() < 1e-9);
        assert!((tip_map["D"].0 - 0.55).abs() < 1e-9);
        assert!((tip_map["E"].0 - 0.55).abs() < 1e-9);

        // Support badges: 95 and 88 >= 70.0 should appear; 40 < 70.0 should NOT appear.
        let ann_texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
        assert!(ann_texts.contains(&"95"));
        assert!(ann_texts.contains(&"88"));
        assert!(!ann_texts.contains(&"40"));
        assert!(ann_texts.contains(&"Clade II"));

        // Clade highlight emitted a Rect patch.
        assert!(
            ax.patches
                .iter()
                .any(|p| matches!(p, PatchSpec::Rect { .. })),
            "expected rectangular clade highlight patch"
        );

        // Zero NaNs anywhere: JSON serialization round-trips cleanly.
        let json = serde_json::to_string(&ax).expect("serialize axes");
        let _roundtrip: AxesSpec = serde_json::from_str(&json).expect("deserialize axes");
    }

    #[test]
    fn apply_cladogram_aligns_all_tips_at_equal_depth() {
        let nwk = "((A:0.05, (B:0.1, C:0.9)92:0.2)85:0.1, D:0.2);";
        let tree = parse_newick(nwk).unwrap();
        let (mut ax, theme) = make_axes();

        let cfg = PhyloConfig {
            layout: PhyloLayoutKind::Cladogram,
            ladderize: false,
            ..PhyloConfig::default()
        };

        let tips = apply_phylo_tree(&mut ax, &tree, &cfg, &theme).expect("cladogram layout");
        assert_eq!(tips.len(), 4);
        ax.validate().expect("axes valid");

        // All tips share the exact same x coordinate (depth = tree height = 3.0).
        let first_x = tips[0].1;
        assert!((first_x - 3.0).abs() < 1e-9);
        for (name, x, _) in &tips {
            assert!(
                (x - first_x).abs() < 1e-9,
                "cladogram tip {name} has x={x}, expected {first_x}"
            );
        }

        // With ladderize=false, leaf order matches Newick order top-to-bottom.
        let names: Vec<&str> = tips.iter().map(|(n, _, _)| n.as_str()).collect();
        assert_eq!(names, vec!["A", "B", "C", "D"]);
    }

    #[test]
    fn apply_circular_layout_emits_arcs_spokes_wedges_and_upright_labels() {
        let nwk = "((A:0.3, B:0.3)98:0.2, (C:0.25, D:0.35)91:0.2, (E:0.4, F:0.4)85:0.1);";
        let tree = parse_newick(nwk).unwrap();
        let (mut ax, theme) = make_axes();

        let cfg = PhyloConfig {
            layout: PhyloLayoutKind::Circular,
            clade_highlights: vec![
                CladeHighlight::new(
                    vec!["A".to_string(), "B".to_string()],
                    Color::from_srgb_u8(0xe7, 0x6f, 0x51),
                )
                .with_label("Group 1"),
            ],
            ..PhyloConfig::default()
        };

        let tips = apply_phylo_tree(&mut ax, &tree, &cfg, &theme).expect("circular layout");
        assert_eq!(tips.len(), 6);
        ax.validate().expect("axes valid");
        assert_eq!(ax.config.aspect, Some(1.0));

        // Tips lie at positive radii <= 1.0.
        for (name, x, y) in &tips {
            let r = x.hypot(*y);
            assert!(
                r > 0.1 && r <= 1.0 + 1e-9,
                "circular tip {name} radius {r} out of expected range"
            );
        }

        // Clade highlight emitted a Polygon wedge.
        assert!(
            ax.patches
                .iter()
                .any(|p| matches!(p, PatchSpec::Polygon { .. })),
            "expected circular wedge Polygon patch"
        );

        // Multi-point concentric arcs were emitted alongside radial spokes.
        let has_arc = ax.series.iter().any(|s| match s {
            SeriesSpec::Line { x, .. } => x.len() >= 8,
            _ => false,
        });
        assert!(has_arc, "expected smooth sampled circular arcs");

        // All tip label rotations remain upright in [-90, 90] degrees.
        for ann in &ax.annotations {
            assert!(
                (-90.0..=90.0).contains(&ann.rotation_deg),
                "label {:?} rotation {} outside upright range [-90, 90]",
                ann.text,
                ann.rotation_deg
            );
        }
    }

    #[test]
    fn handles_single_leaf_branchless_and_invalid_inputs_gracefully() {
        let single = parse_newick("SoloTaxon;").unwrap();
        for layout in [
            PhyloLayoutKind::Rectangular,
            PhyloLayoutKind::Cladogram,
            PhyloLayoutKind::Circular,
        ] {
            let (mut ax, theme) = make_axes();
            let cfg = PhyloConfig {
                layout,
                ..PhyloConfig::default()
            };
            let tips = apply_phylo_tree(&mut ax, &single, &cfg, &theme).unwrap();
            assert_eq!(tips.len(), 1);
            assert_eq!(tips[0].0, "SoloTaxon");
            assert!(tips[0].1.is_finite() && tips[0].2.is_finite());
            ax.validate().unwrap();
        }

        // Non-finite or invalid branch_width returns an informative error.
        let (mut ax, theme) = make_axes();
        let bad_cfg = PhyloConfig {
            branch_width: f64::NAN,
            ..PhyloConfig::default()
        };
        assert!(apply_phylo_tree(&mut ax, &single, &bad_cfg, &theme).is_err());

        // Manually constructed tree with cycle fails validation cleanly.
        let cyclic = PhyloTree {
            nodes: vec![
                PhyloNode {
                    id: 0,
                    name: None,
                    branch_length: None,
                    support: None,
                    children: vec![1],
                    parent: None,
                },
                PhyloNode {
                    id: 1,
                    name: None,
                    branch_length: None,
                    support: None,
                    children: vec![0],
                    parent: Some(0),
                },
            ],
            root: 0,
        };
        assert!(apply_phylo_tree(&mut ax, &cyclic, &PhyloConfig::default(), &theme).is_err());
    }

    #[test]
    fn clade_highlight_by_named_internal_node_and_aligned_leaders() {
        let nwk = "((Alpha:0.1, Beta:0.4)CladeA:0.2, (Gamma:0.25, Delta:0.3)CladeB:0.15);";
        let tree = parse_newick(nwk).unwrap();
        let (mut ax, theme) = make_axes();

        assert_eq!(
            PhyloLayoutKind::from_name("rectangular").unwrap(),
            PhyloLayoutKind::Rectangular
        );
        assert_eq!(
            PhyloLayoutKind::from_name("cladogram").unwrap(),
            PhyloLayoutKind::Cladogram
        );
        assert_eq!(
            PhyloLayoutKind::from_name("circular").unwrap(),
            PhyloLayoutKind::Circular
        );
        assert!(PhyloLayoutKind::from_name("unknown").is_err());

        let cfg = PhyloConfig {
            layout: PhyloLayoutKind::Rectangular,
            align_tip_labels: true,
            clade_highlights: vec![CladeHighlight::new(
                vec!["CladeA".to_string()],
                Color::from_srgb_u8(0x3a, 0x86, 0xff),
            )],
            ..PhyloConfig::default()
        };

        let tips = apply_phylo_tree(&mut ax, &tree, &cfg, &theme).unwrap();
        assert_eq!(tips.len(), 4);
        assert_eq!(ax.patches.len(), 1);
        assert!(
            ax.series.iter().any(|s| matches!(
                s,
                SeriesSpec::Line {
                    linestyle: LineStyle::Dotted,
                    ..
                }
            )),
            "expected dotted tip alignment leader lines"
        );
        ax.validate().unwrap();
    }

    #[test]
    fn radial_text_alignment_keeps_all_angles_upright_including_270_deg() {
        // Screen Y-down CW rotation convention (matching SVG `rotate`).
        let cases = [
            (0.0_f64, TextAlign::Left, 0.0_f64),
            (45.0, TextAlign::Left, -45.0),
            (90.0, TextAlign::Left, -90.0),
            (135.0, TextAlign::Right, 45.0),
            (180.0, TextAlign::Right, 0.0),
            (225.0, TextAlign::Right, -45.0),
            (270.0, TextAlign::Left, 90.0),
            (-90.0, TextAlign::Left, 90.0),
            (315.0, TextAlign::Left, 45.0),
            (360.0, TextAlign::Left, 0.0),
        ];
        for (deg, expected_align, expected_rot) in cases {
            let (align, rot) = radial_text_alignment(deg.to_radians());
            assert_eq!(align, expected_align, "wrong align at {deg} deg");
            assert!(
                (rot - expected_rot).abs() < 1e-9,
                "wrong rotation at {deg} deg: got {rot}, expected {expected_rot}"
            );
            assert!(
                (-90.0..=90.0).contains(&rot),
                "rotation {rot} at {deg} deg outside [-90, 90]"
            );
        }

        // Tiny negative angle that rem_euclid maps to 360.0 stays upright at 0.0.
        let (align_eps, rot_eps) = radial_text_alignment(-1e-18_f64);
        assert_eq!(align_eps, TextAlign::Left);
        assert!((-90.0..=90.0).contains(&rot_eps));

        // Non-finite input falls back cleanly.
        assert_eq!(radial_text_alignment(f64::NAN), (TextAlign::Left, 0.0));

        // End-to-end circular layouts where tips and clade labels land exactly on 270 deg.
        let tree4 = parse_newick("((A:0.2, B:0.2):0.2, (C:0.2, D:0.2):0.2);").unwrap();
        let (mut ax4, theme4) = make_axes();
        let cfg4 = PhyloConfig {
            layout: PhyloLayoutKind::Circular,
            ladderize: false,
            circular_start_deg: 90.0,
            circular_span_deg: 360.0,
            clade_highlights: vec![
                CladeHighlight::new(vec!["C".to_string()], Color::from_srgb_u8(0x2a, 0x9d, 0x8f))
                    .with_label("SouthClade"),
            ],
            ..PhyloConfig::default()
        };
        apply_phylo_tree(&mut ax4, &tree4, &cfg4, &theme4).unwrap();
        ax4.validate().unwrap();
        let c_ann = ax4
            .annotations
            .iter()
            .find(|a| a.text == "C" && a.font_weight != FontWeight::Bold)
            .unwrap();
        assert_eq!(c_ann.align, TextAlign::Left);
        assert!((c_ann.rotation_deg - 90.0).abs() < 1e-9);
        // Curved clade label emits per-character upright glyphs along the outer arc.
        let curved_chars: String = ax4
            .annotations
            .iter()
            .filter(|a| a.font_weight == FontWeight::Bold)
            .map(|a| a.text.as_str())
            .collect();
        assert_eq!(curved_chars, "SouthClade");
        for ann in &ax4.annotations {
            assert!(
                (-90.0..=90.0).contains(&ann.rotation_deg),
                "annotation {:?} rotation {} outside [-90, 90]",
                ann.text,
                ann.rotation_deg
            );
        }

        // 2-leaf 180-deg span starting at 90 deg puts second leaf directly at 270 deg.
        let tree2 = parse_newick("(North:0.3, South:0.3);").unwrap();
        let (mut ax2, theme2) = make_axes();
        let cfg2 = PhyloConfig {
            layout: PhyloLayoutKind::Circular,
            ladderize: false,
            circular_start_deg: 90.0,
            circular_span_deg: 180.0,
            ..PhyloConfig::default()
        };
        apply_phylo_tree(&mut ax2, &tree2, &cfg2, &theme2).unwrap();
        ax2.validate().unwrap();
        let north = ax2.annotations.iter().find(|a| a.text == "North").unwrap();
        let south = ax2.annotations.iter().find(|a| a.text == "South").unwrap();
        assert_eq!(north.align, TextAlign::Left);
        assert!((north.rotation_deg - (-90.0)).abs() < 1e-9);
        assert_eq!(south.align, TextAlign::Left);
        assert!((south.rotation_deg - 90.0).abs() < 1e-9);
    }

    #[test]
    fn parse_deeply_nested_newick_iteratively_on_small_stack() {
        // 256 KiB stack would immediately overflow with recursive parsing at depth 4096.
        let handle = std::thread::Builder::new()
            .name("phylo-deep-newick".to_string())
            .stack_size(256 * 1024)
            .spawn(|| {
                let mut at_limit = String::with_capacity(MAX_NEWICK_DEPTH * 2 + 20);
                for _ in 0..MAX_NEWICK_DEPTH {
                    at_limit.push('(');
                }
                at_limit.push_str("DeepLeaf:0.5");
                for _ in 0..MAX_NEWICK_DEPTH {
                    at_limit.push(')');
                }
                at_limit.push(';');

                let tree = parse_newick(&at_limit).expect("depth == MAX_NEWICK_DEPTH succeeds");
                assert_eq!(tree.nodes.len(), MAX_NEWICK_DEPTH + 1);
                assert_eq!(tree.leaf_count(), 1);
                let leaf = tree.node_by_name("DeepLeaf").expect("DeepLeaf found");
                assert!(tree.nodes[leaf].is_leaf());
                assert!((tree.nodes[leaf].branch_length.unwrap() - 0.5).abs() < 1e-12);

                let over_limit = format!("({at_limit}");
                // Replace trailing ';' with ');' so nesting depth is MAX_NEWICK_DEPTH + 1.
                let over_limit = format!("{});", &over_limit[..over_limit.len() - 1]);
                let err =
                    parse_newick(&over_limit).expect_err("depth == MAX_NEWICK_DEPTH + 1 must fail");
                assert!(
                    err.to_string().contains(&MAX_NEWICK_DEPTH.to_string()),
                    "unexpected error message: {err}"
                );
            })
            .expect("spawn small-stack thread");

        handle.join().expect("small-stack thread should not panic");
    }

    #[test]
    fn parse_newick_lexer_edge_cases_whitespace_escapes_and_negative_lengths() {
        // 1. Unquoted internal whitespace is rejected, while quoted/underscored/trailing spaces work.
        for bad_ws in [
            "(Homo sapiens:0.1, B:0.2);",
            "Homo sapiens;",
            "((A:0.1, B:0.2)Clade One:0.1, C:0.2);",
            "(A\tB:0.1, C:0.2);",
            "(Homo\u{00A0}sapiens:0.1, B:0.2);",
        ] {
            assert!(
                parse_newick(bad_ws).is_err(),
                "expected error for unquoted whitespace in {bad_ws:?}"
            );
        }
        let valid_ws = parse_newick("( Homo_sapiens : 0.1 , 'Homo sapiens' [note] : 0.2 ) ;")
            .expect("quoted spaces, underscores, and token-separating whitespace are valid");
        assert!(valid_ws.node_by_name("Homo_sapiens").is_some());
        assert!(valid_ws.node_by_name("Homo sapiens").is_some());

        // 2. Single-quoted labels support both '' and \' / \\ escapes (matching double quotes).
        let escaped = parse_newick(
            r#"('Pan \'chimp\' troglodytes':0.1, 'dir\\leaf':0.2, 'end\\':0.3, 'Pan ''bonobo''':0.4, "a""b" : 0.5, "a\"b\\c" : 0.6);"#,
        )
        .expect("single- and double-quoted escapes should parse");
        assert!(escaped.node_by_name("Pan 'chimp' troglodytes").is_some());
        assert!(escaped.node_by_name(r"dir\leaf").is_some());
        assert!(escaped.node_by_name(r"end\").is_some());
        assert!(escaped.node_by_name("Pan 'bonobo'").is_some());
        assert!(escaped.node_by_name(r#"a"b"#).is_some());
        assert!(escaped.node_by_name(r#"a"b\c"#).is_some());
        assert!(parse_newick(r"('unterminated\':0.1, B:0.2);").is_err());

        // 3. Negative branch lengths are rejected instead of silently clamped; zero is allowed.
        for bad_neg in [
            "(A:-0.5, B:0.2);",
            "(A:-1e-6, B:0.2);",
            "((A:0.1, B:0.2):-0.05, C:0.3);",
        ] {
            assert!(
                parse_newick(bad_neg).is_err(),
                "expected error for negative branch length in {bad_neg:?}"
            );
        }
        let zero_bl = parse_newick("(A:0.0, B:0);").expect("zero branch lengths are valid");
        assert_eq!(
            zero_bl.nodes[zero_bl.node_by_name("A").unwrap()].branch_length,
            Some(0.0)
        );
        assert_eq!(
            zero_bl.nodes[zero_bl.node_by_name("B").unwrap()].branch_length,
            Some(0.0)
        );
    }

    #[test]
    fn clade_highlight_requires_all_queried_tips_to_match() {
        let nwk = "((Alpha:0.1, Beta:0.2)CladeA:0.15, (Gamma:0.25, Delta:0.3)CladeB:0.1);";
        let tree = parse_newick(nwk).unwrap();
        let (mut ax, theme) = make_axes();

        let cfg = PhyloConfig {
            layout: PhyloLayoutKind::Rectangular,
            clade_highlights: vec![
                // Partially unmatched multi-tip query must be ignored (not fall back to Alpha).
                CladeHighlight::new(
                    vec!["Alpha".to_string(), "TypoTaxon".to_string()],
                    Color::from_srgb_u8(0xe7, 0x6f, 0x51),
                )
                .with_label("PartialInvalid"),
                // Fully matched multi-tip query resolves CladeB cleanly.
                CladeHighlight::new(
                    vec!["Gamma".to_string(), "Delta".to_string()],
                    Color::from_srgb_u8(0x2a, 0x9d, 0x8f),
                )
                .with_label("ValidCladeB"),
            ],
            ..PhyloConfig::default()
        };

        apply_phylo_tree(&mut ax, &tree, &cfg, &theme).unwrap();
        ax.validate().unwrap();

        let rects: Vec<_> = ax
            .patches
            .iter()
            .filter(|p| matches!(p, PatchSpec::Rect { .. }))
            .collect();
        assert_eq!(
            rects.len(),
            1,
            "only fully matched clade highlight should render"
        );

        let ann_texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
        assert!(!ann_texts.contains(&"PartialInvalid"));
        assert!(ann_texts.contains(&"ValidCladeB"));
    }
}
