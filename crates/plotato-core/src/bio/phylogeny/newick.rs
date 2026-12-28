use crate::CoreError;
use plotato_style::Color;
use serde::{Deserialize, Serialize};
use std::fmt::Display;

/// Maximum nesting depth permitted by [`parse_newick`].
pub(super) const MAX_NEWICK_DEPTH: usize = 4096;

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
    pub(super) fn dfs_preorder(&self) -> Result<(Vec<usize>, Vec<Option<usize>>), CoreError> {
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
