//! Non-destructive patchwork figure composition engine (`ComposeNode`, `ComposeOptions`,
//! `compose_specs`, `compose_h`, `compose_v`, `compose_grid`).
//!
//! Composes arbitrary nested horizontal (`HStack`) and vertical (`VStack`) trees of
//! [`FigureSpec`] leaves and [`ComposeNode::Empty`] spacers into a single unified,
//! validated [`FigureSpec`] with exact grid LCM/boundary unification, exhaustive ID
//! remapping, colormap collision renaming (including against sibling built-in references),
//! annotation remapping, per-child shared-limit preservation, contrast-safe mixed-theme
//! adaptation, and optional legend collection/deduplication.

use std::collections::{HashMap, HashSet};
use std::ops::{BitOr, Div};

use plotato_style::Theme;

use crate::CoreError;
use crate::scale::ScaleKind;
use crate::spec::{
    AbcConfig, AxesProjection, AxesSpec, FIGURE_SPEC_SCHEMA_VERSION, FigureSpec, GridCell,
    GridSpec, GuideAlign, GuideSpec, GuideTarget, LegendEntry, LegendLocation, SeriesSpec,
    ShareMode, Side, TextMode,
};
use crate::ternary::is_dark_theme;

mod assembly;
mod colormaps;
mod grid;

pub use assembly::compose_specs;
use grid::validate_ratios;

/// Upper bound on unified grid rows or columns produced by composition.
pub const MAX_COMPOSED_GRID_DIM: usize = 256;

/// Recursive composition tree combining [`FigureSpec`] leaves and empty spacers.
#[derive(Debug, Clone, PartialEq)]
pub enum ComposeNode {
    /// A leaf figure (cloned non-destructively during composition).
    Figure(Box<FigureSpec>),
    /// An empty spacer cell occupying a slot with no axes.
    Empty,
    /// Horizontal stack of child nodes placed left-to-right.
    HStack {
        children: Vec<ComposeNode>,
        ratios: Option<Vec<f64>>,
    },
    /// Vertical stack of child nodes placed top-to-bottom.
    VStack {
        children: Vec<ComposeNode>,
        ratios: Option<Vec<f64>>,
    },
}

impl ComposeNode {
    /// Wrap a [`FigureSpec`] as a leaf node.
    pub fn figure(spec: FigureSpec) -> Self {
        Self::Figure(Box::new(spec))
    }

    /// Create an empty spacer node.
    pub fn empty() -> Self {
        Self::Empty
    }

    /// Create a horizontal stack of child nodes with automatic proportional widths.
    pub fn hstack(children: Vec<ComposeNode>) -> Self {
        Self::HStack {
            children,
            ratios: None,
        }
    }

    /// Create a horizontal stack with explicit relative width ratios.
    pub fn hstack_with_ratios(children: Vec<ComposeNode>, ratios: Vec<f64>) -> Self {
        Self::HStack {
            children,
            ratios: Some(ratios),
        }
    }

    /// Create a vertical stack of child nodes with automatic proportional heights.
    pub fn vstack(children: Vec<ComposeNode>) -> Self {
        Self::VStack {
            children,
            ratios: None,
        }
    }

    /// Create a vertical stack with explicit relative height ratios.
    pub fn vstack_with_ratios(children: Vec<ComposeNode>, ratios: Vec<f64>) -> Self {
        Self::VStack {
            children,
            ratios: Some(ratios),
        }
    }

    /// Attach relative ratios to an [`HStack`](Self::HStack) or [`VStack`](Self::VStack) node.
    pub fn with_ratios(mut self, new_ratios: Vec<f64>) -> Self {
        match &mut self {
            Self::HStack { ratios, .. } | Self::VStack { ratios, .. } => {
                *ratios = Some(new_ratios);
            }
            Self::Figure(_) | Self::Empty => {}
        }
        self
    }

    /// Compose this tree into a unified [`FigureSpec`] using `opts`.
    pub fn to_spec(&self, opts: &ComposeOptions) -> Result<FigureSpec, CoreError> {
        compose_specs(self, opts)
    }
}

impl From<FigureSpec> for ComposeNode {
    fn from(spec: FigureSpec) -> Self {
        Self::Figure(Box::new(spec))
    }
}

impl From<&FigureSpec> for ComposeNode {
    fn from(spec: &FigureSpec) -> Self {
        Self::Figure(Box::new(spec.clone()))
    }
}

impl BitOr for ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: ComposeNode) -> Self::Output {
        match (self, rhs) {
            (
                ComposeNode::HStack {
                    mut children,
                    ratios: None,
                },
                ComposeNode::HStack {
                    children: rhs_children,
                    ratios: None,
                },
            ) => {
                children.extend(rhs_children);
                ComposeNode::HStack {
                    children,
                    ratios: None,
                }
            }
            (
                ComposeNode::HStack {
                    mut children,
                    ratios: None,
                },
                other,
            ) => {
                children.push(other);
                ComposeNode::HStack {
                    children,
                    ratios: None,
                }
            }
            (
                other,
                ComposeNode::HStack {
                    mut children,
                    ratios: None,
                },
            ) => {
                children.insert(0, other);
                ComposeNode::HStack {
                    children,
                    ratios: None,
                }
            }
            (lhs, rhs) => ComposeNode::HStack {
                children: vec![lhs, rhs],
                ratios: None,
            },
        }
    }
}

impl BitOr<&ComposeNode> for &ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: &ComposeNode) -> Self::Output {
        self.clone() | rhs.clone()
    }
}

impl BitOr<ComposeNode> for &ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: ComposeNode) -> Self::Output {
        self.clone() | rhs
    }
}

impl BitOr<&ComposeNode> for ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: &ComposeNode) -> Self::Output {
        self | rhs.clone()
    }
}

impl Div for ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: ComposeNode) -> Self::Output {
        match (self, rhs) {
            (
                ComposeNode::VStack {
                    mut children,
                    ratios: None,
                },
                ComposeNode::VStack {
                    children: rhs_children,
                    ratios: None,
                },
            ) => {
                children.extend(rhs_children);
                ComposeNode::VStack {
                    children,
                    ratios: None,
                }
            }
            (
                ComposeNode::VStack {
                    mut children,
                    ratios: None,
                },
                other,
            ) => {
                children.push(other);
                ComposeNode::VStack {
                    children,
                    ratios: None,
                }
            }
            (
                other,
                ComposeNode::VStack {
                    mut children,
                    ratios: None,
                },
            ) => {
                children.insert(0, other);
                ComposeNode::VStack {
                    children,
                    ratios: None,
                }
            }
            (lhs, rhs) => ComposeNode::VStack {
                children: vec![lhs, rhs],
                ratios: None,
            },
        }
    }
}

impl Div<&ComposeNode> for &ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: &ComposeNode) -> Self::Output {
        self.clone() / rhs.clone()
    }
}

impl Div<ComposeNode> for &ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: ComposeNode) -> Self::Output {
        self.clone() / rhs
    }
}

impl Div<&ComposeNode> for ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: &ComposeNode) -> Self::Output {
        self / rhs.clone()
    }
}

/// Optional figure-level configuration applied when composing a [`ComposeNode`] tree.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ComposeOptions {
    /// Automatic panel lettering configuration (e.g. `"(a)"`, `"A."`).
    pub abc: Option<AbcConfig>,
    /// Figure-level super-title for the composed plate.
    pub suptitle: Option<String>,
    /// When `Some(side)`, collect legends across all child figures (explicit legends and
    /// labeled series on un-legended panels), deduplicate identical swatch entries, remove
    /// collected per-axes legends, and emit one unified figure-level outer legend on `side`.
    pub collect_legends: Option<Side>,
    /// Optional explicit horizontal spacing between subplot columns in points.
    pub wspace_pt: Option<f64>,
    /// Optional explicit vertical spacing between subplot rows in points.
    pub hspace_pt: Option<f64>,
    /// Optional explicit composed figure dimensions `(width_in, height_in)` in inches.
    pub size_in: Option<(f64, f64)>,
    /// Optional theme override for the composed plate (defaults to the first non-empty
    /// child figure's effective theme).
    pub theme: Option<Theme>,
    /// Whether to align axis labels across rows/columns of the composed plate.
    pub align_labels: Option<bool>,
    /// Whether to align row titles across subplots in each row.
    pub align_row_titles: Option<bool>,
    /// X-axis sharing mode for the composed plate (defaults to [`ShareMode::None`]).
    pub share_x: Option<ShareMode>,
    /// Y-axis sharing mode for the composed plate (defaults to [`ShareMode::None`]).
    pub share_y: Option<ShareMode>,
}

impl ComposeOptions {
    /// Construct default composition options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable automatic panel lettering with `style` (e.g. `"(a)"`, `"A"`).
    pub fn with_abc(mut self, style: impl Into<String>) -> Self {
        self.abc = Some(AbcConfig {
            style: style.into(),
            ..AbcConfig::default()
        });
        self
    }

    /// Enable automatic panel lettering with an explicit [`AbcConfig`].
    pub fn with_abc_config(mut self, abc: AbcConfig) -> Self {
        self.abc = Some(abc);
        self
    }

    /// Set the composed figure's super-title.
    pub fn with_suptitle(mut self, suptitle: impl Into<String>) -> Self {
        self.suptitle = Some(suptitle.into());
        self
    }

    /// Collect and deduplicate child legends into a single figure-level legend on `side`.
    pub fn with_collect_legends(mut self, side: Side) -> Self {
        self.collect_legends = Some(side);
        self
    }

    /// Set horizontal spacing between columns in points.
    pub fn with_wspace_pt(mut self, pt: f64) -> Self {
        self.wspace_pt = Some(pt);
        self
    }

    /// Set vertical spacing between rows in points.
    pub fn with_hspace_pt(mut self, pt: f64) -> Self {
        self.hspace_pt = Some(pt);
        self
    }

    /// Set explicit composed figure size `(width_in, height_in)` in inches.
    pub fn with_size_in(mut self, width_in: f64, height_in: f64) -> Self {
        self.size_in = Some((width_in, height_in));
        self
    }

    /// Set the base [`Theme`] of the composed plate.
    pub fn with_theme(mut self, theme: Theme) -> Self {
        self.theme = Some(theme);
        self
    }

    /// Set `grid.align_labels` on the composed plate.
    pub fn with_align_labels(mut self, align: bool) -> Self {
        self.align_labels = Some(align);
        self
    }

    /// Set `grid.align_row_titles` on the composed plate.
    pub fn with_align_row_titles(mut self, align: bool) -> Self {
        self.align_row_titles = Some(align);
        self
    }

    /// Set x-axis sharing mode on the composed plate.
    pub fn with_share_x(mut self, mode: ShareMode) -> Self {
        self.share_x = Some(mode);
        self
    }

    /// Set y-axis sharing mode on the composed plate.
    pub fn with_share_y(mut self, mode: ShareMode) -> Self {
        self.share_y = Some(mode);
        self
    }
}

struct ResolvedNode<'a> {
    nrows: usize,
    ncols: usize,
    row_weights: Vec<f64>,
    col_weights: Vec<f64>,
    nat_w: f64,
    nat_h: f64,
    kind: ResolvedKind<'a>,
}

enum ResolvedKind<'a> {
    Empty,
    Figure(&'a FigureSpec),
    HStack {
        children: Vec<ResolvedNode<'a>>,
        child_row_maps: Vec<Vec<(usize, usize)>>,
        child_col_offsets: Vec<usize>,
    },
    VStack {
        children: Vec<ResolvedNode<'a>>,
        child_row_offsets: Vec<usize>,
        child_col_maps: Vec<Vec<(usize, usize)>>,
    },
}

struct ComposeState {
    base_theme: Theme,
    plate_share_x: ShareMode,
    plate_share_y: ShareMode,
    /// Lowercase keys that MUST NOT be registered as literal custom keys on the plate:
    /// initialized with all built-in references (exact + stripped base), and expanded
    /// dynamically with `P + s` whenever any child commits a modified reference `(P, s)`.
    forbid_literal_keys_lower: HashSet<String>,
    col_cum: Vec<f64>,
    row_cum: Vec<f64>,
    next_axes_id: usize,
    next_colorbar_id: u64,
    next_legend_id: u64,
    /// Plate-wide legend entry id counter (child legends and the collected legend).
    next_entry_id: u64,
    next_share_group_x: u32,
    next_share_group_y: u32,
    child_idx: usize,
    axes: Vec<AxesSpec>,
    guides: Vec<GuideSpec>,
    annotations: Vec<crate::spec::AnnotationSpec>,
    custom_colormaps: HashMap<String, Vec<[u8; 4]>>,
    typst_preambles: Vec<String>,
    collect_legends: bool,
    collected_legend_entries: Vec<LegendEntry>,
}

/// Compose a horizontal row of [`FigureSpec`]s side-by-side (`specs[0] | specs[1] | ...`).
pub fn compose_h(
    specs: &[&FigureSpec],
    ratios: Option<&[f64]>,
    opts: &ComposeOptions,
) -> Result<FigureSpec, CoreError> {
    let children: Vec<ComposeNode> = specs
        .iter()
        .map(|s| ComposeNode::Figure(Box::new((*s).clone())))
        .collect();
    let root = ComposeNode::HStack {
        children,
        ratios: ratios.map(|r| r.to_vec()),
    };
    compose_specs(&root, opts)
}

/// Compose a vertical column of [`FigureSpec`]s top-to-bottom (`specs[0] / specs[1] / ...`).
pub fn compose_v(
    specs: &[&FigureSpec],
    ratios: Option<&[f64]>,
    opts: &ComposeOptions,
) -> Result<FigureSpec, CoreError> {
    let children: Vec<ComposeNode> = specs
        .iter()
        .map(|s| ComposeNode::Figure(Box::new((*s).clone())))
        .collect();
    let root = ComposeNode::VStack {
        children,
        ratios: ratios.map(|r| r.to_vec()),
    };
    compose_specs(&root, opts)
}

/// Compose a 2D grid (rectangular or jagged rows) of optional [`FigureSpec`]s where `None`
/// represents an empty spacer cell.
pub fn compose_grid(
    rows: &[Vec<Option<&FigureSpec>>],
    width_ratios: Option<&[f64]>,
    height_ratios: Option<&[f64]>,
    opts: &ComposeOptions,
) -> Result<FigureSpec, CoreError> {
    if rows.is_empty() {
        return Err(CoreError::InvalidSpec(
            "cannot compose an empty grid (0 rows)".to_string(),
        ));
    }
    let first_len = rows[0].len();
    let is_rectangular = rows.iter().all(|r| r.len() == first_len);
    if let Some(wr) = width_ratios
        && is_rectangular
    {
        validate_ratios(wr, first_len, "width_ratios")?;
    }
    if let Some(hr) = height_ratios {
        validate_ratios(hr, rows.len(), "height_ratios")?;
    }

    let mut row_nodes = Vec::with_capacity(rows.len());
    for (r_idx, row) in rows.iter().enumerate() {
        if row.is_empty() {
            return Err(CoreError::InvalidSpec(format!(
                "cannot compose grid with empty row {r_idx}"
            )));
        }
        let cells: Vec<ComposeNode> = row
            .iter()
            .map(|opt| match opt {
                Some(spec) => ComposeNode::Figure(Box::new((*spec).clone())),
                None => ComposeNode::Empty,
            })
            .collect();
        let row_ratios = match width_ratios {
            Some(wr) if wr.len() == cells.len() => Some(wr.to_vec()),
            Some(_) if cells.len() == 1 => None,
            Some(wr) => {
                return Err(CoreError::InvalidSpec(format!(
                    "width_ratios length ({}) does not match row {r_idx} length ({})",
                    wr.len(),
                    cells.len()
                )));
            }
            None => None,
        };
        if cells.len() == 1 && row_ratios.is_none() {
            if let Some(single_cell) = cells.into_iter().next() {
                row_nodes.push(single_cell);
            }
        } else {
            row_nodes.push(ComposeNode::HStack {
                children: cells,
                ratios: row_ratios,
            });
        }
    }

    if row_nodes.len() == 1
        && height_ratios.is_none()
        && let Some(single) = row_nodes.pop()
    {
        compose_specs(&single, opts)
    } else {
        let root = ComposeNode::VStack {
            children: row_nodes,
            ratios: height_ratios.map(|r| r.to_vec()),
        };
        compose_specs(&root, opts)
    }
}

#[cfg(test)]
mod tests;
