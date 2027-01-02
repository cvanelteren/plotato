//! Publication-grade genomics and omics visualization primitives in pure Rust.
//!
//! All primitives emit standard [`SeriesSpec`], [`PatchSpec`], and [`AnnotationSpec`]
//! nodes into [`AxesSpec`] so SVG, CPU PNG, WGPU, PDF, Typst, and interactive HTML
//! backends render identically:
//! - **Manhattan & Miami plots** ([`apply_manhattan`], [`apply_miami`]): cumulative
//!   chromosome coordinates with inter-chromosome gaps, alternating chromosome colors,
//!   clamped $-\log_{10}(p)$ transforms, genome-wide (`5e-8`) and suggestive (`1e-5`)
//!   dashed reference lines, centered chromosome ticks, and clumped lead-SNP callouts.
//! - **scRNA-seq dot plot** ([`apply_scrna_dotplot`]): `(n_groups x n_genes)` sized and
//!   colormapped circles encoding percent expressed and mean expression on a clean
//!   categorical grid with explicit gene/cluster labels and [`ColorNorm`] support.
//! - **UpSet intersection matrix** ([`compute_upset_intersections`], [`apply_upset_bars`],
//!   [`apply_upset_matrix`], [`apply_upset_set_sizes`]): exact exclusive intersection
//!   counts sorted by frequency or degree with three coordinate-synchronized panels.
//! - **Gene / Sashimi track** ([`apply_gene_track`]): thick CDS and thinner UTR exon
//!   rectangles, intron lines with directional strand chevrons (`>` / `<`), optional
//!   coverage wiggle fill, and parabolic splice-junction arcs labeled with read counts.
//! - **Sequence logo** ([`compute_seqlogo_heights`], [`apply_seqlogo`]): exact Shannon
//!   information content $R_i = \log_2(K) - H_i$ in bits (DNA, RNA, protein, or custom
//!   alphabets), ascending-height stacked vector-polygonal glyphs, and standard
//!   biological color palettes.

use crate::CoreError;
use crate::norm::ColorNorm;
use crate::spec::{AnnotationSpec, AxesSpec, PatchSpec, SeriesSpec, StepMode};
use crate::ternary::is_dark_theme;
use plotato_style::{
    Color, Colormap, FontWeight, HatchPattern, LineStyle, MarkerShape, SpineVisibility, TextAlign,
    TextVAlign, Theme,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::{LN_2, PI};
use std::hash::Hash;

mod expression_sets;
mod gene_track;
mod gwas;
mod seqlogo;

pub use expression_sets::*;
pub use gene_track::*;
pub use gwas::*;
pub use seqlogo::*;

// ===========================================================================
// Shared Internal Helpers
// ===========================================================================

#[inline]
fn pick_rgb(dark: bool, dark_rgb: [u8; 3], light_rgb: [u8; 3]) -> Color {
    let [r, g, b] = if dark { dark_rgb } else { light_rgb };
    Color::from_srgb_u8(r, g, b)
}

#[inline]
fn finite_pos_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        fallback
    }
}

#[inline]
fn spines(left: bool, right: bool, top: bool, bottom: bool) -> SpineVisibility {
    SpineVisibility {
        left,
        right,
        top,
        bottom,
    }
}

fn require_finite_pos(ctx: &str, name: &str, v: f64) -> Result<(), CoreError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "{ctx}: {name} must be finite and > 0, got {v}"
        )));
    }
    Ok(())
}

fn require_nonneg_finite(ctx: &str, name: &str, v: f64) -> Result<(), CoreError> {
    if !v.is_finite() || v < 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "{ctx}: {name} must be finite and >= 0, got {v}"
        )));
    }
    Ok(())
}

fn require_prob_01(ctx: &str, name: &str, v: f64) -> Result<(), CoreError> {
    if !v.is_finite() || v <= 0.0 || v > 1.0 {
        return Err(CoreError::InvalidSpec(format!(
            "{ctx}: {name} must be in (0, 1], got {v}"
        )));
    }
    Ok(())
}

fn require_alpha(ctx: &str, name: &str, v: f32) -> Result<(), CoreError> {
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(CoreError::InvalidSpec(format!(
            "{ctx}: {name} must be finite and in [0, 1], got {v}"
        )));
    }
    Ok(())
}

fn push_text(
    ax: &mut AxesSpec,
    text: String,
    (x, y): (f64, f64),
    color: Color,
    font_size: f64,
    align: TextAlign,
    valign: TextVAlign,
) -> &mut AnnotationSpec {
    let idx = ax.annotations.len();
    ax.annotations.push(AnnotationSpec {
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
        font_family: None,
    });
    &mut ax.annotations[idx]
}

fn push_scatter(
    ax: &mut AxesSpec,
    x: Vec<f64>,
    y: Vec<f64>,
    size: f64,
    color: Color,
    alpha: f32,
    zorder: i32,
) -> &mut SeriesSpec {
    let idx = ax.series.len();
    ax.series.push(SeriesSpec::Scatter {
        x,
        y,
        sizes: vec![size],
        color,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.0,
        alpha,
        label: None,
        zorder,
        source_len: None,
        source_indices: None,
    });
    &mut ax.series[idx]
}

fn push_solid_line(
    ax: &mut AxesSpec,
    x: Vec<f64>,
    y: Vec<f64>,
    color: Color,
    linewidth: f64,
    alpha: f32,
    zorder: i32,
) {
    ax.series.push(SeriesSpec::Line {
        x,
        y,
        label: None,
        color,
        linewidth,
        linestyle: LineStyle::Solid,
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

#[allow(clippy::too_many_arguments)]
fn push_bar(
    ax: &mut AxesSpec,
    positions: Vec<f64>,
    heights: Vec<f64>,
    width: f64,
    horizontal: bool,
    color: Color,
    alpha: f32,
    zorder: i32,
) {
    ax.series.push(SeriesSpec::Bar {
        positions,
        heights,
        bottoms: None,
        width,
        horizontal,
        color,
        edgecolor: None,
        edgewidth: 0.0,
        alpha,
        label: None,
        category_labels: None,
        hatch: HatchPattern::None,
        zorder,
    });
}

fn push_hline(
    ax: &mut AxesSpec,
    y: f64,
    color: Color,
    linewidth: f64,
    alpha: f32,
    zorder: i32,
) -> &mut PatchSpec {
    let idx = ax.patches.len();
    ax.patches.push(PatchSpec::HLine {
        y,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color,
        linewidth,
        linestyle: LineStyle::Dashed,
        alpha,
        label: None,
        zorder: Some(zorder),
        dash_pattern: None,
        dash_offset: None,
    });
    &mut ax.patches[idx]
}

/// Natural genomic chromosome sort key: numeric autosomes (`1..=22`, etc.),
/// then sex/mitochondrial chromosomes (`X`, `Y`, `XY`/`PAR`, `M`/`MT`), then
/// arbitrary contigs lexicographically.
fn chrom_sort_key(raw: &str) -> (u8, u64, String) {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("chr")
        .or_else(|| trimmed.strip_prefix("CHR"))
        .or_else(|| trimmed.strip_prefix("Chr"))
        .unwrap_or(trimmed);
    let upper = stripped.to_ascii_uppercase();
    if let Ok(num) = upper.parse::<u64>() {
        return (0, num, upper);
    }
    match upper.as_str() {
        "X" => (1, 0, upper),
        "Y" => (1, 1, upper),
        "XY" | "PAR" => (1, 2, upper),
        "M" | "MT" | "MITO" => (1, 3, upper),
        _ => (2, 0, upper),
    }
}

/// Return `true` iff `p` is a valid probability in `[0.0, 1.0]`.
#[inline]
fn is_valid_pvalue(p: f64) -> bool {
    p.is_finite() && (0.0..=1.0).contains(&p)
}

/// Format a p-value threshold cleanly for legend labels (e.g. `5e-8`, `1e-5`, `0.01`, `2.5e-7`).
fn format_pvalue_label(p: f64) -> String {
    if !p.is_finite() {
        return format!("{p}");
    }
    if p == 0.0 {
        return "0".to_string();
    }
    if (1e-3..=1.0).contains(&p) {
        let s = format!("{p}");
        return if s.len() <= 8 {
            s
        } else {
            format!("{p:.4}")
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        };
    }
    let s = format!("{p:e}");
    if let Some((mant, _)) = s.split_once('e')
        && mant.len() > 6
        && let Some((rmant, rexp)) = format!("{p:.2e}").split_once('e')
    {
        return format!(
            "{}e{rexp}",
            rmant.trim_end_matches('0').trim_end_matches('.')
        );
    }
    s
}

/// Clamp a finite p-value in `[0.0, 1.0]` and compute $-\log_{10}(p) \ge 0$.
#[inline]
fn neg_log10_p_clamped(p: f64, min_p_clamp: f64, max_y: Option<f64>) -> Option<f64> {
    if !is_valid_pvalue(p) {
        return None;
    }
    let mut y = (-p.clamp(min_p_clamp, 1.0).log10()).max(0.0);
    if let Some(cap) = max_y
        && cap.is_finite()
        && cap > 0.0
    {
        y = y.min(cap);
    }
    Some(y)
}

/// Compute a clean human-readable tick step for `[0, max_val]` targeting `target_ticks` steps.
fn nice_step(max_val: f64, target_ticks: usize) -> f64 {
    if !max_val.is_finite() || max_val <= 0.0 {
        return 1.0;
    }
    let rough = max_val / (target_ticks.max(1) as f64);
    let mag = 10.0_f64.powf(rough.log10().floor());
    let norm = rough / mag;
    let nice = if norm <= 1.2 {
        1.0
    } else if norm <= 2.4 {
        2.0
    } else if norm <= 5.5 {
        5.0
    } else {
        10.0
    };
    nice * mag
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests;
