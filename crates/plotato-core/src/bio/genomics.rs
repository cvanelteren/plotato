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
    });
    ax.annotations.last_mut().unwrap()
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
    ax.series.last_mut().unwrap()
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
    });
    ax.patches.last_mut().unwrap()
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
// 1. Manhattan & Miami Plots
// ===========================================================================

/// Cumulative coordinate layout for a single chromosome on a Manhattan or Miami plot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChromRegion {
    pub name: String,
    pub offset: f64,
    pub span: f64,
    pub center: f64,
    pub min_pos: f64,
    pub max_pos: f64,
}

/// Configuration for a GWAS Manhattan plot ([`apply_manhattan`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManhattanConfig {
    /// Optional explicit chromosome order. When `None`, chromosomes are sorted naturally
    /// (`1..=22`, `X`, `Y`, `MT`, then other contigs).
    pub chrom_order: Option<Vec<String>>,
    /// Explicit gap between consecutive chromosomes in genomic position units.
    /// When `None`, computed automatically as `chrom_gap_frac * total_span`.
    pub chrom_gap: Option<f64>,
    /// Automatic inter-chromosome gap as a fraction of total raw genomic span (default `0.015`).
    pub chrom_gap_frac: f64,
    /// Minimum p-value clamp to prevent `inf` on zero or underflowed p-values (default `1e-300`).
    pub min_p_clamp: f64,
    /// Optional upper cap on $-\log_{10}(p)$ (default `None`).
    pub max_neg_log10_p: Option<f64>,
    /// Genome-wide significance p-value threshold (default `5e-8`).
    pub genome_wide_p: f64,
    /// Optional suggestive significance p-value threshold (default `Some(1e-5)`).
    pub suggestive_p: Option<f64>,
    /// Draw dashed genome-wide and suggestive reference lines (default `true`).
    pub show_thresholds: bool,
    /// Alternating chromosome colors. When empty, uses a high-contrast theme-adaptive pair.
    pub colors: Vec<Color>,
    /// Highlight genome-wide significant SNPs (`p <= genome_wide_p`) in `highlight_color` (default `true`).
    pub highlight_significant: bool,
    /// Accent color for genome-wide significant SNPs (default crimson/coral).
    pub highlight_color: Option<Color>,
    /// Marker area in `pt^2` for background variants (default `12.0`).
    pub marker_size: f64,
    /// Marker area in `pt^2` for highlighted significant variants (default `20.0`).
    pub sig_marker_size: f64,
    /// Marker opacity in `[0.0, 1.0]` (default `0.85`).
    pub alpha: f32,
    /// Maximum number of clumped lead SNPs to auto-annotate when `labels` is supplied (default `10`).
    pub top_n_labels: usize,
    /// P-value threshold for lead-SNP callout labeling (defaults to `genome_wide_p`).
    pub label_p_thresh: Option<f64>,
    /// Minimum cumulative-x separation (fraction of total x-span) between auto-labeled lead SNPs (default `0.04`).
    pub clump_window_frac: f64,
    /// Font size in pt for lead-SNP annotations (default `7.5`).
    pub label_fontsize: f64,
    /// Rotate chromosome x-tick labels in degrees (default `0.0`).
    pub tick_rotation_x: f64,
}

impl Default for ManhattanConfig {
    fn default() -> Self {
        Self {
            chrom_order: None,
            chrom_gap: None,
            chrom_gap_frac: 0.015,
            min_p_clamp: 1e-300,
            max_neg_log10_p: None,
            genome_wide_p: 5e-8,
            suggestive_p: Some(1e-5),
            show_thresholds: true,
            colors: Vec::new(),
            highlight_significant: true,
            highlight_color: None,
            marker_size: 12.0,
            sig_marker_size: 20.0,
            alpha: 0.85,
            top_n_labels: 10,
            label_p_thresh: None,
            clump_window_frac: 0.04,
            label_fontsize: 7.5,
            tick_rotation_x: 0.0,
        }
    }
}

/// Configuration for a mirrored two-trait GWAS Miami plot ([`apply_miami`]).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct MiamiConfig {
    /// Base Manhattan settings (thresholds, p-value clamping, gaps, marker sizing, labeling).
    pub base: ManhattanConfig,
    /// Alternating chromosome colors for the upper trait (Trait A).
    pub top_colors: Vec<Color>,
    /// Alternating chromosome colors for the lower mirrored trait (Trait B).
    pub bottom_colors: Vec<Color>,
    /// Highlight color for genome-wide significant SNPs in Trait A.
    pub top_highlight_color: Option<Color>,
    /// Highlight color for genome-wide significant SNPs in Trait B.
    pub bottom_highlight_color: Option<Color>,
    /// Optional label placed in the upper-left corner for Trait A.
    pub top_label: Option<String>,
    /// Optional label placed in the lower-left corner for Trait B.
    pub bottom_label: Option<String>,
}

/// Compute deterministic cumulative chromosome offsets and tick centers with inter-chromosome gaps.
pub fn compute_chrom_offsets(
    chroms: &[&str],
    positions: &[f64],
    chrom_order: Option<&[String]>,
    chrom_gap: Option<f64>,
    chrom_gap_frac: f64,
) -> Vec<ChromRegion> {
    compute_chrom_offsets_filtered(
        chroms,
        positions,
        None,
        chrom_order,
        chrom_gap,
        chrom_gap_frac,
    )
}

fn compute_chrom_offsets_filtered(
    chroms: &[&str],
    positions: &[f64],
    valid: Option<&[bool]>,
    chrom_order: Option<&[String]>,
    chrom_gap: Option<f64>,
    chrom_gap_frac: f64,
) -> Vec<ChromRegion> {
    let mut bounds: HashMap<String, (f64, f64)> = HashMap::new();
    for (i, (&c, &pos)) in chroms.iter().zip(positions.iter()).enumerate() {
        if valid.is_some_and(|m| !m.get(i).copied().unwrap_or(false)) || !pos.is_finite() {
            continue;
        }
        let name = c.trim();
        if name.is_empty() {
            continue;
        }
        bounds
            .entry(name.to_string())
            .and_modify(|(lo, hi)| {
                *lo = lo.min(pos);
                *hi = hi.max(pos);
            })
            .or_insert((pos, pos));
    }

    if bounds.is_empty() {
        return Vec::new();
    }

    let mut ordered_names: Vec<String> = Vec::with_capacity(bounds.len());
    if let Some(explicit) = chrom_order {
        for name in explicit {
            let clean = name.trim();
            if bounds.contains_key(clean) && !ordered_names.iter().any(|s| s == clean) {
                ordered_names.push(clean.to_string());
            }
        }
    }
    let mut remaining: Vec<String> = bounds
        .keys()
        .filter(|k| !ordered_names.contains(k))
        .cloned()
        .collect();
    remaining.sort_by_key(|a| chrom_sort_key(a));
    ordered_names.extend(remaining);

    let raw_total_span: f64 = ordered_names
        .iter()
        .map(|name| {
            let (lo, hi) = bounds[name];
            (hi - lo).max(0.0)
        })
        .sum();
    let mean_span = (raw_total_span / (ordered_names.len() as f64)).max(1.0);
    let min_chrom_span = (0.05 * mean_span).max(1.0);

    let gap_frac = if chrom_gap_frac.is_finite() && chrom_gap_frac >= 0.0 {
        chrom_gap_frac
    } else {
        0.015
    };
    let gap = match chrom_gap {
        Some(g) if g.is_finite() && g >= 0.0 => g,
        _ if raw_total_span > 0.0 => (gap_frac * raw_total_span).max(0.08 * mean_span),
        _ => 0.5 * min_chrom_span,
    };

    let mut cursor = 0.0_f64;
    let mut regions = Vec::with_capacity(ordered_names.len());
    for name in ordered_names {
        let (min_pos, max_pos) = bounds[&name];
        let raw_span = (max_pos - min_pos).max(0.0);
        let span = raw_span.max(min_chrom_span);
        let offset = cursor + 0.5 * (span - raw_span);
        let center = cursor + 0.5 * span;
        regions.push(ChromRegion {
            name,
            offset,
            span,
            center,
            min_pos,
            max_pos,
        });
        cursor += span + gap;
    }

    regions
}

fn validate_gwas_inputs(
    ctx: &str,
    chroms: &[&str],
    positions: &[f64],
    pvalues: &[f64],
    labels: Option<&[&str]>,
) -> Result<(), CoreError> {
    if chroms.len() != positions.len() || chroms.len() != pvalues.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "{ctx}: chroms ({}), positions ({}), and pvalues ({}) must have equal lengths",
            chroms.len(),
            positions.len(),
            pvalues.len()
        )));
    }
    if let Some(lbls) = labels
        && lbls.len() != chroms.len()
    {
        return Err(CoreError::DataLengthMismatch(format!(
            "{ctx}: labels length ({}) != chroms length ({})",
            lbls.len(),
            chroms.len()
        )));
    }
    Ok(())
}

fn validate_manhattan_config(cfg: &ManhattanConfig) -> Result<(), CoreError> {
    require_prob_01("manhattan", "min_p_clamp", cfg.min_p_clamp)?;
    if let Some(cap) = cfg.max_neg_log10_p {
        require_finite_pos("manhattan", "max_neg_log10_p", cap)?;
    }
    require_prob_01("manhattan", "genome_wide_p", cfg.genome_wide_p)?;
    if let Some(sp) = cfg.suggestive_p {
        require_prob_01("manhattan", "suggestive_p", sp)?;
    }
    require_finite_pos("manhattan", "marker_size", cfg.marker_size)?;
    require_finite_pos("manhattan", "sig_marker_size", cfg.sig_marker_size)?;
    require_alpha("manhattan", "alpha", cfg.alpha)?;
    require_nonneg_finite("manhattan", "clump_window_frac", cfg.clump_window_frac)?;
    Ok(())
}

/// Select clumped top lead SNPs so peak labels do not pile up on the same locus.
fn select_clumped_leads(
    mut candidates: Vec<(f64, f64, String)>,
    top_n: usize,
    min_dx: f64,
) -> Vec<(f64, f64, String)> {
    if top_n == 0 || candidates.is_empty() {
        return Vec::new();
    }
    candidates.sort_by(|a, b| {
        b.1.abs()
            .total_cmp(&a.1.abs())
            .then_with(|| a.0.total_cmp(&b.0))
    });
    let mut selected: Vec<(f64, f64, String)> = Vec::with_capacity(top_n.min(candidates.len()));
    for cand in candidates {
        if selected.len() >= top_n {
            break;
        }
        if selected.iter().any(|s| (s.0 - cand.0).abs() < min_dx) {
            continue;
        }
        selected.push(cand);
    }
    selected
}

fn default_gwas_palette(dark: bool, warm: bool) -> Vec<Color> {
    if warm {
        vec![
            pick_rgb(dark, [0xe0, 0x8a, 0x54], [0xb5, 0x52, 0x2b]),
            pick_rgb(dark, [0xc7, 0xaa, 0x8b], [0xd9, 0x9b, 0x6c]),
        ]
    } else {
        vec![
            pick_rgb(dark, [0x5f, 0xa8, 0xd3], [0x27, 0x5d, 0x8a]),
            pick_rgb(dark, [0x9b, 0xb1, 0xc7], [0x6e, 0xa4, 0xc8]),
        ]
    }
}

struct GwasPainter<'a> {
    ax: &'a mut AxesSpec,
    regions: Vec<ChromRegion>,
    cfg: &'a ManhattanConfig,
    theme: &'a Theme,
    z_next: i32,
}

impl<'a> GwasPainter<'a> {
    fn new(
        ax: &'a mut AxesSpec,
        regions: Vec<ChromRegion>,
        cfg: &'a ManhattanConfig,
        theme: &'a Theme,
    ) -> Self {
        let z_next = ax.series.len() as i32;
        Self {
            ax,
            regions,
            cfg,
            theme,
            z_next,
        }
    }

    fn x_bounds(&self) -> (f64, f64, f64) {
        let x_lo = self
            .regions
            .first()
            .map_or(0.0, |r| r.center - 0.5 * r.span);
        let x_hi = self.regions.last().map_or(1.0, |r| r.center + 0.5 * r.span);
        (x_lo, x_hi, (x_hi - x_lo).max(1.0))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_track(
        &mut self,
        chroms: &[&str],
        positions: &[f64],
        pvalues: &[f64],
        labels: Option<&[&str]>,
        palette: &[Color],
        sig_color: Color,
        sign: f64,
        sig_legend: Option<String>,
    ) -> (f64, Vec<(f64, f64, String)>) {
        let chrom_index: HashMap<&str, usize> = self
            .regions
            .iter()
            .enumerate()
            .map(|(i, r)| (r.name.as_str(), i))
            .collect();
        let nb = palette.len();
        let (mut bx, mut by) = (vec![Vec::new(); nb], vec![Vec::new(); nb]);
        let (mut sx, mut sy, mut leads) = (Vec::new(), Vec::new(), Vec::new());
        let mut max_abs = 0.0_f64;
        let label_p_thresh = self.cfg.label_p_thresh.unwrap_or(self.cfg.genome_wide_p);
        let alpha = self.cfg.alpha.clamp(0.0, 1.0);

        for (i, ((&c, &pos), &p)) in chroms.iter().zip(positions).zip(pvalues).enumerate() {
            if !pos.is_finite() {
                continue;
            }
            let Some(mag) = neg_log10_p_clamped(p, self.cfg.min_p_clamp, self.cfg.max_neg_log10_p)
            else {
                continue;
            };
            let Some(&ci) = chrom_index.get(c.trim()) else {
                continue;
            };
            let reg = &self.regions[ci];
            let (x, y) = (reg.offset + (pos - reg.min_pos), sign * mag);
            max_abs = max_abs.max(mag);

            if self.cfg.highlight_significant && p <= self.cfg.genome_wide_p {
                sx.push(x);
                sy.push(y);
            } else {
                let b = ci % nb;
                bx[b].push(x);
                by[b].push(y);
            }
            if let Some(lbls) = labels
                && p <= label_p_thresh
            {
                let txt = lbls[i].trim();
                if !txt.is_empty() {
                    leads.push((x, y, txt.to_string()));
                }
            }
        }

        for b in 0..nb {
            if !bx[b].is_empty() {
                push_scatter(
                    self.ax,
                    std::mem::take(&mut bx[b]),
                    std::mem::take(&mut by[b]),
                    self.cfg.marker_size,
                    palette[b],
                    alpha,
                    self.z_next,
                );
                self.z_next += 1;
            }
        }
        if !sx.is_empty() {
            let s = push_scatter(
                self.ax,
                sx,
                sy,
                self.cfg.sig_marker_size,
                sig_color,
                alpha.max(0.9),
                self.z_next,
            );
            if let SeriesSpec::Scatter {
                edgecolor,
                edgewidth,
                label,
                ..
            } = s
            {
                *edgecolor = Some(self.theme.axes_facecolor);
                *edgewidth = 0.4;
                *label = sig_legend;
            }
            self.z_next += 1;
        }
        (max_abs, leads)
    }

    fn annotate_leads(
        &mut self,
        candidates: Vec<(f64, f64, String)>,
        clump_dx: f64,
        dy: f64,
        valign: TextVAlign,
    ) {
        let fs = finite_pos_or(self.cfg.label_fontsize, 7.5);
        let col = self.theme.label_color;
        for (lx, ly, text) in select_clumped_leads(candidates, self.cfg.top_n_labels, clump_dx) {
            push_text(
                self.ax,
                text,
                (lx, ly + dy),
                col,
                fs,
                TextAlign::Center,
                valign,
            );
        }
    }

    fn finish_axes(&mut self, ylim: (f64, f64)) {
        let (x_lo, x_hi, x_span) = self.x_bounds();
        self.ax.config.xticks = Some(self.regions.iter().map(|r| r.center).collect());
        self.ax.config.xticklabels = Some(self.regions.iter().map(|r| r.name.clone()).collect());
        self.ax.config.tick_rotation_x = self.cfg.tick_rotation_x;
        self.ax
            .config
            .xlim
            .get_or_insert((x_lo - 0.02 * x_span, x_hi + 0.02 * x_span));
        self.ax.config.ylim.get_or_insert(ylim);
        self.ax
            .config
            .xlabel
            .get_or_insert_with(|| "Chromosome".to_string());
        self.ax
            .config
            .ylabel
            .get_or_insert_with(|| r"Significance ($-\log_{10} p$)".to_string());
        self.ax.config.grid_x.get_or_insert(false);
        self.ax.config.grid_y.get_or_insert(true);
        self.ax
            .config
            .spines
            .get_or_insert(spines(true, false, false, true));
    }
}

/// Emit a publication-grade GWAS Manhattan plot into `ax`.
pub fn apply_manhattan(
    ax: &mut AxesSpec,
    chroms: &[&str],
    positions: &[f64],
    pvalues: &[f64],
    labels: Option<&[&str]>,
    cfg: &ManhattanConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    validate_gwas_inputs("manhattan", chroms, positions, pvalues, labels)?;
    validate_manhattan_config(cfg)?;

    let valid_p: Vec<bool> = pvalues.iter().map(|&p| is_valid_pvalue(p)).collect();
    let regions = compute_chrom_offsets_filtered(
        chroms,
        positions,
        Some(&valid_p),
        cfg.chrom_order.as_deref(),
        cfg.chrom_gap,
        cfg.chrom_gap_frac,
    );
    if regions.is_empty() {
        return Ok(());
    }

    let dark = is_dark_theme(theme);
    let palette = if !cfg.colors.is_empty() {
        cfg.colors.clone()
    } else {
        default_gwas_palette(dark, false)
    };
    let sig_color = cfg
        .highlight_color
        .unwrap_or_else(|| pick_rgb(dark, [0xf2, 0x6a, 0x5b], [0xd6, 0x3b, 0x36]));
    let sug_color = pick_rgb(dark, [0x94, 0xa3, 0xb8], [0x64, 0x74, 0x8b]);

    let mut gp = GwasPainter::new(ax, regions, cfg, theme);
    let (max_y, leads) = gp.emit_track(
        chroms,
        positions,
        pvalues,
        labels,
        &palette,
        sig_color,
        1.0,
        Some("Genome-wide significant".to_string()),
    );

    let y_gw = -cfg.genome_wide_p.log10();
    let y_sug = cfg.suggestive_p.map(|p| -p.log10());
    if cfg.show_thresholds {
        let z = gp.z_next + 1;
        if let PatchSpec::HLine { label, .. } = push_hline(gp.ax, y_gw, sig_color, 0.9, 0.8, z) {
            *label = Some(format!(
                "Genome-wide (p = {})",
                format_pvalue_label(cfg.genome_wide_p)
            ));
        }
        if let (Some(sp), Some(ys)) = (cfg.suggestive_p, y_sug)
            && let PatchSpec::HLine { label, .. } = push_hline(gp.ax, ys, sug_color, 0.8, 0.65, z)
        {
            *label = Some(format!("Suggestive (p = {})", format_pvalue_label(sp)));
        }
    }

    let (_, _, x_span) = gp.x_bounds();
    let mut top_y = max_y.max(1.0);
    if cfg.show_thresholds {
        top_y = top_y.max(y_gw).max(y_sug.unwrap_or(0.0));
    }
    let clump_dx = cfg.clump_window_frac.clamp(0.0, 1.0) * x_span;
    gp.annotate_leads(leads, clump_dx, top_y * 0.025, TextVAlign::Bottom);
    gp.finish_axes((0.0, top_y * 1.14));
    Ok(())
}

/// Emit a mirrored two-trait GWAS Miami plot into `ax`.
///
/// Trait A is plotted upward (`-log10(p) >= 0`) and Trait B is mirrored downward
/// (`+log10(p) <= 0`) on a unified cumulative chromosome coordinate system with
/// positive magnitude y-tick labels on both sides of `y = 0`.
#[allow(clippy::too_many_arguments)]
pub fn apply_miami(
    ax: &mut AxesSpec,
    chroms_top: &[&str],
    pos_top: &[f64],
    p_top: &[f64],
    labels_top: Option<&[&str]>,
    chroms_bottom: &[&str],
    pos_bottom: &[f64],
    p_bottom: &[f64],
    labels_bottom: Option<&[&str]>,
    cfg: &MiamiConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    validate_gwas_inputs("miami (top)", chroms_top, pos_top, p_top, labels_top)?;
    validate_gwas_inputs(
        "miami (bottom)",
        chroms_bottom,
        pos_bottom,
        p_bottom,
        labels_bottom,
    )?;
    validate_manhattan_config(&cfg.base)?;

    let (all_chroms, all_pos): (Vec<&str>, Vec<f64>) = chroms_top
        .iter()
        .zip(pos_top)
        .zip(p_top)
        .chain(chroms_bottom.iter().zip(pos_bottom).zip(p_bottom))
        .filter_map(|((&c, &pos), &p)| (pos.is_finite() && is_valid_pvalue(p)).then_some((c, pos)))
        .unzip();

    let regions = compute_chrom_offsets(
        &all_chroms,
        &all_pos,
        cfg.base.chrom_order.as_deref(),
        cfg.base.chrom_gap,
        cfg.base.chrom_gap_frac,
    );
    if regions.is_empty() {
        return Ok(());
    }

    let dark = is_dark_theme(theme);
    let top_palette = if !cfg.top_colors.is_empty() {
        cfg.top_colors.clone()
    } else if !cfg.base.colors.is_empty() {
        cfg.base.colors.clone()
    } else {
        default_gwas_palette(dark, false)
    };
    let bot_palette = if !cfg.bottom_colors.is_empty() {
        cfg.bottom_colors.clone()
    } else {
        default_gwas_palette(dark, true)
    };
    let top_sig_color = cfg
        .top_highlight_color
        .or(cfg.base.highlight_color)
        .unwrap_or_else(|| pick_rgb(dark, [0xf2, 0x6a, 0x5b], [0xd6, 0x3b, 0x36]));
    let bot_sig_color = cfg
        .bottom_highlight_color
        .unwrap_or_else(|| pick_rgb(dark, [0x62, 0xd1, 0xa8], [0x1b, 0x8a, 0x6b]));

    let mut gp = GwasPainter::new(ax, regions, &cfg.base, theme);
    let (max_top, leads_top) = gp.emit_track(
        chroms_top,
        pos_top,
        p_top,
        labels_top,
        &top_palette,
        top_sig_color,
        1.0,
        cfg.top_label.clone(),
    );
    let (max_bot, leads_bot) = gp.emit_track(
        chroms_bottom,
        pos_bottom,
        p_bottom,
        labels_bottom,
        &bot_palette,
        bot_sig_color,
        -1.0,
        cfg.bottom_label.clone(),
    );

    let z_base = gp.z_next + 1;
    if let PatchSpec::HLine { linestyle, .. } =
        push_hline(gp.ax, 0.0, theme.axes_edgecolor, 1.0, 0.9, z_base)
    {
        *linestyle = LineStyle::Solid;
    }

    let y_gw = -cfg.base.genome_wide_p.log10();
    let y_sug = cfg.base.suggestive_p.map(|p| -p.log10());
    let sug_color = pick_rgb(dark, [0x94, 0xa3, 0xb8], [0x64, 0x74, 0x8b]);
    if cfg.base.show_thresholds {
        for (sign, col) in [(1.0_f64, top_sig_color), (-1.0_f64, bot_sig_color)] {
            push_hline(gp.ax, sign * y_gw, col, 0.85, 0.78, z_base + 1);
            if let Some(ys) = y_sug {
                push_hline(gp.ax, sign * ys, sug_color, 0.75, 0.6, z_base + 1);
            }
        }
    }

    let (_, _, x_span) = gp.x_bounds();
    let thresh_y = if cfg.base.show_thresholds {
        y_gw.max(y_sug.unwrap_or(0.0))
    } else {
        0.0
    };
    let top_lim = max_top.max(thresh_y).max(1.0) * 1.15;
    let bot_lim = max_bot.max(thresh_y).max(1.0) * 1.15;
    let clump_dx = cfg.base.clump_window_frac.clamp(0.0, 1.0) * x_span;
    gp.annotate_leads(leads_top, clump_dx, 0.025 * top_lim, TextVAlign::Bottom);
    gp.annotate_leads(leads_bot, clump_dx, -0.025 * bot_lim, TextVAlign::Top);

    for (opt_lbl, y_frac, col, valign) in [
        (&cfg.top_label, 0.96, top_palette[0], TextVAlign::Top),
        (&cfg.bottom_label, 0.04, bot_palette[0], TextVAlign::Bottom),
    ] {
        if let Some(lbl) = opt_lbl
            && !lbl.trim().is_empty()
        {
            let ann = push_text(
                gp.ax,
                lbl.clone(),
                (0.015, y_frac),
                col,
                theme.label_size,
                TextAlign::Left,
                valign,
            );
            ann.in_axes_fraction = true;
            ann.font_weight = FontWeight::Bold;
        }
    }

    // Mirrored positive-magnitude y-ticks around 0.
    let step = nice_step(top_lim.max(bot_lim), 3);
    let (n_neg, n_pos) = (
        (bot_lim / step).floor() as i64,
        (top_lim / step).floor() as i64,
    );
    let (yticks, yticklabels): (Vec<f64>, Vec<String>) = ((-n_neg)..=n_pos)
        .map(|k| {
            let val = (k as f64) * step;
            let mag = val.abs();
            let lbl = if (mag - mag.round()).abs() < 1e-6 {
                format!("{}", mag.round() as i64)
            } else {
                format!("{mag:.1}")
            };
            (val, lbl)
        })
        .unzip();
    gp.ax.config.yticks = Some(yticks);
    gp.ax.config.yticklabels = Some(yticklabels);
    gp.finish_axes((-bot_lim, top_lim));
    Ok(())
}

// ===========================================================================
// 2. scRNA-seq Dot Plot
// ===========================================================================

/// Configuration for a single-cell RNA-seq marker dot plot ([`apply_scrna_dotplot`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScRnaDotPlotConfig {
    /// Colormap name for mean expression (default `"Reds"`).
    pub colormap: String,
    /// Color normalization applied to `mean_expr` (default [`ColorNorm::Linear`]).
    pub color_norm: ColorNorm,
    /// Optional explicit minimum expression value for color scaling.
    pub vmin: Option<f64>,
    /// Optional explicit maximum expression value for color scaling.
    pub vmax: Option<f64>,
    /// Minimum dot area in `pt^2` for `pct_expressed == 0` (default `8.0`).
    pub min_dot_size: f64,
    /// Maximum dot area in `pt^2` for `pct_expressed == 100` (default `220.0`).
    pub max_dot_size: f64,
    /// Omit dots with `pct_expressed < min_pct_threshold` (default `0.0`).
    pub min_pct_threshold: f64,
    /// Optional dot outline stroke color (defaults to a subtle contrasting edge).
    pub edgecolor: Option<Color>,
    /// Outline stroke width in pt (default `0.55`).
    pub edgewidth: f64,
    /// Dot opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Show clean categorical grid lines through dot centers (default `true`).
    pub show_grid: bool,
    /// Rotation angle in degrees for gene labels along the x-axis (default `45.0`).
    pub gene_label_rotation: f64,
    /// Optional legend label attached to the dot series.
    pub label: Option<String>,
}

impl Default for ScRnaDotPlotConfig {
    fn default() -> Self {
        Self {
            colormap: "Reds".to_string(),
            color_norm: ColorNorm::Linear,
            vmin: None,
            vmax: None,
            min_dot_size: 8.0,
            max_dot_size: 220.0,
            min_pct_threshold: 0.0,
            edgecolor: None,
            edgewidth: 0.55,
            alpha: 0.95,
            show_grid: true,
            gene_label_rotation: 45.0,
            label: None,
        }
    }
}

/// Emit a publication-grade scRNA-seq marker dot plot into `ax`.
///
/// `pct_expressed` (`0.0..=100.0`) and `mean_expr` are row-major flat arrays of shape
/// `(groups.len(), genes.len())`. Group 0 is placed at the top row (`y = n_groups - 1`)
/// for natural table-reading order across all backends.
pub fn apply_scrna_dotplot(
    ax: &mut AxesSpec,
    groups: &[&str],
    genes: &[&str],
    pct_expressed: &[f64],
    mean_expr: &[f64],
    cfg: &ScRnaDotPlotConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    let n_groups = groups.len();
    let n_genes = genes.len();
    let expected = n_groups.checked_mul(n_genes).ok_or_else(|| {
        CoreError::InvalidSpec(format!(
            "scrna_dotplot: matrix dimensions {n_groups}x{n_genes} overflow"
        ))
    })?;
    if pct_expressed.len() != expected || mean_expr.len() != expected {
        return Err(CoreError::DataLengthMismatch(format!(
            "scrna_dotplot: pct_expressed ({}) and mean_expr ({}) must equal n_groups*n_genes ({expected})",
            pct_expressed.len(),
            mean_expr.len()
        )));
    }
    if !cfg.min_dot_size.is_finite()
        || !cfg.max_dot_size.is_finite()
        || cfg.min_dot_size < 0.0
        || cfg.max_dot_size <= 0.0
        || cfg.min_dot_size > cfg.max_dot_size
    {
        return Err(CoreError::InvalidSpec(format!(
            "scrna_dotplot: invalid dot size bounds ({}, {})",
            cfg.min_dot_size, cfg.max_dot_size
        )));
    }
    require_nonneg_finite("scrna_dotplot", "min_pct_threshold", cfg.min_pct_threshold)?;
    if let Some(lo) = cfg.vmin
        && !lo.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "scrna_dotplot: vmin must be finite, got {lo}"
        )));
    }
    if let Some(hi) = cfg.vmax
        && !hi.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "scrna_dotplot: vmax must be finite, got {hi}"
        )));
    }
    if let (Some(lo), Some(hi)) = (cfg.vmin, cfg.vmax)
        && lo >= hi
    {
        return Err(CoreError::InvalidSpec(format!(
            "scrna_dotplot: vmin ({lo}) must be < vmax ({hi})"
        )));
    }

    if n_groups == 0 || n_genes == 0 {
        return Ok(());
    }

    let (mut xs, mut ys, mut sizes, mut c_vals) = (
        Vec::with_capacity(expected),
        Vec::with_capacity(expected),
        Vec::with_capacity(expected),
        Vec::with_capacity(expected),
    );
    let (mut data_min, mut data_max) = (f64::INFINITY, f64::NEG_INFINITY);

    for r in 0..n_groups {
        let y_coord = (n_groups - 1 - r) as f64;
        for c in 0..n_genes {
            let idx = r * n_genes + c;
            let (pct, expr) = (pct_expressed[idx], mean_expr[idx]);
            if !pct.is_finite() || !expr.is_finite() {
                continue;
            }
            let pct_clamped = pct.clamp(0.0, 100.0);
            if pct_clamped < cfg.min_pct_threshold {
                continue;
            }
            xs.push(c as f64);
            ys.push(y_coord);
            sizes.push(
                cfg.min_dot_size + (pct_clamped / 100.0) * (cfg.max_dot_size - cfg.min_dot_size),
            );
            c_vals.push(expr);
            data_min = data_min.min(expr);
            data_max = data_max.max(expr);
        }
    }

    let (vmin, vmax) = if data_min.is_finite() && data_max.is_finite() {
        let lo = cfg.vmin.unwrap_or(data_min);
        let mut hi = cfg.vmax.unwrap_or(data_max);
        if (hi - lo).abs() < 1e-12 {
            hi = lo + 1.0;
        }
        (lo, hi)
    } else {
        (cfg.vmin.unwrap_or(0.0), cfg.vmax.unwrap_or(1.0))
    };

    let fallback_color = Colormap::by_name(&cfg.colormap)
        .map(|cm| cm.sample(0.75))
        .unwrap_or_else(|_| theme.cycle.color_at(0));
    let edgecolor = cfg.edgecolor.or_else(|| {
        Some(if is_dark_theme(theme) {
            Color::from_rgba8(220, 226, 234, 160)
        } else {
            Color::from_rgba8(60, 68, 78, 140)
        })
    });

    ax.config.color_norm = cfg.color_norm.clone();
    if !xs.is_empty() {
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Scatter {
            x: xs,
            y: ys,
            sizes,
            color: fallback_color,
            c_values: Some(c_vals),
            colormap: Some(cfg.colormap.clone()),
            vmin: Some(vmin),
            vmax: Some(vmax),
            marker: MarkerShape::Circle,
            edgecolor,
            edgewidth: cfg.edgewidth.max(0.0),
            alpha: cfg.alpha.clamp(0.0, 1.0),
            label: cfg.label.clone(),
            zorder,
            source_len: None,
            source_indices: None,
        });
    }

    ax.config.xticks = Some((0..n_genes).map(|i| i as f64).collect());
    ax.config.xticklabels = Some(genes.iter().map(|s| (*s).to_string()).collect());
    ax.config.yticks = Some((0..n_groups).map(|i| i as f64).collect());
    ax.config.yticklabels = Some(groups.iter().rev().map(|s| (*s).to_string()).collect());
    ax.config.tick_rotation_x = cfg.gene_label_rotation;
    ax.config.xlim = Some((-0.6, (n_genes as f64 - 1.0) + 0.6));
    ax.config.ylim = Some((-0.6, (n_groups as f64 - 1.0) + 0.6));
    ax.config.grid_x = Some(cfg.show_grid);
    ax.config.grid_y = Some(cfg.show_grid);
    ax.config.xlabel.get_or_insert_with(|| "Gene".to_string());
    ax.config
        .ylabel
        .get_or_insert_with(|| "Cell cluster".to_string());
    ax.config
        .spines
        .get_or_insert(spines(true, true, true, true));

    Ok(())
}

// ===========================================================================
// 3. UpSet Intersection Matrix
// ===========================================================================

/// Ordering strategy for UpSet intersection columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UpSetSortBy {
    /// Descending intersection count (tie-break by ascending degree, then mask).
    #[default]
    Frequency,
    /// Ascending intersection degree (tie-break by descending count, then mask).
    Degree,
    /// Descending intersection degree (tie-break by descending count, then mask).
    DegreeDesc,
}

/// A single exclusive set intersection computed for an UpSet diagram.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpSetIntersection {
    /// Bitmask of participating sets (bit `i` = set `i`).
    pub mask: u64,
    /// Exact number of elements belonging to *strictly* these sets.
    pub count: usize,
    /// Number of active sets (`mask.count_ones() as usize`).
    pub degree: usize,
    /// Ascending indices of active sets.
    pub member_sets: Vec<usize>,
}

/// Precomputed exact set-intersection statistics shared across all three UpSet panels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpSetData {
    pub set_names: Vec<String>,
    pub set_sizes: Vec<usize>,
    pub intersections: Vec<UpSetIntersection>,
}

/// Configuration for UpSet computation and synchronized 3-panel rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpSetConfig {
    /// Column sort ordering (default [`UpSetSortBy::Frequency`]).
    pub sort_by: UpSetSortBy,
    /// Minimum intersection count to retain (default `1`).
    pub min_count: usize,
    /// Minimum intersection degree to retain (default `1`, excluding the empty mask `0`).
    pub min_degree: usize,
    /// Optional cap on the number of rendered intersection columns (default `None`).
    pub max_intersections: Option<usize>,
    /// Fill color for top intersection count bars.
    pub bar_color: Option<Color>,
    /// Fill color for left horizontal set-size bars.
    pub set_size_color: Option<Color>,
    /// Color for active matrix dots and vertical connector segments.
    pub active_dot_color: Option<Color>,
    /// Color for inactive matrix dots.
    pub inactive_dot_color: Option<Color>,
    /// Color for alternating horizontal row shading stripes in the matrix panel.
    pub stripe_color: Option<Color>,
    /// Opacity for alternating row shading stripes (default `0.08`).
    pub stripe_alpha: f32,
    /// Dot marker area in `pt^2` (default `52.0`).
    pub dot_size: f64,
    /// Linewidth in pt for vertical multi-set connectors (default `2.0`).
    pub connector_linewidth: f64,
    /// Width of intersection and set-size bars in category units (default `0.62`).
    pub bar_width: f64,
    /// Annotate numeric counts on top bars and set-size bars (default `true`).
    pub show_counts: bool,
    /// Font size in pt for count labels (default `7.5`).
    pub count_fontsize: f64,
    /// Invert X-axis on the left set-size bar panel so bars extend leftward (default `true`).
    pub invert_set_size_x: bool,
    /// Display set names as y-tick labels on the matrix panel (default `true`).
    pub show_set_labels_on_matrix: bool,
    /// Display set names as y-tick labels on the left set-size bar panel (default `false`).
    pub show_set_labels_on_bars: bool,
}

impl Default for UpSetConfig {
    fn default() -> Self {
        Self {
            sort_by: UpSetSortBy::Frequency,
            min_count: 1,
            min_degree: 1,
            max_intersections: None,
            bar_color: None,
            set_size_color: None,
            active_dot_color: None,
            inactive_dot_color: None,
            stripe_color: None,
            stripe_alpha: 0.08,
            dot_size: 52.0,
            connector_linewidth: 2.0,
            bar_width: 0.62,
            show_counts: true,
            count_fontsize: 7.5,
            invert_set_size_x: true,
            show_set_labels_on_matrix: true,
            show_set_labels_on_bars: false,
        }
    }
}

/// Compute exact exclusive UpSet intersection counts from per-element membership bitmasks.
///
/// Bit `i` of each entry in `masks` indicates membership in `set_names[i]`. Bits `>= set_names.len()`
/// are ignored safely. Supports up to 64 sets.
pub fn compute_upset_intersections(
    set_names: &[&str],
    masks: &[u64],
    cfg: &UpSetConfig,
) -> Result<UpSetData, CoreError> {
    let n_sets = set_names.len();
    if n_sets > 64 {
        return Err(CoreError::InvalidSpec(format!(
            "upset: at most 64 sets are supported for u64 bitmasks, got {n_sets}"
        )));
    }
    let names: Vec<String> = set_names.iter().map(|s| (*s).to_string()).collect();
    if n_sets == 0 {
        return Ok(UpSetData {
            set_names: names,
            set_sizes: Vec::new(),
            intersections: Vec::new(),
        });
    }

    let valid_mask: u64 = if n_sets == 64 {
        u64::MAX
    } else {
        (1u64 << n_sets) - 1
    };

    let mut set_sizes = vec![0usize; n_sets];
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();

    for &raw_mask in masks {
        let m = raw_mask & valid_mask;
        *counts.entry(m).or_insert(0) += 1;
        let mut bits = m;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            set_sizes[idx] += 1;
            bits &= bits - 1;
        }
    }

    let mut intersections: Vec<UpSetIntersection> = counts
        .into_iter()
        .filter_map(|(mask, count)| {
            let degree = mask.count_ones() as usize;
            if count < cfg.min_count || degree < cfg.min_degree {
                return None;
            }
            let mut member_sets = Vec::with_capacity(degree);
            let mut bits = mask;
            while bits != 0 {
                let idx = bits.trailing_zeros() as usize;
                member_sets.push(idx);
                bits &= bits - 1;
            }
            Some(UpSetIntersection {
                mask,
                count,
                degree,
                member_sets,
            })
        })
        .collect();

    intersections.sort_by(|a, b| match cfg.sort_by {
        UpSetSortBy::Frequency => b
            .count
            .cmp(&a.count)
            .then_with(|| a.degree.cmp(&b.degree))
            .then_with(|| a.mask.cmp(&b.mask)),
        UpSetSortBy::Degree => a
            .degree
            .cmp(&b.degree)
            .then_with(|| b.count.cmp(&a.count))
            .then_with(|| a.mask.cmp(&b.mask)),
        UpSetSortBy::DegreeDesc => b
            .degree
            .cmp(&a.degree)
            .then_with(|| b.count.cmp(&a.count))
            .then_with(|| a.mask.cmp(&b.mask)),
    });

    if let Some(limit) = cfg.max_intersections {
        intersections.truncate(limit);
    }

    Ok(UpSetData {
        set_names: names,
        set_sizes,
        intersections,
    })
}

/// Convenience helper that builds membership bitmasks from slices of set elements
/// (deduplicating repeated items within any single set) and computes exact UpSet counts.
pub fn compute_upset_from_sets<T: Eq + Hash>(
    set_names: &[&str],
    sets: &[&[T]],
    cfg: &UpSetConfig,
) -> Result<UpSetData, CoreError> {
    if set_names.len() != sets.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "upset: set_names length ({}) != sets length ({})",
            set_names.len(),
            sets.len()
        )));
    }
    validate_upset_n_sets(sets.len())?;
    let mut item_masks: HashMap<&T, u64> = HashMap::new();
    for (s_idx, members) in sets.iter().enumerate() {
        let bit = 1u64 << s_idx;
        for item in *members {
            *item_masks.entry(item).or_insert(0) |= bit;
        }
    }
    let masks: Vec<u64> = item_masks.into_values().collect();
    compute_upset_intersections(set_names, &masks, cfg)
}

#[inline]
fn upset_row_y(row_idx: usize, n_rows: usize) -> f64 {
    (n_rows - 1 - row_idx) as f64
}

#[inline]
fn cat_axis_lim(n: usize) -> (f64, f64) {
    (-0.6, (n.max(1) as f64 - 1.0) + 0.6)
}

fn validate_upset_n_sets(n_rows: usize) -> Result<(), CoreError> {
    if n_rows > 64 {
        return Err(CoreError::InvalidSpec(format!(
            "upset: at most 64 sets are supported for u64 bitmasks, got {n_rows}"
        )));
    }
    Ok(())
}

fn set_upset_yticks(ax: &mut AxesSpec, data: &UpSetData, show_labels: bool) {
    let n_rows = data.set_names.len();
    ax.config.yticks = Some((0..n_rows).map(|i| i as f64).collect());
    ax.config.yticklabels = Some(if show_labels {
        data.set_names.iter().rev().cloned().collect()
    } else {
        Vec::new()
    });
}

/// Panel 1 (top): emit vertical intersection-size bars synchronized to the UpSet matrix x-axis.
pub fn apply_upset_bars(
    ax: &mut AxesSpec,
    data: &UpSetData,
    cfg: &UpSetConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    require_finite_pos("upset", "bar_width", cfg.bar_width)?;
    let n_rows = data.set_names.len();
    validate_upset_n_sets(n_rows)?;
    let n_cols = data.intersections.len();
    if n_cols == 0 && n_rows == 0 {
        return Ok(());
    }

    let bar_color = cfg
        .bar_color
        .unwrap_or_else(|| pick_rgb(is_dark_theme(theme), [0xd8, 0xe1, 0xeb], [0x2d, 0x37, 0x48]));

    let max_count = if n_cols > 0 {
        let positions: Vec<f64> = (0..n_cols).map(|i| i as f64).collect();
        let heights: Vec<f64> = data
            .intersections
            .iter()
            .map(|it| it.count as f64)
            .collect();
        let max_count = heights.iter().copied().fold(0.0_f64, f64::max).max(1.0);
        let zorder = ax.series.len() as i32;
        push_bar(
            ax,
            positions.clone(),
            heights,
            cfg.bar_width,
            false,
            bar_color,
            0.95,
            zorder,
        );

        if cfg.show_counts {
            let fs = finite_pos_or(cfg.count_fontsize, 7.5);
            let dy = max_count * 0.03;
            for (&x, it) in positions.iter().zip(&data.intersections) {
                push_text(
                    ax,
                    it.count.to_string(),
                    (x, (it.count as f64) + dy),
                    theme.label_color,
                    fs,
                    TextAlign::Center,
                    TextVAlign::Bottom,
                );
            }
        }
        max_count
    } else {
        1.0
    };

    ax.config.xlim = Some(cat_axis_lim(n_cols));
    ax.config.ylim = Some((0.0, max_count * 1.18));
    ax.config.xticks = Some(Vec::new());
    ax.config.xticklabels = Some(Vec::new());
    ax.config
        .ylabel
        .get_or_insert_with(|| "Intersection size".to_string());
    ax.config.grid_x = Some(false);
    ax.config.grid_y.get_or_insert(true);
    ax.config
        .spines
        .get_or_insert(spines(true, false, false, true));
    Ok(())
}

/// Panel 2 (bottom-right): emit the dot-and-connector UpSet membership matrix with
/// alternating horizontal row shading synchronized to both bar panels.
pub fn apply_upset_matrix(
    ax: &mut AxesSpec,
    data: &UpSetData,
    cfg: &UpSetConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    require_finite_pos("upset", "dot_size", cfg.dot_size)?;
    require_nonneg_finite("upset", "connector_linewidth", cfg.connector_linewidth)?;
    require_alpha("upset", "stripe_alpha", cfg.stripe_alpha)?;
    let n_rows = data.set_names.len();
    validate_upset_n_sets(n_rows)?;
    let n_cols = data.intersections.len();
    if n_rows == 0 {
        return Ok(());
    }

    let dark = is_dark_theme(theme);
    let active_color = cfg
        .active_dot_color
        .unwrap_or_else(|| pick_rgb(dark, [0xe2, 0xe8, 0xf0], [0x1f, 0x29, 0x37]));
    let inactive_color = cfg
        .inactive_dot_color
        .unwrap_or_else(|| pick_rgb(dark, [0x47, 0x55, 0x69], [0xd1, 0xd5, 0xdb]));
    let stripe_color = cfg
        .stripe_color
        .unwrap_or_else(|| pick_rgb(dark, [0x94, 0xa3, 0xb8], [0x64, 0x74, 0x8b]));
    let z0 = ax.series.len() as i32;

    for r in (0..n_rows).step_by(2) {
        let y = upset_row_y(r, n_rows);
        ax.patches.push(PatchSpec::HSpan {
            ymin: y - 0.5,
            ymax: y + 0.5,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: stripe_color,
            alpha: cfg.stripe_alpha.clamp(0.0, 1.0),
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: Some(z0 - 1),
        });
    }

    let cap = n_rows * n_cols;
    let (mut inactive_x, mut inactive_y) = (Vec::with_capacity(cap), Vec::with_capacity(cap));
    let (mut active_x, mut active_y) = (Vec::with_capacity(cap), Vec::with_capacity(cap));

    for (col_idx, inter) in data.intersections.iter().enumerate() {
        let x = col_idx as f64;
        let (mut y_min, mut y_max, mut active_count) = (f64::INFINITY, f64::NEG_INFINITY, 0usize);
        for r in 0..n_rows {
            let y = upset_row_y(r, n_rows);
            if ((inter.mask >> r) & 1) == 1 {
                active_x.push(x);
                active_y.push(y);
                y_min = y_min.min(y);
                y_max = y_max.max(y);
                active_count += 1;
            } else {
                inactive_x.push(x);
                inactive_y.push(y);
            }
        }
        if active_count >= 2 {
            push_solid_line(
                ax,
                vec![x, x],
                vec![y_min, y_max],
                active_color,
                cfg.connector_linewidth,
                1.0,
                z0 + 1,
            );
        }
    }

    if !inactive_x.is_empty() {
        push_scatter(
            ax,
            inactive_x,
            inactive_y,
            cfg.dot_size,
            inactive_color,
            0.85,
            z0,
        );
    }
    if !active_x.is_empty() {
        push_scatter(
            ax,
            active_x,
            active_y,
            cfg.dot_size,
            active_color,
            1.0,
            z0 + 2,
        );
    }

    ax.config.xlim = Some(cat_axis_lim(n_cols));
    ax.config.ylim = Some(cat_axis_lim(n_rows));
    ax.config.xticks = Some(Vec::new());
    ax.config.xticklabels = Some(Vec::new());
    set_upset_yticks(ax, data, cfg.show_set_labels_on_matrix);
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.spines = Some(spines(false, false, false, false));
    Ok(())
}

/// Panel 3 (bottom-left): emit horizontal set-size bars synchronized to the UpSet matrix y-axis.
pub fn apply_upset_set_sizes(
    ax: &mut AxesSpec,
    data: &UpSetData,
    cfg: &UpSetConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    require_finite_pos("upset", "bar_width", cfg.bar_width)?;
    let n_rows = data.set_names.len();
    if data.set_sizes.len() != n_rows {
        return Err(CoreError::DataLengthMismatch(format!(
            "upset: set_sizes length ({}) != set_names length ({n_rows})",
            data.set_sizes.len()
        )));
    }
    validate_upset_n_sets(n_rows)?;
    if n_rows == 0 {
        return Ok(());
    }

    let bar_color = cfg
        .set_size_color
        .or(cfg.bar_color)
        .unwrap_or_else(|| pick_rgb(is_dark_theme(theme), [0x64, 0xb5, 0xf6], [0x47, 0x55, 0x69]));

    let positions: Vec<f64> = (0..n_rows).map(|r| upset_row_y(r, n_rows)).collect();
    let lengths: Vec<f64> = data.set_sizes.iter().map(|&s| s as f64).collect();
    let max_size = lengths.iter().copied().fold(0.0_f64, f64::max).max(1.0);
    let zorder = ax.series.len() as i32;
    push_bar(
        ax,
        positions.clone(),
        lengths,
        cfg.bar_width,
        true,
        bar_color,
        0.92,
        zorder,
    );

    if cfg.show_counts {
        let fs = finite_pos_or(cfg.count_fontsize, 7.5);
        let dx = max_size * 0.04;
        let align = if cfg.invert_set_size_x {
            TextAlign::Right
        } else {
            TextAlign::Left
        };
        for (&y, &sz) in positions.iter().zip(&data.set_sizes) {
            push_text(
                ax,
                sz.to_string(),
                ((sz as f64) + dx, y),
                theme.label_color,
                fs,
                align,
                TextVAlign::Center,
            );
        }
    }

    ax.config.ylim = Some(cat_axis_lim(n_rows));
    ax.config.xlim = Some((0.0, max_size * 1.22));
    ax.config.invert_x = cfg.invert_set_size_x;
    set_upset_yticks(ax, data, cfg.show_set_labels_on_bars);
    ax.config
        .xlabel
        .get_or_insert_with(|| "Set size".to_string());
    ax.config.grid_x.get_or_insert(true);
    ax.config.grid_y = Some(false);
    ax.config.spines.get_or_insert(spines(
        !cfg.invert_set_size_x,
        cfg.invert_set_size_x,
        false,
        true,
    ));
    Ok(())
}

// ===========================================================================
// 4. Gene / Sashimi Track
// ===========================================================================

/// Transcriptional strand orientation for intron chevrons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Strand {
    #[default]
    Plus,
    Minus,
    Unstranded,
}

impl Strand {
    /// Parse a strand token (`"+"`, `"-"`, `"."`, `"plus"`, `"minus"`, `"unstranded"`).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "+" | "plus" | "forward" | "fwd" | "1" => Ok(Self::Plus),
            "-" | "minus" | "reverse" | "rev" | "-1" => Ok(Self::Minus),
            "." | "0" | "none" | "unstranded" | "*" => Ok(Self::Unstranded),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid strand {other:?}; expected '+', '-', or '.'"
            ))),
        }
    }
}

/// Exon feature classification controlling rectangle thickness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ExonKind {
    /// Coding sequence (thick exon box).
    #[default]
    Cds,
    /// Untranslated region (thinner 5'/3' UTR box).
    Utr,
}

/// A single genomic exon or UTR interval `[start, end]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Exon {
    pub start: f64,
    pub end: f64,
    #[serde(default)]
    pub kind: ExonKind,
}

impl Exon {
    pub fn cds(start: f64, end: f64) -> Self {
        Self {
            start,
            end,
            kind: ExonKind::Cds,
        }
    }

    pub fn utr(start: f64, end: f64) -> Self {
        Self {
            start,
            end,
            kind: ExonKind::Utr,
        }
    }
}

/// A splice junction spanning `[start, end]` supported by `count` junction reads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpliceJunction {
    pub start: f64,
    pub end: f64,
    pub count: usize,
    pub label: Option<String>,
}

impl SpliceJunction {
    pub fn new(start: f64, end: f64, count: usize) -> Self {
        Self {
            start,
            end,
            count,
            label: None,
        }
    }
}

/// Transcript exon-intron model for a gene track.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneModel {
    pub name: String,
    pub strand: Strand,
    pub exons: Vec<Exon>,
}

/// Optional read-depth coverage wiggle track (`positions` in bp, `depth >= 0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoverageTrack {
    pub positions: Vec<f64>,
    pub depth: Vec<f64>,
}

/// Configuration for a Gene / Sashimi track ([`apply_gene_track`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneTrackConfig {
    /// Fill color for thick CDS exon rectangles.
    pub exon_color: Option<Color>,
    /// Fill color for thinner UTR exon rectangles.
    pub utr_color: Option<Color>,
    /// Color for intron backbone lines and directional strand chevrons.
    pub intron_color: Option<Color>,
    /// Fill and outline color for optional coverage wiggle track.
    pub coverage_color: Option<Color>,
    /// Fill opacity for coverage wiggle track (default `0.40`).
    pub coverage_alpha: f32,
    /// Stroke color for parabolic splice-junction arcs.
    pub junction_color: Option<Color>,
    /// Stroke opacity for splice-junction arcs (default `0.88`).
    pub junction_alpha: f32,
    /// Minimum read count required to display a splice junction (default `1`).
    pub min_junction_reads: usize,
    /// Minimum arc linewidth in pt (default `0.9`).
    pub min_arc_linewidth: f64,
    /// Maximum arc linewidth in pt (default `3.4`).
    pub max_arc_linewidth: f64,
    /// Number of polyline samples per parabolic splice arc (default `40`).
    pub arc_samples: usize,
    /// Spacing between consecutive intron strand chevrons as a fraction of genomic span (default `0.065`).
    pub chevron_spacing_frac: f64,
    /// Display read-count labels at the apex of each splice-junction arc (default `true`).
    pub show_junction_labels: bool,
    /// Display the gene name and strand orientation (default `true`).
    pub show_gene_name: bool,
    /// Font size in pt for junction counts and gene name (default `7.5`).
    pub label_fontsize: f64,
}

impl Default for GeneTrackConfig {
    fn default() -> Self {
        Self {
            exon_color: None,
            utr_color: None,
            intron_color: None,
            coverage_color: None,
            coverage_alpha: 0.40,
            junction_color: None,
            junction_alpha: 0.88,
            min_junction_reads: 1,
            min_arc_linewidth: 0.9,
            max_arc_linewidth: 3.4,
            arc_samples: 40,
            chevron_spacing_frac: 0.065,
            show_junction_labels: true,
            show_gene_name: true,
            label_fontsize: 7.5,
        }
    }
}

/// Linearly interpolate sorted coverage `(positions, depth)` at coordinate `x`.
fn sample_coverage(sorted_cov: &[(f64, f64)], x: f64) -> f64 {
    if sorted_cov.is_empty() {
        return 0.0;
    }
    if x <= sorted_cov[0].0 {
        return sorted_cov[0].1;
    }
    let last = sorted_cov.len() - 1;
    if x >= sorted_cov[last].0 {
        return sorted_cov[last].1;
    }
    let idx = sorted_cov.partition_point(|&(px, _)| px < x);
    let (x0, y0) = sorted_cov[idx - 1];
    let (x1, y1) = sorted_cov[idx];
    let dx = x1 - x0;
    if dx.abs() < 1e-12 {
        return 0.5 * (y0 + y1);
    }
    let t = ((x - x0) / dx).clamp(0.0, 1.0);
    y0 + t * (y1 - y0)
}

/// Merge touching or overlapping exon intervals to identify true intron gaps.
fn merge_intervals(mut intervals: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    if intervals.is_empty() {
        return Vec::new();
    }
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut merged: Vec<(f64, f64)> = vec![intervals[0]];
    for (s, e) in intervals.into_iter().skip(1) {
        if let Some(last) = merged.last_mut()
            && s <= last.1 + 1e-9
        {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }
    merged
}

#[inline]
fn ordered_finite_interval(a: f64, b: f64) -> Option<(f64, f64)> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let (lo, hi) = (a.min(b), a.max(b));
    (hi > lo).then_some((lo, hi))
}

/// Emit a Gene / Sashimi track into `ax`.
///
/// Draws thick CDS and thinner UTR exon rectangles (`PatchSpec::Rect`), intron lines
/// with directional strand chevrons (`>` / `<`), optional read-depth coverage wiggle
/// (`SeriesSpec::FillBetween`), and smooth parabolic splice-junction arcs labeled with
/// junction read counts.
pub fn apply_gene_track(
    ax: &mut AxesSpec,
    gene: &GeneModel,
    coverage: Option<&CoverageTrack>,
    junctions: &[SpliceJunction],
    cfg: &GeneTrackConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    if let Some(cov) = coverage
        && cov.positions.len() != cov.depth.len()
    {
        return Err(CoreError::DataLengthMismatch(format!(
            "gene_track: coverage positions ({}) != depth ({})",
            cov.positions.len(),
            cov.depth.len()
        )));
    }
    if !cfg.min_arc_linewidth.is_finite()
        || !cfg.max_arc_linewidth.is_finite()
        || cfg.min_arc_linewidth <= 0.0
        || cfg.max_arc_linewidth < cfg.min_arc_linewidth
    {
        return Err(CoreError::InvalidSpec(format!(
            "gene_track: invalid arc linewidth bounds ({}, {})",
            cfg.min_arc_linewidth, cfg.max_arc_linewidth
        )));
    }

    let mut clean_exons: Vec<Exon> = gene
        .exons
        .iter()
        .filter_map(|e| {
            let (start, end) = ordered_finite_interval(e.start, e.end)?;
            Some(Exon {
                start,
                end,
                kind: e.kind,
            })
        })
        .collect();
    clean_exons.sort_by(|a, b| a.start.total_cmp(&b.start));

    let mut clean_cov: Vec<(f64, f64)> = Vec::new();
    let mut max_depth = 0.0_f64;
    if let Some(cov) = coverage {
        for (&pos, &d) in cov.positions.iter().zip(&cov.depth) {
            if pos.is_finite() && d.is_finite() {
                let depth = d.max(0.0);
                max_depth = max_depth.max(depth);
                clean_cov.push((pos, depth));
            }
        }
        clean_cov.sort_by(|a, b| a.0.total_cmp(&b.0));
    }

    let clean_junctions: Vec<(f64, f64, usize, String)> = junctions
        .iter()
        .filter_map(|j| {
            if j.count < cfg.min_junction_reads {
                return None;
            }
            let (lo, hi) = ordered_finite_interval(j.start, j.end)?;
            let lbl = j
                .label
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| j.count.to_string());
            Some((lo, hi, j.count, lbl))
        })
        .collect();

    let (mut x_min, mut x_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for (lo, hi) in clean_exons
        .iter()
        .map(|e| (e.start, e.end))
        .chain(clean_cov.iter().map(|&(p, _)| (p, p)))
        .chain(clean_junctions.iter().map(|&(s, e, _, _)| (s, e)))
    {
        x_min = x_min.min(lo);
        x_max = x_max.max(hi);
    }
    if !x_min.is_finite() || !x_max.is_finite() {
        return Ok(());
    }
    let genomic_span = (x_max - x_min).max(1.0);

    let dark = is_dark_theme(theme);
    let exon_color = cfg
        .exon_color
        .unwrap_or_else(|| pick_rgb(dark, [0x5f, 0xa8, 0xd3], [0x1f, 0x4e, 0x79]));
    let utr_color = cfg
        .utr_color
        .unwrap_or_else(|| pick_rgb(dark, [0x89, 0xb8, 0xd6], [0x6c, 0x99, 0xbf]));
    let intron_color = cfg
        .intron_color
        .unwrap_or_else(|| pick_rgb(dark, [0xcb, 0xd5, 0xe1], [0x33, 0x41, 0x55]));
    let cov_color = cfg
        .coverage_color
        .unwrap_or_else(|| pick_rgb(dark, [0x38, 0xbd, 0xf8], [0x2b, 0x8c, 0xbe]));
    let junc_color = cfg
        .junction_color
        .unwrap_or_else(|| pick_rgb(dark, [0xf4, 0x72, 0x62], [0xc8, 0x3e, 0x37]));

    let has_cov = !clean_cov.is_empty() && max_depth > 0.0;
    let y_scale = if has_cov { max_depth } else { 1.0 };
    let (y_gene, cds_h, utr_h) = if has_cov {
        (-0.22 * y_scale, 0.18 * y_scale, 0.09 * y_scale)
    } else {
        (0.0, 0.36, 0.18)
    };
    let mut z_next = ax.series.len() as i32;

    // 1. Optional coverage wiggle fill (y >= 0).
    if has_cov {
        let (cov_x, cov_y): (Vec<f64>, Vec<f64>) = clean_cov.iter().copied().unzip();
        let n_cov = cov_x.len();
        ax.series.push(SeriesSpec::FillBetween {
            x: cov_x,
            y1: cov_y,
            y2: vec![0.0; n_cov],
            color: cov_color,
            alpha: cfg.coverage_alpha.clamp(0.0, 1.0),
            edgecolor: Some(cov_color),
            edgewidth: 0.9,
            label: Some("Coverage".to_string()),
            hatch: HatchPattern::None,
            zorder: z_next,
        });
        z_next += 1;
    }

    // 2. Parabolic splice-junction arcs with read-count labels.
    let samples = cfg.arc_samples.clamp(8, 200);
    let max_junc_count = clean_junctions
        .iter()
        .map(|j| j.2)
        .max()
        .unwrap_or(1)
        .max(1) as f64;
    let label_fs = finite_pos_or(cfg.label_fontsize, 7.5);
    let mut y_top_extent = if has_cov {
        max_depth
    } else {
        y_gene + 0.5 * cds_h
    };

    for &(s, e, count, ref lbl) in &clean_junctions {
        let span_frac = ((e - s) / genomic_span).clamp(0.05, 1.0);
        let (y_s, y_e) = if has_cov {
            (
                sample_coverage(&clean_cov, s),
                sample_coverage(&clean_cov, e),
            )
        } else {
            let base = y_gene + 0.5 * cds_h;
            (base, base)
        };
        let y_peak = y_s.max(y_e) + (0.18 + 0.42 * span_frac.sqrt()) * y_scale;
        let y_ctrl = 2.0 * y_peak - 0.5 * (y_s + y_e);
        y_top_extent = y_top_extent.max(y_peak);

        let (arc_x, arc_y): (Vec<f64>, Vec<f64>) = (0..=samples)
            .map(|k| {
                let t = k as f64 / samples as f64;
                let omt = 1.0 - t;
                (
                    s + t * (e - s),
                    omt * omt * y_s + 2.0 * omt * t * y_ctrl + t * t * y_e,
                )
            })
            .unzip();
        let weight_frac = ((count as f64).ln_1p() / max_junc_count.ln_1p()).clamp(0.0, 1.0);
        let lw =
            cfg.min_arc_linewidth + weight_frac * (cfg.max_arc_linewidth - cfg.min_arc_linewidth);
        push_solid_line(
            ax,
            arc_x,
            arc_y,
            junc_color,
            lw,
            cfg.junction_alpha.clamp(0.0, 1.0),
            z_next + 2,
        );

        if cfg.show_junction_labels {
            let ann = push_text(
                ax,
                lbl.clone(),
                (0.5 * (s + e), y_peak),
                junc_color,
                label_fs,
                TextAlign::Center,
                TextVAlign::Center,
            );
            ann.font_weight = FontWeight::Bold;
            ann.bbox_facecolor = Some(theme.axes_facecolor.with_alpha(0.88));
            ann.bbox_pad = 1.2;
        }
    }

    // 3. Intron backbone, directional strand chevrons, and exon rectangles.
    if !clean_exons.is_empty() {
        let merged = merge_intervals(clean_exons.iter().map(|e| (e.start, e.end)).collect());
        let tx_start = merged.first().map_or(x_min, |v| v.0);
        let tx_end = merged.last().map_or(x_max, |v| v.1);
        push_solid_line(
            ax,
            vec![tx_start, tx_end],
            vec![y_gene, y_gene],
            intron_color,
            1.3,
            0.95,
            z_next,
        );

        if gene.strand != Strand::Unstranded {
            let dir = if gene.strand == Strand::Plus {
                1.0
            } else {
                -1.0
            };
            let spacing = cfg.chevron_spacing_frac.clamp(0.015, 0.5) * genomic_span;
            let (chev_dx, chev_dy) = (0.0085 * genomic_span, 0.24 * cds_h);
            for win in merged.windows(2) {
                let (intron_start, intron_len) = (win[0].1, win[1].0 - win[0].1);
                if intron_len <= 2.5 * chev_dx {
                    continue;
                }
                let n_chev = ((intron_len / spacing).floor() as usize).max(1);
                for k in 1..=n_chev {
                    let cx = intron_start + (k as f64) * intron_len / ((n_chev + 1) as f64);
                    push_solid_line(
                        ax,
                        vec![cx - dir * chev_dx, cx + dir * chev_dx, cx - dir * chev_dx],
                        vec![y_gene + chev_dy, y_gene, y_gene - chev_dy],
                        intron_color,
                        1.0,
                        0.9,
                        z_next + 1,
                    );
                }
            }
        }

        // Draw UTR first, then thick CDS on top.
        for (target_kind, h, fill) in [
            (ExonKind::Utr, utr_h, utr_color),
            (ExonKind::Cds, cds_h, exon_color),
        ] {
            for ex in clean_exons.iter().filter(|e| e.kind == target_kind) {
                ax.patches.push(PatchSpec::Rect {
                    x: ex.start,
                    y: y_gene - 0.5 * h,
                    width: ex.end - ex.start,
                    height: h,
                    facecolor: fill,
                    edgecolor: Some(intron_color),
                    edgewidth: 0.7,
                    alpha: 1.0,
                    hatch: HatchPattern::None,
                    zorder: None,
                });
            }
        }
    }

    let y_bottom_extent = y_gene - 0.5 * cds_h;
    let total_y_span = (y_top_extent - y_bottom_extent).max(0.5);
    let has_gene_name = cfg.show_gene_name && !gene.name.trim().is_empty();
    if has_gene_name {
        let strand_sym = match gene.strand {
            Strand::Plus => " (+)",
            Strand::Minus => " (-)",
            Strand::Unstranded => "",
        };
        let ann = push_text(
            ax,
            format!("{}{strand_sym}", gene.name.trim()),
            (x_min, y_bottom_extent - 0.06 * total_y_span),
            theme.label_color,
            label_fs + 0.5,
            TextAlign::Left,
            TextVAlign::Top,
        );
        ann.font_weight = FontWeight::Bold;
    }

    let x_pad = 0.03 * genomic_span;
    ax.config.xlim.get_or_insert((x_min - x_pad, x_max + x_pad));
    let bot_pad = if has_gene_name { 0.18 } else { 0.08 } * total_y_span;
    ax.config.ylim.get_or_insert((
        y_bottom_extent - bot_pad,
        y_top_extent + 0.14 * total_y_span,
    ));
    ax.config
        .xlabel
        .get_or_insert_with(|| "Genomic position (bp)".to_string());
    if has_cov {
        ax.config
            .ylabel
            .get_or_insert_with(|| "Coverage (reads)".to_string());
        let step = nice_step(max_depth, 3);
        let n_ticks = (max_depth / step).ceil() as usize;
        ax.config.yticks = Some((0..=n_ticks).map(|k| (k as f64) * step).collect());
        ax.config
            .spines
            .get_or_insert(spines(true, false, false, true));
    } else {
        ax.config.yticks = Some(Vec::new());
        ax.config.yticklabels = Some(Vec::new());
        ax.config
            .spines
            .get_or_insert(spines(false, false, false, true));
    }
    ax.config.grid_x.get_or_insert(false);
    ax.config.grid_y.get_or_insert(false);
    Ok(())
}

// ===========================================================================
// 5. Sequence Logo (Shannon Information Content + Vector Polygonal Glyphs)
// ===========================================================================

/// Standard DNA alphabet (`A, C, G, T`).
pub const DNA_ALPHABET: [char; 4] = ['A', 'C', 'G', 'T'];
/// Standard RNA alphabet (`A, C, G, U`).
pub const RNA_ALPHABET: [char; 4] = ['A', 'C', 'G', 'U'];
/// Standard 20-letter IUPAC protein amino-acid alphabet.
pub const PROTEIN_ALPHABET: [char; 20] = [
    'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W',
    'Y',
];

/// Sequence alphabet determining $K$ and maximum Shannon information $\log_2(K)$ bits.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SeqAlphabet {
    #[default]
    Dna,
    Rna,
    Protein,
    Custom(Vec<char>),
}

impl SeqAlphabet {
    /// Ordered symbols in this alphabet.
    pub fn symbols(&self) -> &[char] {
        match self {
            Self::Dna => &DNA_ALPHABET,
            Self::Rna => &RNA_ALPHABET,
            Self::Protein => &PROTEIN_ALPHABET,
            Self::Custom(v) => v.as_slice(),
        }
    }

    /// Alphabet cardinality $K$.
    pub fn len(&self) -> usize {
        self.symbols().len()
    }

    /// Returns `true` if the alphabet has zero symbols.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Theoretical maximum Shannon information $\log_2(K)$ in bits.
    pub fn max_bits(&self) -> f64 {
        let k = self.len();
        if k <= 1 { 0.0 } else { (k as f64).log2() }
    }
}

/// Standard biological color for a nucleotide or amino-acid symbol.
///
/// - **DNA / RNA**: `A` green, `C` blue, `G` amber, `T`/`U` red.
/// - **Protein chemistry palette**:
///   - Polar neutral (`G, S, T, Y, C`): green
///   - Amide (`Q, N`): purple
///   - Basic / positive (`K, R, H`): blue
///   - Acidic / negative (`D, E`): red
///   - Hydrophobic / nonpolar (`A, V, L, I, P, W, F, M`): charcoal (light) / slate-white (dark)
pub fn bio_symbol_color(ch: char, alphabet: &SeqAlphabet, dark: bool) -> Color {
    let up = ch.to_ascii_uppercase();
    match alphabet {
        SeqAlphabet::Protein => match up {
            'G' | 'S' | 'T' | 'Y' | 'C' => Color::from_srgb_u8(0x10, 0x96, 0x48),
            'Q' | 'N' => Color::from_srgb_u8(0x7b, 0x2c, 0xbf),
            'K' | 'R' | 'H' => Color::from_srgb_u8(0x25, 0x5c, 0x99),
            'D' | 'E' => Color::from_srgb_u8(0xd6, 0x28, 0x39),
            'A' | 'V' | 'L' | 'I' | 'P' | 'W' | 'F' | 'M' => {
                pick_rgb(dark, [0xdc, 0xe3, 0xec], [0x22, 0x26, 0x2c])
            }
            _ => Color::from_srgb_u8(0x64, 0x74, 0x8b),
        },
        SeqAlphabet::Dna | SeqAlphabet::Rna | SeqAlphabet::Custom(_) => match up {
            'A' => Color::from_srgb_u8(0x10, 0x96, 0x48),
            'C' => Color::from_srgb_u8(0x25, 0x5c, 0x99),
            'G' => Color::from_srgb_u8(0xf2, 0xa9, 0x1d),
            'T' | 'U' => Color::from_srgb_u8(0xd6, 0x28, 0x39),
            _ if matches!(alphabet, SeqAlphabet::Custom(_)) => {
                pick_rgb(dark, [0x7d, 0xd3, 0xfc], [0x33, 0x41, 0x55])
            }
            _ => pick_rgb(dark, [0xcb, 0xd5, 0xe1], [0x47, 0x55, 0x69]),
        },
    }
}

/// Computed probability and stacked bit-height for a single letter in a sequence logo column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeqLogoLetter {
    pub symbol: char,
    pub probability: f64,
    pub height: f64,
}

/// Computed Shannon entropy, information content ($R_i$), and ascending-height stacked letters
/// for a single motif position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeqLogoColumn {
    pub position: i64,
    pub entropy_bits: f64,
    pub information_bits: f64,
    /// Letters sorted in ascending height order (tallest consensus letter on top).
    pub letters: Vec<SeqLogoLetter>,
}

/// Configuration for a Shannon sequence logo ([`compute_seqlogo_heights`], [`apply_seqlogo`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeqLogoConfig {
    /// Alphabet determining $K$ and color palette (default [`SeqAlphabet::Dna`]).
    pub alphabet: SeqAlphabet,
    /// Fractional horizontal width of each letter column in `(0.1, 1.0]` (default `0.86`).
    pub column_width: f64,
    /// Starting sequence position index for x-axis ticks (default `1`).
    pub start_position: i64,
    /// Optional explicit x-tick labels overriding numeric `start_position..`.
    pub position_labels: Option<Vec<String>>,
    /// Optional sequence count $N$ for Schneider small-sample correction $e_n = (K-1)/(2 \ln(2) N)$.
    /// Default `None` uses exact Shannon information $R_i = \log_2(K) - H_i$.
    pub sample_size: Option<usize>,
    /// Minimum letter height in bits required to draw a glyph (default `0.015`).
    pub min_letter_height: f64,
    /// Optional per-symbol color overrides.
    pub custom_colors: Option<HashMap<char, Color>>,
    /// Glyph fill opacity in `[0.0, 1.0]` (default `0.96`).
    pub alpha: f32,
    /// Show subtle horizontal y-grid lines (default `false`).
    pub show_grid: bool,
}

impl Default for SeqLogoConfig {
    fn default() -> Self {
        Self {
            alphabet: SeqAlphabet::Dna,
            column_width: 0.86,
            start_position: 1,
            position_labels: None,
            sample_size: None,
            min_letter_height: 0.015,
            custom_colors: None,
            alpha: 0.96,
            show_grid: false,
        }
    }
}

/// Compute exact Shannon information content $R_i = \log_2(K) - H_i$ (bits) and
/// ascending-height letter stacks from a row-major `(n_positions x K)` position
/// weight or frequency matrix.
pub fn compute_seqlogo_heights(
    pwm: &[f64],
    n_positions: usize,
    cfg: &SeqLogoConfig,
) -> Result<Vec<SeqLogoColumn>, CoreError> {
    if let SeqAlphabet::Custom(ref custom_syms) = cfg.alphabet {
        let mut seen = HashSet::with_capacity(custom_syms.len());
        for &sym in custom_syms {
            if !seen.insert(sym) {
                return Err(CoreError::InvalidSpec(format!(
                    "seqlogo: custom alphabet contains duplicate symbol '{sym}'"
                )));
            }
        }
    }
    let symbols = cfg.alphabet.symbols();
    let k = symbols.len();
    if k < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "seqlogo: alphabet must have at least 2 symbols, got {k}"
        )));
    }
    let expected = n_positions.checked_mul(k).ok_or_else(|| {
        CoreError::InvalidSpec(format!(
            "seqlogo: matrix dimensions {n_positions}x{k} overflow"
        ))
    })?;
    if pwm.len() != expected {
        return Err(CoreError::DataLengthMismatch(format!(
            "seqlogo: pwm length ({}) != n_positions*K ({expected})",
            pwm.len()
        )));
    }

    let max_bits = (k as f64).log2();
    let e_n = match cfg.sample_size {
        Some(0) => {
            return Err(CoreError::InvalidSpec(
                "seqlogo: sample_size must be >= 1 when specified, got 0".to_string(),
            ));
        }
        Some(n) => ((k - 1) as f64) / (2.0 * LN_2 * (n as f64)),
        None => 0.0,
    };

    let mut columns = Vec::with_capacity(n_positions);
    for pos_idx in 0..n_positions {
        let row = &pwm[pos_idx * k..(pos_idx + 1) * k];
        let max_w = row
            .iter()
            .copied()
            .filter(|w| w.is_finite() && *w > 0.0)
            .fold(0.0_f64, f64::max);

        let position = cfg.start_position.saturating_add(pos_idx as i64);
        if max_w <= 0.0 {
            columns.push(SeqLogoColumn {
                position,
                entropy_bits: max_bits,
                information_bits: 0.0,
                letters: Vec::new(),
            });
            continue;
        }

        let mut probs = vec![0.0_f64; k];
        let mut sum_scaled = 0.0_f64;
        for (p, &w) in probs.iter_mut().zip(row) {
            if w.is_finite() && w > 0.0 {
                let s = w / max_w;
                *p = s;
                sum_scaled += s;
            }
        }
        let mut entropy = 0.0_f64;
        for p in &mut probs {
            if *p > 0.0 {
                *p /= sum_scaled;
                entropy -= *p * p.log2();
            }
        }
        let entropy = entropy.clamp(0.0, max_bits);
        let info_bits = (max_bits - entropy - e_n).max(0.0);

        let mut letters: Vec<SeqLogoLetter> = symbols
            .iter()
            .zip(&probs)
            .filter_map(|(&sym, &p)| {
                let h = p * info_bits;
                (p > 0.0 && h > 0.0).then_some(SeqLogoLetter {
                    symbol: sym,
                    probability: p,
                    height: h,
                })
            })
            .collect();
        letters.sort_by(|a, b| {
            a.height
                .total_cmp(&b.height)
                .then_with(|| a.symbol.cmp(&b.symbol))
        });

        columns.push(SeqLogoColumn {
            position,
            entropy_bits: entropy,
            information_bits: info_bits,
            letters,
        });
    }

    Ok(columns)
}

#[inline]
fn poly(coords: &[f64]) -> Vec<[f64; 2]> {
    coords.chunks_exact(2).map(|c| [c[0], c[1]]).collect()
}

#[inline]
fn rect_poly(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
}

/// Build an elliptical arc ring strip (single simple closed polygon, zero holes).
fn arc_strip_polygon(
    center: [f64; 2],
    outer_r: [f64; 2],
    inner_r: [f64; 2],
    deg_range: [f64; 2],
    steps: usize,
) -> Vec<[f64; 2]> {
    let ([cx, cy], [rx_o, ry_o], [rx_i, ry_i], [d0, d1]) = (center, outer_r, inner_r, deg_range);
    let n = steps.max(4);
    let pt = |i: usize, rx: f64, ry: f64| {
        let rad = (d0 + (i as f64 / n as f64) * (d1 - d0)) * PI / 180.0;
        [
            (cx + rx * rad.cos()).clamp(0.0, 1.0),
            (cy + ry * rad.sin()).clamp(0.0, 1.0),
        ]
    };
    (0..=n)
        .map(|i| pt(i, rx_o, ry_o))
        .chain((0..=n).rev().map(|i| pt(i, rx_i, ry_i)))
        .collect()
}

/// Thicken an open 2D centerline polyline into a single closed ribbon polygon inside `[0, 1]^2`.
fn ribbon_polygon(centerline: &[[f64; 2]], half_wx: f64, half_wy: f64) -> Vec<[f64; 2]> {
    let n = centerline.len();
    if n < 2 {
        return Vec::new();
    }
    let (mut left, mut right) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let prev = centerline[i.saturating_sub(1)];
        let next = centerline[(i + 1).min(n - 1)];
        let (dx, dy) = (next[0] - prev[0], next[1] - prev[1]);
        let len = dx.hypot(dy).max(1e-9);
        let (nx, ny) = (-dy / len, dx / len);
        let [px, py] = centerline[i];
        left.push([
            (px + nx * half_wx).clamp(0.0, 1.0),
            (py + ny * half_wy).clamp(0.0, 1.0),
        ]);
        right.push([
            (px - nx * half_wx).clamp(0.0, 1.0),
            (py - ny * half_wy).clamp(0.0, 1.0),
        ]);
    }
    left.extend(right.into_iter().rev());
    left
}

/// Return one or more simple non-self-intersecting filled polygons in `[0, 1] x [0, 1]`
/// representing a crisp sans-serif uppercase glyph for all 21 DNA/RNA/protein symbols.
fn glyph_polygons(ch: char) -> Option<Vec<Vec<[f64; 2]>>> {
    let polys = match ch.to_ascii_uppercase() {
        'A' => vec![
            poly(&[
                0.02, 0.0, 0.23, 0.0, 0.50, 0.78, 0.77, 0.0, 0.98, 0.0, 0.62, 1.0, 0.38, 1.0,
            ]),
            poly(&[0.19, 0.24, 0.81, 0.24, 0.75, 0.40, 0.25, 0.40]),
        ],
        'C' => vec![arc_strip_polygon(
            [0.54, 0.50],
            [0.50, 0.50],
            [0.29, 0.32],
            [38.0, 322.0],
            20,
        )],
        'D' => vec![
            rect_poly(0.04, 0.0, 0.26, 1.0),
            arc_strip_polygon([0.26, 0.50], [0.70, 0.50], [0.48, 0.33], [-90.0, 90.0], 16),
        ],
        'E' => vec![poly(&[
            0.06, 0.0, 0.96, 0.0, 0.96, 0.16, 0.28, 0.16, 0.28, 0.43, 0.86, 0.43, 0.86, 0.59, 0.28,
            0.59, 0.28, 0.84, 0.96, 0.84, 0.96, 1.0, 0.06, 1.0,
        ])],
        'F' => vec![poly(&[
            0.06, 0.0, 0.28, 0.0, 0.28, 0.44, 0.86, 0.44, 0.86, 0.60, 0.28, 0.60, 0.28, 0.84, 0.96,
            0.84, 0.96, 1.0, 0.06, 1.0,
        ])],
        'G' => vec![
            arc_strip_polygon([0.54, 0.50], [0.50, 0.50], [0.29, 0.32], [38.0, 344.0], 22),
            rect_poly(0.52, 0.38, 0.98, 0.54),
            rect_poly(0.77, 0.06, 0.98, 0.54),
        ],
        'H' => vec![poly(&[
            0.04, 0.0, 0.26, 0.0, 0.26, 0.42, 0.74, 0.42, 0.74, 0.0, 0.96, 0.0, 0.96, 1.0, 0.74,
            1.0, 0.74, 0.58, 0.26, 0.58, 0.26, 1.0, 0.04, 1.0,
        ])],
        'I' => vec![poly(&[
            0.14, 0.0, 0.86, 0.0, 0.86, 0.16, 0.61, 0.16, 0.61, 0.84, 0.86, 0.84, 0.86, 1.0, 0.14,
            1.0, 0.14, 0.84, 0.39, 0.84, 0.39, 0.16, 0.14, 0.16,
        ])],
        'K' => vec![
            rect_poly(0.04, 0.0, 0.26, 1.0),
            poly(&[0.24, 0.42, 0.73, 1.0, 0.98, 1.0, 0.43, 0.42]),
            poly(&[0.32, 0.54, 0.51, 0.54, 0.98, 0.0, 0.73, 0.0]),
        ],
        'L' => vec![poly(&[
            0.06, 0.0, 0.96, 0.0, 0.96, 0.17, 0.28, 0.17, 0.28, 1.0, 0.06, 1.0,
        ])],
        'M' => vec![poly(&[
            0.02, 0.0, 0.21, 0.0, 0.21, 0.68, 0.44, 0.18, 0.56, 0.18, 0.79, 0.68, 0.79, 0.0, 0.98,
            0.0, 0.98, 1.0, 0.74, 1.0, 0.50, 0.46, 0.26, 1.0, 0.02, 1.0,
        ])],
        'N' => vec![poly(&[
            0.04, 0.0, 0.25, 0.0, 0.25, 0.66, 0.74, 0.0, 0.96, 0.0, 0.96, 1.0, 0.75, 1.0, 0.75,
            0.34, 0.26, 1.0, 0.04, 1.0,
        ])],
        'P' => vec![
            rect_poly(0.06, 0.0, 0.28, 1.0),
            arc_strip_polygon([0.28, 0.70], [0.66, 0.30], [0.44, 0.15], [-90.0, 90.0], 14),
        ],
        'Q' => vec![
            arc_strip_polygon([0.50, 0.52], [0.46, 0.48], [0.25, 0.31], [90.0, 270.0], 14),
            arc_strip_polygon([0.50, 0.52], [0.46, 0.48], [0.25, 0.31], [-90.0, 90.0], 14),
            poly(&[0.56, 0.26, 0.73, 0.34, 0.98, 0.0, 0.79, 0.0]),
        ],
        'R' => vec![
            rect_poly(0.06, 0.0, 0.28, 1.0),
            arc_strip_polygon([0.28, 0.70], [0.66, 0.30], [0.44, 0.15], [-90.0, 90.0], 14),
            poly(&[0.44, 0.46, 0.65, 0.46, 0.96, 0.0, 0.72, 0.0]),
        ],
        'S' => vec![ribbon_polygon(
            &poly(&[
                0.86, 0.80, 0.72, 0.90, 0.48, 0.92, 0.25, 0.86, 0.16, 0.73, 0.24, 0.59, 0.50, 0.50,
                0.76, 0.41, 0.84, 0.27, 0.74, 0.13, 0.50, 0.08, 0.25, 0.11, 0.12, 0.21,
            ]),
            0.11,
            0.085,
        )],
        'T' => vec![poly(&[
            0.02, 1.0, 0.98, 1.0, 0.98, 0.83, 0.61, 0.83, 0.61, 0.0, 0.39, 0.0, 0.39, 0.83, 0.02,
            0.83,
        ])],
        'U' => {
            let steps = 14usize;
            let arc = |i: usize, rx: f64, ry: f64| {
                let rad = PI + (i as f64) * PI / (steps as f64);
                [0.50 + rx * rad.cos(), 0.36 + ry * rad.sin()]
            };
            let mut pts = vec![[0.04, 1.0], [0.04, 0.36]];
            pts.extend((1..steps).map(|i| arc(i, 0.46, 0.36)));
            pts.extend([[0.96, 0.36], [0.96, 1.0], [0.74, 1.0], [0.74, 0.36]]);
            pts.extend((1..steps).rev().map(|i| arc(i, 0.24, 0.19)));
            pts.extend([[0.26, 0.36], [0.26, 1.0]]);
            vec![pts]
        }
        'V' => vec![poly(&[
            0.02, 1.0, 0.24, 1.0, 0.50, 0.20, 0.76, 1.0, 0.98, 1.0, 0.62, 0.0, 0.38, 0.0,
        ])],
        'W' => vec![poly(&[
            0.01, 1.0, 0.19, 1.0, 0.30, 0.26, 0.43, 0.82, 0.57, 0.82, 0.70, 0.26, 0.81, 1.0, 0.99,
            1.0, 0.79, 0.0, 0.61, 0.0, 0.50, 0.50, 0.39, 0.0, 0.21, 0.0,
        ])],
        'Y' => vec![poly(&[
            0.02, 1.0, 0.26, 1.0, 0.50, 0.56, 0.74, 1.0, 0.98, 1.0, 0.61, 0.42, 0.61, 0.0, 0.39,
            0.0, 0.39, 0.42,
        ])],
        _ => return None,
    };
    Some(polys)
}

/// Emit a publication-grade Shannon information sequence logo into `ax`.
///
/// `pwm` is a row-major flat array of shape `(n_positions, cfg.alphabet.len())` containing
/// raw counts, weights, or probabilities at each motif position. Letters are stacked in
/// ascending height order using crisp vector-polygonal `PatchSpec::Polygon` glyphs
/// (with automatic scaled text fallback for custom non-standard symbols).
pub fn apply_seqlogo(
    ax: &mut AxesSpec,
    pwm: &[f64],
    n_positions: usize,
    cfg: &SeqLogoConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    if !cfg.column_width.is_finite() || cfg.column_width <= 0.05 || cfg.column_width > 1.0 {
        return Err(CoreError::InvalidSpec(format!(
            "seqlogo: column_width must be in (0.05, 1.0], got {}",
            cfg.column_width
        )));
    }
    require_nonneg_finite("seqlogo", "min_letter_height", cfg.min_letter_height)?;
    require_alpha("seqlogo", "alpha", cfg.alpha)?;

    let columns = compute_seqlogo_heights(pwm, n_positions, cfg)?;
    if columns.is_empty() {
        return Ok(());
    }

    let dark = is_dark_theme(theme);
    let half_w = 0.5 * cfg.column_width;
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let max_bits = cfg.alphabet.max_bits().max(1.0);

    let mut xticks = Vec::with_capacity(n_positions);
    let mut xticklabels = Vec::with_capacity(n_positions);

    for (idx, col) in columns.iter().enumerate() {
        let cx = col.position as f64;
        xticks.push(cx);
        xticklabels.push(
            cfg.position_labels
                .as_ref()
                .and_then(|v| v.get(idx))
                .cloned()
                .unwrap_or_else(|| col.position.to_string()),
        );

        let (x0, dx) = (cx - half_w, cfg.column_width);
        let mut y_cursor = 0.0_f64;
        for letter in &col.letters {
            let y0 = y_cursor;
            let y1 = y_cursor + letter.height;
            y_cursor = y1;
            if letter.height < cfg.min_letter_height {
                continue;
            }

            let color = cfg
                .custom_colors
                .as_ref()
                .and_then(|map| {
                    map.get(&letter.symbol)
                        .or_else(|| map.get(&letter.symbol.to_ascii_uppercase()))
                })
                .copied()
                .unwrap_or_else(|| bio_symbol_color(letter.symbol, &cfg.alphabet, dark));

            if let Some(polys) = glyph_polygons(letter.symbol) {
                let dy = y1 - y0;
                for poly in polys {
                    ax.patches.push(PatchSpec::Polygon {
                        points: poly
                            .into_iter()
                            .map(|[u, v]| [x0 + u * dx, y0 + v * dy])
                            .collect(),
                        facecolor: color,
                        edgecolor: None,
                        edgewidth: 0.0,
                        alpha,
                        hatch: HatchPattern::None,
                        zorder: None,
                        exclude_from_bounds: false,
                    });
                }
            } else {
                let fs = (6.0 + 18.0 * (letter.height / max_bits)).clamp(6.0, 26.0);
                push_text(
                    ax,
                    letter.symbol.to_string(),
                    (cx, 0.5 * (y0 + y1)),
                    color,
                    fs,
                    TextAlign::Center,
                    TextVAlign::Center,
                )
                .font_weight = FontWeight::Bold;
            }
        }
    }

    let first_x = columns[0].position as f64;
    let last_x = columns[columns.len() - 1].position as f64;
    ax.config.xticks = Some(xticks);
    ax.config.xticklabels = Some(xticklabels);
    ax.config.xlim.get_or_insert((first_x - 0.6, last_x + 0.6));
    ax.config.ylim.get_or_insert((0.0, max_bits * 1.05));
    ax.config
        .xlabel
        .get_or_insert_with(|| "Position".to_string());
    ax.config
        .ylabel
        .get_or_insert_with(|| r"Information ($R_i$, bits)".to_string());
    ax.config.grid_x = Some(false);
    ax.config.grid_y.get_or_insert(cfg.show_grid);
    ax.config
        .spines
        .get_or_insert(spines(true, false, false, true));
    Ok(())
}

// ===========================================================================
// Unit Tests
// ===========================================================================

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
    fn manhattan_layout_clamping_thresholds_and_lead_labels() {
        let theme = Theme::ultraplot();
        let mut ax = test_axes();

        let chroms = ["chr2", "chr1", "chr1", "chr1", "chrX", "chr10", "chr1"];
        let positions = [1_000.0, 100.0, 200.0, 300.0, 500.0, 800.0, f64::NAN];
        let pvalues = [1e-9, 0.5, 0.0, 1e-6, 1e-12, 0.2, 1e-8];
        let labels = ["rs2", "rs1a", "rs_zero", "rs1b", "rsX", "rs10", "rs_nan"];

        let cfg = ManhattanConfig {
            max_neg_log10_p: Some(40.0),
            ..Default::default()
        };

        apply_manhattan(
            &mut ax,
            &chroms,
            &positions,
            &pvalues,
            Some(&labels),
            &cfg,
            &theme,
        )
        .unwrap();
        assert!(ax.validate().is_ok());

        // Natural chromosome sort order: chr1, chr2, chr10, chrX.
        let xticklabels = ax.config.xticklabels.as_ref().unwrap();
        assert_eq!(xticklabels, &["chr1", "chr2", "chr10", "chrX"]);

        // Tick centers strictly increase with inter-chromosome gaps.
        let xticks = ax.config.xticks.as_ref().unwrap();
        assert_eq!(xticks.len(), 4);
        assert!(xticks.windows(2).all(|w| w[1] > w[0]));

        // Genome-wide (5e-8) and suggestive (1e-5) dashed HLines present.
        let hlines: Vec<f64> = ax
            .patches
            .iter()
            .filter_map(|p| match p {
                PatchSpec::HLine { y, linestyle, .. } if *linestyle == LineStyle::Dashed => {
                    Some(*y)
                }
                _ => None,
            })
            .collect();
        assert_eq!(hlines.len(), 2);
        assert!((hlines[0] - (-5e-8_f64.log10())).abs() < 1e-9);
        assert!((hlines[1] - 5.0).abs() < 1e-9);

        // Zero p-value was clamped finitely to max_neg_log10_p (40.0) without inf/NaN.
        let sig_series = ax
            .series
            .iter()
            .find(|s| s.label() == Some("Genome-wide significant"))
            .unwrap();
        if let SeriesSpec::Scatter { y, .. } = sig_series {
            assert!(y.iter().all(|v| v.is_finite()));
            assert!(y.iter().any(|&v| (v - 40.0).abs() < 1e-9));
        } else {
            panic!("expected Scatter series");
        }

        // Significant lead SNPs auto-annotated.
        let ann_texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
        assert!(ann_texts.contains(&"rs_zero"));
        assert!(ann_texts.contains(&"rsX"));
        assert!(ann_texts.contains(&"rs2"));
        assert!(!ann_texts.contains(&"rs_nan"));
    }

    #[test]
    fn miami_mirrors_trait_b_downward_on_shared_chromosomes() {
        let theme = Theme::ultraplot();
        let mut ax = test_axes();

        let c_top = ["1", "1", "2"];
        let p_top = [100.0, 500.0, 200.0];
        let pv_top = [1e-10, 0.05, 1e-4];
        let l_top = ["SNP_A1", "SNP_A2", "SNP_A3"];

        let c_bot = ["1", "2", "3"];
        let p_bot = [300.0, 600.0, 150.0];
        let pv_bot = [1e-12, 0.2, 1e-9];
        let l_bot = ["SNP_B1", "SNP_B2", "SNP_B3"];

        let cfg = MiamiConfig {
            top_label: Some("Trait A".to_string()),
            bottom_label: Some("Trait B".to_string()),
            ..Default::default()
        };

        apply_miami(
            &mut ax,
            &c_top,
            &p_top,
            &pv_top,
            Some(&l_top),
            &c_bot,
            &p_bot,
            &pv_bot,
            Some(&l_bot),
            &cfg,
            &theme,
        )
        .unwrap();
        assert!(ax.validate().is_ok());

        // Union of chromosomes: 1, 2, 3.
        assert_eq!(
            ax.config.xticklabels.as_deref(),
            Some(&["1".to_string(), "2".to_string(), "3".to_string()][..])
        );

        // Both positive (Trait A) and negative (Trait B) y values exist.
        let mut has_pos = false;
        let mut has_neg = false;
        for s in &ax.series {
            if let SeriesSpec::Scatter { y, .. } = s {
                for &v in y {
                    if v > 0.0 {
                        has_pos = true;
                    }
                    if v < 0.0 {
                        has_neg = true;
                    }
                }
            }
        }
        assert!(has_pos && has_neg);

        // Baseline at y = 0 plus mirrored threshold lines.
        assert!(ax.patches.iter().any(|p| matches!(
            p,
            PatchSpec::HLine { y, linestyle: LineStyle::Solid, .. } if y.abs() < 1e-12
        )));

        // Y-tick labels are non-negative magnitudes.
        let ylbls = ax.config.yticklabels.as_ref().unwrap();
        assert!(ylbls.iter().all(|s| !s.starts_with('-')));
    }

    #[test]
    fn scrna_dotplot_emits_sized_colormapped_grid_and_handles_nan() {
        let theme = Theme::ultraplot();
        let mut ax = test_axes();

        let groups = ["T cells", "B cells", "Monocytes"];
        let genes = ["CD3D", "MS4A1", "LYZ", "NKG7"];
        let pct = [
            92.0,
            2.0,
            5.0,
            40.0, // T cells
            1.0,
            95.0,
            3.0,
            f64::NAN, // B cells (with NaN)
            4.0,
            1.0,
            98.0,
            10.0, // Monocytes
        ];
        let expr = [
            2.8, 0.1, 0.2, 1.1, // T cells
            0.0, 3.1, 0.1, 0.5, // B cells
            0.2, 0.0, 3.5, 0.3, // Monocytes
        ];

        let cfg = ScRnaDotPlotConfig {
            color_norm: ColorNorm::TwoSlope { vcenter: 1.5 },
            ..Default::default()
        };

        apply_scrna_dotplot(&mut ax, &groups, &genes, &pct, &expr, &cfg, &theme).unwrap();
        assert!(ax.validate().is_ok());
        assert_eq!(ax.config.color_norm, ColorNorm::TwoSlope { vcenter: 1.5 });
        assert_eq!(
            ax.config.xticklabels.as_deref(),
            Some(
                &[
                    "CD3D".to_string(),
                    "MS4A1".to_string(),
                    "LYZ".to_string(),
                    "NKG7".to_string()
                ][..]
            )
        );
        // Group 0 ("T cells") sits at top row y = 2 -> reversed yticklabels.
        assert_eq!(
            ax.config.yticklabels.as_deref(),
            Some(
                &[
                    "Monocytes".to_string(),
                    "B cells".to_string(),
                    "T cells".to_string()
                ][..]
            )
        );

        // 11 valid dots (1 NaN skipped), sizes monotonically track pct_expressed.
        assert_eq!(ax.series.len(), 1);
        if let SeriesSpec::Scatter {
            x,
            y,
            sizes,
            c_values,
            colormap,
            ..
        } = &ax.series[0]
        {
            assert_eq!(x.len(), 11);
            assert_eq!(y.len(), 11);
            assert_eq!(sizes.len(), 11);
            assert_eq!(c_values.as_ref().unwrap().len(), 11);
            assert_eq!(colormap.as_deref(), Some("Reds"));
            // T cells CD3D (92%) > T cells MS4A1 (2%).
            assert!(sizes[0] > sizes[1]);
        } else {
            panic!("expected Scatter series");
        }
    }

    #[test]
    fn upset_exact_intersections_sorting_and_synchronized_panels() {
        let theme = Theme::ultraplot();
        let set_names = ["RNA-seq", "ATAC-seq", "ChIP-seq"];
        // Exclusive memberships:
        // mask 0b001 (RNA only): 4
        // mask 0b011 (RNA & ATAC): 6
        // mask 0b111 (all three): 2
        // mask 0b100 (ChIP only): 3
        // mask 0b000 (none): 1 (excluded by min_degree = 1)
        let masks = [
            0b001, 0b001, 0b001, 0b001, 0b011, 0b011, 0b011, 0b011, 0b011, 0b011, 0b111, 0b111,
            0b100, 0b100, 0b100, 0b000,
        ];

        let cfg = UpSetConfig::default();
        let data = compute_upset_intersections(&set_names, &masks, &cfg).unwrap();

        // Set sizes: RNA = 4+6+2 = 12, ATAC = 6+2 = 8, ChIP = 2+3 = 5.
        assert_eq!(data.set_sizes, vec![12, 8, 5]);
        // Sorted by frequency descending: 6 (0b011), 4 (0b001), 3 (0b100), 2 (0b111).
        let counts: Vec<(u64, usize)> = data
            .intersections
            .iter()
            .map(|i| (i.mask, i.count))
            .collect();
        assert_eq!(counts, vec![(0b011, 6), (0b001, 4), (0b100, 3), (0b111, 2)]);

        // Sort by degree ascending: deg 1 (4, 3), deg 2 (6), deg 3 (2).
        let cfg_deg = UpSetConfig {
            sort_by: UpSetSortBy::Degree,
            ..Default::default()
        };
        let data_deg = compute_upset_intersections(&set_names, &masks, &cfg_deg).unwrap();
        let degs: Vec<usize> = data_deg.intersections.iter().map(|i| i.degree).collect();
        assert_eq!(degs, vec![1, 1, 2, 3]);

        // Also test from_sets convenience constructor with duplicates.
        let s0 = ["g1", "g2", "g3", "g1"];
        let s1 = ["g2", "g3", "g4"];
        let s2 = ["g3", "g5"];
        let from_sets =
            compute_upset_from_sets(&set_names, &[&s0[..], &s1[..], &s2[..]], &cfg).unwrap();
        assert_eq!(from_sets.set_sizes, vec![3, 3, 2]);
        assert_eq!(
            from_sets
                .intersections
                .iter()
                .map(|i| i.count)
                .sum::<usize>(),
            5
        );

        // Render all 3 synchronized panels and verify shared axis limits.
        let mut ax_bars = test_axes();
        let mut ax_mat = test_axes();
        let mut ax_sizes = test_axes();
        apply_upset_bars(&mut ax_bars, &data, &cfg, &theme).unwrap();
        apply_upset_matrix(&mut ax_mat, &data, &cfg, &theme).unwrap();
        apply_upset_set_sizes(&mut ax_sizes, &data, &cfg, &theme).unwrap();

        assert!(ax_bars.validate().is_ok());
        assert!(ax_mat.validate().is_ok());
        assert!(ax_sizes.validate().is_ok());

        // Top bars and matrix share exact xlim; matrix and left set-sizes share exact ylim.
        assert_eq!(ax_bars.config.xlim, ax_mat.config.xlim);
        assert_eq!(ax_mat.config.ylim, ax_sizes.config.ylim);
        // Alternating row shading HSpan patches exist on matrix.
        assert!(
            ax_mat
                .patches
                .iter()
                .any(|p| matches!(p, PatchSpec::HSpan { .. }))
        );
        // Connector lines emitted for multi-set intersections (0b011 and 0b111 => 2 lines).
        let connector_lines = ax_mat
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Line { .. }))
            .count();
        assert_eq!(connector_lines, 2);
    }

    #[test]
    fn gene_track_emits_cds_utr_chevrons_coverage_and_parabolic_junctions() {
        let theme = Theme::ultraplot();
        let mut ax = test_axes();

        let gene = GeneModel {
            name: "BRCA1".to_string(),
            strand: Strand::Plus,
            exons: vec![
                Exon::utr(100.0, 200.0),
                Exon::cds(200.0, 450.0),
                Exon::cds(900.0, 1200.0),
                Exon::cds(1600.0, 1850.0),
                Exon::utr(1850.0, 2000.0),
            ],
        };
        let cov = CoverageTrack {
            positions: vec![
                100.0, 300.0, 450.0, 650.0, 900.0, 1100.0, 1400.0, 1750.0, 2000.0,
            ],
            depth: vec![15.0, 82.0, 75.0, 2.0, 70.0, 95.0, 1.0, 60.0, 10.0],
        };
        let junctions = vec![
            SpliceJunction::new(450.0, 900.0, 48),
            SpliceJunction::new(1200.0, 1600.0, 32),
            SpliceJunction::new(450.0, 1600.0, 7),
        ];

        let cfg = GeneTrackConfig::default();
        apply_gene_track(&mut ax, &gene, Some(&cov), &junctions, &cfg, &theme).unwrap();
        assert!(ax.validate().is_ok());

        // 5 exon rectangles with CDS strictly thicker than UTR.
        let mut cds_heights = Vec::new();
        let mut utr_heights = Vec::new();
        for p in &ax.patches {
            if let PatchSpec::Rect { width, height, .. } = p {
                if (*width - 100.0).abs() < 1e-6 || (*width - 150.0).abs() < 1e-6 {
                    utr_heights.push(*height);
                } else {
                    cds_heights.push(*height);
                }
            }
        }
        assert_eq!(cds_heights.len(), 3);
        assert_eq!(utr_heights.len(), 2);
        assert!(cds_heights[0] > utr_heights[0] * 1.5);

        // Coverage FillBetween present.
        assert!(
            ax.series
                .iter()
                .any(|s| matches!(s, SeriesSpec::FillBetween { .. }))
        );

        // Parabolic splice arcs (samples + 1 = 41 points each) + intron line + chevrons.
        let arc_count = ax
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Line { x, .. } if x.len() == cfg.arc_samples + 1))
            .count();
        assert_eq!(arc_count, 3);

        // Directional chevron 3-point polylines inside the 2 true introns.
        let chevron_count = ax
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Line { x, .. } if x.len() == 3))
            .count();
        assert!(chevron_count >= 2);

        // Junction count labels and gene name present.
        let texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
        assert!(texts.contains(&"48"));
        assert!(texts.contains(&"32"));
        assert!(texts.contains(&"7"));
        assert!(texts.contains(&"BRCA1 (+)"));
    }

    #[test]
    fn seqlogo_exact_shannon_bits_dna_and_protein_and_glyphs() {
        let theme = Theme::ultraplot();

        // 1. Exact Shannon bits for DNA (K = 4 -> max 2.0 bits):
        // Col 0: pure A ([1, 0, 0, 0]) => R = 2.0 bits, H = 0.0 bits
        // Col 1: uniform ([0.25, 0.25, 0.25, 0.25]) => R = 0.0 bits, H = 2.0 bits
        // Col 2: 50/50 C/G ([0, 0.5, 0.5, 0]) => H = 1.0 bit, R = 1.0 bit (each height 0.5)
        // Col 3: raw counts [10, 30, 0, 60] => A=0.1, C=0.3, T=0.6 stacked ascending
        let dna_pwm = [
            1.0, 0.0, 0.0, 0.0, // pure A
            0.25, 0.25, 0.25, 0.25, // uniform
            0.0, 0.5, 0.5, 0.0, // 50/50 C/G
            10.0, 30.0, 0.0, 60.0, // ascending stack A < C < T
        ];
        let cfg = SeqLogoConfig::default();
        let cols = compute_seqlogo_heights(&dna_pwm, 4, &cfg).unwrap();

        assert!((cols[0].entropy_bits - 0.0).abs() < 1e-12);
        assert!((cols[0].information_bits - 2.0).abs() < 1e-12);
        assert_eq!(cols[0].letters.len(), 1);
        assert_eq!(cols[0].letters[0].symbol, 'A');
        assert!((cols[0].letters[0].height - 2.0).abs() < 1e-12);

        assert!((cols[1].entropy_bits - 2.0).abs() < 1e-12);
        assert!((cols[1].information_bits - 0.0).abs() < 1e-12);
        assert!(cols[1].letters.is_empty());

        assert!((cols[2].entropy_bits - 1.0).abs() < 1e-12);
        assert!((cols[2].information_bits - 1.0).abs() < 1e-12);
        assert_eq!(cols[2].letters.len(), 2);
        assert!((cols[2].letters[0].height - 0.5).abs() < 1e-12);
        assert!((cols[2].letters[1].height - 0.5).abs() < 1e-12);

        // Ascending stack order: A (0.1) < C (0.3) < T (0.6).
        let syms: Vec<char> = cols[3].letters.iter().map(|l| l.symbol).collect();
        assert_eq!(syms, vec!['A', 'C', 'T']);
        assert!(
            cols[3]
                .letters
                .windows(2)
                .all(|w| w[0].height <= w[1].height)
        );
        let sum_h: f64 = cols[3].letters.iter().map(|l| l.height).sum();
        assert!((sum_h - cols[3].information_bits).abs() < 1e-12);

        let mut ax = test_axes();
        apply_seqlogo(&mut ax, &dna_pwm, 4, &cfg, &theme).unwrap();
        assert!(ax.validate().is_ok());
        assert!(
            ax.patches
                .iter()
                .any(|p| matches!(p, PatchSpec::Polygon { .. }))
        );
        assert_eq!(ax.config.xticks.as_deref(), Some(&[1.0, 2.0, 3.0, 4.0][..]));

        // 2. Exact Shannon bits for Protein (K = 20 -> max log2(20) bits).
        let mut prot_pwm = vec![0.0_f64; 40];
        prot_pwm[0] = 1.0; // Pure 'A' at col 0 => log2(20)
        for j in 0..20 {
            prot_pwm[20 + j] = 1.0; // Uniform at col 1 => 0.0
        }
        let prot_cfg = SeqLogoConfig {
            alphabet: SeqAlphabet::Protein,
            ..Default::default()
        };
        let prot_cols = compute_seqlogo_heights(&prot_pwm, 2, &prot_cfg).unwrap();
        assert!((prot_cols[0].information_bits - 20.0_f64.log2()).abs() < 1e-12);
        assert!((prot_cols[1].information_bits - 0.0).abs() < 1e-12);

        // 3. Verify all 21 bio vector glyphs produce valid finite polygons inside [0, 1]^2.
        for &ch in DNA_ALPHABET
            .iter()
            .chain(RNA_ALPHABET.iter())
            .chain(PROTEIN_ALPHABET.iter())
        {
            let polys = glyph_polygons(ch).expect("missing bio glyph");
            assert!(!polys.is_empty());
            for poly in polys {
                assert!(poly.len() >= 3);
                for [x, y] in poly {
                    assert!(x.is_finite() && (0.0..=1.0).contains(&x));
                    assert!(y.is_finite() && (0.0..=1.0).contains(&y));
                }
            }
        }
    }

    #[test]
    fn graceful_empty_and_nan_inputs_never_panic() {
        let theme = Theme::ultraplot();

        let mut ax1 = test_axes();
        apply_manhattan(
            &mut ax1,
            &[],
            &[],
            &[],
            None,
            &ManhattanConfig::default(),
            &theme,
        )
        .unwrap();

        let mut ax2 = test_axes();
        apply_scrna_dotplot(
            &mut ax2,
            &[],
            &[],
            &[],
            &[],
            &ScRnaDotPlotConfig::default(),
            &theme,
        )
        .unwrap();

        let empty_upset =
            compute_upset_intersections(&["A", "B"], &[], &UpSetConfig::default()).unwrap();
        let mut ax3 = test_axes();
        apply_upset_bars(&mut ax3, &empty_upset, &UpSetConfig::default(), &theme).unwrap();
        apply_upset_matrix(&mut ax3, &empty_upset, &UpSetConfig::default(), &theme).unwrap();
        apply_upset_set_sizes(&mut ax3, &empty_upset, &UpSetConfig::default(), &theme).unwrap();

        let empty_gene = GeneModel {
            name: String::new(),
            strand: Strand::Unstranded,
            exons: vec![Exon::cds(f64::NAN, 10.0)],
        };
        let mut ax4 = test_axes();
        apply_gene_track(
            &mut ax4,
            &empty_gene,
            None,
            &[],
            &GeneTrackConfig::default(),
            &theme,
        )
        .unwrap();

        let mut ax5 = test_axes();
        let nan_pwm = [f64::NAN, -1.0, f64::INFINITY, 0.0];
        apply_seqlogo(&mut ax5, &nan_pwm, 1, &SeqLogoConfig::default(), &theme).unwrap();
    }

    #[test]
    fn manhattan_excludes_invalid_pvalue_chroms_and_outlier_positions() {
        let theme = Theme::ultraplot();
        let mut ax = test_axes();

        let chroms = [
            "chr1", "chr1", "chr1", "chr1", "chr1", "chr2", "chr2", "chr2", "chr3",
        ];
        let positions = [100.0, 200.0, 1e9, 2e9, 3e9, 50.0, 100.0, 150.0, 500.0];
        let pvalues = [
            1e-4,
            0.2,
            f64::NAN,
            -0.1,
            1.5,
            f64::NAN,
            f64::INFINITY,
            1.2,
            0.01,
        ];

        apply_manhattan(
            &mut ax,
            &chroms,
            &positions,
            &pvalues,
            None,
            &ManhattanConfig::default(),
            &theme,
        )
        .unwrap();
        assert!(ax.validate().is_ok());

        // chr2 has only invalid p-values, so it must not appear on the x-axis.
        assert_eq!(
            ax.config.xticklabels.as_deref(),
            Some(&["chr1".to_string(), "chr3".to_string()][..])
        );
        // Outlier positions on skipped chr1 rows must not stretch xlim anywhere near 1e9.
        let (x_lo, x_hi) = ax.config.xlim.unwrap();
        assert!(x_lo.is_finite() && x_hi.is_finite());
        assert!(
            x_hi - x_lo < 10_000.0,
            "span stretched by skipped rows: {x_lo}..{x_hi}"
        );

        // Total plotted points == 3 (chr1: 1e-4, 0.2; chr3: 0.01).
        let n_pts: usize = ax
            .series
            .iter()
            .map(|s| match s {
                SeriesSpec::Scatter { x, .. } => x.len(),
                _ => 0,
            })
            .sum();
        assert_eq!(n_pts, 3);

        // All-invalid p-values should leave axes clean with no regions/ticks.
        let mut ax_empty = test_axes();
        apply_manhattan(
            &mut ax_empty,
            &["chr1", "chr2"],
            &[100.0, 200.0],
            &[f64::NAN, 1.5],
            None,
            &ManhattanConfig::default(),
            &theme,
        )
        .unwrap();
        assert!(ax_empty.series.is_empty());
        assert!(ax_empty.config.xticks.is_none());
    }

    #[test]
    fn miami_filters_invalid_pvalues_per_trait_without_stretching_spans() {
        let theme = Theme::ultraplot();
        let mut ax = test_axes();

        // Top: chr1 valid + huge outlier with p > 1.0; chr2 invalid; chr3 invalid.
        let c_top = ["chr1", "chr1", "chr2", "chr3"];
        let pos_top = [100.0, 1e9, 500.0, 200.0];
        let p_top = [1e-5, 1.5, f64::NAN, -0.1];

        // Bottom: chr2 valid; chr3 invalid.
        let c_bot = ["chr2", "chr3"];
        let pos_bot = [600.0, 250.0];
        let p_bot = [1e-9, f64::INFINITY];

        apply_miami(
            &mut ax,
            &c_top,
            &pos_top,
            &p_top,
            None,
            &c_bot,
            &pos_bot,
            &p_bot,
            None,
            &MiamiConfig::default(),
            &theme,
        )
        .unwrap();
        assert!(ax.validate().is_ok());

        // chr1 (valid in top) and chr2 (valid in bottom) remain; chr3 (invalid in both) is dropped.
        assert_eq!(
            ax.config.xticklabels.as_deref(),
            Some(&["chr1".to_string(), "chr2".to_string()][..])
        );
        let (x_lo, x_hi) = ax.config.xlim.unwrap();
        assert!(
            x_hi - x_lo < 10_000.0,
            "span stretched by skipped row: {x_lo}..{x_hi}"
        );
    }

    #[test]
    fn manhattan_and_miami_reject_invalid_config_fields() {
        let theme = Theme::ultraplot();
        let c = ["chr1"];
        let pos = [100.0];
        let p = [0.05];

        let bad_configs = [
            ManhattanConfig {
                max_neg_log10_p: Some(0.0),
                ..Default::default()
            },
            ManhattanConfig {
                max_neg_log10_p: Some(-5.0),
                ..Default::default()
            },
            ManhattanConfig {
                max_neg_log10_p: Some(f64::NAN),
                ..Default::default()
            },
            ManhattanConfig {
                max_neg_log10_p: Some(f64::INFINITY),
                ..Default::default()
            },
            ManhattanConfig {
                alpha: f32::NAN,
                ..Default::default()
            },
            ManhattanConfig {
                alpha: f32::INFINITY,
                ..Default::default()
            },
            ManhattanConfig {
                alpha: -0.1,
                ..Default::default()
            },
            ManhattanConfig {
                alpha: 1.5,
                ..Default::default()
            },
            ManhattanConfig {
                clump_window_frac: f64::NAN,
                ..Default::default()
            },
            ManhattanConfig {
                clump_window_frac: f64::INFINITY,
                ..Default::default()
            },
            ManhattanConfig {
                clump_window_frac: -0.01,
                ..Default::default()
            },
        ];

        for cfg in &bad_configs {
            let mut ax = test_axes();
            assert!(
                matches!(
                    apply_manhattan(&mut ax, &c, &pos, &p, None, cfg, &theme),
                    Err(CoreError::InvalidSpec(_))
                ),
                "expected InvalidSpec for manhattan cfg {cfg:?}"
            );
            let miami_cfg = MiamiConfig {
                base: cfg.clone(),
                ..Default::default()
            };
            let mut ax_m = test_axes();
            assert!(
                matches!(
                    apply_miami(
                        &mut ax_m, &c, &pos, &p, None, &c, &pos, &p, None, &miami_cfg, &theme
                    ),
                    Err(CoreError::InvalidSpec(_))
                ),
                "expected InvalidSpec for miami cfg {cfg:?}"
            );
        }
    }

    #[test]
    fn manhattan_p_gt_1_custom_threshold_labels_and_hidden_thresholds_ylim() {
        let theme = Theme::ultraplot();

        // p > 1.0 must be rejected as None, while p == 1.0 maps to 0.0.
        assert_eq!(neg_log10_p_clamped(1.0, 1e-300, None), Some(0.0));
        assert_eq!(neg_log10_p_clamped(1.0001, 1e-300, None), None);

        // Custom thresholds reflected in HLine legend labels.
        let mut ax = test_axes();
        let cfg = ManhattanConfig {
            genome_wide_p: 1e-6,
            suggestive_p: Some(0.01),
            show_thresholds: true,
            ..Default::default()
        };
        apply_manhattan(&mut ax, &["chr1"], &[100.0], &[0.5], None, &cfg, &theme).unwrap();
        let labels: Vec<&str> = ax
            .patches
            .iter()
            .filter_map(|p| match p {
                PatchSpec::HLine { label, .. } => label.as_deref(),
                _ => None,
            })
            .collect();
        assert_eq!(
            labels,
            vec!["Genome-wide (p = 1e-6)", "Suggestive (p = 0.01)"]
        );

        // When show_thresholds == false, y-limits must not inflate to y_gw.
        let mut ax_no_t = test_axes();
        let cfg_no_t = ManhattanConfig {
            show_thresholds: false,
            ..Default::default()
        };
        apply_manhattan(
            &mut ax_no_t,
            &["chr1", "chr2"],
            &[100.0, 200.0],
            &[0.1, 0.2],
            None,
            &cfg_no_t,
            &theme,
        )
        .unwrap();
        let (_, y_hi) = ax_no_t.config.ylim.unwrap();
        assert!(
            y_hi < 2.0,
            "manhattan ylim inflated despite show_thresholds=false: {y_hi}"
        );

        let mut ax_miami = test_axes();
        let miami_no_t = MiamiConfig {
            base: cfg_no_t,
            ..Default::default()
        };
        apply_miami(
            &mut ax_miami,
            &["chr1"],
            &[100.0],
            &[0.1],
            None,
            &["chr1"],
            &[100.0],
            &[0.2],
            None,
            &miami_no_t,
            &theme,
        )
        .unwrap();
        let (m_lo, m_hi) = ax_miami.config.ylim.unwrap();
        assert!(
            m_lo > -2.0 && m_hi < 2.0,
            "miami ylim inflated despite show_thresholds=false: ({m_lo}, {m_hi})"
        );
    }

    #[test]
    fn seqlogo_handles_overflowing_weights_and_validates_alphabet_sample_size_and_alpha() {
        let theme = Theme::ultraplot();

        // 1. Overflowing weights [1e308, 1e308, 0, 0] should normalize cleanly to 50/50 -> 1.0 bit.
        let huge_pwm = [1e308, 1e308, 0.0, 0.0];
        let cols = compute_seqlogo_heights(&huge_pwm, 1, &SeqLogoConfig::default()).unwrap();
        assert!((cols[0].entropy_bits - 1.0).abs() < 1e-12);
        assert!((cols[0].information_bits - 1.0).abs() < 1e-12);
        assert_eq!(cols[0].letters.len(), 2);
        assert!((cols[0].letters[0].height - 0.5).abs() < 1e-12);
        assert!((cols[0].letters[1].height - 0.5).abs() < 1e-12);

        // 2. Duplicate symbols in SeqAlphabet::Custom must be rejected.
        let dup_cfg = SeqLogoConfig {
            alphabet: SeqAlphabet::Custom(vec!['A', 'C', 'A']),
            ..Default::default()
        };
        assert!(matches!(
            compute_seqlogo_heights(&[1.0, 1.0, 1.0], 1, &dup_cfg),
            Err(CoreError::InvalidSpec(_))
        ));

        // 3. sample_size == Some(0) must be rejected.
        let zero_n_cfg = SeqLogoConfig {
            sample_size: Some(0),
            ..Default::default()
        };
        assert!(matches!(
            compute_seqlogo_heights(&[1.0, 0.0, 0.0, 0.0], 1, &zero_n_cfg),
            Err(CoreError::InvalidSpec(_))
        ));

        // 4. Non-finite or out-of-range alpha in apply_seqlogo must be rejected.
        for bad_alpha in [f32::NAN, f32::INFINITY, -0.1, 1.2] {
            let mut ax = test_axes();
            let bad_cfg = SeqLogoConfig {
                alpha: bad_alpha,
                ..Default::default()
            };
            assert!(matches!(
                apply_seqlogo(&mut ax, &[1.0, 0.0, 0.0, 0.0], 1, &bad_cfg, &theme),
                Err(CoreError::InvalidSpec(_))
            ));
        }
    }

    #[test]
    fn upset_validates_max_64_sets_lengths_stripe_alpha_and_configures_empty_intersections() {
        let theme = Theme::ultraplot();
        let cfg = UpSetConfig::default();

        // 1. Manually constructed UpSetData with > 64 sets must return InvalidSpec without panicking.
        let too_many = UpSetData {
            set_names: (0..65).map(|i| format!("S{i}")).collect(),
            set_sizes: vec![1; 65],
            intersections: vec![UpSetIntersection {
                mask: 1,
                count: 1,
                degree: 1,
                member_sets: vec![0],
            }],
        };
        assert!(matches!(
            apply_upset_bars(&mut test_axes(), &too_many, &cfg, &theme),
            Err(CoreError::InvalidSpec(_))
        ));
        assert!(matches!(
            apply_upset_matrix(&mut test_axes(), &too_many, &cfg, &theme),
            Err(CoreError::InvalidSpec(_))
        ));
        assert!(matches!(
            apply_upset_set_sizes(&mut test_axes(), &too_many, &cfg, &theme),
            Err(CoreError::InvalidSpec(_))
        ));

        // 2. Mismatched set_sizes vs set_names must return DataLengthMismatch.
        let mismatch = UpSetData {
            set_names: vec!["A".to_string(), "B".to_string()],
            set_sizes: vec![5],
            intersections: Vec::new(),
        };
        assert!(matches!(
            apply_upset_set_sizes(&mut test_axes(), &mismatch, &cfg, &theme),
            Err(CoreError::DataLengthMismatch(_))
        ));

        // 3. Non-finite or out-of-range stripe_alpha must return InvalidSpec.
        let valid_data = compute_upset_intersections(&["A", "B"], &[0b11], &cfg).unwrap();
        for bad_alpha in [f32::NAN, f32::INFINITY, -0.1, 1.5] {
            let bad_cfg = UpSetConfig {
                stripe_alpha: bad_alpha,
                ..Default::default()
            };
            assert!(matches!(
                apply_upset_matrix(&mut test_axes(), &valid_data, &bad_cfg, &theme),
                Err(CoreError::InvalidSpec(_))
            ));
        }

        // 4. Empty intersections (e.g. filtered out by min_count) with non-empty set_names
        //    must still configure all three panels cleanly and keep limits synchronized.
        let high_min = UpSetConfig {
            min_count: 100,
            ..Default::default()
        };
        let filtered =
            compute_upset_intersections(&["A", "B", "C"], &[0b001, 0b011], &high_min).unwrap();
        assert!(filtered.intersections.is_empty());

        let mut ax_bars = test_axes();
        let mut ax_mat = test_axes();
        let mut ax_sizes = test_axes();
        apply_upset_bars(&mut ax_bars, &filtered, &high_min, &theme).unwrap();
        apply_upset_matrix(&mut ax_mat, &filtered, &high_min, &theme).unwrap();
        apply_upset_set_sizes(&mut ax_sizes, &filtered, &high_min, &theme).unwrap();

        assert!(ax_bars.validate().is_ok());
        assert!(ax_mat.validate().is_ok());
        assert!(ax_sizes.validate().is_ok());
        assert!(ax_bars.series.is_empty());
        assert_eq!(ax_bars.config.xlim, ax_mat.config.xlim);
        assert_eq!(ax_mat.config.ylim, ax_sizes.config.ylim);
        assert_eq!(
            ax_mat.config.yticklabels.as_deref(),
            Some(&["C".to_string(), "B".to_string(), "A".to_string()][..])
        );
        assert!(
            ax_mat
                .patches
                .iter()
                .any(|p| matches!(p, PatchSpec::HSpan { .. }))
        );
        assert_eq!(ax_bars.config.ylabel.as_deref(), Some("Intersection size"));
    }
}
