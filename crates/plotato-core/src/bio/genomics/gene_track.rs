//! Gene models, exon/intron tracks, splice junctions, and coverage.

use super::*;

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
