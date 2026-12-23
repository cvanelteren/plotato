//! GWAS Manhattan and Miami plots.

use super::*;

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
