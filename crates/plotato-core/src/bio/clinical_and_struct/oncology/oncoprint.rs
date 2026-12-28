use super::super::*;

// ===========================================================================
// 3. OncoPrint / Comut Matrix
// ===========================================================================

/// Genomic alteration category rendered in [`apply_oncoprint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AlterationKind {
    /// Copy-number amplification (full-height crimson rectangle).
    Amplification,
    /// Copy-number deep deletion (full-height royal-blue rectangle).
    DeepDeletion,
    /// Truncating / nonsense / frameshift mutation (mid-height charcoal bar).
    Truncating,
    /// Missense point mutation (mid-height green bar).
    Missense,
    /// Splice-site alteration (mid-height orange bar).
    Splice,
    /// In-frame insertion or deletion (mid-height sienna bar).
    Inframe,
    /// Structural gene fusion (mid-height purple bar).
    Fusion,
    /// Promoter / regulatory alteration (mid-height teal bar).
    Promoter,
}

impl AlterationKind {
    /// Canonical legend display order.
    pub const ALL: [Self; 8] = [
        Self::Amplification,
        Self::DeepDeletion,
        Self::Truncating,
        Self::Missense,
        Self::Splice,
        Self::Inframe,
        Self::Fusion,
        Self::Promoter,
    ];

    /// Parse an alteration kind from a string name or cBioPortal abbreviation.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "amp" | "amplification" | "cna_amp" | "gain" => Ok(Self::Amplification),
            "del" | "homdel" | "deep_deletion" | "deep deletion" | "cna_del" | "deletion" => {
                Ok(Self::DeepDeletion)
            }
            "trunc" | "truncating" | "nonsense" | "frameshift" | "lof" => Ok(Self::Truncating),
            "missense" | "snv" | "mut" | "mutation" => Ok(Self::Missense),
            "splice" | "splice_site" | "splice site" => Ok(Self::Splice),
            "inframe" | "indel" | "in_frame" => Ok(Self::Inframe),
            "fusion" | "sv" | "structural" => Ok(Self::Fusion),
            "promoter" | "regulatory" => Ok(Self::Promoter),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid OncoPrint alteration kind {other:?}"
            ))),
        }
    }

    /// Returns `true` for copy-number alterations drawn as full-height cell fills.
    pub const fn is_cna(self) -> bool {
        matches!(self, Self::Amplification | Self::DeepDeletion)
    }

    /// Priority rank (higher sorts earlier within the same gene block).
    pub const fn priority(self) -> u8 {
        match self {
            Self::Amplification => 8,
            Self::DeepDeletion => 7,
            Self::Truncating => 6,
            Self::Missense => 5,
            Self::Splice => 4,
            Self::Inframe => 3,
            Self::Fusion => 2,
            Self::Promoter => 1,
        }
    }

    /// Human-readable legend label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Amplification => "Amplification",
            Self::DeepDeletion => "Deep deletion",
            Self::Truncating => "Truncating mutation",
            Self::Missense => "Missense mutation",
            Self::Splice => "Splice mutation",
            Self::Inframe => "In-frame indel",
            Self::Fusion => "Fusion",
            Self::Promoter => "Promoter mutation",
        }
    }

    /// Standard cBioPortal-inspired alteration color.
    pub const fn default_color(self) -> Color {
        match self {
            Self::Amplification => rgb_u8(0xd6, 0x27, 0x28),
            Self::DeepDeletion => rgb_u8(0x1f, 0x77, 0xb4),
            Self::Truncating => rgb_u8(0x26, 0x26, 0x2a),
            Self::Missense => rgb_u8(0x2c, 0xa0, 0x2c),
            Self::Splice => rgb_u8(0xff, 0x7f, 0x0e),
            Self::Inframe => rgb_u8(0x8c, 0x56, 0x4b),
            Self::Fusion => rgb_u8(0x94, 0x67, 0xbd),
            Self::Promoter => rgb_u8(0x17, 0xbe, 0xcf),
        }
    }
}

/// Configuration for [`apply_oncoprint`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OncoPrintConfig {
    /// Sort gene rows descending by alteration frequency (default `true`).
    pub sort_genes_by_freq: bool,
    /// Sort sample columns by memoSort mutual exclusivity (default `true`).
    pub sort_samples_memo: bool,
    /// Horizontal gap between sample tiles in cell units in `[0, 0.5)` (default `0.14`).
    pub col_gap: f64,
    /// Vertical gap between gene rows in cell units in `[0, 0.5)` (default `0.18`).
    pub row_gap: f64,
    /// Height of mid-height SNV/splice/fusion bars as a fraction of tile height (default `0.42`).
    pub mutation_height_frac: f64,
    /// Optional background tile color (`None` uses theme-aware soft grey).
    pub background_color: Option<Color>,
    /// Show right-side per-gene alteration frequency percentage labels (default `true`).
    pub show_frequency_labels: bool,
    /// Font size in pt for frequency labels (default `8.2`).
    pub frequency_fontsize: f64,
    /// Show sample labels along the x-axis (default `false`).
    pub show_sample_labels: bool,
    /// Emit deduplicated legend entries for present alteration kinds (default `true`).
    pub show_legend: bool,
    /// Optional custom color overrides per alteration kind.
    pub custom_colors: BTreeMap<AlterationKind, Color>,
}

impl Default for OncoPrintConfig {
    fn default() -> Self {
        Self {
            sort_genes_by_freq: true,
            sort_samples_memo: true,
            col_gap: 0.14,
            row_gap: 0.18,
            mutation_height_frac: 0.42,
            background_color: None,
            show_frequency_labels: true,
            frequency_fontsize: 8.2,
            show_sample_labels: false,
            show_legend: true,
            custom_colors: BTreeMap::new(),
        }
    }
}

/// Summary layout returned by [`apply_oncoprint`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OncoPrintLayout {
    /// Original gene indices ordered top-to-bottom as displayed.
    pub gene_order: Vec<usize>,
    /// Original sample indices ordered left-to-right as displayed.
    pub sample_order: Vec<usize>,
    /// Per-gene altered sample fraction in `[0, 1]`, aligned with `gene_order`.
    pub gene_frequencies: Vec<f64>,
    /// Fraction of samples harboring at least one alteration in any gene.
    pub altered_sample_fraction: f64,
}

/// Compute exact lexicographic memoSort sample ordering for mutual exclusivity.
///
/// Given a gene display order `gene_order` and the `(n_genes x n_samples)` matrix,
/// returns sample indices sorted so samples altered in the top-most gene appear
/// first (creating the classic OncoPrint mutual-exclusivity staircase) without
/// floating-point exponent overflow for arbitrary gene counts. Out-of-bounds
/// gene indices or ragged sample rows are treated safely as empty cells.
pub fn sort_oncoprint_samples(
    alterations: &[Vec<Vec<AlterationKind>>],
    gene_order: &[usize],
    n_samples: usize,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n_samples).collect();
    let n_ordered = gene_order.len();
    if n_samples <= 1 || n_ordered == 0 {
        return order;
    }

    // Precompute contiguous sample-major u8 bitmasks so sorting performs linear
    // cache-friendly scans and preserves co-occurring alteration combinations.
    let mut masks = vec![0u8; n_samples * n_ordered];
    for (pos, &g) in gene_order.iter().enumerate() {
        if let Some(row) = alterations.get(g) {
            let cols = row.len().min(n_samples);
            for (s, cell) in row.iter().take(cols).enumerate() {
                let mut mask = 0u8;
                for &alt in cell {
                    mask |= 1u8 << (alt.priority() - 1);
                }
                masks[s * n_ordered + pos] = mask;
            }
        }
    }

    order.sort_by(|&sa, &sb| {
        let row_a = &masks[sa * n_ordered..(sa + 1) * n_ordered];
        let row_b = &masks[sb * n_ordered..(sb + 1) * n_ordered];
        // Primary pass: presence/absence waterfall across ordered genes.
        for (&ma, &mb) in row_a.iter().zip(row_b.iter()) {
            let a_has = ma != 0;
            let b_has = mb != 0;
            if a_has != b_has {
                return b_has.cmp(&a_has);
            }
        }
        // Secondary pass: group identical alteration combinations descending by full bitmask.
        row_b.cmp(row_a).then_with(|| sa.cmp(&sb))
    });
    order
}

/// Emit an OncoPrint / Comut genomic alteration matrix into `ax`.
///
/// `alterations` has shape `n_genes` rows by `n_samples` columns, where each
/// cell holds zero or more [`AlterationKind`] events for that `(gene, sample)`.
pub fn apply_oncoprint(
    ax: &mut AxesSpec,
    gene_names: &[&str],
    sample_names: &[&str],
    alterations: &[Vec<Vec<AlterationKind>>],
    cfg: &OncoPrintConfig,
    theme: &Theme,
) -> Result<OncoPrintLayout, CoreError> {
    let n_genes = alterations.len();
    if gene_names.len() != n_genes {
        return Err(CoreError::DataLengthMismatch(format!(
            "oncoprint gene_names length ({}) != alteration rows ({n_genes})",
            gene_names.len()
        )));
    }
    if n_genes == 0 {
        return Ok(OncoPrintLayout::default());
    }
    let n_samples = alterations[0].len();
    for (g, row) in alterations.iter().enumerate() {
        if row.len() != n_samples {
            return Err(CoreError::DataLengthMismatch(format!(
                "oncoprint row {g} length ({}) != n_samples ({n_samples})",
                row.len()
            )));
        }
    }
    if !sample_names.is_empty() && sample_names.len() != n_samples {
        return Err(CoreError::DataLengthMismatch(format!(
            "oncoprint sample_names length ({}) != n_samples ({n_samples})",
            sample_names.len()
        )));
    }
    if n_samples == 0 {
        return Ok(OncoPrintLayout::default());
    }
    if !cfg.col_gap.is_finite() || !(0.0..0.9).contains(&cfg.col_gap) {
        return Err(CoreError::InvalidSpec(format!(
            "oncoprint col_gap must be in [0, 0.9), got {}",
            cfg.col_gap
        )));
    }
    if !cfg.row_gap.is_finite() || !(0.0..0.9).contains(&cfg.row_gap) {
        return Err(CoreError::InvalidSpec(format!(
            "oncoprint row_gap must be in [0, 0.9), got {}",
            cfg.row_gap
        )));
    }
    if !cfg.mutation_height_frac.is_finite() || !(0.05..=1.0).contains(&cfg.mutation_height_frac) {
        return Err(CoreError::InvalidSpec(format!(
            "oncoprint mutation_height_frac must be in [0.05, 1.0], got {}",
            cfg.mutation_height_frac
        )));
    }

    // Per-gene alteration counts.
    let gene_counts: Vec<usize> = alterations
        .iter()
        .map(|row| row.iter().filter(|cell| !cell.is_empty()).count())
        .collect();

    let mut gene_order: Vec<usize> = (0..n_genes).collect();
    if cfg.sort_genes_by_freq {
        gene_order.sort_by(|&a, &b| gene_counts[b].cmp(&gene_counts[a]).then_with(|| a.cmp(&b)));
    }

    let sample_order = if cfg.sort_samples_memo {
        sort_oncoprint_samples(alterations, &gene_order, n_samples)
    } else {
        (0..n_samples).collect()
    };

    let altered_samples = (0..n_samples)
        .filter(|&s| (0..n_genes).any(|g| !alterations[g][s].is_empty()))
        .count();

    let bg_tile = cfg.background_color.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::from_srgb_u8(0x2b, 0x31, 0x3a),
            Color::from_srgb_u8(0xe5, 0xe7, 0xeb),
        )
    });
    let text_col = theme_text_color(theme);

    let cell_w = 1.0 - cfg.col_gap;
    let cell_h = 1.0 - cfg.row_gap;
    let mut_band_h = cell_h * cfg.mutation_height_frac;

    let mut present_kinds: BTreeMap<AlterationKind, bool> = BTreeMap::new();
    let color_of = |kind: AlterationKind| -> Color {
        cfg.custom_colors
            .get(&kind)
            .copied()
            .unwrap_or_else(|| kind.default_color())
    };
    let emit_stacked =
        |ax: &mut AxesSpec, x0: f64, y_start: f64, band_h: f64, items: &mut [AlterationKind]| {
            if items.is_empty() {
                return;
            }
            items.sort_by_key(|a| std::cmp::Reverse(a.priority()));
            let slice_h = band_h / (items.len() as f64);
            for (k, &alt) in items.iter().enumerate() {
                push_rect(
                    ax,
                    x0,
                    y_start + (k as f64) * slice_h,
                    cell_w,
                    slice_h,
                    color_of(alt),
                );
            }
        };

    let mut gene_frequencies = Vec::with_capacity(n_genes);
    let freq_fs = bio_clean_pos(cfg.frequency_fontsize, 8.2);

    for (display_row, &g_idx) in gene_order.iter().enumerate() {
        // Place most-frequently altered gene at the top row.
        let yc = (n_genes - 1 - display_row) as f64;
        let freq = (gene_counts[g_idx] as f64) / (n_samples as f64);
        gene_frequencies.push(freq);

        for (display_col, &s_idx) in sample_order.iter().enumerate() {
            let x0 = (display_col as f64) - 0.5 * cell_w;
            let y0 = yc - 0.5 * cell_h;
            push_rect(ax, x0, y0, cell_w, cell_h, bg_tile);

            let cell = &alterations[g_idx][s_idx];
            if cell.is_empty() {
                continue;
            }

            // Partition into full-height CNAs and mid-height point/structural alterations.
            let (mut cnas, mut muts) = (Vec::new(), Vec::new());
            for &alt in cell {
                present_kinds.insert(alt, true);
                let bucket = if alt.is_cna() { &mut cnas } else { &mut muts };
                if !bucket.contains(&alt) {
                    bucket.push(alt);
                }
            }
            emit_stacked(ax, x0, y0, cell_h, &mut cnas);
            emit_stacked(ax, x0, yc - 0.5 * mut_band_h, mut_band_h, &mut muts);
        }

        // Right-side gene mutation frequency percentage label.
        if cfg.show_frequency_labels {
            let pct = 100.0 * freq;
            let pct_text = if (pct - pct.round()).abs() < 0.05 {
                format!("{:.0}%", pct.round())
            } else {
                format!("{pct:.1}%")
            };
            bio_push_text(
                ax,
                pct_text,
                (n_samples as f64) - 0.5 + 0.35,
                yc,
                text_col,
                freq_fs,
                TextAlign::Left,
                TextVAlign::Center,
                FontWeight::Medium,
                0.0,
            );
        }
    }

    // Legend proxies for present alteration categories.
    if cfg.show_legend {
        for kind in AlterationKind::ALL {
            if present_kinds.contains_key(&kind) {
                push_patch_legend_proxy(ax, kind.label().to_string(), color_of(kind), None, 1.0, 5);
            }
        }
    }

    // Configure OncoPrint axes.
    let right_pad = if cfg.show_frequency_labels {
        ((n_samples as f64) * 0.14).max(1.8)
    } else {
        0.55
    };
    ax.config
        .xlim
        .get_or_insert((-0.55, (n_samples as f64) - 0.5 + right_pad));
    ax.config.ylim.get_or_insert((-0.6, (n_genes as f64) - 0.4));

    // Y-axis ticks placed from bottom (y=0) to top (y=n_genes-1).
    ax.config.yticks = Some((0..n_genes).map(|i| i as f64).collect());
    ax.config.yticklabels = Some(
        gene_order
            .iter()
            .rev()
            .map(|&g| gene_names[g].to_string())
            .collect(),
    );

    if cfg.show_sample_labels && !sample_names.is_empty() {
        ax.config.xticks = Some((0..n_samples).map(|i| i as f64).collect());
        ax.config.xticklabels = Some(
            sample_order
                .iter()
                .map(|&s| sample_names[s].to_string())
                .collect(),
        );
        if ax.config.tick_rotation_x == 0.0 {
            ax.config.tick_rotation_x = 90.0;
        }
    } else {
        ax.config.xticks = Some(Vec::new());
    }

    ax.config.spines.get_or_insert_with(bio_no_spines);
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);

    Ok(OncoPrintLayout {
        gene_order,
        sample_order,
        gene_frequencies,
        altered_sample_fraction: (altered_samples as f64) / (n_samples as f64),
    })
}
