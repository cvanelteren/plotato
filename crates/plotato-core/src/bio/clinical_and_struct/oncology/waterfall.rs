use super::super::*;

// ===========================================================================
// 1. Waterfall Plot (Clinical RECIST Tumor Response)
// ===========================================================================

/// RECIST 1.1 best overall tumor response category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RecistResponse {
    /// Complete Response (CR): target lesion disappearance (`<= -100%`).
    CompleteResponse,
    /// Partial Response (PR): at least `30%` decrease (`<= -30%`).
    PartialResponse,
    /// Stable Disease (SD): between `-30%` and `+20%`.
    StableDisease,
    /// Progressive Disease (PD): at least `20%` increase (`>= +20%`).
    ProgressiveDisease,
}

impl RecistResponse {
    /// All four categories in canonical clinical legend order (CR, PR, SD, PD).
    pub const ALL: [Self; 4] = [
        Self::CompleteResponse,
        Self::PartialResponse,
        Self::StableDisease,
        Self::ProgressiveDisease,
    ];

    /// Classify a percent tumor size change using standard RECIST 1.1 cutoffs
    /// (`pd_threshold` defaults to `+20.0`, `pr_threshold` defaults to `-30.0`).
    pub fn from_change_pct(change_pct: f64, pd_threshold: f64, pr_threshold: f64) -> Self {
        if change_pct <= -99.999 {
            Self::CompleteResponse
        } else if change_pct <= pr_threshold {
            Self::PartialResponse
        } else if change_pct >= pd_threshold {
            Self::ProgressiveDisease
        } else {
            Self::StableDisease
        }
    }

    /// Parse a RECIST category from a short code or full name.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "cr" | "complete" | "complete response" | "complete_response" => {
                Ok(Self::CompleteResponse)
            }
            "pr" | "partial" | "partial response" | "partial_response" => Ok(Self::PartialResponse),
            "sd" | "stable" | "stable disease" | "stable_disease" => Ok(Self::StableDisease),
            "pd"
            | "progressive"
            | "progression"
            | "progressive disease"
            | "progressive_disease" => Ok(Self::ProgressiveDisease),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid RECIST response {other:?}; expected 'CR', 'PR', 'SD', or 'PD'"
            ))),
        }
    }

    /// Short two-letter clinical abbreviation (`CR`, `PR`, `SD`, `PD`).
    pub const fn short_code(self) -> &'static str {
        match self {
            Self::CompleteResponse => "CR",
            Self::PartialResponse => "PR",
            Self::StableDisease => "SD",
            Self::ProgressiveDisease => "PD",
        }
    }

    /// Full legend label.
    pub const fn legend_label(self) -> &'static str {
        match self {
            Self::CompleteResponse => "Complete response (CR)",
            Self::PartialResponse => "Partial response (PR)",
            Self::StableDisease => "Stable disease (SD)",
            Self::ProgressiveDisease => "Progressive disease (PD)",
        }
    }

    /// Default colorblind-friendly clinical oncology palette color.
    pub const fn default_color(self) -> Color {
        match self {
            Self::CompleteResponse => rgb_u8(0x1b, 0x6c, 0xa8),
            Self::PartialResponse => rgb_u8(0x2a, 0x9d, 0x8f),
            Self::StableDisease => rgb_u8(0xe6, 0x9f, 0x00),
            Self::ProgressiveDisease => rgb_u8(0xd6, 0x45, 0x41),
        }
    }
}

/// Single patient observation for [`apply_waterfall`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaterfallEntry {
    /// Patient identifier.
    pub patient_id: String,
    /// Best percentage change in target lesion sum from baseline (e.g. `-45.0` or `+32.0`).
    pub change_pct: f64,
    /// Optional explicit RECIST category; inferred automatically from `change_pct` when `None`.
    pub response: Option<RecistResponse>,
}

impl WaterfallEntry {
    /// Create a patient waterfall entry with automatic RECIST classification.
    pub fn new(patient_id: impl Into<String>, change_pct: f64) -> Self {
        Self {
            patient_id: patient_id.into(),
            change_pct,
            response: None,
        }
    }

    /// Override the RECIST response category explicitly (e.g. PD due to new lesions).
    pub fn with_response(mut self, response: RecistResponse) -> Self {
        self.response = Some(response);
        self
    }
}

/// Configuration for [`apply_waterfall`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaterfallConfig {
    /// Sort bars descending from largest growth (`+`) on left to deepest shrinkage (`-`) on right (default `true`).
    pub sort_descending: bool,
    /// Bar width in category units in `(0, 1]` (default `0.78`).
    pub bar_width: f64,
    /// Bar fill opacity (default `0.92`).
    pub alpha: f32,
    /// Optional bar edge color (`None` uses theme-aware subtle contrast).
    pub edgecolor: Option<Color>,
    /// Bar outline stroke width in pt (default `0.45`).
    pub edgewidth: f64,
    /// RECIST progressive disease threshold in `%` (default `+20.0`).
    pub pd_threshold: f64,
    /// RECIST partial response threshold in `%` (default `-30.0`).
    pub pr_threshold: f64,
    /// Draw dashed RECIST threshold reference lines at `pd_threshold` and `pr_threshold` (default `true`).
    pub show_thresholds: bool,
    /// Draw solid zero-change baseline at `0%` (default `true`).
    pub show_zero_line: bool,
    /// Annotate `+20% (PD)` and `-30% (PR)` on the right edge (default `true`).
    pub show_threshold_labels: bool,
    /// Display patient ID tick labels along the x-axis (`None` auto-enables when `<= 30` patients).
    pub show_patient_labels: Option<bool>,
    /// Attach legend labels to each present response category (default `true`).
    pub show_legend: bool,
    /// Optional display clamp `(min_pct, max_pct)` for extreme growth outliers.
    pub clamp_pct: Option<(f64, f64)>,
    /// Optional color override for CR bars.
    pub cr_color: Option<Color>,
    /// Optional color override for PR bars.
    pub pr_color: Option<Color>,
    /// Optional color override for SD bars.
    pub sd_color: Option<Color>,
    /// Optional color override for PD bars.
    pub pd_color: Option<Color>,
    /// Base z-order for waterfall bars (default `4`).
    pub zorder: Option<i32>,
}

impl Default for WaterfallConfig {
    fn default() -> Self {
        Self {
            sort_descending: true,
            bar_width: 0.78,
            alpha: 0.92,
            edgecolor: None,
            edgewidth: 0.45,
            pd_threshold: 20.0,
            pr_threshold: -30.0,
            show_thresholds: true,
            show_zero_line: true,
            show_threshold_labels: true,
            show_patient_labels: None,
            show_legend: true,
            clamp_pct: None,
            cr_color: None,
            pr_color: None,
            sd_color: None,
            pd_color: None,
            zorder: None,
        }
    }
}

impl WaterfallConfig {
    fn color_for(&self, resp: RecistResponse) -> Color {
        let ov = match resp {
            RecistResponse::CompleteResponse => self.cr_color,
            RecistResponse::PartialResponse => self.pr_color,
            RecistResponse::StableDisease => self.sd_color,
            RecistResponse::ProgressiveDisease => self.pd_color,
        };
        ov.unwrap_or_else(|| resp.default_color())
    }
}

/// Summary layout returned by [`apply_waterfall`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WaterfallLayout {
    /// Original entry indices in left-to-right plotted order.
    pub sorted_indices: Vec<usize>,
    /// Count of Complete Response patients.
    pub cr_count: usize,
    /// Count of Partial Response patients.
    pub pr_count: usize,
    /// Count of Stable Disease patients.
    pub sd_count: usize,
    /// Count of Progressive Disease patients.
    pub pd_count: usize,
    /// Objective Response Rate `(CR + PR) / N * 100`.
    pub orr_pct: f64,
    /// Disease Control Rate `(CR + PR + SD) / N * 100`.
    pub dcr_pct: f64,
}

/// Emit a clinical RECIST waterfall plot into `ax`.
pub fn apply_waterfall(
    ax: &mut AxesSpec,
    entries: &[WaterfallEntry],
    cfg: &WaterfallConfig,
    theme: &Theme,
) -> Result<WaterfallLayout, CoreError> {
    validate_unit_open_lo("waterfall bar_width", cfg.bar_width)?;
    if !cfg.pd_threshold.is_finite() || !cfg.pr_threshold.is_finite() {
        return Err(CoreError::InvalidSpec(
            "waterfall RECIST thresholds must be finite".to_string(),
        ));
    }

    let mut valid: Vec<(usize, f64, RecistResponse)> = entries
        .iter()
        .enumerate()
        .filter_map(|(idx, e)| {
            if !e.change_pct.is_finite() {
                return None;
            }
            let resp = e.response.unwrap_or_else(|| {
                RecistResponse::from_change_pct(e.change_pct, cfg.pd_threshold, cfg.pr_threshold)
            });
            let val = if let Some((lo, hi)) = cfg.clamp_pct
                && lo.is_finite()
                && hi.is_finite()
                && lo < hi
            {
                e.change_pct.clamp(lo, hi)
            } else {
                e.change_pct
            };
            Some((idx, val, resp))
        })
        .collect();

    if valid.is_empty() {
        return Ok(WaterfallLayout::default());
    }

    valid.sort_by(|a, b| {
        let ord = if cfg.sort_descending {
            b.1.total_cmp(&a.1)
        } else {
            a.1.total_cmp(&b.1)
        };
        ord.then_with(|| a.0.cmp(&b.0))
    });

    let n = valid.len();
    let z = cfg.zorder.unwrap_or(4);
    let edge_col = cfg.edgecolor.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::rgba(0.95, 0.97, 1.0, 0.35),
            Color::rgba(0.15, 0.18, 0.22, 0.45),
        )
    });

    let mut layout = WaterfallLayout {
        sorted_indices: valid.iter().map(|&(i, _, _)| i).collect(),
        ..WaterfallLayout::default()
    };

    let mut min_y = cfg.pr_threshold.min(-35.0);
    let mut max_y = cfg.pd_threshold.max(25.0);

    for resp in RecistResponse::ALL {
        let mut positions = Vec::new();
        let mut heights = Vec::new();
        for (slot, &(_, val, r)) in valid.iter().enumerate() {
            if r == resp {
                positions.push(slot as f64);
                heights.push(val);
                min_y = min_y.min(val);
                max_y = max_y.max(val);
            }
        }
        let count = positions.len();
        match resp {
            RecistResponse::CompleteResponse => layout.cr_count = count,
            RecistResponse::PartialResponse => layout.pr_count = count,
            RecistResponse::StableDisease => layout.sd_count = count,
            RecistResponse::ProgressiveDisease => layout.pd_count = count,
        }
        if count > 0 {
            push_bar(
                ax,
                positions,
                heights,
                None,
                cfg.bar_width,
                false,
                cfg.color_for(resp),
                Some(edge_col),
                cfg.edgewidth.max(0.0),
                cfg.alpha.clamp(0.0, 1.0),
                cfg.show_legend.then(|| resp.legend_label().to_string()),
                z,
            );
        }
    }

    let nf = n as f64;
    layout.orr_pct = 100.0 * ((layout.cr_count + layout.pr_count) as f64) / nf;
    layout.dcr_pct = 100.0 * ((layout.cr_count + layout.pr_count + layout.sd_count) as f64) / nf;

    let text_col = theme_text_color(theme);

    if cfg.show_zero_line {
        bio_push_hline(
            ax,
            0.0,
            text_col.with_alpha(0.65),
            0.9,
            LineStyle::Solid,
            0.8,
            z + 2,
        );
    }

    if cfg.show_thresholds {
        let pd_col = cfg.color_for(RecistResponse::ProgressiveDisease);
        let pr_col = cfg.color_for(RecistResponse::PartialResponse);

        bio_push_hline(
            ax,
            cfg.pd_threshold,
            pd_col,
            1.1,
            LineStyle::Dashed,
            0.85,
            z + 3,
        );
        bio_push_hline(
            ax,
            cfg.pr_threshold,
            pr_col,
            1.1,
            LineStyle::Dashed,
            0.85,
            z + 3,
        );

        if cfg.show_threshold_labels {
            let dy = 0.025 * (max_y - min_y).abs().max(20.0);
            let x_anchor = nf - 0.55;
            let pd_sign = if cfg.pd_threshold > 0.0 { "+" } else { "" };
            bio_push_text(
                ax,
                format!("{pd_sign}{:.0}% (PD)", cfg.pd_threshold),
                x_anchor,
                cfg.pd_threshold + dy,
                pd_col,
                7.8,
                TextAlign::Right,
                TextVAlign::Bottom,
                FontWeight::Medium,
                0.0,
            );
            bio_push_text(
                ax,
                format!("{:.0}% (PR)", cfg.pr_threshold),
                x_anchor,
                cfg.pr_threshold - dy,
                pr_col,
                7.8,
                TextAlign::Right,
                TextVAlign::Top,
                FontWeight::Medium,
                0.0,
            );
        }
    }

    // Configure clean axes framing.
    ax.config.xlim.get_or_insert((-0.65, nf - 0.35));
    ax.config.ylim.get_or_insert_with(|| {
        let y_pad = ((max_y - min_y).abs() * 0.10).max(8.0);
        let lo = (min_y - y_pad).min(-100.0_f64.max(min_y - y_pad));
        (lo, max_y + y_pad)
    });

    if cfg.show_patient_labels.unwrap_or(n <= 30) {
        ax.config.xticks = Some((0..n).map(|i| i as f64).collect());
        ax.config.xticklabels = Some(
            valid
                .iter()
                .map(|&(idx, _, _)| entries[idx].patient_id.clone())
                .collect(),
        );
        if n > 10 && ax.config.tick_rotation_x == 0.0 {
            ax.config.tick_rotation_x = 45.0;
        }
    } else {
        ax.config.xticks = Some(Vec::new());
    }

    ax.config
        .xlabel
        .get_or_insert_with(|| "Patients".to_string());
    ax.config
        .ylabel
        .get_or_insert_with(|| r"Best tumor change ($\Delta$, %)".to_string());
    ax.config.grid_x.get_or_insert(false);
    ax.config.grid_y.get_or_insert(true);

    Ok(layout)
}
