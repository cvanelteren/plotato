//! Oncology response plots: waterfall, swimmer, and OncoPrint layouts.

use super::*;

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

// ===========================================================================
// 2. Swimmer Plot (Horizontal Clinical Timelines & Milestones)
// ===========================================================================

/// Milestone event type placed along a patient's treatment bar in [`apply_swimmer`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SwimmerEventKind {
    /// Initial objective response onset.
    ResponseOnset,
    /// Complete response achievement.
    CompleteResponse,
    /// Partial response achievement.
    PartialResponse,
    /// Documented disease progression.
    Progression,
    /// Treatment discontinuation or end of therapy.
    TreatmentEnd,
    /// Notable adverse event.
    AdverseEvent,
    /// Custom named clinical milestone.
    Custom(String),
}

impl SwimmerEventKind {
    /// Parse a milestone kind from a descriptive string.
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "response" | "response_onset" | "response onset" | "onset" => Self::ResponseOnset,
            "cr" | "complete_response" | "complete response" => Self::CompleteResponse,
            "pr" | "partial_response" | "partial response" => Self::PartialResponse,
            "pd" | "progression" | "progressive_disease" | "relapse" => Self::Progression,
            "end" | "treatment_end" | "treatment end" | "off_treatment" | "discontinued" => {
                Self::TreatmentEnd
            }
            "ae" | "adverse" | "adverse_event" | "adverse event" | "toxicity" => Self::AdverseEvent,
            _ => Self::Custom(name.trim().to_string()),
        }
    }

    fn legend_label(&self) -> String {
        match self {
            Self::ResponseOnset => "Response onset".to_string(),
            Self::CompleteResponse => "Complete response (CR)".to_string(),
            Self::PartialResponse => "Partial response (PR)".to_string(),
            Self::Progression => "Disease progression".to_string(),
            Self::TreatmentEnd => "Treatment end".to_string(),
            Self::AdverseEvent => "Adverse event".to_string(),
            Self::Custom(s) => s.clone(),
        }
    }

    fn default_style(&self) -> (MarkerShape, Color) {
        match self {
            Self::ResponseOnset => (
                MarkerShape::TriangleUp,
                Color::from_srgb_u8(0x1b, 0x9e, 0x77),
            ),
            Self::CompleteResponse => (MarkerShape::Star, Color::from_srgb_u8(0x1b, 0x6c, 0xa8)),
            Self::PartialResponse => (MarkerShape::Circle, Color::from_srgb_u8(0x2a, 0x9d, 0x8f)),
            Self::Progression => (MarkerShape::Cross, Color::from_srgb_u8(0xd6, 0x27, 0x28)),
            Self::TreatmentEnd => (MarkerShape::Square, Color::from_srgb_u8(0x37, 0x41, 0x51)),
            Self::AdverseEvent => (MarkerShape::Diamond, Color::from_srgb_u8(0xe6, 0x7e, 0x22)),
            Self::Custom(_) => (MarkerShape::Hexagon, Color::from_srgb_u8(0x75, 0x70, 0xb3)),
        }
    }
}

/// Single milestone event on a patient's swimmer lane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwimmerEvent {
    /// Time of the event along the horizontal timeline axis.
    pub time: f64,
    /// Milestone classification.
    pub kind: SwimmerEventKind,
    /// Optional short callout text above the marker.
    pub label: Option<String>,
}

impl SwimmerEvent {
    /// Construct a milestone event at `time`.
    pub fn new(time: f64, kind: SwimmerEventKind) -> Self {
        Self {
            time,
            kind,
            label: None,
        }
    }
}

/// Single patient timeline entry for [`apply_swimmer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwimmerPatient {
    /// Patient identifier displayed on the y-axis.
    pub patient_id: String,
    /// Treatment start time (default `0.0`).
    pub start_time: f64,
    /// Total bar duration (`>= 0.0`).
    pub duration: f64,
    /// Cohort / arm name used for bar coloring and legend grouping.
    pub cohort: String,
    /// Whether the patient remains on therapy (renders a directional arrow at bar tip).
    pub ongoing: bool,
    /// Clinical milestone events along this patient's timeline.
    pub events: Vec<SwimmerEvent>,
}

impl SwimmerPatient {
    /// Create a patient timeline starting at `t = 0`.
    pub fn new(patient_id: impl Into<String>, duration: f64) -> Self {
        Self {
            patient_id: patient_id.into(),
            start_time: 0.0,
            duration,
            cohort: "Cohort".to_string(),
            ongoing: false,
            events: Vec::new(),
        }
    }

    /// Assign a treatment cohort or arm name.
    pub fn with_cohort(mut self, cohort: impl Into<String>) -> Self {
        self.cohort = cohort.into();
        self
    }

    /// Set a non-zero start time.
    pub fn with_start_time(mut self, start_time: f64) -> Self {
        self.start_time = start_time;
        self
    }

    /// Mark whether treatment is ongoing (draws a right-pointing arrow at the bar tip).
    pub fn with_ongoing(mut self, ongoing: bool) -> Self {
        self.ongoing = ongoing;
        self
    }

    /// Append a milestone event to this patient's timeline.
    pub fn with_event(mut self, time: f64, kind: SwimmerEventKind) -> Self {
        self.events.push(SwimmerEvent::new(time, kind));
        self
    }
}

/// Configuration for [`apply_swimmer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwimmerConfig {
    /// Sort patients by duration so the longest timeline sits at the top (default `true`).
    pub sort_by_duration: bool,
    /// Horizontal bar thickness in lane units in `(0, 1]` (default `0.68`).
    pub bar_height: f64,
    /// Bar fill opacity (default `0.86`).
    pub alpha: f32,
    /// Bar border width in pt (default `0.45`).
    pub edgewidth: f64,
    /// Milestone marker area in pt^2 (default `46.0`).
    pub marker_size: f64,
    /// Ongoing arrow extension as a fraction of maximum end time (default `0.055`).
    pub arrow_length_frac: f64,
    /// Ongoing arrow head length in pt (default `6.8`).
    pub arrow_head_length: f64,
    /// Ongoing arrow head width in pt (default `5.2`).
    pub arrow_head_width: f64,
    /// Optional explicit cohort color palette (`None` uses the axes/theme cycle).
    pub cohort_colors: Option<Vec<Color>>,
    /// Display patient IDs as y-axis tick labels (default `true`).
    pub show_patient_labels: bool,
    /// Attach legend entries for cohorts and present event kinds (default `true`).
    pub show_legend: bool,
    /// Time unit string used in default x-axis label (default `"months"`).
    pub time_unit: String,
    /// Base z-order for timeline bars (default `3`).
    pub zorder: Option<i32>,
}

impl Default for SwimmerConfig {
    fn default() -> Self {
        Self {
            sort_by_duration: true,
            bar_height: 0.68,
            alpha: 0.86,
            edgewidth: 0.45,
            marker_size: 46.0,
            arrow_length_frac: 0.055,
            arrow_head_length: 6.8,
            arrow_head_width: 5.2,
            cohort_colors: None,
            show_patient_labels: true,
            show_legend: true,
            time_unit: "months".to_string(),
            zorder: None,
        }
    }
}

/// Summary layout returned by [`apply_swimmer`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SwimmerLayout {
    /// Original patient indices ordered bottom (`y = 0`) to top (`y = n - 1`).
    pub sorted_indices: Vec<usize>,
    /// Distinct cohorts in appearance order.
    pub cohorts: Vec<String>,
    /// Count of ongoing patients rendered with continuation arrows.
    pub ongoing_count: usize,
    /// Maximum timeline end value across valid patients.
    pub max_end_time: f64,
}

/// Emit a clinical swimmer plot into `ax`.
pub fn apply_swimmer(
    ax: &mut AxesSpec,
    patients: &[SwimmerPatient],
    cfg: &SwimmerConfig,
    theme: &Theme,
) -> Result<SwimmerLayout, CoreError> {
    validate_unit_open_lo("swimmer bar_height", cfg.bar_height)?;
    bio_validate_pos("swimmer", "marker_size", cfg.marker_size)?;

    let mut valid: Vec<usize> = patients
        .iter()
        .enumerate()
        .filter_map(|(idx, p)| {
            if p.duration.is_finite() && p.duration >= 0.0 && p.start_time.is_finite() {
                Some(idx)
            } else {
                None
            }
        })
        .collect();

    if valid.is_empty() {
        return Ok(SwimmerLayout::default());
    }

    if cfg.sort_by_duration {
        // Ascending y so the longest duration sits at the top lane (y = n - 1).
        valid.sort_by(|&a, &b| {
            patients[a]
                .duration
                .total_cmp(&patients[b].duration)
                .then_with(|| a.cmp(&b))
        });
    }

    // Collect distinct cohorts in deterministic first-seen order.
    fn cohort_of(p: &SwimmerPatient) -> &str {
        if p.cohort.trim().is_empty() {
            "Cohort"
        } else {
            p.cohort.as_str()
        }
    }
    let mut cohorts: Vec<String> = Vec::new();
    for &idx in &valid {
        let cname = cohort_of(&patients[idx]);
        if !cohorts.iter().any(|c| c == cname) {
            cohorts.push(cname.to_string());
        }
    }

    let z = cfg.zorder.unwrap_or(3);
    let text_col = theme_text_color(theme);
    let edge_col = theme_pick(
        theme,
        Color::rgba(0.95, 0.97, 1.0, 0.30),
        Color::rgba(0.15, 0.18, 0.22, 0.35),
    );

    let (min_start, max_end) =
        valid
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &idx| {
                let p = &patients[idx];
                (lo.min(p.start_time), hi.max(p.start_time + p.duration))
            });
    let span = (max_end - min_start).max(1.0);
    let arrow_dx = (cfg.arrow_length_frac.clamp(0.01, 0.25)) * span;

    // Emit one horizontal Bar series per cohort for clean grouped legends.
    for (c_idx, cohort_name) in cohorts.iter().enumerate() {
        let (mut positions, mut durations, mut bottoms) = (Vec::new(), Vec::new(), Vec::new());
        for (lane, &p_idx) in valid.iter().enumerate() {
            let p = &patients[p_idx];
            if cohort_of(p) == cohort_name.as_str() {
                positions.push(lane as f64);
                durations.push(p.duration);
                bottoms.push(p.start_time);
            }
        }
        if !positions.is_empty() {
            let col = resolve_palette_color(cfg.cohort_colors.as_deref(), ax, theme, c_idx);
            push_bar(
                ax,
                positions,
                durations,
                Some(bottoms),
                cfg.bar_height,
                true,
                col,
                Some(edge_col),
                cfg.edgewidth.max(0.0),
                cfg.alpha.clamp(0.0, 1.0),
                cfg.show_legend.then(|| cohort_name.clone()),
                z,
            );
        }
    }

    // Ongoing continuation arrows and milestone event aggregation.
    let mut ongoing_count = 0_usize;
    let mut events_by_kind: BTreeMap<SwimmerEventKind, (Vec<f64>, Vec<f64>)> = BTreeMap::new();

    for (lane, &p_idx) in valid.iter().enumerate() {
        let p = &patients[p_idx];
        let y = lane as f64;
        if p.ongoing {
            ongoing_count += 1;
            let bar_end = p.start_time + p.duration;
            ax.patches.push(PatchSpec::Arrow {
                x: bar_end + arrow_dx,
                y,
                xytext: [bar_end, y],
                text: None,
                color: text_col,
                linewidth: 1.35,
                head_length: cfg.arrow_head_length.max(2.0),
                head_width: cfg.arrow_head_width.max(2.0),
                font_size: None,
                clip_text: None,
                clip_ha: None,
                clip_va: None,
                clip_pad_pt: None,
                zorder: None,
                clip_rotation_deg: None,
                clip_bold: false,
                clip_italic: false,
                clip_linespacing: None,
            });
        }

        for ev in &p.events {
            if !ev.time.is_finite() {
                continue;
            }
            let entry = events_by_kind.entry(ev.kind.clone()).or_default();
            entry.0.push(ev.time);
            entry.1.push(y);

            if let Some(ref lbl) = ev.label
                && !lbl.trim().is_empty()
            {
                bio_push_text(
                    ax,
                    lbl.clone(),
                    ev.time,
                    y + 0.36 * cfg.bar_height,
                    text_col,
                    7.2,
                    TextAlign::Center,
                    TextVAlign::Bottom,
                    FontWeight::Normal,
                    0.0,
                );
            }
        }
    }

    // Emit milestone event markers above bars with deduplicated legend labels.
    let marker_edge = theme_pick(theme, Color::from_srgb_u8(0x12, 0x15, 0x1a), Color::WHITE);
    for (kind, (ex, ey)) in events_by_kind {
        let (shape, color) = kind.default_style();
        bio_push_scatter(
            ax,
            ex,
            ey,
            cfg.marker_size,
            color,
            shape,
            Some(marker_edge),
            0.9,
            1.0,
            cfg.show_legend.then(|| kind.legend_label()),
            z + 5,
        );
    }

    let n = valid.len();
    ax.config.xlim.get_or_insert_with(|| {
        let right_pad = if ongoing_count > 0 {
            arrow_dx * 2.1
        } else {
            0.06 * span
        };
        let left_pad = if min_start >= 0.0 { 0.0 } else { 0.04 * span };
        (min_start - left_pad, max_end + right_pad)
    });
    ax.config.ylim.get_or_insert((-0.65, (n as f64) - 0.35));
    if cfg.show_patient_labels {
        ax.config.yticks = Some((0..n).map(|i| i as f64).collect());
        ax.config.yticklabels = Some(
            valid
                .iter()
                .map(|&idx| patients[idx].patient_id.clone())
                .collect(),
        );
    }
    ax.config.xlabel.get_or_insert_with(|| {
        let unit = cfg.time_unit.trim();
        if unit.is_empty() {
            r"Treatment duration ($t$)".to_string()
        } else {
            format!(r"Treatment duration ($t$, {unit})")
        }
    });
    ax.config
        .ylabel
        .get_or_insert_with(|| "Patient".to_string());
    ax.config.grid_x.get_or_insert(true);
    ax.config.grid_y.get_or_insert(false);

    Ok(SwimmerLayout {
        sorted_indices: valid,
        cohorts,
        ongoing_count,
        max_end_time: max_end,
    })
}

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
