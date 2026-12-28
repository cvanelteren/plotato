use super::super::*;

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
