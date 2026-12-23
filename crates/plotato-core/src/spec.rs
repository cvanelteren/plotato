use crate::CoreError;
use crate::camera::Camera3D;
use crate::norm::ColorNorm;
use crate::scale::ScaleKind;
use crate::ticks::{FormatterSpec, LocatorSpec};
use plotato_style::{
    Color, ColorCycle, Colormap, FontWeight, HatchPattern, LineCap, LineStyle, MarkerShape,
    SpineVisibility, TextAlign, TextVAlign, Theme, TickDirection,
};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

pub use plotato_geo::{
    CelestialFrame, GeoProjection, InputCrs, WcsBeamSpec, WcsOverlaySpec, WcsProjection,
    WcsScalebarSpec, WcsSip, WcsSpec, WcsTickFormat, format_angular_length, format_dec_sexagesimal,
    format_ra_sexagesimal, transform_celestial_frame,
};

/// Per-figure theme overrides (all optional, applied on top of `FigureSpec::theme`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ThemeOverride {
    #[serde(default)]
    pub font_size: Option<f64>,
    #[serde(default)]
    pub title_size: Option<f64>,
    #[serde(default)]
    pub label_size: Option<f64>,
    #[serde(default)]
    pub tick_label_size: Option<f64>,
    #[serde(default)]
    pub axes_linewidth: Option<f64>,
    #[serde(default)]
    pub axes_edgecolor: Option<Color>,
    #[serde(default)]
    pub axes_facecolor: Option<Color>,
    #[serde(default)]
    pub figure_facecolor: Option<Color>,
    #[serde(default)]
    pub grid_color: Option<Color>,
    #[serde(default)]
    pub grid_alpha: Option<f32>,
    #[serde(default)]
    pub grid_linewidth: Option<f64>,
    #[serde(default)]
    pub grid_minor_alpha: Option<f32>,
    #[serde(default)]
    pub grid_linestyle: Option<LineStyle>,
    #[serde(default)]
    pub title_weight: Option<FontWeight>,
    #[serde(default)]
    pub title_color: Option<Color>,
    #[serde(default)]
    pub label_pad: Option<f64>,
    #[serde(default)]
    pub suptitle_size: Option<f64>,
    #[serde(default)]
    pub suptitle_weight: Option<FontWeight>,
    #[serde(default)]
    pub suptitle_pad: Option<f64>,
    #[serde(default)]
    pub abc_size: Option<f64>,
    #[serde(default)]
    pub abc_weight: Option<FontWeight>,
    #[serde(default)]
    pub abc_color: Option<Color>,
    #[serde(default)]
    pub line_width: Option<f64>,
    #[serde(default)]
    pub tick_major_size: Option<f64>,
    #[serde(default)]
    pub tick_minor_size: Option<f64>,
    #[serde(default)]
    pub tick_minor_visible: Option<bool>,
    #[serde(default)]
    pub tick_direction: Option<TickDirection>,
    #[serde(default)]
    pub legend_frameon: Option<bool>,
    #[serde(default)]
    pub legend_font_size: Option<f64>,
    #[serde(default)]
    pub colorbar_width_pt: Option<f64>,
    #[serde(default)]
    pub colorbar_pad_em: Option<f64>,
    #[serde(default)]
    pub font_family: Option<String>,
    #[serde(default)]
    pub spines_top: Option<bool>,
    #[serde(default)]
    pub spines_right: Option<bool>,
    #[serde(default)]
    pub spines_bottom: Option<bool>,
    #[serde(default)]
    pub spines_left: Option<bool>,
    #[serde(default)]
    pub axes_grid: Option<bool>,
    #[serde(default)]
    pub axes_grid_minor: Option<bool>,
    #[serde(default)]
    pub cycle: Option<String>,
    #[serde(default)]
    pub cmap_sequential: Option<String>,
    #[serde(default)]
    pub cmap_diverging: Option<String>,
}

/// Controls how text labels, titles, and annotations are interpreted and rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TextMode {
    /// Default Plotato LaTeX-style `$...$` mathtext parsing.
    #[default]
    MathText,
    /// Verbatim valid Typst markup for labels, titles, annotations, etc.
    Typst,
    /// Literal text without `$...$` math parsing.
    Plain,
}

fn is_default_text_mode(mode: &TextMode) -> bool {
    *mode == TextMode::MathText
}

impl TextMode {
    /// Canonical lowercase name (`"mathtext"`, `"typst"`, or `"plain"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MathText => "mathtext",
            Self::Typst => "typst",
            Self::Plain => "plain",
        }
    }
}

impl std::fmt::Display for TextMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<TextMode> for plotato_style::TextMetricsMode {
    #[inline]
    fn from(mode: TextMode) -> Self {
        match mode {
            TextMode::MathText => Self::MathText,
            TextMode::Typst => Self::Typst,
            TextMode::Plain => Self::Plain,
        }
    }
}

impl std::str::FromStr for TextMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mathtext" | "math" | "latex" | "default" => Ok(Self::MathText),
            "typst" | "typ" => Ok(Self::Typst),
            "plain" | "raw" | "literal" | "none" => Ok(Self::Plain),
            other => Err(CoreError::InvalidSpec(format!(
                "unknown text_mode '{other}'; expected 'mathtext', 'typst', or 'plain'"
            ))),
        }
    }
}

/// Current serialized `FigureSpec` JSON schema version.
pub const FIGURE_SPEC_SCHEMA_VERSION: u32 = 1;

fn default_schema_version() -> u32 {
    FIGURE_SPEC_SCHEMA_VERSION
}

fn serialize_schema_version<S>(v: &u32, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    if *v == 0 || *v > FIGURE_SPEC_SCHEMA_VERSION {
        return Err(serde::ser::Error::custom(format!(
            "unsupported FigureSpec schema_version {v} (supported: 1..={FIGURE_SPEC_SCHEMA_VERSION})"
        )));
    }
    serializer.serialize_u32(*v)
}

fn deserialize_schema_version<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = u32::deserialize(deserializer)?;
    if v == 0 || v > FIGURE_SPEC_SCHEMA_VERSION {
        return Err(serde::de::Error::custom(format!(
            "unsupported FigureSpec schema_version {v} (supported: 1..={FIGURE_SPEC_SCHEMA_VERSION})"
        )));
    }
    Ok(v)
}

/// Top-level serializable figure specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FigureSpec {
    /// Explicit JSON schema version (defaults to `FIGURE_SPEC_SCHEMA_VERSION` when omitted
    /// in legacy v0.5.0 payloads).
    #[serde(
        default = "default_schema_version",
        serialize_with = "serialize_schema_version",
        deserialize_with = "deserialize_schema_version"
    )]
    pub schema_version: u32,
    pub theme: Theme,
    /// Optional explicit figure size `(width_in, height_in)` in inches.
    /// When `None`, computed deterministically from `grid.ref_width_in` and ratios.
    pub size_in: Option<(f64, f64)>,
    pub dpi: f64,
    pub grid: GridSpec,
    pub axes: Vec<AxesSpec>,
    pub guides: Vec<GuideSpec>,
    pub suptitle: Option<String>,
    pub abc: Option<AbcConfig>,
    #[serde(default)]
    pub annotations: Vec<AnnotationSpec>,
    #[serde(default)]
    pub custom_colormaps: HashMap<String, Vec<[u8; 4]>>,
    #[serde(default)]
    pub theme_override: Option<ThemeOverride>,
    #[serde(default, skip_serializing_if = "is_default_text_mode")]
    pub text_mode: TextMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typst_preamble: Option<String>,
}

impl Default for FigureSpec {
    fn default() -> Self {
        Self::subplots(1, 1)
    }
}

impl ThemeOverride {
    /// Apply all `Some(...)` overrides on top of `theme` and return the resulting [`Theme`].
    pub fn apply_to(&self, theme: &Theme) -> Theme {
        let mut t = theme.clone();
        if let Some(v) = self.font_size {
            t.font_size = v;
        }
        if let Some(v) = self.title_size {
            t.title_size = v;
        }
        if let Some(v) = self.title_weight {
            t.title_weight = v;
        }
        if let Some(v) = self.title_color {
            t.title_color = v;
        }
        if let Some(v) = self.label_size {
            t.label_size = v;
        }
        if let Some(v) = self.label_pad {
            t.label_pad = v;
        }
        if let Some(v) = self.suptitle_size {
            t.suptitle_size = v;
        }
        if let Some(v) = self.suptitle_weight {
            t.suptitle_weight = v;
        }
        if let Some(v) = self.suptitle_pad {
            t.suptitle_pad = v;
        }
        if let Some(v) = self.abc_size {
            t.abc_size = v;
        }
        if let Some(v) = self.abc_weight {
            t.abc_weight = v;
        }
        if let Some(v) = self.abc_color {
            t.abc_color = Some(v);
        }
        if let Some(v) = self.tick_label_size {
            t.tick_label_size = v;
        }
        if let Some(v) = self.axes_linewidth {
            t.axes_linewidth = v;
        }
        if let Some(v) = self.axes_edgecolor {
            t.axes_edgecolor = v;
        }
        if let Some(v) = self.axes_facecolor {
            t.axes_facecolor = v;
        }
        if let Some(v) = self.figure_facecolor {
            t.figure_facecolor = v;
        }
        if let Some(v) = self.grid_color {
            t.grid_color = v;
        }
        if let Some(v) = self.grid_alpha {
            t.grid_alpha = v;
        }
        if let Some(v) = self.grid_minor_alpha {
            t.grid_minor_alpha = v;
        }
        if let Some(v) = self.grid_linewidth {
            t.grid_linewidth = v;
        }
        if let Some(v) = self.grid_linestyle {
            t.grid_linestyle = v;
        }
        if let Some(v) = self.line_width {
            t.line_width = v;
        }
        if let Some(v) = self.tick_major_size {
            t.tick_major_size = v;
        }
        if let Some(v) = self.tick_minor_size {
            t.tick_minor_size = v;
        }
        if let Some(v) = self.tick_minor_visible {
            t.tick_minor_visible = v;
        }
        if let Some(v) = self.tick_direction {
            t.tick_direction = v;
        }
        if let Some(v) = self.legend_frameon {
            t.legend_frameon = v;
        }
        if let Some(v) = self.legend_font_size {
            t.legend_fontsize = v;
        }
        if let Some(v) = self.colorbar_width_pt {
            t.colorbar_width_in = v / 72.0;
        }
        if let Some(v) = self.colorbar_pad_em {
            t.colorbar_pad_em = v;
        }
        if let Some(ref fam) = self.font_family
            && !fam.trim().is_empty()
        {
            let parts: Vec<String> = fam
                .split(',')
                .map(|s| s.trim().trim_matches('"').trim_matches('\'').to_string())
                .filter(|s| !s.is_empty())
                .collect();
            for (i, part) in parts.into_iter().enumerate() {
                t.font_families.insert(i, part);
            }
        }
        if let Some(v) = self.spines_top {
            t.axes_spines.top = v;
        }
        if let Some(v) = self.spines_right {
            t.axes_spines.right = v;
        }
        if let Some(v) = self.spines_bottom {
            t.axes_spines.bottom = v;
        }
        if let Some(v) = self.spines_left {
            t.axes_spines.left = v;
        }
        if let Some(v) = self.axes_grid {
            t.axes_grid = v;
        }
        if let Some(v) = self.axes_grid_minor {
            t.axes_grid_minor = v;
        }
        if let Some(ref cyc_name) = self.cycle {
            if let Ok(cyc) = ColorCycle::by_name(cyc_name) {
                t.cycle = cyc;
            } else if cyc_name.contains(',') || cyc_name.trim_start().starts_with('#') {
                let colors: Vec<Color> = cyc_name
                    .split(',')
                    .filter_map(|part| {
                        let s = part.trim();
                        if s.is_empty() {
                            None
                        } else {
                            Color::from_hex(s).ok()
                        }
                    })
                    .collect();
                if !colors.is_empty() {
                    t.cycle = ColorCycle::new("custom", colors);
                }
            }
        }
        if let Some(ref cm) = self.cmap_sequential {
            t.cmap_sequential = cm.clone();
        }
        if let Some(ref cm) = self.cmap_diverging {
            t.cmap_diverging = cm.clone();
        }
        t
    }
}

fn effective_theme_from<'a>(
    theme: &'a Theme,
    theme_override: Option<&ThemeOverride>,
) -> Cow<'a, Theme> {
    let Some(ov) = theme_override else {
        return Cow::Borrowed(theme);
    };
    Cow::Owned(ov.apply_to(theme))
}

fn find_axes_mut(axes: &mut [AxesSpec], id: usize) -> Option<&mut AxesSpec> {
    fn find_mut(ax: &mut AxesSpec, id: usize) -> Option<&mut AxesSpec> {
        if ax.id == id {
            return Some(ax);
        }
        if let Some(tx) = &mut ax.twin_x
            && let Some(found) = find_mut(tx, id)
        {
            return Some(found);
        }
        if let Some(ty) = &mut ax.twin_y
            && let Some(found) = find_mut(ty, id)
        {
            return Some(found);
        }
        for twin in &mut ax.extra_twins {
            if let Some(found) = find_mut(twin, id) {
                return Some(found);
            }
        }
        for panel in &mut ax.panels {
            if let Some(found) = find_mut(&mut panel.axes, id) {
                return Some(found);
            }
        }
        for inset in &mut ax.insets {
            if let Some(found) = find_mut(&mut inset.axes, id) {
                return Some(found);
            }
        }
        None
    }
    axes.iter_mut().find_map(|ax| find_mut(ax, id))
}

impl FigureSpec {
    /// Construct a `nrows x ncols` grid of 2D axes with UltraPlot defaults.
    pub fn subplots(nrows: usize, ncols: usize) -> Self {
        let nrows = nrows.max(1);
        let ncols = ncols.max(1);
        let theme = Theme::ultraplot();
        let grid = GridSpec::new(nrows, ncols, &theme);
        let mut axes = Vec::with_capacity(nrows * ncols);
        let mut id = 0;
        for row in 0..nrows {
            for col in 0..ncols {
                axes.push(AxesSpec::new(
                    id,
                    GridCell {
                        row,
                        col,
                        rowspan: 1,
                        colspan: 1,
                    },
                ));
                id += 1;
            }
        }
        Self {
            schema_version: FIGURE_SPEC_SCHEMA_VERSION,
            theme,
            size_in: None,
            dpi: 150.0,
            grid,
            axes,
            guides: Vec::new(),
            suptitle: None,
            abc: None,
            annotations: Vec::new(),
            custom_colormaps: HashMap::new(),
            theme_override: None,
            text_mode: TextMode::default(),
            typst_preamble: None,
        }
    }

    /// Set the figure text interpretation mode (`MathText`, `Typst`, or `Plain`).
    pub fn with_text_mode(mut self, mode: TextMode) -> Self {
        self.text_mode = mode;
        self
    }

    /// Set an optional Typst preamble emitted in `plotato-export-typst` right after
    /// `#set page(...)` and `#set text(...)`.
    pub fn with_typst_preamble(mut self, preamble: impl Into<String>) -> Self {
        let s = preamble.into();
        self.typst_preamble = if s.trim().is_empty() { None } else { Some(s) };
        self
    }

    /// Borrow or construct the effective theme with all `Some(...)` fields from
    /// `theme_override` applied (zero clones when `theme_override` is `None`).
    pub fn effective_theme_cow(&self) -> Cow<'_, Theme> {
        effective_theme_from(&self.theme, self.theme_override.as_ref())
    }

    /// Return the effective theme with all `Some(...)` fields from `theme_override` applied.
    pub fn effective_theme(&self) -> Theme {
        self.effective_theme_cow().into_owned()
    }

    /// Resolve a colormap by name: checks `self.custom_colormaps` first (supporting `_r` reversal,
    /// `_s` 180° cyclic shift, and combinations thereof), then falls back to `Colormap::by_name(name)`.
    pub fn resolve_colormap(&self, name: &str) -> Result<Colormap, CoreError> {
        let trimmed = name.trim();
        let lookup_custom = |key: &str| -> Option<&Vec<[u8; 4]>> {
            self.custom_colormaps.get(key).or_else(|| {
                self.custom_colormaps
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(key))
                    .map(|(_, v)| v)
            })
        };

        if let Some(lut) = lookup_custom(trimmed) {
            return Ok(Colormap {
                name: trimmed.to_string(),
                lut: lut.clone(),
            });
        }
        let mut base = trimmed;
        let mut rev = false;
        let mut shift = false;
        loop {
            if let Some(b) = base.strip_suffix("_r").or_else(|| base.strip_suffix("_R")) {
                rev = !rev;
                base = b;
            } else if let Some(b) = base.strip_suffix("_s").or_else(|| base.strip_suffix("_S")) {
                shift = !shift;
                base = b;
            } else {
                break;
            }
        }
        if (rev || shift)
            && let Some(lut) = lookup_custom(base)
        {
            let mut cm = Colormap {
                name: base.to_string(),
                lut: lut.clone(),
            };
            if rev {
                cm = cm.reversed();
            }
            if shift {
                cm = cm.shifted(180.0);
            }
            return Ok(cm);
        }
        Colormap::by_name(trimmed).map_err(CoreError::from)
    }

    /// Validate that `name` resolves either to a custom colormap on this figure or a built-in colormap.
    pub fn validate_colormap(&self, name: &str) -> Result<(), CoreError> {
        self.resolve_colormap(name).map(|_| ())
    }

    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    pub fn axes_mut(&mut self, id: usize) -> Option<&mut AxesSpec> {
        find_axes_mut(&mut self.axes, id)
    }

    pub fn axes_ref(&self, id: usize) -> Option<&AxesSpec> {
        self.axes_ref_any(id)
    }

    /// Recursively search top-level axes, twin axes (`twin_x`/`twin_y`/`extra_twins`), marginal panels, and insets for `id`.
    pub fn axes_ref_any(&self, id: usize) -> Option<&AxesSpec> {
        fn find_in(ax: &AxesSpec, id: usize) -> Option<&AxesSpec> {
            if ax.id == id {
                return Some(ax);
            }
            if let Some(tx) = &ax.twin_x
                && let Some(found) = find_in(tx, id)
            {
                return Some(found);
            }
            if let Some(ty) = &ax.twin_y
                && let Some(found) = find_in(ty, id)
            {
                return Some(found);
            }
            for twin in &ax.extra_twins {
                if let Some(found) = find_in(twin, id) {
                    return Some(found);
                }
            }
            for panel in &ax.panels {
                if let Some(found) = find_in(&panel.axes, id) {
                    return Some(found);
                }
            }
            for inset in &ax.insets {
                if let Some(found) = find_in(&inset.axes, id) {
                    return Some(found);
                }
            }
            None
        }
        self.axes.iter().find_map(|ax| find_in(ax, id))
    }

    /// Collect all axes IDs recursively (top-level axes, `twin_x`, `twin_y`, `extra_twins`, panels, insets).
    pub fn all_axes_ids(&self) -> Vec<usize> {
        fn collect(ax: &AxesSpec, out: &mut Vec<usize>) {
            out.push(ax.id);
            if let Some(tx) = &ax.twin_x {
                collect(tx, out);
            }
            if let Some(ty) = &ax.twin_y {
                collect(ty, out);
            }
            for twin in &ax.extra_twins {
                collect(twin, out);
            }
            for panel in &ax.panels {
                collect(&panel.axes, out);
            }
            for inset in &ax.insets {
                collect(&inset.axes, out);
            }
        }
        let mut out = Vec::with_capacity(self.axes.len());
        for ax in &self.axes {
            collect(ax, &mut out);
        }
        out
    }

    /// Return the next unused axes ID across all top-level and nested axes.
    pub fn next_axes_id(&self) -> usize {
        self.all_axes_ids().into_iter().max().map_or(0, |m| m + 1)
    }

    pub fn with_theme(mut self, theme: Theme) -> Self {
        self.theme = theme;
        self
    }

    pub fn with_size_in(mut self, width_in: f64, height_in: f64) -> Self {
        self.size_in = Some((width_in, height_in));
        self
    }

    pub fn with_dpi(mut self, dpi: f64) -> Self {
        self.dpi = dpi;
        self
    }

    pub fn with_suptitle(mut self, suptitle: impl Into<String>) -> Self {
        self.suptitle = Some(suptitle.into());
        self
    }

    pub fn with_abc(mut self, abc: AbcConfig) -> Self {
        self.abc = Some(abc);
        self
    }

    pub fn add_line(
        &mut self,
        axes_id: usize,
        x: Vec<f64>,
        y: Vec<f64>,
        label: Option<&str>,
    ) -> Result<&mut Self, CoreError> {
        let theme = effective_theme_from(&self.theme, self.theme_override.as_ref());
        let ax = find_axes_mut(&mut self.axes, axes_id)
            .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes id {axes_id}")))?;
        ax.add_line(x, y, label, &theme);
        Ok(self)
    }

    pub fn add_scatter(
        &mut self,
        axes_id: usize,
        x: Vec<f64>,
        y: Vec<f64>,
        label: Option<&str>,
    ) -> Result<&mut Self, CoreError> {
        let theme = effective_theme_from(&self.theme, self.theme_override.as_ref());
        let ax = find_axes_mut(&mut self.axes, axes_id)
            .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes id {axes_id}")))?;
        ax.add_scatter(x, y, label, &theme);
        Ok(self)
    }

    pub fn add_bar(
        &mut self,
        axes_id: usize,
        positions: Vec<f64>,
        heights: Vec<f64>,
        width: f64,
        label: Option<&str>,
    ) -> Result<&mut Self, CoreError> {
        let theme = effective_theme_from(&self.theme, self.theme_override.as_ref());
        let ax = find_axes_mut(&mut self.axes, axes_id)
            .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes id {axes_id}")))?;
        ax.add_bar(positions, heights, width, label, &theme);
        Ok(self)
    }

    pub fn add_colorbar(
        &mut self,
        target: GuideTarget,
        side: Side,
        colormap: impl Into<String>,
        vmin: f64,
        vmax: f64,
        label: Option<&str>,
    ) -> &mut Self {
        self.guides.push(GuideSpec::Colorbar {
            target,
            side,
            colormap: colormap.into(),
            vmin,
            vmax,
            label: label.map(ToString::to_string),
            ticks: None,
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Neither,
            inset: None,
            norm: None,
            length_frac: None,
            draw_edges: false,
            reverse: false,
            tick_loc: None,
            locator: None,
            formatter: None,
            align: GuideAlign::Center,
            tick_len_pt: None,
            tick_dir: None,
            minor_ticks: false,
            label_loc: None,
            label_weight: None,
            label_rotation: None,
            extend_size_pt: None,
            extend_rect: false,
            label_size: None,
            tick_label_size: None,
            id: None,
        });
        self
    }

    pub fn add_legend(
        &mut self,
        target: GuideTarget,
        loc: LegendLocation,
        entries: Option<Vec<LegendEntry>>,
        title: Option<&str>,
    ) -> &mut Self {
        let resolved_entries = entries.unwrap_or_else(|| self.auto_legend_entries(&target));
        self.guides.push(GuideSpec::Legend {
            target,
            loc,
            entries: resolved_entries,
            title: title.map(ToString::to_string),
            ncols: None,
            frameon: None,
            fontsize: None,
            order: None,
            center: false,
            alphabetize: false,
            reverse: false,
            facecolor: None,
            edgecolor: None,
            frame_alpha: None,
            align: GuideAlign::Center,
            fancybox: None,
            shadow: false,
            columnspacing_pt: None,
            pad_pt: None,
            bbox_to_anchor: None,
            bbox_to_anchor_size: None,
        });
        self
    }

    pub fn auto_legend_entries(&self, target: &GuideTarget) -> Vec<LegendEntry> {
        let mut out = Vec::new();
        match target {
            GuideTarget::Axes(id) => {
                if let Some(ax) = self.axes_ref_any(*id) {
                    out.extend(ax.auto_legend_entries());
                }
            }
            GuideTarget::Figure => {
                for ax in &self.axes {
                    out.extend(ax.auto_legend_entries());
                }
            }
            GuideTarget::GridSpan {
                row_start,
                row_end,
                col_start,
                col_end,
            } => {
                for ax in &self.axes {
                    if ax.cell.row >= *row_start
                        && ax.cell.row <= *row_end
                        && ax.cell.col >= *col_start
                        && ax.cell.col <= *col_end
                    {
                        out.extend(ax.auto_legend_entries());
                    }
                }
            }
        }
        out
    }

    /// Resolve the effective [`ColorNorm`] for a colorbar target from the target axes' config.
    pub fn colorbar_norm(&self, target: &GuideTarget) -> ColorNorm {
        match target {
            GuideTarget::Axes(id) => self
                .axes_ref_any(*id)
                .map(|ax| ax.config.color_norm.clone())
                .unwrap_or_default(),
            GuideTarget::Figure => self
                .axes
                .first()
                .map(|ax| ax.config.color_norm.clone())
                .unwrap_or_default(),
            GuideTarget::GridSpan {
                row_start,
                row_end,
                col_start,
                col_end,
            } => self
                .axes
                .iter()
                .find(|ax| {
                    ax.cell.row >= *row_start
                        && ax.cell.row <= *row_end
                        && ax.cell.col >= *col_start
                        && ax.cell.col <= *col_end
                })
                .map(|ax| ax.config.color_norm.clone())
                .unwrap_or_default(),
        }
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if self.schema_version == 0 || self.schema_version > FIGURE_SPEC_SCHEMA_VERSION {
            return Err(CoreError::InvalidSpec(format!(
                "unsupported FigureSpec schema_version {} (supported: 1..={FIGURE_SPEC_SCHEMA_VERSION})",
                self.schema_version
            )));
        }
        if !self.dpi.is_finite() || self.dpi <= 0.0 {
            return Err(CoreError::InvalidSpec(format!("invalid dpi: {}", self.dpi)));
        }
        if let Some((w, h)) = self.size_in
            && (!w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0)
        {
            return Err(CoreError::InvalidSpec(format!(
                "invalid size_in: ({w}, {h})"
            )));
        }
        if self.grid.nrows == 0 || self.grid.ncols == 0 {
            return Err(CoreError::InvalidSpec(
                "grid nrows and ncols must be >= 1".to_string(),
            ));
        }
        if self.grid.nrows.checked_mul(self.grid.ncols).is_none() {
            return Err(CoreError::InvalidSpec(format!(
                "grid dimensions {}x{} overflow",
                self.grid.nrows, self.grid.ncols
            )));
        }
        if !self.grid.ref_width_in.is_finite() || self.grid.ref_width_in <= 0.0 {
            return Err(CoreError::InvalidSpec(format!(
                "invalid grid.ref_width_in: {}",
                self.grid.ref_width_in
            )));
        }
        if !self.grid.ref_aspect.is_finite() || self.grid.ref_aspect <= 0.0 {
            return Err(CoreError::InvalidSpec(format!(
                "invalid grid.ref_aspect: {}",
                self.grid.ref_aspect
            )));
        }
        if self.grid.width_ratios.len() != self.grid.ncols {
            return Err(CoreError::DataLengthMismatch(format!(
                "grid.width_ratios length {} != grid.ncols {}",
                self.grid.width_ratios.len(),
                self.grid.ncols
            )));
        }
        if self
            .grid
            .width_ratios
            .iter()
            .any(|r| !r.is_finite() || *r <= 0.0)
        {
            return Err(CoreError::InvalidSpec(
                "grid.width_ratios must contain only finite positive values".to_string(),
            ));
        }
        if self.grid.height_ratios.len() != self.grid.nrows {
            return Err(CoreError::DataLengthMismatch(format!(
                "grid.height_ratios length {} != grid.nrows {}",
                self.grid.height_ratios.len(),
                self.grid.nrows
            )));
        }
        if self
            .grid
            .height_ratios
            .iter()
            .any(|r| !r.is_finite() || *r <= 0.0)
        {
            return Err(CoreError::InvalidSpec(
                "grid.height_ratios must contain only finite positive values".to_string(),
            ));
        }

        fn collect_unique_ids(ax: &AxesSpec, ids: &mut HashSet<usize>) -> Result<(), CoreError> {
            if !ids.insert(ax.id) {
                return Err(CoreError::InvalidSpec(format!(
                    "duplicate axes id {}",
                    ax.id
                )));
            }
            if let Some(tx) = &ax.twin_x {
                collect_unique_ids(tx, ids)?;
            }
            if let Some(ty) = &ax.twin_y {
                collect_unique_ids(ty, ids)?;
            }
            for twin in &ax.extra_twins {
                collect_unique_ids(twin, ids)?;
            }
            for panel in &ax.panels {
                collect_unique_ids(&panel.axes, ids)?;
            }
            for inset in &ax.insets {
                collect_unique_ids(&inset.axes, ids)?;
            }
            Ok(())
        }

        let mut valid_axes_ids = HashSet::with_capacity(self.axes.len());
        for ax in &self.axes {
            collect_unique_ids(ax, &mut valid_axes_ids)?;
            let row_end = ax.cell.row.checked_add(ax.cell.rowspan);
            let col_end = ax.cell.col.checked_add(ax.cell.colspan);
            if row_end.is_none_or(|r| r > self.grid.nrows)
                || col_end.is_none_or(|c| c > self.grid.ncols)
            {
                return Err(CoreError::InvalidSpec(format!(
                    "axes {} cell {:?} exceeds {}x{} grid",
                    ax.id, ax.cell, self.grid.nrows, self.grid.ncols
                )));
            }
            ax.validate()?;
        }

        for guide in &self.guides {
            let target = match guide {
                GuideSpec::Colorbar {
                    target,
                    colormap,
                    vmin,
                    vmax,
                    ..
                } => {
                    if !vmin.is_finite() || !vmax.is_finite() {
                        return Err(CoreError::InvalidSpec(
                            "colorbar vmin/vmax must be finite".to_string(),
                        ));
                    }
                    self.validate_colormap(colormap)?;
                    target
                }
                GuideSpec::Legend { target, .. } => target,
            };
            match target {
                GuideTarget::Axes(id) => {
                    if !valid_axes_ids.contains(id) {
                        return Err(CoreError::InvalidSpec(format!(
                            "guide references unknown axes id {id}"
                        )));
                    }
                }
                GuideTarget::GridSpan {
                    row_start,
                    row_end,
                    col_start,
                    col_end,
                } => {
                    if row_start > row_end
                        || *row_end >= self.grid.nrows
                        || col_start > col_end
                        || *col_end >= self.grid.ncols
                    {
                        return Err(CoreError::InvalidSpec(format!(
                            "guide GridSpan ({row_start}..={row_end}, {col_start}..={col_end}) is out of bounds for {}x{} grid",
                            self.grid.nrows, self.grid.ncols
                        )));
                    }
                }
                GuideTarget::Figure => {}
            }
        }

        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShareMode {
    None,
    /// Hide interior ticks/labels on aligned columns (x) / rows (y) and synchronize limits.
    Auto,
    All,
    Row,
    Col,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GridSpec {
    pub nrows: usize,
    pub ncols: usize,
    pub width_ratios: Vec<f64>,
    pub height_ratios: Vec<f64>,
    pub ref_width_in: f64,
    /// `width / height` aspect ratio for a single reference cell (default `1.0`, matching UltraPlot).
    pub ref_aspect: f64,
    pub share_x: ShareMode,
    pub share_y: ShareMode,
    pub span_x: bool,
    pub span_y: bool,
    pub inner_pad_pt: f64,
    pub outer_pad_pt: f64,
    #[serde(default)]
    pub align_row_titles: bool,
    #[serde(default)]
    pub wspace_pt: Option<f64>,
    #[serde(default)]
    pub hspace_pt: Option<f64>,
    #[serde(default)]
    pub left_pad_pt: Option<f64>,
    #[serde(default)]
    pub right_pad_pt: Option<f64>,
    #[serde(default)]
    pub top_pad_pt: Option<f64>,
    #[serde(default)]
    pub bottom_pad_pt: Option<f64>,
    #[serde(default)]
    pub left_labels: Vec<String>,
    #[serde(default)]
    pub right_labels: Vec<String>,
    #[serde(default)]
    pub top_labels: Vec<String>,
    #[serde(default)]
    pub bottom_labels: Vec<String>,
    #[serde(default)]
    pub share_x_level: Option<u8>,
    #[serde(default)]
    pub share_y_level: Option<u8>,
    #[serde(default)]
    pub align_labels: bool,
    #[serde(default)]
    pub panel_pad_pt: Option<f64>,
}

impl GridSpec {
    pub fn new(nrows: usize, ncols: usize, theme: &Theme) -> Self {
        Self {
            nrows,
            ncols,
            width_ratios: vec![1.0; ncols],
            height_ratios: vec![1.0; nrows],
            ref_width_in: theme.ref_width_in,
            ref_aspect: 1.0,
            share_x: ShareMode::Auto,
            share_y: ShareMode::Auto,
            span_x: true,
            span_y: true,
            inner_pad_pt: theme.inner_pad_em * theme.font_size,
            outer_pad_pt: theme.outer_pad_em * theme.font_size,
            align_row_titles: false,
            wspace_pt: None,
            hspace_pt: None,
            left_pad_pt: None,
            right_pad_pt: None,
            top_pad_pt: None,
            bottom_pad_pt: None,
            left_labels: Vec::new(),
            right_labels: Vec::new(),
            top_labels: Vec::new(),
            bottom_labels: Vec::new(),
            share_x_level: None,
            share_y_level: None,
            align_labels: false,
            panel_pad_pt: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridCell {
    pub row: usize,
    pub col: usize,
    pub rowspan: usize,
    pub colspan: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbcConfig {
    pub style: String, // e.g. "a", "A", "(a)", "a."
    pub loc: AbcLocation,
}

impl Default for AbcConfig {
    fn default() -> Self {
        Self {
            style: "a".to_string(),
            loc: AbcLocation::UpperLeftOuter,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AbcLocation {
    UpperLeftOuter,
    CenterOuter,
    UpperRightOuter,
    OuterLeft,
    OuterRight,
    UpperLeftInner,
    UpperCenterInner,
    UpperRightInner,
    LowerLeftInner,
    LowerCenterInner,
    LowerRightInner,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AxesProjection {
    Cartesian2D,
    ThreeD(Camera3D),
    Polar,
    Geo {
        projection: GeoProjection,
        show_coastlines: bool,
        show_graticules: bool,
        ocean_color: Option<Color>,
        land_color: Option<Color>,
        #[serde(default)]
        show_borders: bool,
        #[serde(default)]
        show_rivers: bool,
        #[serde(default)]
        center_lon: f64,
        #[serde(default)]
        lonlim: Option<(f64, f64)>,
        #[serde(default)]
        latlim: Option<(f64, f64)>,
        #[serde(default)]
        boundinglat: Option<f64>,
        #[serde(default)]
        lon_step: Option<f64>,
        #[serde(default)]
        lat_step: Option<f64>,
        #[serde(default)]
        show_labels: bool,
        #[serde(default)]
        show_lon_labels: Option<bool>,
        #[serde(default)]
        show_lat_labels: Option<bool>,
        #[serde(default)]
        dms: bool,
        #[serde(default)]
        show_lakes: bool,
        #[serde(default = "default_true_flag")]
        round_boundary: bool,
        #[serde(default)]
        show_minor_graticules: Option<bool>,
        #[serde(default)]
        coast_color: Option<Color>,
        #[serde(default)]
        border_color: Option<Color>,
        #[serde(default)]
        river_color: Option<Color>,
        #[serde(default)]
        lake_color: Option<Color>,
        #[serde(default)]
        show_innerborders: bool,
        #[serde(default)]
        innerborders_color: Option<Color>,
    },
    Globe3D {
        camera: Camera3D,
        show_coastlines: bool,
        show_graticules: bool,
        ocean_color: Color,
        land_color: Color,
        #[serde(default)]
        show_borders: bool,
        #[serde(default)]
        show_rivers: bool,
    },
    /// Native pure-Rust FITS Celestial World Coordinate System (WCS) projection.
    Wcs(WcsSpec),
    /// Native pure-Rust Taylor diagram projection (`quadrant` in `1..=4`).
    Taylor {
        #[serde(default = "default_taylor_quadrant")]
        quadrant: u8,
        #[serde(default)]
        std_max: Option<f64>,
        #[serde(default)]
        ref_std: Option<f64>,
        #[serde(default = "default_true_flag")]
        show_rmsd: bool,
        #[serde(default)]
        corr_ticks: Vec<f64>,
        #[serde(default)]
        theta_unit: Option<String>,
        #[serde(default)]
        corr_label: Option<String>,
    },
}

/// Curated cartographic basemap color & feature presets for geographic axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BasemapPreset {
    /// Natural Earth-inspired physical atlas (warm parchment land, soft azure ocean, slate coastlines, crisp rivers & lakes).
    Physical,
    /// Modern dark-mode cartography (deep midnight ocean, charcoal land, cool steel coastlines & muted graticules).
    Dark,
    /// Clean Positron/minimal publication basemap (alabaster land, whisper-light ocean, delicate hairline borders).
    Minimal,
    /// CARTO Voyager-inspired editorial basemap (warm linen land, pastel marine ocean, warm taupe borders, clear hydrography).
    Voyager,
    /// Oceanographic/marine focus (rich pelagic cerulean ocean, muted neutral stone land, crisp nautical linework).
    Ocean,
    /// Architectural cyanotype / blueprint map (deep Prussian blue ocean, cobalt land, luminous ice-white linework).
    Blueprint,
}

/// Resolved palette and feature toggles for a [`BasemapPreset`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasemapStyle {
    pub land: bool,
    pub land_color: Color,
    pub ocean: bool,
    pub ocean_color: Color,
    pub coastlines: bool,
    pub coastlines_color: Color,
    pub borders: bool,
    pub borders_color: Color,
    pub lakes: bool,
    pub lakes_color: Color,
    pub rivers: bool,
    pub rivers_color: Color,
    pub gridlines: bool,
    pub gridlines_color: Color,
    pub minor_gridlines: bool,
    pub frame_color: Color,
}

impl BasemapPreset {
    /// Parse a basemap preset name (case-insensitive, supports common cartographic aliases).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "physical" | "natural" | "atlas" | "terrain" | "earth" => Ok(Self::Physical),
            "dark" | "darkmatter" | "dark_matter" | "dark-matter" | "night" => Ok(Self::Dark),
            "minimal" | "light" | "positron" | "clean" | "grayscale" | "greyscale" => {
                Ok(Self::Minimal)
            }
            "voyager" | "editorial" | "carto" | "streets" => Ok(Self::Voyager),
            "ocean" | "marine" | "bathymetry" | "sea" | "nautical" => Ok(Self::Ocean),
            "blueprint" | "cyanotype" | "technical" | "drafting" => Ok(Self::Blueprint),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid basemap preset {other:?}; expected 'physical', 'dark', 'minimal', 'voyager', 'ocean', or 'blueprint'"
            ))),
        }
    }

    /// Return the canonical lowercase preset name.
    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::Physical => "physical",
            Self::Dark => "dark",
            Self::Minimal => "minimal",
            Self::Voyager => "voyager",
            Self::Ocean => "ocean",
            Self::Blueprint => "blueprint",
        }
    }

    /// Return all 6 built-in basemap presets.
    pub fn all() -> &'static [Self] {
        &[
            Self::Physical,
            Self::Dark,
            Self::Minimal,
            Self::Voyager,
            Self::Ocean,
            Self::Blueprint,
        ]
    }

    /// Resolve the coordinated cartographic palette and feature visibility for this preset.
    pub fn style(self) -> BasemapStyle {
        match self {
            Self::Physical => BasemapStyle {
                land: true,
                land_color: Color::from_rgba8(236, 232, 221, 255),
                ocean: true,
                ocean_color: Color::from_rgba8(203, 227, 244, 255),
                coastlines: true,
                coastlines_color: Color::from_rgba8(79, 98, 114, 255),
                borders: true,
                borders_color: Color::from_rgba8(141, 136, 124, 255),
                lakes: true,
                lakes_color: Color::from_rgba8(183, 215, 238, 255),
                rivers: true,
                rivers_color: Color::from_rgba8(108, 163, 204, 255),
                gridlines: true,
                gridlines_color: Color::from_rgba8(109, 131, 150, 115),
                minor_gridlines: false,
                frame_color: Color::from_rgba8(55, 65, 81, 255),
            },
            Self::Dark => BasemapStyle {
                land: true,
                land_color: Color::from_rgba8(31, 41, 55, 255),
                ocean: true,
                ocean_color: Color::from_rgba8(17, 24, 39, 255),
                coastlines: true,
                coastlines_color: Color::from_rgba8(75, 94, 116, 255),
                borders: true,
                borders_color: Color::from_rgba8(55, 70, 89, 255),
                lakes: true,
                lakes_color: Color::from_rgba8(20, 33, 51, 255),
                rivers: false,
                rivers_color: Color::from_rgba8(45, 88, 120, 255),
                gridlines: true,
                gridlines_color: Color::from_rgba8(100, 116, 139, 90),
                minor_gridlines: false,
                frame_color: Color::from_rgba8(148, 163, 184, 255),
            },
            Self::Minimal => BasemapStyle {
                land: true,
                land_color: Color::from_rgba8(233, 237, 242, 255),
                ocean: true,
                ocean_color: Color::from_rgba8(248, 250, 252, 255),
                coastlines: true,
                coastlines_color: Color::from_rgba8(148, 163, 184, 255),
                borders: true,
                borders_color: Color::from_rgba8(203, 213, 225, 255),
                lakes: true,
                lakes_color: Color::from_rgba8(241, 245, 249, 255),
                rivers: false,
                rivers_color: Color::from_rgba8(203, 213, 225, 255),
                gridlines: false,
                gridlines_color: Color::from_rgba8(148, 163, 184, 76),
                minor_gridlines: false,
                frame_color: Color::from_rgba8(100, 116, 139, 255),
            },
            Self::Voyager => BasemapStyle {
                land: true,
                land_color: Color::from_rgba8(244, 241, 234, 255),
                ocean: true,
                ocean_color: Color::from_rgba8(212, 233, 247, 255),
                coastlines: true,
                coastlines_color: Color::from_rgba8(118, 147, 168, 255),
                borders: true,
                borders_color: Color::from_rgba8(184, 175, 162, 255),
                lakes: true,
                lakes_color: Color::from_rgba8(196, 225, 245, 255),
                rivers: true,
                rivers_color: Color::from_rgba8(126, 182, 220, 255),
                gridlines: true,
                gridlines_color: Color::from_rgba8(138, 160, 178, 96),
                minor_gridlines: false,
                frame_color: Color::from_rgba8(71, 85, 105, 255),
            },
            Self::Ocean => BasemapStyle {
                land: true,
                land_color: Color::from_rgba8(220, 218, 211, 255),
                ocean: true,
                ocean_color: Color::from_rgba8(184, 216, 238, 255),
                coastlines: true,
                coastlines_color: Color::from_rgba8(56, 85, 110, 255),
                borders: false,
                borders_color: Color::from_rgba8(167, 164, 156, 255),
                lakes: true,
                lakes_color: Color::from_rgba8(168, 205, 232, 255),
                rivers: true,
                rivers_color: Color::from_rgba8(91, 148, 190, 255),
                gridlines: true,
                gridlines_color: Color::from_rgba8(74, 115, 150, 102),
                minor_gridlines: true,
                frame_color: Color::from_rgba8(43, 69, 91, 255),
            },
            Self::Blueprint => BasemapStyle {
                land: true,
                land_color: Color::from_rgba8(22, 58, 102, 255),
                ocean: true,
                ocean_color: Color::from_rgba8(12, 36, 66, 255),
                coastlines: true,
                coastlines_color: Color::from_rgba8(216, 240, 255, 255),
                borders: true,
                borders_color: Color::from_rgba8(126, 180, 220, 255),
                lakes: true,
                lakes_color: Color::from_rgba8(14, 43, 77, 255),
                rivers: true,
                rivers_color: Color::from_rgba8(137, 196, 238, 255),
                gridlines: true,
                gridlines_color: Color::from_rgba8(147, 197, 253, 108),
                minor_gridlines: true,
                frame_color: Color::from_rgba8(219, 234, 254, 255),
            },
        }
    }
}

impl AxesProjection {
    /// Apply a curated [`BasemapPreset`] directly to a `Geo` or `Globe3D` projection.
    pub fn apply_basemap(&mut self, preset: BasemapPreset) {
        let s = preset.style();
        match self {
            Self::Geo {
                show_coastlines,
                show_graticules,
                ocean_color,
                land_color,
                show_borders,
                show_rivers,
                show_lakes,
                show_minor_graticules,
                coast_color,
                border_color,
                river_color,
                lake_color,
                ..
            } => {
                *land_color = s.land.then_some(s.land_color);
                *ocean_color = s.ocean.then_some(s.ocean_color);
                *show_coastlines = s.coastlines;
                *coast_color = Some(s.coastlines_color);
                *show_borders = s.borders;
                *border_color = Some(s.borders_color);
                *show_lakes = s.lakes;
                *lake_color = Some(s.lakes_color);
                *show_rivers = s.rivers;
                *river_color = Some(s.rivers_color);
                *show_graticules = s.gridlines;
                *show_minor_graticules = Some(s.minor_gridlines);
            }
            Self::Globe3D {
                show_coastlines,
                show_graticules,
                ocean_color,
                land_color,
                show_borders,
                show_rivers,
                ..
            } => {
                *land_color = s.land_color;
                *ocean_color = s.ocean_color;
                *show_coastlines = s.coastlines;
                *show_borders = s.borders;
                *show_rivers = s.rivers;
                *show_graticules = s.gridlines;
            }
            _ => {}
        }
    }
}

fn default_taylor_quadrant() -> u8 {
    1
}

fn default_true_flag() -> bool {
    true
}

fn default_theta_dir() -> f64 {
    1.0
}

fn default_r_label_pos_deg() -> f64 {
    22.5
}

/// Companion configuration for `AxesProjection::Polar` stored on [`AxesConfig`],
/// preserving 100% backward compatibility with the unit `AxesProjection::Polar` variant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolarConfig {
    #[serde(default)]
    pub theta0_deg: f64,
    #[serde(default = "default_theta_dir")]
    pub theta_dir: f64,
    #[serde(default)]
    pub thetalim: Option<(f64, f64)>,
    #[serde(default)]
    pub r0: Option<f64>,
    #[serde(default = "default_r_label_pos_deg")]
    pub r_label_pos_deg: f64,
    #[serde(default = "default_true_flag")]
    pub show_r_border: bool,
    #[serde(default)]
    pub r_scale_log: bool,
    #[serde(default)]
    pub theta_step_deg: Option<f64>,
    #[serde(default)]
    pub theta_label: Option<String>,
    #[serde(default)]
    pub r_label: Option<String>,
}

impl Default for PolarConfig {
    fn default() -> Self {
        Self {
            theta0_deg: 0.0,
            theta_dir: 1.0,
            thetalim: None,
            r0: None,
            r_label_pos_deg: 22.5,
            show_r_border: true,
            r_scale_log: false,
            theta_step_deg: None,
            theta_label: None,
            r_label: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InsetSpec {
    pub bounds_frac: [f64; 4],
    pub indicate_zoom: bool,
    pub indicator_color: Color,
    #[serde(default)]
    pub indicator_linewidth: Option<f64>,
    #[serde(default)]
    pub indicator_facecolor: Option<Color>,
    #[serde(default)]
    pub indicator_dashed: bool,
    pub axes: Box<AxesSpec>,
}

fn default_external_alpha() -> f32 {
    1.0
}

/// Optional pre-rendered RGBA PNG overlay attached to an axes slot (e.g. embedded
/// Cartopy, Astropy WCSAxes, or Seaborn figures passed into the native GPU viewer).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalImageOverlay {
    pub png_base64: String,
    #[serde(default)]
    pub box_outer: bool,
    #[serde(default = "default_external_alpha")]
    pub alpha: f32,
}

/// Explicit offset position for a single axes spine (e.g., `('axes', 1.2)` or `('outward', 20.0)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpineOffset {
    pub side: Side,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axes_frac: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outward_pt: Option<f64>,
}

/// Distinguishes twin axes sharing host X (`TwinX`, independent Y axis) vs sharing host Y
/// (`TwinY`, independent X axis).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TwinKind {
    TwinX,
    TwinY,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxesSpec {
    pub id: usize,
    pub cell: GridCell,
    pub projection: AxesProjection,
    pub config: AxesConfig,
    pub series: Vec<SeriesSpec>,
    pub annotations: Vec<AnnotationSpec>,
    pub panels: Vec<PanelSpec>,
    #[serde(default)]
    pub twin_x: Option<Box<AxesSpec>>,
    #[serde(default)]
    pub twin_y: Option<Box<AxesSpec>>,
    #[serde(default)]
    pub extra_twins: Vec<AxesSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub twin_kind: Option<TwinKind>,
    #[serde(default)]
    pub patches: Vec<PatchSpec>,
    #[serde(default)]
    pub insets: Vec<InsetSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_image: Option<ExternalImageOverlay>,
    /// Optional per-axes x-axis sharing group ID (assigned e.g. by patchwork composition to
    /// preserve a child figure's internal shared x-limits inside an unshared plate).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share_group_x: Option<u32>,
    /// Optional per-axes y-axis sharing group ID (assigned e.g. by patchwork composition to
    /// preserve a child figure's internal shared y-limits inside an unshared plate).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share_group_y: Option<u32>,
}

impl AxesSpec {
    pub fn new(id: usize, cell: GridCell) -> Self {
        Self {
            id,
            cell,
            projection: AxesProjection::Cartesian2D,
            config: AxesConfig::default(),
            series: Vec::new(),
            annotations: Vec::new(),
            panels: Vec::new(),
            twin_x: None,
            twin_y: None,
            extra_twins: Vec::new(),
            twin_kind: None,
            patches: Vec::new(),
            insets: Vec::new(),
            external_image: None,
            share_group_x: None,
            share_group_y: None,
        }
    }

    pub fn next_cycle_color(&self, theme: &Theme) -> Color {
        let cycle = self.config.cycle.as_ref().unwrap_or(&theme.cycle);
        cycle.color_at(self.series.len())
    }

    pub fn add_series(&mut self, series: SeriesSpec) -> &mut Self {
        self.series.push(series);
        self
    }

    pub fn add_line(
        &mut self,
        x: Vec<f64>,
        y: Vec<f64>,
        label: Option<&str>,
        theme: &Theme,
    ) -> &mut Self {
        let color = self.next_cycle_color(theme);
        let zorder = self.series.len() as i32;
        self.series.push(SeriesSpec::Line {
            x,
            y,
            label: label.map(ToString::to_string),
            color,
            linewidth: theme.line_width,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: theme.marker_size,
            alpha: 1.0,
            step: StepMode::None,
            zorder,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        self
    }

    pub fn add_scatter(
        &mut self,
        x: Vec<f64>,
        y: Vec<f64>,
        label: Option<&str>,
        theme: &Theme,
    ) -> &mut Self {
        let color = self.next_cycle_color(theme);
        let zorder = self.series.len() as i32;
        let area = theme.marker_size * theme.marker_size;
        self.series.push(SeriesSpec::Scatter {
            x,
            y,
            sizes: vec![area],
            color,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: theme.patch_linewidth,
            alpha: 1.0,
            label: label.map(ToString::to_string),
            zorder,
            source_len: None,
            source_indices: None,
        });
        self
    }

    pub fn add_bar(
        &mut self,
        positions: Vec<f64>,
        heights: Vec<f64>,
        width: f64,
        label: Option<&str>,
        theme: &Theme,
    ) -> &mut Self {
        let color = self.next_cycle_color(theme);
        let zorder = self.series.len() as i32;
        self.series.push(SeriesSpec::Bar {
            positions,
            heights,
            bottoms: None,
            width,
            horizontal: false,
            color,
            edgecolor: Some(theme.patch_edgecolor),
            edgewidth: theme.patch_linewidth,
            alpha: 1.0,
            label: label.map(ToString::to_string),
            category_labels: None,
            hatch: HatchPattern::None,
            zorder,
        });
        self
    }

    pub fn add_histogram(
        &mut self,
        values: Vec<f64>,
        bins: usize,
        label: Option<&str>,
        theme: &Theme,
    ) -> &mut Self {
        let color = self.next_cycle_color(theme);
        let zorder = self.series.len() as i32;
        self.series.push(SeriesSpec::Histogram {
            values,
            bins,
            range: None,
            density: false,
            cumulative: false,
            horizontal: false,
            color,
            edgecolor: Some(theme.patch_edgecolor),
            alpha: 1.0,
            label: label.map(ToString::to_string),
            hatch: HatchPattern::None,
            zorder,
        });
        self
    }

    pub fn add_fill_between(
        &mut self,
        x: Vec<f64>,
        y1: Vec<f64>,
        y2: Vec<f64>,
        label: Option<&str>,
        theme: &Theme,
    ) -> &mut Self {
        let color = self.next_cycle_color(theme);
        let zorder = self.series.len() as i32;
        self.series.push(SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            alpha: 0.35,
            edgecolor: None,
            edgewidth: theme.patch_linewidth,
            label: label.map(ToString::to_string),
            hatch: HatchPattern::None,
            zorder,
        });
        self
    }

    pub fn add_annotation(&mut self, annotation: AnnotationSpec) -> &mut Self {
        self.annotations.push(annotation);
        self
    }

    pub fn add_patch(&mut self, patch: PatchSpec) -> &mut Self {
        self.patches.push(patch);
        self
    }

    pub fn auto_legend_entries(&self) -> Vec<LegendEntry> {
        let mut out: Vec<LegendEntry> = self
            .series
            .iter()
            .filter_map(|s| s.legend_entry())
            .collect();
        out.extend(self.patches.iter().filter_map(|p| p.legend_entry()));
        if let Some(tx) = &self.twin_x {
            out.extend(tx.auto_legend_entries());
        }
        if let Some(ty) = &self.twin_y {
            out.extend(ty.auto_legend_entries());
        }
        for twin in &self.extra_twins {
            out.extend(twin.auto_legend_entries());
        }
        for inset in &self.insets {
            out.extend(inset.axes.auto_legend_entries());
        }
        out
    }

    pub fn set_title(&mut self, title: impl Into<String>) -> &mut Self {
        self.config.title = Some(title.into());
        self
    }

    pub fn set_xlabel(&mut self, xlabel: impl Into<String>) -> &mut Self {
        self.config.xlabel = Some(xlabel.into());
        self
    }

    pub fn set_ylabel(&mut self, ylabel: impl Into<String>) -> &mut Self {
        self.config.ylabel = Some(ylabel.into());
        self
    }

    pub fn set_xlim(&mut self, min: f64, max: f64) -> &mut Self {
        self.config.xlim = Some((min, max));
        self
    }

    pub fn set_ylim(&mut self, min: f64, max: f64) -> &mut Self {
        self.config.ylim = Some((min, max));
        self
    }

    /// Apply a curated cartographic [`BasemapPreset`] to this axes in one ergonomic call,
    /// coordinating land, ocean, coastlines, borders, lakes, rivers, graticules, gridline color,
    /// canvas facecolor, and frame/tick contrast colors.
    pub fn apply_basemap(&mut self, preset: BasemapPreset) -> &mut Self {
        let s = preset.style();
        self.projection.apply_basemap(preset);
        self.config.facecolor = Some(s.ocean_color);
        self.config.grid_color = Some(s.gridlines_color);
        self.config.x_color = Some(s.frame_color);
        self.config.y_color = Some(s.frame_color);
        self
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if self.cell.rowspan == 0 || self.cell.colspan == 0 {
            return Err(CoreError::InvalidSpec(format!(
                "axes {} rowspan/colspan must be >= 1",
                self.id
            )));
        }
        if let AxesProjection::Taylor { quadrant, .. } = &self.projection
            && !(1..=4).contains(quadrant)
        {
            return Err(CoreError::InvalidSpec(format!(
                "axes {} Taylor quadrant must be in 1..=4, got {quadrant}",
                self.id
            )));
        }
        for (name, lim) in [
            ("xlim", self.config.xlim),
            ("ylim", self.config.ylim),
            ("zlim", self.config.zlim),
            ("x_bounds", self.config.x_bounds),
            ("y_bounds", self.config.y_bounds),
        ] {
            if let Some((a, b)) = lim
                && (!a.is_finite() || !b.is_finite())
            {
                return Err(CoreError::InvalidSpec(format!(
                    "axes {} {name} contains non-finite value ({a}, {b})",
                    self.id
                )));
            }
        }
        for (axis_name, scale, lim) in [
            ("x", &self.config.xscale, self.config.xlim),
            ("y", &self.config.yscale, self.config.ylim),
        ] {
            match scale {
                ScaleKind::Log { base } => {
                    if !base.is_finite() || *base <= 0.0 || (*base - 1.0).abs() <= 1e-12 {
                        return Err(CoreError::InvalidSpec(format!(
                            "axes {} {axis_name}scale Log base must be finite, positive, and != 1, got {base}",
                            self.id
                        )));
                    }
                    if let Some((lo, hi)) = lim
                        && (lo <= 0.0 || hi <= 0.0)
                    {
                        return Err(CoreError::InvalidSpec(format!(
                            "axes {} Log {axis_name}lim must be strictly positive, got ({lo}, {hi})",
                            self.id
                        )));
                    }
                }
                ScaleKind::Symlog {
                    linthresh,
                    linscale,
                    base,
                } => {
                    if !linthresh.is_finite()
                        || *linthresh <= 0.0
                        || !linscale.is_finite()
                        || *linscale <= 0.0
                        || !base.is_finite()
                        || *base <= 1.0
                    {
                        return Err(CoreError::InvalidSpec(format!(
                            "axes {} invalid Symlog {axis_name}scale parameters (linthresh={linthresh}, linscale={linscale}, base={base})",
                            self.id
                        )));
                    }
                }
                ScaleKind::Power { gamma, .. } => {
                    if !gamma.is_finite() || *gamma <= 0.0 {
                        return Err(CoreError::InvalidSpec(format!(
                            "axes {} Power {axis_name}scale gamma must be finite and positive, got {gamma}",
                            self.id
                        )));
                    }
                }
                ScaleKind::Asinh { linear_width } => {
                    if !linear_width.is_finite() || *linear_width <= 0.0 {
                        return Err(CoreError::InvalidSpec(format!(
                            "axes {} Asinh {axis_name}scale linear_width must be finite and positive, got {linear_width}",
                            self.id
                        )));
                    }
                }
                _ => {}
            }
        }
        for series in &self.series {
            validate_series(series)?;
        }
        for panel in &self.panels {
            panel.axes.validate()?;
        }
        if let Some(tx) = &self.twin_x {
            tx.validate()?;
        }
        if let Some(ty) = &self.twin_y {
            ty.validate()?;
        }
        for twin in &self.extra_twins {
            twin.validate()?;
        }
        for off in &self.config.spine_offsets {
            if let Some(f) = off.axes_frac
                && !f.is_finite()
            {
                return Err(CoreError::InvalidSpec(format!(
                    "axes {} spine_offset axes_frac must be finite",
                    self.id
                )));
            }
            if let Some(pt) = off.outward_pt
                && !pt.is_finite()
            {
                return Err(CoreError::InvalidSpec(format!(
                    "axes {} spine_offset outward_pt must be finite",
                    self.id
                )));
            }
        }
        for inset in &self.insets {
            if inset.bounds_frac.iter().any(|&v| !v.is_finite())
                || inset.bounds_frac[2] <= 0.0
                || inset.bounds_frac[3] <= 0.0
            {
                return Err(CoreError::InvalidSpec(format!(
                    "axes {} inset bounds_frac {:?} must be finite with positive width and height",
                    self.id, inset.bounds_frac
                )));
            }
            inset.axes.validate()?;
        }
        for sec in &self.config.secondary_axes {
            if !sec.tick_labels.is_empty() && sec.tick_labels.len() != sec.tick_values.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "axes {} secondary axis tick_labels.len() ({}) != tick_values.len() ({})",
                    self.id,
                    sec.tick_labels.len(),
                    sec.tick_values.len()
                )));
            }
        }
        Ok(())
    }
}

fn validate_series(series: &SeriesSpec) -> Result<(), CoreError> {
    match series {
        SeriesSpec::Line { x, y, .. } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Line: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
        }
        SeriesSpec::Scatter {
            x,
            y,
            sizes,
            c_values,
            source_len,
            source_indices,
            ..
        } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Scatter: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
            if !sizes.is_empty() && sizes.len() != 1 && sizes.len() != x.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Scatter: sizes.len() ({}) incompatible with x.len() ({})",
                    sizes.len(),
                    x.len()
                )));
            }
            if let Some(cv) = c_values
                && cv.len() != x.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Scatter: c_values.len() ({}) != x.len() ({})",
                    cv.len(),
                    x.len()
                )));
            }
            if let Some(slen) = source_len
                && *slen < x.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Scatter: source_len ({slen}) < x.len() ({})",
                    x.len()
                )));
            }
            if let Some(idxs) = source_indices {
                if idxs.len() != x.len() {
                    return Err(CoreError::DataLengthMismatch(format!(
                        "Scatter: source_indices.len() ({}) != x.len() ({})",
                        idxs.len(),
                        x.len()
                    )));
                }
                if let Some(slen) = source_len
                    && idxs.iter().any(|&i| i >= *slen)
                {
                    return Err(CoreError::InvalidSpec(format!(
                        "Scatter: source_indices contains index >= source_len ({slen})"
                    )));
                }
            }
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            ..
        } => {
            if positions.len() != heights.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Bar: positions.len() ({}) != heights.len() ({})",
                    positions.len(),
                    heights.len()
                )));
            }
            if let Some(b) = bottoms
                && b.len() != heights.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Bar: bottoms.len() ({}) != heights.len() ({})",
                    b.len(),
                    heights.len()
                )));
            }
        }
        SeriesSpec::FillBetween { x, y1, y2, .. } => {
            if x.len() != y1.len() || x.len() != y2.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "FillBetween: lengths x={}, y1={}, y2={} do not match",
                    x.len(),
                    y1.len(),
                    y2.len()
                )));
            }
        }
        SeriesSpec::ErrorBar {
            x,
            y,
            xerr,
            yerr,
            xerr_low,
            yerr_low,
            ..
        } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "ErrorBar: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
            if let Some(xe) = xerr
                && xe.len() != x.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "ErrorBar: xerr.len() ({}) != x.len() ({})",
                    xe.len(),
                    x.len()
                )));
            }
            if let Some(ye) = yerr
                && ye.len() != y.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "ErrorBar: yerr.len() ({}) != y.len() ({})",
                    ye.len(),
                    y.len()
                )));
            }
            if let Some(xel) = xerr_low
                && xel.len() != x.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "ErrorBar: xerr_low.len() ({}) != x.len() ({})",
                    xel.len(),
                    x.len()
                )));
            }
            if let Some(yel) = yerr_low
                && yel.len() != y.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "ErrorBar: yerr_low.len() ({}) != y.len() ({})",
                    yel.len(),
                    y.len()
                )));
            }
        }
        SeriesSpec::Image {
            data, nrows, ncols, ..
        } => {
            let expected = nrows.checked_mul(*ncols).ok_or_else(|| {
                CoreError::InvalidSpec(format!("Image: nrows*ncols ({nrows}x{ncols}) overflows"))
            })?;
            if data.len() != expected {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Image: data.len() ({}) != nrows*ncols ({expected})",
                    data.len()
                )));
            }
        }
        SeriesSpec::GeoRaster {
            values,
            rgba,
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            ..
        } => {
            let expected = nrows.checked_mul(*ncols).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "GeoRaster: nrows*ncols ({nrows}x{ncols}) overflows"
                ))
            })?;
            if let Some(buf) = rgba {
                let expected_bytes = expected.checked_mul(4).ok_or_else(|| {
                    CoreError::InvalidSpec(format!(
                        "GeoRaster: rgba buffer size ({nrows}x{ncols}x4) overflows"
                    ))
                })?;
                if buf.len() != expected_bytes {
                    return Err(CoreError::DataLengthMismatch(format!(
                        "GeoRaster: rgba.len() ({}) != nrows*ncols*4 ({expected_bytes})",
                        buf.len()
                    )));
                }
            } else if values.len() != expected {
                return Err(CoreError::DataLengthMismatch(format!(
                    "GeoRaster: values.len() ({}) != nrows*ncols ({expected})",
                    values.len()
                )));
            }
            if !x_bounds.0.is_finite()
                || !x_bounds.1.is_finite()
                || !y_bounds.0.is_finite()
                || !y_bounds.1.is_finite()
                || x_bounds.0 == x_bounds.1
                || y_bounds.0 == y_bounds.1
            {
                return Err(CoreError::InvalidSpec(format!(
                    "GeoRaster: bounds x={x_bounds:?}, y={y_bounds:?} must be finite and non-degenerate"
                )));
            }
        }
        SeriesSpec::QuadMesh {
            x_edges,
            y_edges,
            z,
            nrows,
            ncols,
            ..
        } => {
            let expected_z = nrows.checked_mul(*ncols).ok_or_else(|| {
                CoreError::InvalidSpec(format!("QuadMesh: nrows*ncols ({nrows}x{ncols}) overflows"))
            })?;
            let expected_x = ncols.checked_add(1).ok_or_else(|| {
                CoreError::InvalidSpec(format!("QuadMesh: ncols+1 ({ncols}) overflows"))
            })?;
            let expected_y = nrows.checked_add(1).ok_or_else(|| {
                CoreError::InvalidSpec(format!("QuadMesh: nrows+1 ({nrows}) overflows"))
            })?;
            if x_edges.len() != expected_x || y_edges.len() != expected_y || z.len() != expected_z {
                return Err(CoreError::DataLengthMismatch(format!(
                    "QuadMesh: expected x_edges={expected_x}, y_edges={expected_y}, z={expected_z}"
                )));
            }
        }
        SeriesSpec::Contour {
            x,
            y,
            z,
            nrows,
            ncols,
            ..
        }
        | SeriesSpec::Surface3D {
            x,
            y,
            z,
            nrows,
            ncols,
            ..
        } => {
            let expected = nrows.checked_mul(*ncols).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "Grid series: nrows*ncols ({nrows}x{ncols}) overflows"
                ))
            })?;
            let ok_1d = x.len() == *ncols && y.len() == *nrows;
            let ok_2d = x.len() == expected && y.len() == expected;
            if z.len() != expected || (!ok_1d && !ok_2d) {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Grid series: incompatible x={}, y={}, z={} for {}x{}",
                    x.len(),
                    y.len(),
                    z.len(),
                    nrows,
                    ncols
                )));
            }
        }
        SeriesSpec::Quiver { x, y, u, v, .. } => {
            if x.len() != y.len() || x.len() != u.len() || x.len() != v.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Quiver: x, y, u, v must have equal lengths".to_string(),
                ));
            }
        }
        SeriesSpec::Scatter3D {
            x,
            y,
            z,
            sizes,
            c_values,
            ..
        } => {
            if x.len() != y.len() || x.len() != z.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Scatter3D: x, y, z must have equal lengths".to_string(),
                ));
            }
            if !sizes.is_empty() && sizes.len() != 1 && sizes.len() != x.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Scatter3D: incompatible sizes length".to_string(),
                ));
            }
            if let Some(cv) = c_values
                && cv.len() != x.len()
            {
                return Err(CoreError::DataLengthMismatch(
                    "Scatter3D: c_values length mismatch".to_string(),
                ));
            }
        }
        SeriesSpec::Line3D { x, y, z, .. } => {
            if x.len() != y.len() || x.len() != z.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Line3D: x, y, z must have equal lengths".to_string(),
                ));
            }
        }
        SeriesSpec::Mesh3D {
            vertices,
            indices,
            vertex_colors,
            ..
        } => {
            if let Some(vc) = vertex_colors
                && vc.len() != vertices.len()
            {
                return Err(CoreError::DataLengthMismatch(
                    "Mesh3D: vertex_colors length != vertices length".to_string(),
                ));
            }
            let n = vertices.len();
            for tri in indices {
                if tri.iter().any(|&idx| idx as usize >= n) {
                    return Err(CoreError::InvalidSpec(format!(
                        "Mesh3D: triangle index out of bounds for {n} vertices"
                    )));
                }
            }
        }
        SeriesSpec::HexBin { x, y, .. } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "HexBin: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
        }
        SeriesSpec::Stem { x, y, .. } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Stem: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
        }
        SeriesSpec::Pie {
            values,
            labels,
            colors,
            explode,
            ..
        } => {
            if !labels.is_empty() && labels.len() != values.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Pie: labels.len() ({}) != values.len() ({})",
                    labels.len(),
                    values.len()
                )));
            }
            if !colors.is_empty() && colors.len() != values.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Pie: colors.len() ({}) != values.len() ({})",
                    colors.len(),
                    values.len()
                )));
            }
            if !explode.is_empty() && explode.len() != values.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Pie: explode.len() ({}) != values.len() ({})",
                    explode.len(),
                    values.len()
                )));
            }
        }
        SeriesSpec::StreamPlot {
            x,
            y,
            u,
            v,
            nrows,
            ncols,
            ..
        } => {
            let expected = nrows.checked_mul(*ncols).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "StreamPlot: nrows*ncols ({nrows}x{ncols}) overflows"
                ))
            })?;
            let ok_1d = x.len() == *ncols && y.len() == *nrows;
            let ok_2d = x.len() == expected && y.len() == expected;
            if u.len() != expected || v.len() != expected || (!ok_1d && !ok_2d) {
                return Err(CoreError::DataLengthMismatch(format!(
                    "StreamPlot: incompatible x={}, y={}, u={}, v={} for {}x{}",
                    x.len(),
                    y.len(),
                    u.len(),
                    v.len(),
                    nrows,
                    ncols
                )));
            }
        }
        SeriesSpec::Barbs { x, y, u, v, .. } => {
            if x.len() != y.len() || x.len() != u.len() || x.len() != v.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Barbs: x, y, u, v must have equal lengths".to_string(),
                ));
            }
        }
        SeriesSpec::TriColor {
            x, y, z, triangles, ..
        }
        | SeriesSpec::TriContour {
            x, y, z, triangles, ..
        } => {
            if x.len() != y.len() || x.len() != z.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Tri series: x, y, z must have equal lengths".to_string(),
                ));
            }
            if let Some(tris) = triangles {
                let n = x.len();
                for tri in tris {
                    if tri.iter().any(|&idx| idx as usize >= n) {
                        return Err(CoreError::InvalidSpec(format!(
                            "Tri series: triangle index out of bounds for {n} vertices"
                        )));
                    }
                }
            }
        }
        SeriesSpec::Histogram { .. }
        | SeriesSpec::BoxPlot { .. }
        | SeriesSpec::ViolinPlot { .. } => {}
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SecondaryAxisSpec {
    pub side: Side,
    pub tick_values: Vec<f64>,
    pub tick_labels: Vec<String>,
    pub label: Option<String>,
}

/// Declarative tick or tick-label visibility/side specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TickLoc {
    Bottom,
    Top,
    Left,
    Right,
    Both,
    Neither,
}

impl TickLoc {
    pub fn from_str_spec(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bottom" | "b" => Some(Self::Bottom),
            "top" | "t" => Some(Self::Top),
            "left" | "l" => Some(Self::Left),
            "right" | "r" => Some(Self::Right),
            "both" => Some(Self::Both),
            "neither" | "none" | "off" | "false" | "" => Some(Self::Neither),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxesConfig {
    pub title: Option<String>,
    pub title_align: TextAlign,
    #[serde(default)]
    pub ltitle: Option<String>,
    #[serde(default)]
    pub rtitle: Option<String>,
    #[serde(default)]
    pub ultitle: Option<String>,
    #[serde(default)]
    pub uctitle: Option<String>,
    #[serde(default)]
    pub urtitle: Option<String>,
    #[serde(default)]
    pub lltitle: Option<String>,
    #[serde(default)]
    pub lctitle: Option<String>,
    #[serde(default)]
    pub lrtitle: Option<String>,
    pub xlabel: Option<String>,
    pub ylabel: Option<String>,
    pub zlabel: Option<String>,
    pub xlim: Option<(f64, f64)>,
    pub ylim: Option<(f64, f64)>,
    pub zlim: Option<(f64, f64)>,
    pub xscale: ScaleKind,
    pub yscale: ScaleKind,
    pub zscale: ScaleKind,
    pub invert_x: bool,
    pub invert_y: bool,
    /// Optional fixed data aspect (`dy / dx` pixel ratio, e.g. `Some(1.0)` for equal aspect).
    pub aspect: Option<f64>,
    pub grid_x: Option<bool>,
    pub grid_y: Option<bool>,
    pub minor_ticks_x: Option<bool>,
    pub minor_ticks_y: Option<bool>,
    pub spines: Option<SpineVisibility>,
    pub xticks: Option<Vec<f64>>,
    pub yticks: Option<Vec<f64>>,
    pub xticklabels: Option<Vec<String>>,
    pub yticklabels: Option<Vec<String>>,
    pub tick_rotation_x: f64,
    pub facecolor: Option<Color>,
    pub margin_x: Option<f64>,
    pub margin_y: Option<f64>,
    pub cycle: Option<ColorCycle>,
    #[serde(default)]
    pub color_norm: ColorNorm,
    #[serde(default)]
    pub secondary_axes: Vec<SecondaryAxisSpec>,
    #[serde(default)]
    pub hatch: HatchPattern,
    #[serde(default)]
    pub grid_minor_x: Option<bool>,
    #[serde(default)]
    pub grid_minor_y: Option<bool>,
    #[serde(default)]
    pub tick_rotation_y: f64,
    #[serde(default)]
    pub x_tick_loc: Option<Side>,
    #[serde(default)]
    pub y_tick_loc: Option<Side>,
    #[serde(default)]
    pub xtick_loc: Option<TickLoc>,
    #[serde(default)]
    pub ytick_loc: Option<TickLoc>,
    #[serde(default)]
    pub xtick_label_loc: Option<TickLoc>,
    #[serde(default)]
    pub ytick_label_loc: Option<TickLoc>,
    #[serde(default)]
    pub tick_dir_x: Option<TickDirection>,
    #[serde(default)]
    pub tick_dir_y: Option<TickDirection>,
    /// Optional Tufte-style spine bounds `(lo, hi)` clipping only the drawn X spine line & X ticks
    /// without altering data `xlim`.
    #[serde(default, alias = "x_spine_bounds")]
    pub x_bounds: Option<(f64, f64)>,
    /// Optional Tufte-style spine bounds `(lo, hi)` clipping only the drawn Y spine line & Y ticks
    /// without altering data `ylim`.
    #[serde(default, alias = "y_spine_bounds")]
    pub y_bounds: Option<(f64, f64)>,
    #[serde(default)]
    pub x_spine_loc: Option<String>,
    #[serde(default)]
    pub y_spine_loc: Option<String>,
    #[serde(default)]
    pub xlabel_size: Option<f64>,
    #[serde(default)]
    pub ylabel_size: Option<f64>,
    #[serde(default)]
    pub xlabel_color: Option<Color>,
    #[serde(default)]
    pub ylabel_color: Option<Color>,
    #[serde(default)]
    pub xlabel_pos: Option<f64>,
    #[serde(default)]
    pub ylabel_pos: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xlabel_rotation: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ylabel_rotation: Option<f64>,
    #[serde(default)]
    pub x_color: Option<Color>,
    #[serde(default)]
    pub y_color: Option<Color>,
    #[serde(default)]
    pub tick_label_size_x: Option<f64>,
    #[serde(default)]
    pub tick_label_size_y: Option<f64>,
    #[serde(default)]
    pub tick_label_weight_x: Option<FontWeight>,
    #[serde(default)]
    pub tick_label_weight_y: Option<FontWeight>,
    #[serde(default)]
    pub abc_override: Option<String>,
    #[serde(default)]
    pub abc_loc_override: Option<AbcLocation>,
    #[serde(default)]
    pub polar: PolarConfig,
    #[serde(default)]
    pub x_locator: Option<LocatorSpec>,
    #[serde(default)]
    pub y_locator: Option<LocatorSpec>,
    #[serde(default)]
    pub x_formatter: Option<FormatterSpec>,
    #[serde(default)]
    pub y_formatter: Option<FormatterSpec>,
    #[serde(default)]
    pub xtick_len_pt: Option<f64>,
    #[serde(default)]
    pub ytick_len_pt: Option<f64>,
    #[serde(default)]
    pub xtick_minor_len_pt: Option<f64>,
    #[serde(default)]
    pub ytick_minor_len_pt: Option<f64>,
    #[serde(default)]
    pub xtick_width_pt: Option<f64>,
    #[serde(default)]
    pub ytick_width_pt: Option<f64>,
    #[serde(default)]
    pub title_pad_pt: Option<f64>,
    #[serde(default = "default_true_flag")]
    pub title_above: bool,
    #[serde(default)]
    pub title_border: bool,
    #[serde(default)]
    pub title_bbox: bool,
    #[serde(default)]
    pub abc_border: bool,
    #[serde(default)]
    pub abc_bbox: bool,
    #[serde(default)]
    pub spine_offsets: Vec<SpineOffset>,
    /// When `true` and one axis has explicit limits while the other is auto, compute auto bounds
    /// strictly from in-bounds data points.
    #[serde(default)]
    pub inbounds: bool,
    /// Optional per-axes gridline / graticule color override (set e.g. by [`BasemapPreset`]).
    #[serde(default)]
    pub grid_color: Option<Color>,
    #[serde(default)]
    pub grid_linestyle: Option<LineStyle>,
    #[serde(default)]
    pub grid_linewidth: Option<f64>,
    #[serde(default)]
    pub grid_alpha: Option<f64>,
    #[serde(default)]
    pub title_weight: Option<FontWeight>,
    #[serde(default)]
    pub title_color: Option<Color>,
    #[serde(default)]
    pub label_pad_x: Option<f64>,
    #[serde(default)]
    pub label_pad_y: Option<f64>,
    #[serde(default)]
    pub abc_size: Option<f64>,
    #[serde(default)]
    pub abc_color: Option<Color>,
    #[serde(default)]
    pub spine_linewidth: Option<f64>,
    #[serde(default)]
    pub spine_lw_bottom: Option<f64>,
    #[serde(default)]
    pub spine_lw_top: Option<f64>,
    #[serde(default)]
    pub spine_lw_left: Option<f64>,
    #[serde(default)]
    pub spine_lw_right: Option<f64>,
    #[serde(default)]
    pub grid_linestyle_x: Option<LineStyle>,
    #[serde(default)]
    pub grid_linestyle_y: Option<LineStyle>,
    #[serde(default)]
    pub grid_linewidth_x: Option<f64>,
    #[serde(default)]
    pub grid_linewidth_y: Option<f64>,
    #[serde(default)]
    pub grid_alpha_x: Option<f64>,
    #[serde(default)]
    pub grid_alpha_y: Option<f64>,
    #[serde(default)]
    pub grid_color_x: Option<Color>,
    #[serde(default)]
    pub grid_color_y: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spine_color_bottom: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spine_color_top: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spine_color_left: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spine_color_right: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_color_x: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_color_y: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_minor_color_x: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_minor_color_y: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_label_color_x: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_label_color_y: Option<Color>,
}

impl Default for AxesConfig {
    fn default() -> Self {
        Self {
            title: None,
            title_align: TextAlign::Center,
            ltitle: None,
            rtitle: None,
            ultitle: None,
            uctitle: None,
            urtitle: None,
            lltitle: None,
            lctitle: None,
            lrtitle: None,
            xlabel: None,
            ylabel: None,
            zlabel: None,
            xlim: None,
            ylim: None,
            zlim: None,
            xscale: ScaleKind::Linear,
            yscale: ScaleKind::Linear,
            zscale: ScaleKind::Linear,
            invert_x: false,
            invert_y: false,
            aspect: None,
            grid_x: None,
            grid_y: None,
            minor_ticks_x: None,
            minor_ticks_y: None,
            spines: None,
            xticks: None,
            yticks: None,
            xticklabels: None,
            yticklabels: None,
            tick_rotation_x: 0.0,
            facecolor: None,
            margin_x: None,
            margin_y: None,
            cycle: None,
            color_norm: ColorNorm::Linear,
            secondary_axes: Vec::new(),
            hatch: HatchPattern::None,
            grid_minor_x: None,
            grid_minor_y: None,
            tick_rotation_y: 0.0,
            x_tick_loc: None,
            y_tick_loc: None,
            xtick_loc: None,
            ytick_loc: None,
            xtick_label_loc: None,
            ytick_label_loc: None,
            tick_dir_x: None,
            tick_dir_y: None,
            x_bounds: None,
            y_bounds: None,
            x_spine_loc: None,
            y_spine_loc: None,
            xlabel_size: None,
            ylabel_size: None,
            xlabel_color: None,
            ylabel_color: None,
            xlabel_pos: None,
            ylabel_pos: None,
            xlabel_rotation: None,
            ylabel_rotation: None,
            x_color: None,
            y_color: None,
            tick_label_size_x: None,
            tick_label_size_y: None,
            tick_label_weight_x: None,
            tick_label_weight_y: None,
            abc_override: None,
            abc_loc_override: None,
            polar: PolarConfig::default(),
            x_locator: None,
            y_locator: None,
            x_formatter: None,
            y_formatter: None,
            xtick_len_pt: None,
            ytick_len_pt: None,
            xtick_minor_len_pt: None,
            ytick_minor_len_pt: None,
            xtick_width_pt: None,
            ytick_width_pt: None,
            title_pad_pt: None,
            title_above: true,
            title_border: false,
            title_bbox: false,
            abc_border: false,
            abc_bbox: false,
            spine_offsets: Vec::new(),
            inbounds: false,
            grid_color: None,
            grid_linestyle: None,
            grid_linewidth: None,
            grid_alpha: None,
            title_weight: None,
            title_color: None,
            label_pad_x: None,
            label_pad_y: None,
            abc_size: None,
            abc_color: None,
            spine_linewidth: None,
            spine_lw_bottom: None,
            spine_lw_top: None,
            spine_lw_left: None,
            spine_lw_right: None,
            grid_linestyle_x: None,
            grid_linestyle_y: None,
            grid_linewidth_x: None,
            grid_linewidth_y: None,
            grid_alpha_x: None,
            grid_alpha_y: None,
            grid_color_x: None,
            grid_color_y: None,
            spine_color_bottom: None,
            spine_color_top: None,
            spine_color_left: None,
            spine_color_right: None,
            tick_color_x: None,
            tick_color_y: None,
            tick_minor_color_x: None,
            tick_minor_color_y: None,
            tick_label_color_x: None,
            tick_label_color_y: None,
        }
    }
}

/// Geometric patch, reference line/span, or arrow annotation on an axes.
fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PatchSpec {
    HLine {
        y: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Color,
        linewidth: f64,
        linestyle: LineStyle,
        alpha: f32,
        label: Option<String>,
        #[serde(default)]
        zorder: Option<i32>,
    },
    VLine {
        x: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Color,
        linewidth: f64,
        linestyle: LineStyle,
        alpha: f32,
        label: Option<String>,
        #[serde(default)]
        zorder: Option<i32>,
    },
    HSpan {
        ymin: f64,
        ymax: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Color,
        alpha: f32,
        edgecolor: Option<Color>,
        label: Option<String>,
        #[serde(default)]
        hatch: HatchPattern,
        #[serde(default)]
        linewidth: Option<f64>,
        #[serde(default)]
        zorder: Option<i32>,
    },
    VSpan {
        xmin: f64,
        xmax: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Color,
        alpha: f32,
        edgecolor: Option<Color>,
        label: Option<String>,
        #[serde(default)]
        hatch: HatchPattern,
        #[serde(default)]
        linewidth: Option<f64>,
        #[serde(default)]
        zorder: Option<i32>,
    },
    Rect {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        facecolor: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        #[serde(default)]
        hatch: HatchPattern,
        #[serde(default)]
        zorder: Option<i32>,
    },
    Circle {
        cx: f64,
        cy: f64,
        radius: f64,
        facecolor: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        #[serde(default)]
        hatch: HatchPattern,
        #[serde(default)]
        zorder: Option<i32>,
    },
    Polygon {
        points: Vec<[f64; 2]>,
        facecolor: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        #[serde(default)]
        hatch: HatchPattern,
        #[serde(default)]
        zorder: Option<i32>,
        #[serde(default, skip_serializing_if = "is_false")]
        exclude_from_bounds: bool,
    },
    Arrow {
        x: f64,
        y: f64,
        xytext: [f64; 2],
        text: Option<String>,
        color: Color,
        linewidth: f64,
        head_length: f64,
        head_width: f64,
        font_size: Option<f64>,
        #[serde(default)]
        clip_text: Option<String>,
        #[serde(default)]
        clip_ha: Option<TextAlign>,
        #[serde(default)]
        clip_va: Option<TextVAlign>,
        #[serde(default)]
        clip_pad_pt: Option<f64>,
        #[serde(default)]
        clip_rotation_deg: Option<f64>,
        #[serde(default)]
        clip_bold: bool,
        #[serde(default)]
        clip_italic: bool,
        #[serde(default)]
        clip_linespacing: Option<f64>,
        #[serde(default)]
        zorder: Option<i32>,
    },
}

impl PatchSpec {
    /// Return the explicit `zorder` of this patch, if specified.
    #[inline]
    pub fn zorder(&self) -> Option<i32> {
        match self {
            Self::HLine { zorder, .. }
            | Self::VLine { zorder, .. }
            | Self::HSpan { zorder, .. }
            | Self::VSpan { zorder, .. }
            | Self::Rect { zorder, .. }
            | Self::Circle { zorder, .. }
            | Self::Polygon { zorder, .. }
            | Self::Arrow { zorder, .. } => *zorder,
        }
    }

    /// Return `true` for reference-line/span patches (`HLine`, `VLine`, `HSpan`, `VSpan`).
    #[inline]
    pub fn is_reference(&self) -> bool {
        matches!(
            self,
            Self::HLine { .. } | Self::VLine { .. } | Self::HSpan { .. } | Self::VSpan { .. }
        )
    }

    pub fn legend_entry(&self) -> Option<LegendEntry> {
        match self {
            Self::HLine {
                color,
                linewidth,
                linestyle,
                label: Some(label),
                ..
            }
            | Self::VLine {
                color,
                linewidth,
                linestyle,
                label: Some(label),
                ..
            } => Some(LegendEntry {
                label: label.clone(),
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: *linestyle,
                    marker: MarkerShape::None,
                },
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
            }),
            Self::HSpan {
                color,
                edgecolor,
                hatch,
                label: Some(label),
                ..
            }
            | Self::VSpan {
                color,
                edgecolor,
                hatch,
                label: Some(label),
                ..
            } => Some(LegendEntry {
                label: label.clone(),
                color: *color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: *edgecolor,
                hatch: if hatch.is_none() { None } else { Some(*hatch) },
                markerfacecolor: None,
                markeredgewidth: None,
            }),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Side {
    Top,
    Bottom,
    Left,
    Right,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanelSpec {
    pub side: Side,
    pub width_pt: f64,
    pub pad_pt: f64,
    pub axes: Box<AxesSpec>,
    #[serde(default = "default_true_flag")]
    pub share: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnnotationSpec {
    pub text: String,
    pub x: f64,
    pub y: f64,
    pub color: Option<Color>,
    pub font_size: Option<f64>,
    pub align: TextAlign,
    #[serde(default)]
    pub valign: plotato_style::TextVAlign,
    #[serde(default)]
    pub font_weight: FontWeight,
    #[serde(default)]
    pub italic: bool,
    #[serde(default)]
    pub linespacing: Option<f64>,
    pub in_axes_fraction: bool,
    #[serde(default)]
    pub rotation_deg: f64,
    #[serde(default)]
    pub border_color: Option<Color>,
    #[serde(default)]
    pub border_width: f64,
    #[serde(default)]
    pub bbox_facecolor: Option<Color>,
    #[serde(default)]
    pub bbox_edgecolor: Option<Color>,
    #[serde(default)]
    pub bbox_pad: f64,
    #[serde(default)]
    pub bbox_radius_pt: Option<f64>,
    #[serde(default)]
    pub bbox_linewidth: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StepMode {
    None,
    Pre,
    Mid,
    Post,
}

/// Deserialize a `Vec<f64>` where JSON `null` elements map to `f64::NAN`.
///
/// `serde_json` serializes non-finite `f64` values (`NaN`, `±INFINITY`) as JSON `null`,
/// which standard `Vec<f64>` deserialization rejects. Mapping `null` back to `f64::NAN`
/// restores lossless round-trips for pen-up polyline breaks and masked data values.
/// Note that serialized `±INFINITY` also collapses to `f64::NAN`, which is benign because
/// all layout and render checks guard on `!v.is_finite()`.
fn deserialize_vec_f64_null_as_nan<'de, D>(deserializer: D) -> Result<Vec<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct VecF64NullAsNanVisitor;

    impl<'de> serde::de::Visitor<'de> for VecF64NullAsNanVisitor {
        type Value = Vec<f64>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a sequence of numbers or nulls")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(4096));
            while let Some(v) = seq.next_element::<Option<f64>>()? {
                out.push(v.unwrap_or(f64::NAN));
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(VecF64NullAsNanVisitor)
}

/// Deserialize an `Option<Vec<f64>>` where explicit JSON `null` (or a missing field with
/// `#[serde(default)]`) yields `None`, while a sequence containing `null` elements yields
/// `Some(vec)` with `null` mapped to `f64::NAN`.
///
/// Note that serialized `±INFINITY` also collapses to `f64::NAN`, which is benign because
/// all layout and render checks guard on `!v.is_finite()`.
fn deserialize_opt_vec_f64_null_as_nan<'de, D>(
    deserializer: D,
) -> Result<Option<Vec<f64>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct OptVecF64NullAsNanVisitor;

    impl<'de> serde::de::Visitor<'de> for OptVecF64NullAsNanVisitor {
        type Value = Option<Vec<f64>>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("null or a sequence of numbers or nulls")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(None)
        }

        fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            deserialize_vec_f64_null_as_nan(deserializer).map(Some)
        }
    }

    deserializer.deserialize_option(OptVecF64NullAsNanVisitor)
}

/// Deserialize a `Vec<[f64; 3]>` where JSON `null` vertex coordinates map to `f64::NAN`.
///
/// Note that serialized `±INFINITY` also collapses to `f64::NAN`, which is benign because
/// all layout and render checks guard on `!v.is_finite()`.
fn deserialize_vec_f64_triple_null_as_nan<'de, D>(
    deserializer: D,
) -> Result<Vec<[f64; 3]>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct VecF64TripleNullAsNanVisitor;

    impl<'de> serde::de::Visitor<'de> for VecF64TripleNullAsNanVisitor {
        type Value = Vec<[f64; 3]>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a sequence of 3-element coordinate arrays of numbers or nulls")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(4096));
            while let Some([a, b, c]) = seq.next_element::<[Option<f64>; 3]>()? {
                out.push([
                    a.unwrap_or(f64::NAN),
                    b.unwrap_or(f64::NAN),
                    c.unwrap_or(f64::NAN),
                ]);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(VecF64TripleNullAsNanVisitor)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoxGroupData {
    pub label: Option<String>,
    #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
    pub values: Vec<f64>,
}

/// Which side(s) of a violin KDE body to draw (`"both"`, `"low"`, or `"high"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ViolinSide {
    #[default]
    Both,
    Low,
    High,
}

impl ViolinSide {
    /// Parse a side string (`"both"|"full"`, `"low"|"left"|"bottom"`, `"high"|"right"|"top"`).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "both" | "full" => Ok(Self::Both),
            "low" | "left" | "bottom" | "neg" | "negative" => Ok(Self::Low),
            "high" | "right" | "top" | "pos" | "positive" => Ok(Self::High),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid violin side {other:?}; expected 'both', 'low', or 'high'"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViolinGroupData {
    pub label: Option<String>,
    #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Interpolation {
    Nearest,
    Bilinear,
}

/// Unified 2D + 3D scientific plot series specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SeriesSpec {
    Line {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        label: Option<String>,
        color: Color,
        linewidth: f64,
        linestyle: LineStyle,
        #[serde(default)]
        dash_pattern: Option<Vec<f64>>,
        #[serde(default)]
        dash_offset: Option<f64>,
        #[serde(default)]
        capstyle: Option<LineCap>,
        marker: MarkerShape,
        markersize: f64,
        #[serde(default)]
        markerfacecolor: Option<Color>,
        #[serde(default)]
        markeredgecolor: Option<Color>,
        #[serde(default)]
        markeredgewidth: Option<f64>,
        alpha: f32,
        step: StepMode,
        zorder: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bounds_override: Option<([f64; 2], [f64; 2])>,
        #[serde(default, skip_serializing_if = "is_false")]
        exclude_from_bounds: bool,
    },
    Scatter {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        sizes: Vec<f64>,
        color: Color,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        c_values: Option<Vec<f64>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        marker: MarkerShape,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source_len: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source_indices: Option<Vec<usize>>,
    },
    Bar {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        positions: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        heights: Vec<f64>,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        bottoms: Option<Vec<f64>>,
        width: f64,
        horizontal: bool,
        color: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        category_labels: Option<Vec<String>>,
        #[serde(default)]
        hatch: HatchPattern,
        zorder: i32,
    },
    Histogram {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        values: Vec<f64>,
        bins: usize,
        range: Option<(f64, f64)>,
        density: bool,
        cumulative: bool,
        horizontal: bool,
        color: Color,
        edgecolor: Option<Color>,
        alpha: f32,
        label: Option<String>,
        #[serde(default)]
        hatch: HatchPattern,
        zorder: i32,
    },
    BoxPlot {
        groups: Vec<BoxGroupData>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        positions: Vec<f64>,
        width: f64,
        horizontal: bool,
        show_fliers: bool,
        show_means: bool,
        color: Color,
        edgecolor: Color,
        alpha: f32,
        label: Option<String>,
        #[serde(default)]
        hatch: HatchPattern,
        zorder: i32,
    },
    ViolinPlot {
        groups: Vec<ViolinGroupData>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        positions: Vec<f64>,
        width: f64,
        horizontal: bool,
        #[serde(default)]
        side: ViolinSide,
        show_box: bool,
        show_median: bool,
        color: Color,
        edgecolor: Color,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    FillBetween {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y1: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y2: Vec<f64>,
        color: Color,
        alpha: f32,
        edgecolor: Option<Color>,
        edgewidth: f64,
        label: Option<String>,
        #[serde(default)]
        hatch: HatchPattern,
        zorder: i32,
    },
    ErrorBar {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        xerr: Option<Vec<f64>>,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        yerr: Option<Vec<f64>>,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        xerr_low: Option<Vec<f64>>,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        yerr_low: Option<Vec<f64>>,
        color: Color,
        #[serde(default)]
        ecolor: Option<Color>,
        linewidth: f64,
        #[serde(default)]
        elinewidth: Option<f64>,
        capsize: f64,
        #[serde(default)]
        capthick: Option<f64>,
        marker: MarkerShape,
        markersize: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Image {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        data: Vec<f64>,
        nrows: usize,
        ncols: usize,
        /// `[xmin, xmax, ymin, ymax]`
        extent: Option<[f64; 4]>,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        origin_lower: bool,
        interpolation: Interpolation,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    /// Pre-reprojected geospatial raster in target map-projection coordinates.
    ///
    /// Row `0` corresponds to `y_bounds.1` (top / north). Non-finite (`NaN`) scalar
    /// pixels or zero-alpha RGBA pixels composite 100% transparently across SVG, PDF,
    /// CPU PNG, and WGPU renderers with zero opaque corner artifacts.
    GeoRaster {
        #[serde(default, deserialize_with = "deserialize_vec_f64_null_as_nan")]
        values: Vec<f64>,
        #[serde(default)]
        rgba: Option<Vec<u8>>,
        nrows: usize,
        ncols: usize,
        x_bounds: (f64, f64),
        y_bounds: (f64, f64),
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        interpolation: Interpolation,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source_crs: Option<InputCrs>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        affine: Option<[f64; 6]>,
    },
    QuadMesh {
        /// Length `ncols + 1`
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x_edges: Vec<f64>,
        /// Length `nrows + 1`
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y_edges: Vec<f64>,
        /// Row-major `nrows * ncols`
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        nrows: usize,
        ncols: usize,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        edgecolor: Option<Color>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        linewidth: Option<f64>,
        label: Option<String>,
        zorder: i32,
    },
    Contour {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        nrows: usize,
        ncols: usize,
        levels: Vec<f64>,
        filled: bool,
        #[serde(default)]
        extend: ColorbarExtend,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        linewidth: f64,
        #[serde(default)]
        linestyles: Option<Vec<LineStyle>>,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Quiver {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        u: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        v: Vec<f64>,
        color: Color,
        scale: Option<f64>,
        linewidth: f64,
        head_length: f64,
        head_width: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Surface3D {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        nrows: usize,
        ncols: usize,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        wireframe: bool,
        alpha: f32,
        label: Option<String>,
    },
    Scatter3D {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        sizes: Vec<f64>,
        color: Color,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        c_values: Option<Vec<f64>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f32,
        label: Option<String>,
    },
    Line3D {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        color: Color,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
    },
    Mesh3D {
        #[serde(deserialize_with = "deserialize_vec_f64_triple_null_as_nan")]
        vertices: Vec<[f64; 3]>,
        indices: Vec<[u32; 3]>,
        vertex_colors: Option<Vec<Color>>,
        face_color: Color,
        alpha: f32,
        label: Option<String>,
    },
    HexBin {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        gridsize: usize,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        norm: ColorNorm,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Stem {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        baseline: f64,
        line_color: Color,
        marker_color: Color,
        linewidth: f64,
        markersize: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Pie {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        values: Vec<f64>,
        labels: Vec<String>,
        colors: Vec<Color>,
        explode: Vec<f64>,
        start_angle_deg: f64,
        show_pct: bool,
        alpha: f32,
        zorder: i32,
    },
    StreamPlot {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        u: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        v: Vec<f64>,
        nrows: usize,
        ncols: usize,
        density: f64,
        color: Option<Color>,
        colormap: Option<String>,
        linewidth: f64,
        arrow_size: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Barbs {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        u: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        v: Vec<f64>,
        color: Color,
        length_pt: f64,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    TriColor {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        triangles: Option<Vec<[u32; 3]>>,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    TriContour {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        triangles: Option<Vec<[u32; 3]>>,
        levels: Vec<f64>,
        filled: bool,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
}

impl SeriesSpec {
    pub fn label(&self) -> Option<&str> {
        match self {
            Self::Line { label, .. }
            | Self::Scatter { label, .. }
            | Self::Bar { label, .. }
            | Self::Histogram { label, .. }
            | Self::BoxPlot { label, .. }
            | Self::ViolinPlot { label, .. }
            | Self::FillBetween { label, .. }
            | Self::ErrorBar { label, .. }
            | Self::Image { label, .. }
            | Self::GeoRaster { label, .. }
            | Self::QuadMesh { label, .. }
            | Self::Contour { label, .. }
            | Self::Quiver { label, .. }
            | Self::Surface3D { label, .. }
            | Self::Scatter3D { label, .. }
            | Self::Line3D { label, .. }
            | Self::Mesh3D { label, .. }
            | Self::HexBin { label, .. }
            | Self::Stem { label, .. }
            | Self::StreamPlot { label, .. }
            | Self::Barbs { label, .. }
            | Self::TriColor { label, .. }
            | Self::TriContour { label, .. } => label.as_deref(),
            Self::Pie { .. } => None,
        }
    }

    pub fn legend_entry(&self) -> Option<LegendEntry> {
        let label = self.label()?.to_string();
        match self {
            Self::Line {
                color,
                linewidth,
                linestyle,
                marker,
                markersize,
                markerfacecolor,
                markeredgecolor,
                markeredgewidth,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: *linestyle,
                    marker: *marker,
                },
                markersize: if *marker != MarkerShape::None {
                    Some(*markersize)
                } else {
                    None
                },
                edgecolor: *markeredgecolor,
                markerfacecolor: *markerfacecolor,
                markeredgewidth: *markeredgewidth,
                hatch: None,
            }),
            Self::Scatter {
                color,
                marker,
                sizes,
                edgecolor,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Marker { marker: *marker },
                markersize: sizes
                    .first()
                    .copied()
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .map(f64::sqrt),
                edgecolor: *edgecolor,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
            }),
            Self::Bar {
                color,
                edgecolor,
                hatch,
                ..
            }
            | Self::Histogram {
                color,
                edgecolor,
                hatch,
                ..
            }
            | Self::FillBetween {
                color,
                edgecolor,
                hatch,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: *edgecolor,
                hatch: if hatch.is_none() { None } else { Some(*hatch) },
                markerfacecolor: None,
                markeredgewidth: None,
            }),
            Self::BoxPlot {
                color,
                edgecolor,
                hatch,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: Some(*edgecolor),
                hatch: if hatch.is_none() { None } else { Some(*hatch) },
                markerfacecolor: None,
                markeredgewidth: None,
            }),
            Self::ViolinPlot {
                color, edgecolor, ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: Some(*edgecolor),
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
            }),
            Self::ErrorBar {
                color,
                linewidth,
                marker,
                markersize,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: LineStyle::Solid,
                    marker: *marker,
                },
                markersize: if *marker != MarkerShape::None {
                    Some(*markersize)
                } else {
                    None
                },
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
            }),
            Self::Stem {
                line_color,
                linewidth,
                markersize,
                ..
            } => Some(LegendEntry {
                label,
                color: *line_color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: LineStyle::Solid,
                    marker: MarkerShape::Circle,
                },
                markersize: Some(*markersize),
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
            }),
            Self::StreamPlot {
                color,
                colormap,
                linewidth,
                ..
            } => {
                let resolved_color = color.unwrap_or_else(|| {
                    colormap
                        .as_deref()
                        .and_then(|name| Colormap::by_name(name).ok())
                        .map(|cm| cm.sample(0.5))
                        .unwrap_or(Color::BLACK)
                });
                Some(LegendEntry {
                    label,
                    color: resolved_color,
                    kind: LegendSwatchKind::Line {
                        linewidth: *linewidth,
                        linestyle: LineStyle::Solid,
                        marker: MarkerShape::None,
                    },
                    markersize: None,
                    edgecolor: None,
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
                })
            }
            Self::Quiver {
                color, linewidth, ..
            }
            | Self::Line3D {
                color, linewidth, ..
            }
            | Self::Barbs {
                color, linewidth, ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: LineStyle::Solid,
                    marker: MarkerShape::None,
                },
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
            }),
            Self::Scatter3D { color, .. } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Marker {
                    marker: MarkerShape::Circle,
                },
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
            }),
            Self::Mesh3D { face_color, .. } => Some(LegendEntry {
                label,
                color: *face_color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
            }),
            Self::GeoRaster { colormap, .. } => {
                if label.trim().is_empty() {
                    return None;
                }
                let color = Colormap::by_name(colormap)
                    .map(|cm| cm.sample(0.65))
                    .unwrap_or(Color::from_rgba8(0x21, 0x91, 0x8c, 255));
                Some(LegendEntry {
                    label,
                    color,
                    kind: LegendSwatchKind::Patch,
                    markersize: None,
                    edgecolor: None,
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
                })
            }
            Self::Image { .. }
            | Self::QuadMesh { .. }
            | Self::Contour { .. }
            | Self::Surface3D { .. }
            | Self::HexBin { .. }
            | Self::Pie { .. }
            | Self::TriColor { .. }
            | Self::TriContour { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GuideTarget {
    Axes(usize),
    Figure,
    GridSpan {
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LegendLocation {
    UpperRight,
    UpperLeft,
    LowerLeft,
    LowerRight,
    UpperCenter,
    LowerCenter,
    CenterLeft,
    CenterRight,
    Center,
    OuterTop,
    OuterBottom,
    OuterLeft,
    OuterRight,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LegendSwatchKind {
    Line {
        linewidth: f64,
        linestyle: LineStyle,
        marker: MarkerShape,
    },
    Marker {
        marker: MarkerShape,
    },
    Patch,
    Tuple(Vec<LegendEntry>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegendEntry {
    pub label: String,
    pub color: Color,
    pub kind: LegendSwatchKind,
    #[serde(default)]
    pub markersize: Option<f64>,
    #[serde(default)]
    pub edgecolor: Option<Color>,
    #[serde(default)]
    pub markerfacecolor: Option<Color>,
    #[serde(default)]
    pub markeredgewidth: Option<f64>,
    #[serde(default)]
    pub hatch: Option<HatchPattern>,
}

/// Triangular extension caps on colorbars (UltraPlot / Matplotlib `extend=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ColorbarExtend {
    #[default]
    Neither,
    Min,
    Max,
    Both,
}

impl ColorbarExtend {
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "min" => Self::Min,
            "max" => Self::Max,
            "both" => Self::Both,
            _ => Self::Neither,
        }
    }
}

/// Corner location for an inset colorbar inside an axes plot box (`loc="ul"|"ur"|"ll"|"lr"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorbarInsetLoc {
    UpperLeft,
    UpperRight,
    LowerLeft,
    LowerRight,
}

impl ColorbarInsetLoc {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ul" | "upper left" | "upper_left" | "upper-left" | "top left" | "tl" => {
                Some(Self::UpperLeft)
            }
            "ur" | "upper right" | "upper_right" | "upper-right" | "top right" | "tr" => {
                Some(Self::UpperRight)
            }
            "ll" | "lower left" | "lower_left" | "lower-left" | "bottom left" | "bl" => {
                Some(Self::LowerLeft)
            }
            "lr" | "lower right" | "lower_right" | "lower-right" | "bottom right" | "br" => {
                Some(Self::LowerRight)
            }
            _ => None,
        }
    }
}

fn default_inset_frameon() -> bool {
    true
}

fn default_inset_cb_alpha() -> f32 {
    0.85
}

/// Configuration for an UltraPlot-style inset colorbar rendered inside a target axes corner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorbarInset {
    pub loc: ColorbarInsetLoc,
    /// Fraction of the target axes width for the bar length (defaults to ~0.38).
    #[serde(default)]
    pub length_frac: Option<f64>,
    /// Whether to draw a translucent backing frame behind the inset colorbar (default true).
    #[serde(default = "default_inset_frameon")]
    pub frameon: bool,
    /// Opacity of the backing frame fill (default 0.85).
    #[serde(default = "default_inset_cb_alpha")]
    pub framealpha: f32,
}

/// Parallel alignment of an outer colorbar or legend along its anchor edge.
///
/// - On horizontal sides (`Top` / `Bottom`): `Start` = left, `Center` = centered, `End` = right.
/// - On vertical sides (`Left` / `Right`): `Start` = top, `Center` = centered, `End` = bottom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GuideAlign {
    #[default]
    Center,
    Start,
    End,
}

impl GuideAlign {
    /// Parse an UltraPlot-style alignment string (`"center"`, `"top"`/`"t"`, `"bottom"`/`"b"`,
    /// `"left"`/`"l"`, `"right"`/`"r"`, `"start"`, `"end"`) given whether the guide lies along a
    /// horizontal side (`Top`/`Bottom`) or vertical side (`Left`/`Right`).
    pub fn from_name(name: &str, horizontal: bool) -> Result<Self, String> {
        let key = name.trim().to_ascii_lowercase();
        match key.as_str() {
            "center" | "c" | "middle" | "m" => Ok(Self::Center),
            "start" => Ok(Self::Start),
            "end" => Ok(Self::End),
            "left" | "l" => {
                if horizontal {
                    Ok(Self::Start)
                } else {
                    Err(format!(
                        "align={name:?} is only valid for horizontal ('top'/'bottom') guides; use 'top', 'center', or 'bottom'"
                    ))
                }
            }
            "right" | "r" => {
                if horizontal {
                    Ok(Self::End)
                } else {
                    Err(format!(
                        "align={name:?} is only valid for horizontal ('top'/'bottom') guides; use 'top', 'center', or 'bottom'"
                    ))
                }
            }
            "top" | "t" | "upper" | "u" => {
                if !horizontal {
                    Ok(Self::Start)
                } else {
                    Err(format!(
                        "align={name:?} is only valid for vertical ('left'/'right') guides; use 'left', 'center', or 'right'"
                    ))
                }
            }
            "bottom" | "b" | "lower" => {
                if !horizontal {
                    Ok(Self::End)
                } else {
                    Err(format!(
                        "align={name:?} is only valid for vertical ('left'/'right') guides; use 'left', 'center', or 'right'"
                    ))
                }
            }
            _ => Err(format!(
                "unknown guide align={name:?}; expected 'center', 'left'/'right' (horizontal), or 'top'/'bottom' (vertical)"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GuideSpec {
    Colorbar {
        target: GuideTarget,
        side: Side,
        colormap: String,
        vmin: f64,
        vmax: f64,
        label: Option<String>,
        ticks: Option<Vec<f64>>,
        width_pt: Option<f64>,
        pad_pt: Option<f64>,
        #[serde(default)]
        extend: ColorbarExtend,
        #[serde(default)]
        inset: Option<ColorbarInset>,
        #[serde(default)]
        norm: Option<ColorNorm>,
        #[serde(default)]
        length_frac: Option<f64>,
        #[serde(default)]
        draw_edges: bool,
        #[serde(default)]
        reverse: bool,
        #[serde(default)]
        tick_loc: Option<Side>,
        #[serde(default)]
        locator: Option<LocatorSpec>,
        #[serde(default)]
        formatter: Option<FormatterSpec>,
        #[serde(default)]
        align: GuideAlign,
        #[serde(default)]
        tick_len_pt: Option<f64>,
        #[serde(default)]
        tick_dir: Option<TickDirection>,
        #[serde(default)]
        minor_ticks: bool,
        #[serde(default)]
        label_loc: Option<Side>,
        #[serde(default)]
        label_weight: Option<FontWeight>,
        #[serde(default)]
        label_rotation: Option<f64>,
        #[serde(default)]
        extend_size_pt: Option<f64>,
        #[serde(default)]
        extend_rect: bool,
        #[serde(default)]
        label_size: Option<f64>,
        #[serde(default)]
        tick_label_size: Option<f64>,
        #[serde(default)]
        id: Option<u64>,
    },
    Legend {
        target: GuideTarget,
        loc: LegendLocation,
        entries: Vec<LegendEntry>,
        title: Option<String>,
        ncols: Option<usize>,
        frameon: Option<bool>,
        fontsize: Option<f64>,
        #[serde(default)]
        order: Option<String>,
        #[serde(default)]
        center: bool,
        #[serde(default)]
        alphabetize: bool,
        #[serde(default)]
        reverse: bool,
        #[serde(default)]
        facecolor: Option<Color>,
        #[serde(default)]
        edgecolor: Option<Color>,
        #[serde(default)]
        frame_alpha: Option<f32>,
        #[serde(default)]
        align: GuideAlign,
        #[serde(default)]
        fancybox: Option<bool>,
        #[serde(default)]
        shadow: bool,
        #[serde(default)]
        columnspacing_pt: Option<f64>,
        #[serde(default)]
        pad_pt: Option<f64>,
        #[serde(default)]
        bbox_to_anchor: Option<[f64; 2]>,
        #[serde(default)]
        bbox_to_anchor_size: Option<[f64; 2]>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_helpers_and_json_round_trip() {
        let mut fig = FigureSpec::subplots(1, 2)
            .with_theme(Theme::ultraplot())
            .with_size_in(8.0, 3.5)
            .with_dpi(200.0)
            .with_suptitle("Experiment Summary");

        fig.add_line(
            0,
            vec![0.0, 1.0, 2.0],
            vec![1.0, 2.0, 3.0],
            Some("Signal A"),
        )
        .unwrap();
        fig.add_scatter(0, vec![0.5, 1.5], vec![1.5, 2.5], Some("Points"))
            .unwrap();
        fig.add_bar(1, vec![0.0, 1.0], vec![3.0, 5.0], 0.6, Some("Bars"))
            .unwrap();

        if let Some(ax0) = fig.axes_mut(0) {
            ax0.set_title("Left")
                .set_xlabel("Time (s)")
                .set_ylabel("Amplitude")
                .set_xlim(0.0, 2.0);
        }

        fig.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperLeft,
            None,
            Some("Legend"),
        );
        fig.add_colorbar(
            GuideTarget::Axes(1),
            Side::Right,
            "Fire",
            0.0,
            10.0,
            Some("Intensity"),
        );

        assert!(fig.validate().is_ok());
        assert_eq!(fig.auto_legend_entries(&GuideTarget::Axes(0)).len(), 2);
        assert_eq!(fig.auto_legend_entries(&GuideTarget::Figure).len(), 3);

        let json = fig.to_json().unwrap();
        let decoded = FigureSpec::from_json(&json).unwrap();
        assert_eq!(fig, decoded);
    }

    #[test]
    fn validation_catches_bad_lengths_and_grid_bounds() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![0.0], None).unwrap();
        assert!(matches!(
            fig.validate(),
            Err(CoreError::DataLengthMismatch(_))
        ));

        let mut fig2 = FigureSpec::subplots(1, 1);
        fig2.axes[0].cell.col = 1;
        assert!(matches!(fig2.validate(), Err(CoreError::InvalidSpec(_))));

        let mut fig3 = FigureSpec::subplots(1, 1);
        fig3.add_colorbar(GuideTarget::Axes(99), Side::Right, "Fire", 0.0, 1.0, None);
        assert!(matches!(fig3.validate(), Err(CoreError::InvalidSpec(_))));
    }

    #[test]
    fn v02_projections_patches_twins_and_series_round_trip() {
        let mut fig = FigureSpec::subplots(2, 2);

        // Polar axes with patches & Stem
        fig.axes[0].projection = AxesProjection::Polar;
        fig.axes[0].add_patch(PatchSpec::HLine {
            y: 1.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Dashed,
            alpha: 0.8,
            label: Some("Threshold".to_string()),
            zorder: None,
        });
        fig.axes[0].add_patch(PatchSpec::VLine {
            x: 0.5,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Dotted,
            alpha: 0.8,
            label: None,
            zorder: None,
        });
        fig.axes[0].add_patch(PatchSpec::HSpan {
            ymin: 0.2,
            ymax: 0.8,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_rgba8(43, 91, 132, 64),
            alpha: 0.3,
            edgecolor: None,
            label: Some("Band".to_string()),
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        fig.axes[0].add_patch(PatchSpec::VSpan {
            xmin: 1.0,
            xmax: 2.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_rgba8(200, 90, 50, 64),
            alpha: 0.3,
            edgecolor: Some(Color::BLACK),
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        fig.axes[0].add_patch(PatchSpec::Rect {
            x: 0.1,
            y: 0.2,
            width: 0.3,
            height: 0.4,
            facecolor: Color::WHITE,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: None,
        });
        fig.axes[0].add_patch(PatchSpec::Circle {
            cx: 0.5,
            cy: 0.5,
            radius: 0.25,
            facecolor: Color::WHITE,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 0.5,
            hatch: HatchPattern::None,
            zorder: None,
        });
        fig.axes[0].add_patch(PatchSpec::Polygon {
            points: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
            facecolor: Color::BLACK,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 0.5,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
        fig.axes[0].add_patch(PatchSpec::Arrow {
            x: 1.0,
            y: 2.0,
            xytext: [0.5, 1.5],
            text: Some("Peak".to_string()),
            color: Color::BLACK,
            linewidth: 1.0,
            head_length: 6.0,
            head_width: 4.0,
            font_size: Some(8.0),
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
        fig.axes[0].add_series(SeriesSpec::Stem {
            x: vec![0.0, 1.0, 2.0],
            y: vec![1.0, 3.0, 2.0],
            baseline: 0.0,
            line_color: Color::BLACK,
            marker_color: Color::BLACK,
            linewidth: 1.2,
            markersize: 4.0,
            alpha: 1.0,
            label: Some("Stems".to_string()),
            zorder: 0,
        });

        // Geo axes with HexBin & twin_x
        fig.axes[1].projection = AxesProjection::Geo {
            projection: GeoProjection::Orthographic {
                center_lon: -20.0,
                center_lat: 35.0,
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_rgba8(220, 235, 248, 255)),
            land_color: Some(Color::from_rgba8(235, 230, 220, 255)),
            show_borders: false,
            show_rivers: false,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: None,
            lat_step: None,
            show_labels: false,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            show_lakes: false,
            round_boundary: true,
            show_minor_graticules: None,
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
        };
        fig.axes[1].config.color_norm = ColorNorm::TwoSlope { vcenter: 5.0 };
        fig.axes[1].add_series(SeriesSpec::HexBin {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 2.0],
            gridsize: 15,
            colormap: "Fire".to_string(),
            vmin: None,
            vmax: None,
            norm: ColorNorm::Log,
            alpha: 0.9,
            label: Some("Density".to_string()),
            zorder: 1,
        });
        let mut twin = AxesSpec::new(100, fig.axes[1].cell);
        twin.add_line(vec![0.0, 1.0], vec![10.0, 20.0], Some("Twin"), &fig.theme);
        fig.axes[1].twin_x = Some(Box::new(twin));

        // Globe3D axes with StreamPlot
        fig.axes[2].projection = AxesProjection::Globe3D {
            camera: Camera3D::default(),
            show_coastlines: true,
            show_graticules: false,
            ocean_color: Color::from_rgba8(30, 60, 120, 255),
            land_color: Color::from_rgba8(90, 130, 80, 255),
            show_borders: false,
            show_rivers: false,
        };
        fig.axes[2].add_series(SeriesSpec::StreamPlot {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            u: vec![1.0; 4],
            v: vec![0.0; 4],
            nrows: 2,
            ncols: 2,
            density: 1.0,
            color: None,
            colormap: Some("Viridis".to_string()),
            linewidth: 1.0,
            arrow_size: 1.0,
            alpha: 1.0,
            label: Some("Flow".to_string()),
            zorder: 0,
        });

        // Pie chart
        fig.axes[3].add_series(SeriesSpec::Pie {
            values: vec![30.0, 50.0, 20.0],
            labels: vec!["A".into(), "B".into(), "C".into()],
            colors: vec![],
            explode: vec![0.0, 0.1, 0.0],
            start_angle_deg: 90.0,
            show_pct: true,
            alpha: 1.0,
            zorder: 0,
        });

        assert!(fig.validate().is_ok());
        assert_eq!(fig.axes[0].auto_legend_entries().len(), 3);
        assert_eq!(fig.axes[1].auto_legend_entries().len(), 1);
        assert_eq!(fig.axes[2].auto_legend_entries().len(), 1);
        assert_eq!(
            fig.colorbar_norm(&GuideTarget::Axes(1)),
            ColorNorm::TwoSlope { vcenter: 5.0 }
        );

        let json = fig.to_json().unwrap();
        let decoded = FigureSpec::from_json(&json).unwrap();
        assert_eq!(fig, decoded);
    }

    #[test]
    fn v02_series_validation_errors() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].add_series(SeriesSpec::HexBin {
            x: vec![0.0, 1.0],
            y: vec![0.0],
            gridsize: 10,
            colormap: "Fire".into(),
            vmin: None,
            vmax: None,
            norm: ColorNorm::Linear,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        assert!(matches!(
            fig.validate(),
            Err(CoreError::DataLengthMismatch(_))
        ));

        fig.axes[0].series.clear();
        fig.axes[0].add_series(SeriesSpec::Pie {
            values: vec![1.0, 2.0],
            labels: vec!["only_one".into()],
            colors: vec![],
            explode: vec![],
            start_angle_deg: 0.0,
            show_pct: false,
            alpha: 1.0,
            zorder: 0,
        });
        assert!(matches!(
            fig.validate(),
            Err(CoreError::DataLengthMismatch(_))
        ));

        fig.axes[0].series.clear();
        fig.axes[0].add_series(SeriesSpec::StreamPlot {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            u: vec![1.0, 2.0],
            v: vec![1.0, 2.0],
            nrows: 2,
            ncols: 2,
            density: 1.0,
            color: None,
            colormap: None,
            linewidth: 1.0,
            arrow_size: 1.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        assert!(matches!(
            fig.validate(),
            Err(CoreError::DataLengthMismatch(_))
        ));
    }

    #[test]
    fn v01_json_backward_compat_deserializes_with_defaults() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("S"))
            .unwrap();
        let mut val = serde_json::to_value(&fig).unwrap();
        // Strip v0.2.0 fields to simulate a v0.1.0 JSON payload
        let ax_obj = val["axes"][0].as_object_mut().unwrap();
        ax_obj.remove("twin_x");
        ax_obj.remove("twin_y");
        ax_obj.remove("patches");
        ax_obj["config"]
            .as_object_mut()
            .unwrap()
            .remove("color_norm");

        let v01_json = serde_json::to_string(&val).unwrap();
        let decoded = FigureSpec::from_json(&v01_json).unwrap();
        assert_eq!(decoded, fig);
    }

    #[test]
    fn guides_targeting_twin_and_panel_axes_validate_and_resolve() {
        let mut fig = FigureSpec::subplots(1, 1);
        let theme = fig.theme.clone();
        let mut tx = AxesSpec::new(10, fig.axes[0].cell);
        tx.config.color_norm = ColorNorm::Log;
        tx.add_line(vec![0.0, 1.0], vec![10.0, 20.0], Some("Right"), &theme);
        let mut panel_ax = AxesSpec::new(11, fig.axes[0].cell);
        panel_ax.add_line(vec![0.0, 1.0], vec![1.0, 2.0], Some("Panel"), &theme);

        fig.axes[0].twin_x = Some(Box::new(tx));
        fig.axes[0].panels.push(PanelSpec {
            side: Side::Right,
            width_pt: 36.0,
            pad_pt: 4.0,
            axes: Box::new(panel_ax),
            share: true,
        });

        fig.add_legend(
            GuideTarget::Axes(10),
            LegendLocation::UpperRight,
            None,
            None,
        );
        fig.add_colorbar(GuideTarget::Axes(10), Side::Right, "Fire", 1.0, 100.0, None);
        fig.add_legend(GuideTarget::Axes(11), LegendLocation::UpperLeft, None, None);

        assert!(fig.validate().is_ok());
        assert_eq!(fig.colorbar_norm(&GuideTarget::Axes(10)), ColorNorm::Log);
        assert_eq!(fig.auto_legend_entries(&GuideTarget::Axes(10)).len(), 1);
        assert_eq!(fig.auto_legend_entries(&GuideTarget::Axes(11)).len(), 1);

        // Unknown axes id must still fail validation
        fig.add_legend(
            GuideTarget::Axes(999),
            LegendLocation::UpperLeft,
            None,
            None,
        );
        assert!(fig.validate().is_err());
    }

    #[test]
    fn v03_insets_secondary_axes_abc_hatch_and_series_round_trip() {
        let mut fig = FigureSpec::subplots(2, 1).with_abc(AbcConfig {
            style: "(a)".to_string(),
            loc: AbcLocation::OuterLeft,
        });
        fig.grid.align_row_titles = true;
        let theme = fig.theme.clone();

        // Inset on axes 0
        let mut inset_ax = AxesSpec::new(200, fig.axes[0].cell);
        inset_ax.add_line(vec![0.1, 0.2], vec![1.0, 4.0], Some("Zoom"), &theme);
        fig.axes[0].insets.push(InsetSpec {
            bounds_frac: [0.55, 0.55, 0.35, 0.35],
            indicate_zoom: true,
            indicator_color: Color::BLACK,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(inset_ax),
        });

        // Secondary axis + hatch on axes 0
        fig.axes[0].config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Top,
            tick_values: vec![0.0, 1.0, 2.0],
            tick_labels: vec!["0 K".into(), "100 K".into(), "200 K".into()],
            label: Some("Temperature".into()),
        });
        fig.axes[0].config.hatch = HatchPattern::Slash;

        // Hatched Bar & Patch
        fig.axes[0].add_series(SeriesSpec::Bar {
            positions: vec![0.0, 1.0],
            heights: vec![2.0, 3.0],
            bottoms: None,
            width: 0.6,
            horizontal: false,
            color: Color::BLACK,
            edgecolor: None,
            edgewidth: 0.6,
            alpha: 1.0,
            label: Some("Bars".into()),
            category_labels: None,
            hatch: HatchPattern::Cross,
            zorder: 0,
        });
        fig.axes[0].add_patch(PatchSpec::Rect {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
            facecolor: Color::WHITE,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.5,
            hatch: HatchPattern::Dots,
            zorder: None,
        });

        // Barbs, TriColor, TriContour
        fig.axes[0].add_series(SeriesSpec::Barbs {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            u: vec![10.0, -5.0],
            v: vec![5.0, 10.0],
            color: Color::BLACK,
            length_pt: 12.0,
            linewidth: 0.8,
            alpha: 1.0,
            label: Some("Wind".into()),
            zorder: 1,
        });
        fig.axes[1].add_series(SeriesSpec::TriColor {
            x: vec![0.0, 1.0, 0.0, 1.0],
            y: vec![0.0, 0.0, 1.0, 1.0],
            z: vec![0.0, 1.0, 1.0, 2.0],
            triangles: Some(vec![[0, 1, 2], [1, 3, 2]]),
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(2.0),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 1.0,
            label: Some("TriField".into()),
            zorder: 0,
        });
        fig.axes[1].add_series(SeriesSpec::TriContour {
            x: vec![0.0, 1.0, 0.0, 1.0],
            y: vec![0.0, 0.0, 1.0, 1.0],
            z: vec![0.0, 1.0, 1.0, 2.0],
            triangles: None,
            levels: vec![0.5, 1.0, 1.5],
            filled: true,
            colormap: "Fire".into(),
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            alpha: 0.9,
            label: Some("TriContours".into()),
            zorder: 1,
        });

        // Geo borders & rivers
        fig.axes[1].projection = AxesProjection::Geo {
            projection: GeoProjection::EqualEarth,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: None,
            land_color: None,
            show_borders: true,
            show_rivers: true,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: None,
            lat_step: None,
            show_labels: false,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            show_lakes: false,
            round_boundary: true,
            show_minor_graticules: None,
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
        };

        fig.add_legend(
            GuideTarget::Axes(200),
            LegendLocation::UpperRight,
            None,
            None,
        );

        assert!(fig.validate().is_ok());
        assert!(fig.axes_ref_any(200).is_some());
        // Inset entry + Bars + Wind = 3
        assert_eq!(fig.axes[0].auto_legend_entries().len(), 3);
        assert_eq!(fig.axes[1].series[0].label(), Some("TriField"));
        assert_eq!(fig.axes[1].series[1].label(), Some("TriContours"));
        assert!(fig.axes[1].series[0].legend_entry().is_none());
        assert!(fig.axes[1].series[1].legend_entry().is_none());

        let json = fig.to_json().unwrap();
        let decoded = FigureSpec::from_json(&json).unwrap();
        assert_eq!(fig, decoded);
    }

    #[test]
    fn v03_validation_errors_and_backward_compat_json() {
        // Validation errors for Barbs, TriColor, TriContour, InsetSpec, SecondaryAxisSpec
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].add_series(SeriesSpec::Barbs {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            u: vec![1.0],
            v: vec![1.0, 2.0],
            color: Color::BLACK,
            length_pt: 10.0,
            linewidth: 1.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        assert!(matches!(
            fig.validate(),
            Err(CoreError::DataLengthMismatch(_))
        ));

        fig.axes[0].series.clear();
        fig.axes[0].add_series(SeriesSpec::TriColor {
            x: vec![0.0, 1.0, 0.0],
            y: vec![0.0, 0.0, 1.0],
            z: vec![0.0, 1.0, 2.0],
            triangles: Some(vec![[0, 1, 99]]),
            colormap: "Fire".into(),
            vmin: None,
            vmax: None,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        assert!(matches!(fig.validate(), Err(CoreError::InvalidSpec(_))));

        fig.axes[0].series.clear();
        let cell0 = fig.axes[0].cell;
        fig.axes[0].insets.push(InsetSpec {
            bounds_frac: [0.5, 0.5, 0.0, 0.2],
            indicate_zoom: false,
            indicator_color: Color::BLACK,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(AxesSpec::new(50, cell0)),
        });
        assert!(matches!(fig.validate(), Err(CoreError::InvalidSpec(_))));

        fig.axes[0].insets.clear();
        fig.axes[0].config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Right,
            tick_values: vec![1.0, 2.0],
            tick_labels: vec!["only_one".into()],
            label: None,
        });
        assert!(matches!(
            fig.validate(),
            Err(CoreError::DataLengthMismatch(_))
        ));

        // Backward-compatible JSON deserialization when v0.3.0 fields are absent
        let mut fig_compat = FigureSpec::subplots(1, 1);
        fig_compat.axes[0].projection = AxesProjection::Geo {
            projection: GeoProjection::PlateCarree,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: None,
            land_color: None,
            show_borders: false,
            show_rivers: false,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: None,
            lat_step: None,
            show_labels: false,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            show_lakes: false,
            round_boundary: true,
            show_minor_graticules: None,
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
        };
        fig_compat
            .add_bar(0, vec![0.0, 1.0], vec![1.0, 2.0], 0.5, Some("B"))
            .unwrap();
        fig_compat.axes[0].add_patch(PatchSpec::Rect {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
            facecolor: Color::WHITE,
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: None,
        });

        let mut val = serde_json::to_value(&fig_compat).unwrap();
        val["grid"]
            .as_object_mut()
            .unwrap()
            .remove("align_row_titles");
        let ax0 = val["axes"][0].as_object_mut().unwrap();
        ax0.remove("insets");
        ax0["config"]
            .as_object_mut()
            .unwrap()
            .remove("secondary_axes");
        ax0["config"].as_object_mut().unwrap().remove("hatch");
        ax0["projection"]["Geo"]
            .as_object_mut()
            .unwrap()
            .remove("show_borders");
        ax0["projection"]["Geo"]
            .as_object_mut()
            .unwrap()
            .remove("show_rivers");
        ax0["series"][0]["Bar"]
            .as_object_mut()
            .unwrap()
            .remove("hatch");
        ax0["patches"][0]["Rect"]
            .as_object_mut()
            .unwrap()
            .remove("hatch");

        let legacy_json = serde_json::to_string(&val).unwrap();
        let decoded = FigureSpec::from_json(&legacy_json).unwrap();
        assert_eq!(decoded, fig_compat);
    }

    #[test]
    fn theme_override_and_custom_colormap_resolution_and_validation() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.theme_override = Some(ThemeOverride {
            font_size: Some(11.0),
            title_size: Some(13.0),
            spines_top: Some(false),
            spines_right: Some(false),
            axes_grid: Some(false),
            axes_grid_minor: Some(true),
            grid_minor_alpha: Some(0.22),
            colorbar_width_pt: Some(18.0),
            font_family: Some("Inter".to_string()),
            cycle: Some("ggplot".to_string()),
            ..Default::default()
        });
        let eff = fig.effective_theme();
        assert!((eff.font_size - 11.0).abs() < 1e-12);
        assert!((eff.title_size - 13.0).abs() < 1e-12);
        assert!(!eff.axes_spines.top);
        assert!(!eff.axes_spines.right);
        assert!(eff.axes_spines.left);
        assert!(!eff.axes_grid);
        assert!(eff.axes_grid_minor);
        assert!((eff.grid_minor_alpha - 0.22).abs() < 1e-6);
        assert!((eff.colorbar_width_in - 0.25).abs() < 1e-12);
        assert_eq!(eff.font_families[0], "Inter");
        assert_eq!(eff.cycle.name, "ggplot");

        // Custom colormap with _r reversal
        fig.custom_colormaps.insert(
            "MyCustom".to_string(),
            vec![[10, 20, 30, 255], [200, 210, 220, 255]],
        );
        let cm = fig.resolve_colormap("MyCustom").unwrap();
        assert_eq!(cm.lut[0], [10, 20, 30, 255]);
        assert_eq!(cm.lut[1], [200, 210, 220, 255]);
        let cm_r = fig.resolve_colormap("MyCustom_r").unwrap();
        assert_eq!(cm_r.lut[0], [200, 210, 220, 255]);
        assert_eq!(cm_r.lut[1], [10, 20, 30, 255]);

        fig.add_colorbar(
            GuideTarget::Axes(0),
            Side::Right,
            "MyCustom_r",
            0.0,
            1.0,
            None,
        );
        assert!(fig.validate().is_ok());

        fig.add_colorbar(
            GuideTarget::Axes(0),
            Side::Bottom,
            "DoesNotExistCmap",
            0.0,
            1.0,
            None,
        );
        assert!(matches!(fig.validate(), Err(CoreError::Style(_))));
    }

    #[test]
    fn tier2_geo_polar_taylor_and_specs_round_trip_and_compat() {
        let mut fig = FigureSpec::subplots(1, 3);

        // 1. Regional Geo with labels, lakes, and custom feature colors
        fig.axes[0].projection = AxesProjection::Geo {
            projection: GeoProjection::LambertConformal {
                center_lon: -95.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0),
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_rgba8(210, 230, 245, 255)),
            land_color: Some(Color::from_rgba8(240, 236, 224, 255)),
            show_borders: true,
            show_rivers: true,
            center_lon: -95.0,
            lonlim: Some((-130.0, -60.0)),
            latlim: Some((20.0, 55.0)),
            boundinglat: None,
            lon_step: Some(15.0),
            lat_step: Some(10.0),
            show_labels: true,
            show_lon_labels: Some(true),
            show_lat_labels: Some(true),
            dms: false,
            show_lakes: true,
            round_boundary: false,
            show_minor_graticules: Some(true),
            coast_color: Some(Color::BLACK),
            border_color: Some(Color::from_rgba8(120, 120, 120, 255)),
            river_color: Some(Color::from_rgba8(40, 110, 180, 255)),
            lake_color: Some(Color::from_rgba8(160, 200, 235, 255)),
            show_innerborders: true,
            innerborders_color: Some(Color::from_rgba8(128, 128, 128, 255)),
        };

        // 2. Polar with PolarConfig + declarative locators/formatters
        fig.axes[1].projection = AxesProjection::Polar;
        fig.axes[1].config.polar = PolarConfig {
            theta0_deg: 90.0,
            theta_dir: -1.0,
            thetalim: Some((0.0, 180.0)),
            r0: Some(-10.0),
            r_label_pos_deg: 45.0,
            show_r_border: false,
            r_scale_log: false,
            theta_step_deg: Some(30.0),
            theta_label: Some("Azimuth".into()),
            r_label: Some("Gain (dB)".into()),
        };
        fig.axes[1].config.x_locator = Some(LocatorSpec::Multiple {
            base: 30.0,
            offset: 0.0,
        });
        fig.axes[1].config.x_formatter = Some(FormatterSpec::Degree {
            dms: false,
            is_lon: None,
        });

        // 3. Taylor Q1..=Q4 validation + new fields
        for q in 1..=4 {
            fig.axes[2].projection = AxesProjection::Taylor {
                quadrant: q,
                std_max: Some(2.0),
                ref_std: Some(1.0),
                show_rmsd: true,
                corr_ticks: vec![0.0, 0.5, 0.8, 0.9, 0.95, 0.99],
                theta_unit: Some("corr".into()),
                corr_label: Some("Correlation".into()),
            };
            assert!(
                fig.validate().is_ok(),
                "Taylor quadrant {q} should be valid"
            );
        }

        let json = fig.to_json().unwrap();
        let decoded = FigureSpec::from_json(&json).unwrap();
        assert_eq!(decoded, fig);

        // Invalid Taylor quadrants (0 and 5) fail validation
        for bad_q in [0_u8, 5_u8] {
            fig.axes[2].projection = AxesProjection::Taylor {
                quadrant: bad_q,
                std_max: None,
                ref_std: None,
                show_rmsd: true,
                corr_ticks: Vec::new(),
                theta_unit: None,
                corr_label: None,
            };
            assert!(matches!(fig.validate(), Err(CoreError::InvalidSpec(_))));
        }

        // Backward-compat JSON: strip all Tier 2 fields and verify defaults
        let mut compat = FigureSpec::subplots(1, 1);
        compat.axes[0].projection = AxesProjection::Taylor {
            quadrant: 2,
            std_max: Some(1.5),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: Vec::new(),
            theta_unit: None,
            corr_label: None,
        };
        compat.add_colorbar(GuideTarget::Axes(0), Side::Right, "Fire", 0.0, 1.0, None);
        let mut val = serde_json::to_value(&compat).unwrap();
        let cfg = val["axes"][0]["config"].as_object_mut().unwrap();
        cfg.remove("polar");
        cfg.remove("x_locator");
        cfg.remove("y_locator");
        cfg.remove("x_formatter");
        cfg.remove("y_formatter");
        let taylor = val["axes"][0]["projection"]["Taylor"]
            .as_object_mut()
            .unwrap();
        taylor.remove("corr_ticks");
        taylor.remove("theta_unit");
        taylor.remove("corr_label");
        let cb = val["guides"][0]["Colorbar"].as_object_mut().unwrap();
        cb.remove("locator");
        cb.remove("formatter");

        let legacy_json = serde_json::to_string(&val).unwrap();
        let decoded_compat = FigureSpec::from_json(&legacy_json).unwrap();
        assert_eq!(decoded_compat, compat);
        assert_eq!(decoded_compat.axes[0].config.polar, PolarConfig::default());
        assert!((decoded_compat.axes[0].config.polar.theta_dir - 1.0).abs() < 1e-12);
        assert!((decoded_compat.axes[0].config.polar.r_label_pos_deg - 22.5).abs() < 1e-12);
        assert!(decoded_compat.axes[0].config.polar.show_r_border);
    }

    #[test]
    fn validate_enforces_global_ids_grid_geometry_span_bounds_and_overflow() {
        // 1. Nested duplicate IDs (twin_x, twin_y, extra_twins, panels, insets) are rejected
        let mut fig = FigureSpec::subplots(1, 2);
        fig.axes[0].twin_x = Some(Box::new(AxesSpec::new(
            1, // collides with top-level axes[1].id
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        )));
        assert!(matches!(fig.validate(), Err(CoreError::InvalidSpec(_))));

        fig.axes[0].twin_x = None;
        fig.axes[0].panels.push(PanelSpec {
            side: Side::Right,
            width_pt: 28.0,
            pad_pt: 4.0,
            axes: Box::new(AxesSpec::new(
                0, // collides with host axes[0].id
                GridCell {
                    row: 0,
                    col: 0,
                    rowspan: 1,
                    colspan: 1,
                },
            )),
            share: true,
        });
        assert!(matches!(fig.validate(), Err(CoreError::InvalidSpec(_))));

        fig.axes[0].panels.clear();
        fig.axes[0].insets.push(InsetSpec {
            bounds_frac: [0.5, 0.5, 0.4, 0.4],
            indicate_zoom: false,
            indicator_color: Color::BLACK,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(AxesSpec::new(
                10,
                GridCell {
                    row: 0,
                    col: 0,
                    rowspan: 1,
                    colspan: 1,
                },
            )),
        });
        fig.axes[1].extra_twins.push(AxesSpec::new(
            10, // collides with axes[0].insets[0].axes.id
            GridCell {
                row: 0,
                col: 1,
                rowspan: 1,
                colspan: 1,
            },
        ));
        assert!(matches!(fig.validate(), Err(CoreError::InvalidSpec(_))));

        // Unique nested IDs validate cleanly
        fig.axes[1].extra_twins[0].id = 11;
        assert!(fig.validate().is_ok());

        // 2. Finite positive grid ref_width_in, ref_aspect, width_ratios, height_ratios
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut f = FigureSpec::subplots(1, 2);
            f.grid.ref_width_in = bad;
            assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));

            let mut f = FigureSpec::subplots(1, 2);
            f.grid.ref_aspect = bad;
            assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));

            let mut f = FigureSpec::subplots(1, 2);
            f.grid.width_ratios[1] = bad;
            assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));

            let mut f = FigureSpec::subplots(2, 1);
            f.grid.height_ratios[0] = bad;
            assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));
        }

        // 3. GuideTarget::GridSpan bounds validation
        for bad_target in [
            GuideTarget::GridSpan {
                row_start: 1,
                row_end: 0, // inverted
                col_start: 0,
                col_end: 0,
            },
            GuideTarget::GridSpan {
                row_start: 0,
                row_end: 2, // >= nrows (2)
                col_start: 0,
                col_end: 1,
            },
            GuideTarget::GridSpan {
                row_start: 0,
                row_end: 1,
                col_start: 1,
                col_end: 0, // inverted
            },
            GuideTarget::GridSpan {
                row_start: 0,
                row_end: 0,
                col_start: 0,
                col_end: 2, // >= ncols (2)
            },
        ] {
            let mut f = FigureSpec::subplots(2, 2);
            f.add_legend(bad_target, LegendLocation::UpperRight, None, None);
            assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));
        }
        let mut ok_span = FigureSpec::subplots(2, 2);
        ok_span.add_legend(
            GuideTarget::GridSpan {
                row_start: 0,
                row_end: 1,
                col_start: 0,
                col_end: 1,
            },
            LegendLocation::UpperRight,
            None,
            None,
        );
        assert!(ok_span.validate().is_ok());

        // 4. Overflow-safe cell spans and nrows*ncols checks
        let mut cell_overflow = FigureSpec::subplots(1, 1);
        cell_overflow.axes[0].cell.row = usize::MAX;
        cell_overflow.axes[0].cell.rowspan = 1;
        assert!(matches!(
            cell_overflow.validate(),
            Err(CoreError::InvalidSpec(_))
        ));

        let mut img_overflow = FigureSpec::subplots(1, 1);
        img_overflow.axes[0].add_series(SeriesSpec::Image {
            data: Vec::new(),
            nrows: usize::MAX,
            ncols: 2,
            extent: None,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            origin_lower: false,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        assert!(matches!(
            img_overflow.validate(),
            Err(CoreError::InvalidSpec(_))
        ));
    }

    #[test]
    fn figure_spec_add_series_honors_effective_theme_and_zero_clone_cow() {
        let fig_plain = FigureSpec::subplots(1, 1);
        assert!(matches!(fig_plain.effective_theme_cow(), Cow::Borrowed(_)));

        let mut fig = FigureSpec::subplots(1, 1);
        fig.theme_override = Some(ThemeOverride {
            line_width: Some(3.25),
            cycle: Some("ggplot".to_string()),
            ..Default::default()
        });
        assert!(matches!(fig.effective_theme_cow(), Cow::Owned(_)));
        let expected_c0 = ColorCycle::by_name("ggplot").unwrap().color_at(0);
        let expected_c1 = ColorCycle::by_name("ggplot").unwrap().color_at(1);
        let expected_c2 = ColorCycle::by_name("ggplot").unwrap().color_at(2);

        fig.add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("L"))
            .unwrap();
        fig.add_scatter(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("S"))
            .unwrap();
        fig.add_bar(0, vec![0.0, 1.0], vec![1.0, 2.0], 0.8, Some("B"))
            .unwrap();

        match &fig.axes[0].series[0] {
            SeriesSpec::Line {
                color, linewidth, ..
            } => {
                assert_eq!(*color, expected_c0);
                assert!((*linewidth - 3.25).abs() < 1e-12);
            }
            other => panic!("expected Line, got {other:?}"),
        }
        match &fig.axes[0].series[1] {
            SeriesSpec::Scatter { color, .. } => assert_eq!(*color, expected_c1),
            other => panic!("expected Scatter, got {other:?}"),
        }
        match &fig.axes[0].series[2] {
            SeriesSpec::Bar { color, .. } => assert_eq!(*color, expected_c2),
            other => panic!("expected Bar, got {other:?}"),
        }
    }

    #[test]
    fn spine_bounds_and_inbounds_serde_and_validation() {
        let mut fig = FigureSpec::subplots(1, 1);
        assert_eq!(fig.axes[0].config.x_bounds, None);
        assert_eq!(fig.axes[0].config.y_bounds, None);
        assert!(!fig.axes[0].config.inbounds);

        fig.axes[0].config.x_bounds = Some((1.0, 5.0));
        fig.axes[0].config.y_bounds = Some((-2.5, 4.5));
        fig.axes[0].config.inbounds = true;
        assert!(fig.validate().is_ok());

        // Serde round-trip preserves all three fields
        let json = fig.to_json().unwrap();
        let decoded = FigureSpec::from_json(&json).unwrap();
        assert_eq!(decoded.axes[0].config.x_bounds, Some((1.0, 5.0)));
        assert_eq!(decoded.axes[0].config.y_bounds, Some((-2.5, 4.5)));
        assert!(decoded.axes[0].config.inbounds);

        // Backward-compatible deserialization when the 3 fields are absent
        let mut val = serde_json::to_value(&fig).unwrap();
        let cfg = val["axes"][0]["config"].as_object_mut().unwrap();
        cfg.remove("x_bounds");
        cfg.remove("y_bounds");
        cfg.remove("inbounds");
        let legacy = FigureSpec::from_json(&serde_json::to_string(&val).unwrap()).unwrap();
        assert_eq!(legacy.axes[0].config.x_bounds, None);
        assert_eq!(legacy.axes[0].config.y_bounds, None);
        assert!(!legacy.axes[0].config.inbounds);

        // Serde alias: legacy "x_spine_bounds" / "y_spine_bounds" JSON still deserializes into x_bounds / y_bounds
        let mut alias_val = serde_json::to_value(&fig).unwrap();
        let alias_cfg = alias_val["axes"][0]["config"].as_object_mut().unwrap();
        let xb = alias_cfg.remove("x_bounds").unwrap();
        let yb = alias_cfg.remove("y_bounds").unwrap();
        alias_cfg.insert("x_spine_bounds".to_string(), xb);
        alias_cfg.insert("y_spine_bounds".to_string(), yb);
        let from_alias =
            FigureSpec::from_json(&serde_json::to_string(&alias_val).unwrap()).unwrap();
        assert_eq!(from_alias.axes[0].config.x_bounds, Some((1.0, 5.0)));
        assert_eq!(from_alias.axes[0].config.y_bounds, Some((-2.5, 4.5)));

        // Non-finite x_bounds / y_bounds fail validation
        for bad in [
            (f64::NAN, 1.0),
            (0.0, f64::NAN),
            (f64::NEG_INFINITY, 1.0),
            (0.0, f64::INFINITY),
        ] {
            let mut f = FigureSpec::subplots(1, 1);
            f.axes[0].config.x_bounds = Some(bad);
            assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));

            let mut f = FigureSpec::subplots(1, 1);
            f.axes[0].config.y_bounds = Some(bad);
            assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));
        }

        // Cyclic _s and _r_s colormaps validate cleanly on FigureSpec
        let mut cmap_fig = FigureSpec::subplots(1, 1);
        assert!(cmap_fig.validate_colormap("twilight_s").is_ok());
        assert!(cmap_fig.validate_colormap("hsv_r_s").is_ok());
        cmap_fig.custom_colormaps.insert(
            "MyCyclic".to_string(),
            vec![
                [10, 20, 30, 255],
                [100, 120, 140, 255],
                [200, 210, 220, 255],
            ],
        );
        assert!(cmap_fig.validate_colormap("MyCyclic_s").is_ok());
        assert!(cmap_fig.validate_colormap("MyCyclic_r_s").is_ok());
    }

    #[test]
    fn basemap_preset_from_name_and_apply_basemap() {
        // Canonical names and aliases
        assert_eq!(
            BasemapPreset::from_name("physical").unwrap(),
            BasemapPreset::Physical
        );
        assert_eq!(
            BasemapPreset::from_name("Atlas").unwrap(),
            BasemapPreset::Physical
        );
        assert_eq!(
            BasemapPreset::from_name("dark_matter").unwrap(),
            BasemapPreset::Dark
        );
        assert_eq!(
            BasemapPreset::from_name("positron").unwrap(),
            BasemapPreset::Minimal
        );
        assert_eq!(
            BasemapPreset::from_name("VOYAGER").unwrap(),
            BasemapPreset::Voyager
        );
        assert_eq!(
            BasemapPreset::from_name("marine").unwrap(),
            BasemapPreset::Ocean
        );
        assert_eq!(
            BasemapPreset::from_name("cyanotype").unwrap(),
            BasemapPreset::Blueprint
        );
        assert!(BasemapPreset::from_name("unknown_basemap").is_err());

        for &preset in BasemapPreset::all() {
            assert_eq!(
                BasemapPreset::from_name(preset.canonical_name()).unwrap(),
                preset
            );
            let style = preset.style();
            let mut fig = FigureSpec::subplots(1, 1);
            fig.axes[0].projection = AxesProjection::Geo {
                projection: GeoProjection::Robinson,
                show_coastlines: false,
                show_graticules: false,
                ocean_color: None,
                land_color: None,
                show_borders: false,
                show_rivers: false,
                center_lon: 0.0,
                lonlim: None,
                latlim: None,
                boundinglat: None,
                lon_step: None,
                lat_step: None,
                show_labels: false,
                show_lon_labels: None,
                show_lat_labels: None,
                dms: false,
                show_lakes: false,
                round_boundary: true,
                show_minor_graticules: None,
                coast_color: None,
                border_color: None,
                river_color: None,
                lake_color: None,
                show_innerborders: false,
                innerborders_color: None,
            };
            fig.axes[0].apply_basemap(preset);
            assert!(fig.validate().is_ok());
            assert_eq!(fig.axes[0].config.facecolor, Some(style.ocean_color));
            assert_eq!(fig.axes[0].config.grid_color, Some(style.gridlines_color));
            assert_eq!(fig.axes[0].config.x_color, Some(style.frame_color));
            match &fig.axes[0].projection {
                AxesProjection::Geo {
                    show_coastlines,
                    show_graticules,
                    ocean_color,
                    land_color,
                    show_borders,
                    show_rivers,
                    show_lakes,
                    coast_color,
                    border_color,
                    river_color,
                    lake_color,
                    ..
                } => {
                    assert_eq!(*show_coastlines, style.coastlines);
                    assert_eq!(*show_graticules, style.gridlines);
                    assert_eq!(*ocean_color, Some(style.ocean_color));
                    assert_eq!(*land_color, Some(style.land_color));
                    assert_eq!(*show_borders, style.borders);
                    assert_eq!(*show_rivers, style.rivers);
                    assert_eq!(*show_lakes, style.lakes);
                    assert_eq!(*coast_color, Some(style.coastlines_color));
                    assert_eq!(*border_color, Some(style.borders_color));
                    assert_eq!(*river_color, Some(style.rivers_color));
                    assert_eq!(*lake_color, Some(style.lakes_color));
                }
                other => panic!("expected Geo projection, got {other:?}"),
            }
        }
    }

    fn assert_f64_slice_eq_with_nan(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            if e.is_nan() {
                assert!(a.is_nan(), "index {idx}: expected NaN, got {a}");
            } else {
                assert!((a - e).abs() < 1e-12, "index {idx}: expected {e}, got {a}");
            }
        }
    }

    #[test]
    fn nan_data_series_json_round_trip() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(
            0,
            vec![0.0, 1.0, f64::NAN, 2.0, 3.0],
            vec![1.0, 2.0, f64::NAN, 0.5, 1.5],
            Some("Segmented"),
        )
        .unwrap();
        fig.axes[0].add_series(SeriesSpec::Scatter {
            x: vec![0.0, f64::NAN, 2.0],
            y: vec![1.0, 2.0, f64::NAN],
            sizes: vec![16.0, f64::NAN, 25.0],
            color: Color::BLACK,
            c_values: Some(vec![0.1, f64::NAN, 0.9]),
            colormap: Some("Viridis".into()),
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            label: Some("Pts".into()),
            zorder: 1,
            source_len: None,
            source_indices: None,
        });
        fig.axes[0].add_series(SeriesSpec::Scatter {
            x: vec![0.0, 1.0],
            y: vec![1.0, 2.0],
            sizes: vec![16.0],
            color: Color::BLACK,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
        let theme = fig.theme.clone();
        fig.axes[0].add_fill_between(
            vec![0.0, 1.0, f64::NAN, 2.0],
            vec![0.0, 0.5, f64::NAN, 1.0],
            vec![1.0, 1.5, f64::NAN, 2.0],
            Some("Band"),
            &theme,
        );
        fig.axes[0].add_series(SeriesSpec::ErrorBar {
            x: vec![0.0, f64::NAN, 2.0],
            y: vec![1.0, 2.0, f64::NAN],
            xerr: Some(vec![0.1, f64::NAN, 0.2]),
            yerr: Some(vec![f64::NAN, 0.3, 0.4]),
            color: Color::BLACK,
            linewidth: 1.0,
            capsize: 3.0,
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            label: Some("Err".into()),
            zorder: 4,
        });
        fig.axes[0].add_series(SeriesSpec::Image {
            data: vec![1.0, f64::NAN, 3.0, f64::INFINITY],
            nrows: 2,
            ncols: 2,
            extent: None,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            origin_lower: false,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 5,
        });
        fig.axes[0].add_series(SeriesSpec::BoxPlot {
            groups: vec![BoxGroupData {
                label: Some("G1".into()),
                values: vec![1.0, f64::NAN, 3.0],
            }],
            positions: vec![0.0],
            width: 0.5,
            horizontal: false,
            show_fliers: true,
            show_means: false,
            color: Color::BLACK,
            edgecolor: Color::BLACK,
            alpha: 1.0,
            label: None,
            hatch: HatchPattern::None,
            zorder: 6,
        });
        fig.axes[0].add_series(SeriesSpec::ViolinPlot {
            groups: vec![ViolinGroupData {
                label: Some("V1".into()),
                values: vec![2.0, f64::NAN, 4.0],
            }],
            positions: vec![0.0],
            width: 0.5,
            horizontal: false,
            side: ViolinSide::Both,
            show_box: true,
            show_median: true,
            color: Color::BLACK,
            edgecolor: Color::BLACK,
            alpha: 1.0,
            label: None,
            zorder: 7,
        });
        fig.axes[0].add_series(SeriesSpec::Mesh3D {
            vertices: vec![[0.0, 0.0, 0.0], [1.0, f64::NAN, 0.0], [0.0, 1.0, 0.0]],
            indices: vec![[0, 1, 2]],
            vertex_colors: None,
            face_color: Color::BLACK,
            alpha: 1.0,
            label: None,
        });

        let json = fig.to_json().unwrap();
        assert!(json.contains("null"));
        let decoded = FigureSpec::from_json(&json).unwrap();
        assert!(decoded.validate().is_ok());

        // Re-serializing produces identical JSON (NaN and +INF both serialize to null -> NaN -> null)
        assert_eq!(decoded.to_json().unwrap(), json);

        match &decoded.axes[0].series[0] {
            SeriesSpec::Line { x, y, .. } => {
                assert_f64_slice_eq_with_nan(x, &[0.0, 1.0, f64::NAN, 2.0, 3.0]);
                assert_f64_slice_eq_with_nan(y, &[1.0, 2.0, f64::NAN, 0.5, 1.5]);
            }
            other => panic!("expected Line, got {other:?}"),
        }
        match &decoded.axes[0].series[1] {
            SeriesSpec::Scatter {
                x,
                y,
                sizes,
                c_values,
                ..
            } => {
                assert_f64_slice_eq_with_nan(x, &[0.0, f64::NAN, 2.0]);
                assert_f64_slice_eq_with_nan(y, &[1.0, 2.0, f64::NAN]);
                assert_f64_slice_eq_with_nan(sizes, &[16.0, f64::NAN, 25.0]);
                assert_f64_slice_eq_with_nan(c_values.as_deref().unwrap(), &[0.1, f64::NAN, 0.9]);
            }
            other => panic!("expected Scatter, got {other:?}"),
        }
        match &decoded.axes[0].series[2] {
            SeriesSpec::Scatter { c_values, .. } => assert!(c_values.is_none()),
            other => panic!("expected Scatter, got {other:?}"),
        }
        match &decoded.axes[0].series[3] {
            SeriesSpec::FillBetween { x, y1, y2, .. } => {
                assert_f64_slice_eq_with_nan(x, &[0.0, 1.0, f64::NAN, 2.0]);
                assert_f64_slice_eq_with_nan(y1, &[0.0, 0.5, f64::NAN, 1.0]);
                assert_f64_slice_eq_with_nan(y2, &[1.0, 1.5, f64::NAN, 2.0]);
            }
            other => panic!("expected FillBetween, got {other:?}"),
        }
        match &decoded.axes[0].series[4] {
            SeriesSpec::ErrorBar {
                x, y, xerr, yerr, ..
            } => {
                assert_f64_slice_eq_with_nan(x, &[0.0, f64::NAN, 2.0]);
                assert_f64_slice_eq_with_nan(y, &[1.0, 2.0, f64::NAN]);
                assert_f64_slice_eq_with_nan(xerr.as_deref().unwrap(), &[0.1, f64::NAN, 0.2]);
                assert_f64_slice_eq_with_nan(yerr.as_deref().unwrap(), &[f64::NAN, 0.3, 0.4]);
            }
            other => panic!("expected ErrorBar, got {other:?}"),
        }
        match &decoded.axes[0].series[5] {
            SeriesSpec::Image { data, .. } => {
                // Serialized f64::INFINITY also collapses to f64::NAN via JSON null
                assert_f64_slice_eq_with_nan(data, &[1.0, f64::NAN, 3.0, f64::NAN]);
            }
            other => panic!("expected Image, got {other:?}"),
        }
        match &decoded.axes[0].series[6] {
            SeriesSpec::BoxPlot { groups, .. } => {
                assert_f64_slice_eq_with_nan(&groups[0].values, &[1.0, f64::NAN, 3.0]);
            }
            other => panic!("expected BoxPlot, got {other:?}"),
        }
        match &decoded.axes[0].series[7] {
            SeriesSpec::ViolinPlot { groups, .. } => {
                assert_f64_slice_eq_with_nan(&groups[0].values, &[2.0, f64::NAN, 4.0]);
            }
            other => panic!("expected ViolinPlot, got {other:?}"),
        }
        match &decoded.axes[0].series[8] {
            SeriesSpec::Mesh3D { vertices, .. } => {
                assert_f64_slice_eq_with_nan(&vertices[1], &[1.0, f64::NAN, 0.0]);
            }
            other => panic!("expected Mesh3D, got {other:?}"),
        }

        // Missing optional data field (`#[serde(default)]`) deserializes to `None`
        let mut val = serde_json::to_value(&fig).unwrap();
        val["axes"][0]["series"][2]["Scatter"]
            .as_object_mut()
            .unwrap()
            .remove("c_values");
        let missing_opt = FigureSpec::from_json(&serde_json::to_string(&val).unwrap()).unwrap();
        match &missing_opt.axes[0].series[2] {
            SeriesSpec::Scatter { c_values, .. } => assert!(c_values.is_none()),
            other => panic!("expected Scatter, got {other:?}"),
        }
    }

    #[test]
    fn scalar_null_in_non_data_fields_is_rejected() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("L"))
            .unwrap();
        fig.add_scatter(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("S"))
            .unwrap();
        fig.axes[0].set_xlim(0.0, 10.0);

        let base = serde_json::to_value(&fig).unwrap();

        // Scalar non-data fields must still reject JSON null
        let mut bad_dpi = base.clone();
        bad_dpi["dpi"] = serde_json::Value::Null;
        assert!(FigureSpec::from_json(&serde_json::to_string(&bad_dpi).unwrap()).is_err());

        let mut bad_lw = base.clone();
        bad_lw["axes"][0]["series"][0]["Line"]["linewidth"] = serde_json::Value::Null;
        assert!(FigureSpec::from_json(&serde_json::to_string(&bad_lw).unwrap()).is_err());

        let mut bad_ms = base.clone();
        bad_ms["axes"][0]["series"][0]["Line"]["markersize"] = serde_json::Value::Null;
        assert!(FigureSpec::from_json(&serde_json::to_string(&bad_ms).unwrap()).is_err());

        let mut bad_rot = base.clone();
        bad_rot["axes"][0]["config"]["tick_rotation_x"] = serde_json::Value::Null;
        assert!(FigureSpec::from_json(&serde_json::to_string(&bad_rot).unwrap()).is_err());

        let mut bad_xlim = base.clone();
        bad_xlim["axes"][0]["config"]["xlim"] = serde_json::json!([0.0, null]);
        assert!(FigureSpec::from_json(&serde_json::to_string(&bad_xlim).unwrap()).is_err());

        let mut bad_ref_w = base.clone();
        bad_ref_w["grid"]["ref_width_in"] = serde_json::Value::Null;
        assert!(FigureSpec::from_json(&serde_json::to_string(&bad_ref_w).unwrap()).is_err());

        let mut bad_ratio = base.clone();
        bad_ratio["grid"]["width_ratios"] = serde_json::json!([null]);
        assert!(FigureSpec::from_json(&serde_json::to_string(&bad_ratio).unwrap()).is_err());

        // Wrong element type inside data vectors and wrong type for optional data vectors still fail
        let mut bad_elem = base.clone();
        bad_elem["axes"][0]["series"][0]["Line"]["x"] = serde_json::json!([0.0, "not-a-number"]);
        assert!(FigureSpec::from_json(&serde_json::to_string(&bad_elem).unwrap()).is_err());

        let mut bad_opt_vec = base;
        bad_opt_vec["axes"][0]["series"][1]["Scatter"]["c_values"] = serde_json::json!(42);
        assert!(FigureSpec::from_json(&serde_json::to_string(&bad_opt_vec).unwrap()).is_err());
    }

    #[test]
    fn figure_spec_schema_version_roundtrip_legacy_and_validation() {
        let fig = FigureSpec::subplots(1, 1);
        assert_eq!(fig.schema_version, FIGURE_SPEC_SCHEMA_VERSION);
        let json_str = fig.to_json().unwrap();
        let mut doc: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(
            doc["schema_version"],
            serde_json::json!(FIGURE_SPEC_SCHEMA_VERSION)
        );

        // Legacy JSON payload omitting `schema_version` defaults to current schema version
        doc.as_object_mut().unwrap().remove("schema_version");
        let legacy_fig = FigureSpec::from_json(&serde_json::to_string(&doc).unwrap()).unwrap();
        assert_eq!(legacy_fig.schema_version, FIGURE_SPEC_SCHEMA_VERSION);
        assert!(legacy_fig.validate().is_ok());

        // Unsupported / malformed schema versions are rejected cleanly
        for bad in [
            serde_json::json!(0),
            serde_json::json!(FIGURE_SPEC_SCHEMA_VERSION + 1),
            serde_json::json!(999),
            serde_json::json!(-1),
            serde_json::json!(1.5),
            serde_json::json!("1"),
            serde_json::Value::Null,
            serde_json::json!(true),
        ] {
            let mut bad_doc = doc.clone();
            bad_doc["schema_version"] = bad;
            assert!(
                FigureSpec::from_json(&serde_json::to_string(&bad_doc).unwrap()).is_err(),
                "expected invalid schema_version to fail deserialization"
            );
        }

        // Direct in-memory mutation is rejected by both validate() and to_json()/Serde serialization
        let mut mutated = fig;
        for bad_v in [0, FIGURE_SPEC_SCHEMA_VERSION + 1, 999] {
            mutated.schema_version = bad_v;
            assert!(mutated.validate().is_err());
            assert!(mutated.to_json().is_err());
            assert!(serde_json::to_string(&mutated).is_err());
        }
    }
}
