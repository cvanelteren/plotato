use super::*;

/// Per-figure theme overrides (all optional, applied on top of `FigureSpec::theme`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ThemeOverride {
    /// Base body font size in points (proportionally scales unset derived text sizes).
    #[serde(default)]
    pub font_size: Option<f64>,
    /// Axes title font size in points.
    #[serde(default)]
    pub title_size: Option<f64>,
    /// Axis label (`xlabel` / `ylabel`) font size in points.
    #[serde(default)]
    pub label_size: Option<f64>,
    /// Axis tick label font size in points.
    #[serde(default)]
    pub tick_label_size: Option<f64>,
    /// Axes spine stroke width in points.
    #[serde(default)]
    pub axes_linewidth: Option<f64>,
    /// Axes spine and border stroke color.
    #[serde(default)]
    pub axes_edgecolor: Option<Color>,
    /// Default background fill color inside each axes plot box.
    #[serde(default)]
    pub axes_facecolor: Option<Color>,
    /// Outer figure canvas background fill color.
    #[serde(default)]
    pub figure_facecolor: Option<Color>,
    /// Major and minor gridline stroke color.
    #[serde(default)]
    pub grid_color: Option<Color>,
    /// Major gridline opacity in `[0.0, 1.0]`.
    #[serde(default)]
    pub grid_alpha: Option<f32>,
    /// Major gridline stroke width in points.
    #[serde(default)]
    pub grid_linewidth: Option<f64>,
    /// Minor gridline opacity in `[0.0, 1.0]`.
    #[serde(default)]
    pub grid_minor_alpha: Option<f32>,
    /// Gridline dash style.
    #[serde(default)]
    pub grid_linestyle: Option<LineStyle>,
    /// Axes title font weight.
    #[serde(default)]
    pub title_weight: Option<FontWeight>,
    /// Axes title ink color.
    #[serde(default)]
    pub title_color: Option<Color>,
    /// Axis-label / legend text ink (`Theme::label_color`).
    #[serde(default)]
    pub label_color: Option<Color>,
    /// Padding in points between tick labels and axis titles.
    #[serde(default)]
    pub label_pad: Option<f64>,
    /// Figure suptitle font size in points.
    #[serde(default)]
    pub suptitle_size: Option<f64>,
    /// Figure suptitle font weight.
    #[serde(default)]
    pub suptitle_weight: Option<FontWeight>,
    /// Padding in points below the figure suptitle.
    #[serde(default)]
    pub suptitle_pad: Option<f64>,
    /// Figure suptitle ink color.
    #[serde(default)]
    pub suptitle_color: Option<Color>,
    /// Subplot `abc` panel label font size in points.
    #[serde(default)]
    pub abc_size: Option<f64>,
    /// Subplot `abc` panel label font weight.
    #[serde(default)]
    pub abc_weight: Option<FontWeight>,
    /// Subplot `abc` panel label ink color.
    #[serde(default)]
    pub abc_color: Option<Color>,
    /// Default line series stroke width in points.
    #[serde(default)]
    pub line_width: Option<f64>,
    /// Major tick mark length in points.
    #[serde(default)]
    pub tick_major_size: Option<f64>,
    /// Minor tick mark length in points.
    #[serde(default)]
    pub tick_minor_size: Option<f64>,
    /// Default visibility of minor tick marks.
    #[serde(default)]
    pub tick_minor_visible: Option<bool>,
    /// Default tick mark direction (`In`, `Out`, or `InOut`).
    #[serde(default)]
    pub tick_direction: Option<TickDirection>,
    /// Whether legends draw a surrounding frame box by default.
    #[serde(default)]
    pub legend_frameon: Option<bool>,
    /// Default legend entry font size in points.
    #[serde(default)]
    pub legend_font_size: Option<f64>,
    /// Default outer colorbar thickness in points.
    #[serde(default)]
    pub colorbar_width_pt: Option<f64>,
    /// Default gap between an axes and its outer colorbar in `em` units.
    #[serde(default)]
    pub colorbar_pad_em: Option<f64>,
    /// Comma-separated preferred font family list prepended to theme fallback fonts.
    #[serde(default)]
    pub font_family: Option<String>,
    /// Default visibility of top axes spines.
    #[serde(default)]
    pub spines_top: Option<bool>,
    /// Default visibility of right axes spines.
    #[serde(default)]
    pub spines_right: Option<bool>,
    /// Default visibility of bottom axes spines.
    #[serde(default)]
    pub spines_bottom: Option<bool>,
    /// Default visibility of left axes spines.
    #[serde(default)]
    pub spines_left: Option<bool>,
    /// Default visibility of major gridlines on axes.
    #[serde(default)]
    pub axes_grid: Option<bool>,
    /// Default visibility of minor gridlines on axes.
    #[serde(default)]
    pub axes_grid_minor: Option<bool>,
    /// Named color cycle or comma-separated hex palette override.
    #[serde(default)]
    pub cycle: Option<String>,
    /// Default sequential colormap name for scalar plots.
    #[serde(default)]
    pub cmap_sequential: Option<String>,
    /// Default diverging colormap name for centered scalar plots.
    #[serde(default)]
    pub cmap_diverging: Option<String>,
}

/// Current serialized `FigureSpec` semantic version string (`"1.0"`).
pub const FIGURE_SPEC_VERSION: &str = "1.0";

/// Current serialized `FigureSpec` JSON schema version.
pub const FIGURE_SPEC_SCHEMA_VERSION: u32 = 1;

pub(super) fn default_spec_version() -> String {
    FIGURE_SPEC_VERSION.to_string()
}

pub(super) fn serialize_spec_version<S>(v: &str, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    if v != FIGURE_SPEC_VERSION {
        return Err(serde::ser::Error::custom(format!(
            "unsupported FigureSpec spec_version {v:?} (expected {FIGURE_SPEC_VERSION:?})"
        )));
    }
    serializer.serialize_str(v)
}

pub(super) fn deserialize_spec_version<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = String::deserialize(deserializer)?;
    if v != FIGURE_SPEC_VERSION {
        return Err(serde::de::Error::custom(format!(
            "unsupported FigureSpec spec_version {v:?} (expected {FIGURE_SPEC_VERSION:?})"
        )));
    }
    Ok(v)
}

pub(super) fn default_schema_version() -> u32 {
    FIGURE_SPEC_SCHEMA_VERSION
}

pub(super) fn serialize_schema_version<S>(v: &u32, serializer: S) -> Result<S::Ok, S::Error>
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

pub(super) fn deserialize_schema_version<'de, D>(deserializer: D) -> Result<u32, D::Error>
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
    #[serde(
        default = "default_spec_version",
        serialize_with = "serialize_spec_version",
        deserialize_with = "deserialize_spec_version"
    )]
    /// Semantic `FigureSpec` format version string (`"1.0"`). Defaults to `"1.0"` when
    /// omitted in legacy payloads.
    pub spec_version: String,
    #[serde(
        default = "default_schema_version",
        serialize_with = "serialize_schema_version",
        deserialize_with = "deserialize_schema_version"
    )]
    /// Explicit JSON schema version (defaults to `FIGURE_SPEC_SCHEMA_VERSION` when omitted
    /// in legacy v0.5.0 payloads).
    pub schema_version: u32,
    /// Base publication theme supplying default typography, colors, ticks, and spacing.
    pub theme: Theme,
    /// Optional explicit figure size `(width_in, height_in)` in inches.
    /// When `None`, computed deterministically from `grid.ref_width_in` and ratios.
    pub size_in: Option<(f64, f64)>,
    /// Target raster export resolution in dots per inch.
    pub dpi: f64,
    /// Subplot grid dimensions, aspect ratios, padding, and axis-sharing policy.
    pub grid: GridSpec,
    /// Top-level axes belonging to this figure.
    pub axes: Vec<AxesSpec>,
    /// Figure-level and axes-level colorbar and legend guides.
    pub guides: Vec<GuideSpec>,
    /// Optional top-level figure super-title string.
    pub suptitle: Option<String>,
    /// Optional explicit color override for `suptitle`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suptitle_color: Option<Color>,
    /// Optional normalized horizontal position `[0.0, 1.0]` for `suptitle`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suptitle_x: Option<f64>,
    /// Optional normalized vertical position `[0.0, 1.0]` for `suptitle`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suptitle_y: Option<f64>,
    /// Optional horizontal text alignment for `suptitle`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suptitle_ha: Option<TextAlign>,
    /// Optional vertical text alignment for `suptitle`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suptitle_va: Option<plotato_style::TextVAlign>,
    /// Optional automatic subplot panel lettering configuration (e.g. `a`, `(a)`, `A.`).
    pub abc: Option<AbcConfig>,
    /// Figure-level text annotations anchored in normalized figure coordinates.
    #[serde(default)]
    pub annotations: Vec<AnnotationSpec>,
    /// User-registered custom colormaps keyed by name, stored as 256-entry RGBA8 lookup tables.
    #[serde(default)]
    pub custom_colormaps: HashMap<String, Vec<[u8; 4]>>,
    /// Optional per-figure theme overrides layered on top of `theme`.
    #[serde(default)]
    pub theme_override: Option<ThemeOverride>,
    /// Text markup interpretation mode (`MathText`, `Typst`, or `Plain`).
    #[serde(default, skip_serializing_if = "is_default_text_mode")]
    pub text_mode: TextMode,
    /// Optional custom Typst preamble emitted during Typst figure export.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typst_preamble: Option<String>,
    /// Optional declarative interactivity layer (sliders, toggles, dropdowns, axis/camera links,
    /// brushes, keyframes). Ignored by static publication exporters (SVG/PDF/Typst/PNG/TIFF).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interactive: Option<InteractiveSpec>,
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
            if t.font_size > 0.0 && v.is_finite() && v > 0.0 {
                let scale = v / t.font_size;
                t.font_size = v;
                if self.label_size.is_none() {
                    t.label_size *= scale;
                }
                if self.tick_label_size.is_none() {
                    t.tick_label_size *= scale;
                }
                if self.title_size.is_none() {
                    t.title_size *= scale;
                }
                if self.suptitle_size.is_none() {
                    t.suptitle_size *= scale;
                }
                if self.abc_size.is_none() {
                    t.abc_size *= scale;
                }
                if self.legend_font_size.is_none() {
                    t.legend_fontsize *= scale;
                }
            } else {
                t.font_size = v;
            }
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
        if let Some(v) = self.label_color {
            t.label_color = v;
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

pub(super) fn effective_theme_from<'a>(
    theme: &'a Theme,
    theme_override: Option<&ThemeOverride>,
) -> Cow<'a, Theme> {
    let Some(ov) = theme_override else {
        return Cow::Borrowed(theme);
    };
    Cow::Owned(ov.apply_to(theme))
}

pub(super) fn find_axes_mut(axes: &mut [AxesSpec], id: usize) -> Option<&mut AxesSpec> {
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
            spec_version: FIGURE_SPEC_VERSION.to_string(),
            schema_version: FIGURE_SPEC_SCHEMA_VERSION,
            theme,
            size_in: None,
            dpi: 150.0,
            grid,
            axes,
            guides: Vec::new(),
            suptitle: None,
            suptitle_color: None,
            suptitle_x: None,
            suptitle_y: None,
            suptitle_ha: None,
            suptitle_va: None,
            abc: None,
            annotations: Vec::new(),
            custom_colormaps: HashMap::new(),
            theme_override: None,
            text_mode: TextMode::default(),
            typst_preamble: None,
            interactive: None,
        }
    }

    /// Mutably borrow the figure's [`InteractiveSpec`], initializing an empty default if `None`.
    pub fn interactive_mut(&mut self) -> &mut InteractiveSpec {
        self.interactive
            .get_or_insert_with(InteractiveSpec::default)
    }

    /// Return a cloned [`FigureSpec`] with `interactive` stripped to `None` (clean archival/publication spec).
    pub fn without_interactive(&self) -> FigureSpec {
        let mut clean = self.clone();
        clean.interactive = None;
        clean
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

    /// Serialize this [`FigureSpec`] to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Deserialize a [`FigureSpec`] from a JSON string.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Recursively look up a mutable reference to the axes with identifier `id`.
    pub fn axes_mut(&mut self, id: usize) -> Option<&mut AxesSpec> {
        find_axes_mut(&mut self.axes, id)
    }

    /// Recursively look up a shared reference to the axes with identifier `id`.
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

    /// Replace the figure's base [`Theme`] and return `self` for chaining.
    pub fn with_theme(mut self, theme: Theme) -> Self {
        self.theme = theme;
        self
    }

    /// Set an explicit figure canvas size `(width_in, height_in)` in inches.
    pub fn with_size_in(mut self, width_in: f64, height_in: f64) -> Self {
        self.size_in = Some((width_in, height_in));
        self
    }

    /// Set the target rasterization resolution in dots per inch.
    pub fn with_dpi(mut self, dpi: f64) -> Self {
        self.dpi = dpi;
        self
    }

    /// Set the figure super-title string and return `self` for chaining.
    pub fn with_suptitle(mut self, suptitle: impl Into<String>) -> Self {
        self.suptitle = Some(suptitle.into());
        self
    }

    /// Configure automatic subplot `abc` panel labels and return `self` for chaining.
    pub fn with_abc(mut self, abc: AbcConfig) -> Self {
        self.abc = Some(abc);
        self
    }

    /// Append a themed 2D line series to the axes identified by `axes_id`.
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

    /// Append a themed 2D scatter series to the axes identified by `axes_id`.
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

    /// Append a themed vertical bar series to the axes identified by `axes_id`.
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

    /// Attach a colorbar guide to `target` along `side` for scalar range `[vmin, vmax]`.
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

    /// Attach a legend guide to `target` at `loc`, auto-collecting entries when `entries` is `None`.
    pub fn add_legend(
        &mut self,
        target: GuideTarget,
        loc: LegendLocation,
        entries: Option<Vec<LegendEntry>>,
        title: Option<&str>,
    ) -> &mut Self {
        let resolved_entries = entries.unwrap_or_else(|| self.auto_legend_entries(&target));
        // `None` (legacy, id-less) on overflow rather than colliding with `u64::MAX`.
        let new_id = max_legend_id(&self.guides).checked_add(1);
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
            label_color: None,
            title_color: None,
            id: new_id,
        });
        self
    }

    /// Collect automatic [`LegendEntry`] items across all axes covered by `target`.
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

    /// Validate schema version, grid dimensions, unique axes/legend IDs, guides, and interactivity.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.spec_version != FIGURE_SPEC_VERSION {
            return Err(CoreError::InvalidSpec(format!(
                "unsupported FigureSpec spec_version {:?} (expected {FIGURE_SPEC_VERSION:?})",
                self.spec_version
            )));
        }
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

        let mut legend_ids = std::collections::HashSet::new();
        for guide in &self.guides {
            if let GuideSpec::Legend { id, entries, .. } = guide {
                if let Some(id) = id
                    && !legend_ids.insert(*id)
                {
                    return Err(CoreError::InvalidSpec(format!(
                        "duplicate legend id {id}: legend ids must be unique"
                    )));
                }
                let mut entry_ids = std::collections::HashSet::new();
                for eid in entries.iter().filter_map(|e| e.entry_id) {
                    if !entry_ids.insert(eid) {
                        return Err(CoreError::InvalidSpec(format!(
                            "duplicate legend entry id {eid}: entry ids must be unique per legend"
                        )));
                    }
                }
            }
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

        if let Some(ref inter) = self.interactive {
            inter.validate(&valid_axes_ids, &self.axes)?;
        }

        Ok(())
    }
}

/// Axis limit and tick-label sharing policy across subplot grid rows and columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShareMode {
    None,
    /// Hide interior ticks/labels on aligned columns (x) / rows (y) and synchronize limits.
    Auto,
    All,
    Row,
    Col,
}

/// Subplot grid geometry, sizing ratios, padding, outer row/column labels, and axis sharing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GridSpec {
    /// Number of subplot rows in the grid (must be `>= 1`).
    pub nrows: usize,
    /// Number of subplot columns in the grid (must be `>= 1`).
    pub ncols: usize,
    /// Relative column width weights (length must equal `ncols`).
    pub width_ratios: Vec<f64>,
    /// Relative row height weights (length must equal `nrows`).
    pub height_ratios: Vec<f64>,
    /// Physical width in inches of a single reference subplot cell.
    pub ref_width_in: f64,
    /// `width / height` aspect ratio for a single reference cell (default `1.0`, matching UltraPlot).
    pub ref_aspect: f64,
    /// Horizontal (x-axis) sharing policy across subplot columns.
    pub share_x: ShareMode,
    /// Vertical (y-axis) sharing policy across subplot rows.
    pub share_y: ShareMode,
    /// Whether identical x-axis labels across a row collapse into a single spanning label.
    pub span_x: bool,
    /// Whether identical y-axis labels across a column collapse into a single spanning label.
    pub span_y: bool,
    /// Default spacing in points between adjacent subplot cells.
    pub inner_pad_pt: f64,
    /// Default outer margin in points around the subplot grid perimeter.
    pub outer_pad_pt: f64,
    /// Whether to align panel titles horizontally across subplots in the same row.
    #[serde(default)]
    pub align_row_titles: bool,
    /// Optional explicit horizontal spacing override in points between columns.
    #[serde(default)]
    pub wspace_pt: Option<f64>,
    /// Optional explicit vertical spacing override in points between rows.
    #[serde(default)]
    pub hspace_pt: Option<f64>,
    /// Optional explicit left figure margin in points.
    #[serde(default)]
    pub left_pad_pt: Option<f64>,
    /// Optional explicit right figure margin in points.
    #[serde(default)]
    pub right_pad_pt: Option<f64>,
    /// Optional explicit top figure margin in points.
    #[serde(default)]
    pub top_pad_pt: Option<f64>,
    /// Optional explicit bottom figure margin in points.
    #[serde(default)]
    pub bottom_pad_pt: Option<f64>,
    /// Optional per-row outer labels placed along the left side of the grid.
    #[serde(default)]
    pub left_labels: Vec<String>,
    /// Optional per-row outer labels placed along the right side of the grid.
    #[serde(default)]
    pub right_labels: Vec<String>,
    /// Optional per-column outer labels placed along the top of the grid.
    #[serde(default)]
    pub top_labels: Vec<String>,
    /// Optional per-column outer labels placed along the bottom of the grid.
    #[serde(default)]
    pub bottom_labels: Vec<String>,
    /// Optional UltraPlot numeric sharing level (`0..=4`) controlling x-axis limit/tick/label sharing.
    #[serde(default)]
    pub share_x_level: Option<u8>,
    /// Optional UltraPlot numeric sharing level (`0..=4`) controlling y-axis limit/tick/label sharing.
    #[serde(default)]
    pub share_y_level: Option<u8>,
    /// Whether to align axis labels across rows and columns to a shared baseline.
    #[serde(default)]
    pub align_labels: bool,
    /// Optional default gap in points between a host axes and its docked marginal panels.
    #[serde(default)]
    pub panel_pad_pt: Option<f64>,
}

impl GridSpec {
    /// Construct a uniform `nrows x ncols` [`GridSpec`] sized from `theme` defaults.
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

/// Zero-based row/column slot and span occupied by an axes in a [`GridSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridCell {
    /// Zero-based starting row index (top = `0`).
    pub row: usize,
    /// Zero-based starting column index (left = `0`).
    pub col: usize,
    /// Number of consecutive grid rows spanned by this axes (`>= 1`).
    pub rowspan: usize,
    /// Number of consecutive grid columns spanned by this axes (`>= 1`).
    pub colspan: usize,
}

/// Configuration for automatic sequential subplot labels (e.g. `a`, `A`, `(a)`, `a.`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbcConfig {
    /// Format template controlling label case and punctuation (e.g. `"a"`, `"A"`, `"(a)"`, `"a."`).
    pub style: String, // e.g. "a", "A", "(a)", "a."
    /// Placement location of the panel label relative to each axes frame.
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

/// Placement anchor for automatic subplot `abc` panel labels.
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
