use super::super::*;
use super::theme_override::{effective_theme_from, find_axes_mut};

/// Current serialized `FigureSpec` semantic version string (`"1.0"`).
pub const FIGURE_SPEC_VERSION: &str = "1.0";

/// Current serialized `FigureSpec` JSON schema version.
pub const FIGURE_SPEC_SCHEMA_VERSION: u32 = 1;

fn default_spec_version() -> String {
    FIGURE_SPEC_VERSION.to_string()
}

fn serialize_spec_version<S>(v: &str, serializer: S) -> Result<S::Ok, S::Error>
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

fn deserialize_spec_version<'de, D>(deserializer: D) -> Result<String, D::Error>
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
            borderpad_pt: None,
            handlelength_pt: None,
            handletextpad_pt: None,
            labelspacing_pt: None,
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
}
