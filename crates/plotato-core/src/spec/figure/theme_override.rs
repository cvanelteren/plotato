use super::super::*;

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
    /// Default legend inner frame border padding in font-size ems.
    #[serde(default)]
    pub legend_borderpad_em: Option<f64>,
    /// Default legend swatch handle length in font-size ems.
    #[serde(default)]
    pub legend_handlelength_em: Option<f64>,
    /// Default gap between legend swatch handle and label text in font-size ems.
    #[serde(default)]
    pub legend_handletextpad_em: Option<f64>,
    /// Default vertical gap between legend rows in font-size ems.
    #[serde(default)]
    pub legend_labelspacing_em: Option<f64>,
    /// Default horizontal gap between legend columns in font-size ems.
    #[serde(default)]
    pub legend_columnspacing_em: Option<f64>,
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
        if let Some(v) = self.legend_borderpad_em
            && v.is_finite()
            && v >= 0.0
        {
            t.legend_borderpad_em = v;
        }
        if let Some(v) = self.legend_handlelength_em
            && v.is_finite()
            && v >= 0.0
        {
            t.legend_handlelength_em = v;
        }
        if let Some(v) = self.legend_handletextpad_em
            && v.is_finite()
            && v >= 0.0
        {
            t.legend_handletextpad_em = v;
        }
        if let Some(v) = self.legend_labelspacing_em
            && v.is_finite()
            && v >= 0.0
        {
            t.legend_labelspacing_em = v;
        }
        if let Some(v) = self.legend_columnspacing_em
            && v.is_finite()
            && v >= 0.0
        {
            t.legend_columnspacing_em = v;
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

pub(in crate::spec::figure) fn effective_theme_from<'a>(
    theme: &'a Theme,
    theme_override: Option<&ThemeOverride>,
) -> Cow<'a, Theme> {
    let Some(ov) = theme_override else {
        return Cow::Borrowed(theme);
    };
    Cow::Owned(ov.apply_to(theme))
}

pub(in crate::spec::figure) fn find_axes_mut(
    axes: &mut [AxesSpec],
    id: usize,
) -> Option<&mut AxesSpec> {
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
