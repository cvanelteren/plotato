use super::*;

impl<'a> AxesHandle<'a> {
    /// Place a text annotation at data coordinates `(x, y)`.
    ///
    /// # Arguments
    /// - `x`: Horizontal anchor coordinate in data units.
    /// - `y`: Vertical anchor coordinate in data units.
    /// - `text`: Annotation text string.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .text(2.4, 0.92, "Resonance Peak ($f_0$)")
    ///     .xlim(0.0, 5.0);
    /// ```
    pub fn text(&mut self, x: f64, y: f64, text: impl Into<String>) -> &mut Self {
        self.spec_mut().annotations.push(AnnotationSpec {
            text: text.into(),
            x,
            y,
            color: None,
            font_size: None,
            align: TextAlign::Left,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            in_axes_fraction: false,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
            clip_on: None,
            font_family: None,
        });
        self
    }

    /// Place an arrow annotation pointing to `xy` with label `text` positioned at `xytext`.
    ///
    /// # Arguments
    /// - `text`: Callout label text rendered at `xytext`.
    /// - `xy`: Arrow tip target coordinate `(x, y)` in data units.
    /// - `xytext`: Label origin coordinate `(x, y)` in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .annotate("Phase Transition", (3.2, 0.85), (4.5, 1.15))
    ///     .xlim(0.0, 6.0);
    /// ```
    pub fn annotate(
        &mut self,
        text: impl Into<String>,
        xy: (f64, f64),
        xytext: (f64, f64),
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut().patches.push(PatchSpec::Arrow {
            x: xy.0,
            y: xy.1,
            xytext: [xytext.0, xytext.1],
            text: Some(text.into()),
            color: theme.axes_edgecolor,
            linewidth: theme.line_width,
            head_length: 6.0,
            head_width: 4.0,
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
        self
    }

    /// Draw a horizontal reference line across the subplot at data coordinate `y`.
    ///
    /// # Arguments
    /// - `y`: Vertical data coordinate of the horizontal line.
    /// - `color`: Optional hex or named color string (`None` inherits theme foreground).
    /// - `linewidth`: Stroke width in typographic points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .axhline(0.0, Some("#64748b"), 0.9)
    ///     .ylabel("Residual ($r$)");
    /// ```
    pub fn axhline(&mut self, y: f64, color: Option<&str>, linewidth: f64) -> &mut Self {
        let col = self.resolve_optional_color(color);
        self.spec_mut().patches.push(PatchSpec::HLine {
            y,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: col,
            linewidth,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });
        self
    }

    /// Draw a vertical reference line across the subplot at data coordinate `x`.
    ///
    /// # Arguments
    /// - `x`: Horizontal data coordinate of the vertical line.
    /// - `color`: Optional hex or named color string (`None` inherits theme foreground).
    /// - `linewidth`: Stroke width in typographic points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .axvline(1.0, Some("#dc2626"), 1.0)
    ///     .xlabel("Critical Parameter ($\\lambda$)");
    /// ```
    pub fn axvline(&mut self, x: f64, color: Option<&str>, linewidth: f64) -> &mut Self {
        let col = self.resolve_optional_color(color);
        self.spec_mut().patches.push(PatchSpec::VLine {
            x,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: col,
            linewidth,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });
        self
    }

    /// Attach an automatic legend for this subplot at `loc`.
    ///
    /// # Arguments
    /// - `loc`: Placement [`LegendLocation`] inside or outside this subplot.
    ///
    /// # Examples
    /// ```
    /// use plotato::{LegendLocation, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .plot(&[0.0, 2.0, 4.0], &[1.0, 0.5, 0.25], Some("Decay"))
    ///     .legend(LegendLocation::UpperRight);
    /// ```
    pub fn legend(&mut self, loc: LegendLocation) -> &mut Self {
        let id = self.axes_id;
        self.spec.add_legend(GuideTarget::Axes(id), loc, None, None);
        self
    }

    /// Attach a colorbar to this subplot on `side`.
    ///
    /// # Arguments
    /// - `side`: Axes edge (`Top`, `Bottom`, `Left`, or `Right`) where the colorbar attaches.
    /// - `cmap`: Colormap name matching the colormapped series.
    /// - `vmin`: Minimum scalar value on the colorbar.
    /// - `vmax`: Maximum scalar value on the colorbar.
    /// - `label`: Optional physical quantity label alongside the colorbar.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Side, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .heatmap(&[0.1, 0.6, 0.4, 0.9], 2, 2, "Viridis")
    ///     .colorbar(Side::Right, "Viridis", 0.0, 1.0, Some("Flux ($F$)"));
    /// ```
    pub fn colorbar(
        &mut self,
        side: Side,
        cmap: impl Into<String>,
        vmin: f64,
        vmax: f64,
        label: Option<&str>,
    ) -> &mut Self {
        let id = self.axes_id;
        self.spec
            .add_colorbar(GuideTarget::Axes(id), side, cmap, vmin, vmax, label);
        self
    }

    // ── Specialized Scientific & Statistical Plots ───────────────────────────

    /// Configure this subplot as a native ternary simplex diagram using `cfg`.
    ///
    /// # Arguments
    /// - `cfg`: Vertex labels, scale, and grid styling [`TernaryConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TernaryConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ternary(TernaryConfig::default())
    ///     .title("Fe-Cr-Ni Phase Diagram");
    /// ```
    pub fn ternary(&mut self, cfg: TernaryConfig) -> &mut Self {
        let dark = is_dark_theme(&self.spec.effective_theme());
        apply_ternary_frame(self.spec_mut(), &cfg, dark);
        self
    }

    /// Project barycentric `(t, l, r)` samples onto the equilateral simplex and plot as scatter points.
    ///
    /// # Arguments
    /// - `t`: Top-vertex component weights.
    /// - `l`: Lower-left-vertex component weights matching `t.len()`.
    /// - `r`: Lower-right-vertex component weights matching `t.len()`.
    ///
    /// # Examples
    /// ```
    /// use plotato::{TernaryConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ternary(TernaryConfig::default())
    ///     .ternary_scatter(&[0.6, 0.3], &[0.2, 0.5], &[0.2, 0.2]);
    /// ```
    pub fn ternary_scatter(
        &mut self,
        t: impl AsRef<[f64]>,
        l: impl AsRef<[f64]>,
        r: impl AsRef<[f64]>,
    ) -> &mut Self {
        let (x, y) = barycentric_to_cartesian_slice(t.as_ref(), l.as_ref(), r.as_ref(), None);
        self.scatter(&x, &y, None)
    }

    /// Project barycentric `(t, l, r)` coordinates onto the equilateral simplex and plot as a line.
    ///
    /// # Arguments
    /// - `t`: Top-vertex component weights along the trajectory.
    /// - `l`: Lower-left-vertex component weights matching `t.len()`.
    /// - `r`: Lower-right-vertex component weights matching `t.len()`.
    ///
    /// # Examples
    /// ```
    /// use plotato::{TernaryConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ternary(TernaryConfig::default())
    ///     .ternary_plot(&[0.8, 0.5, 0.2], &[0.1, 0.3, 0.5], &[0.1, 0.2, 0.3]);
    /// ```
    pub fn ternary_plot(
        &mut self,
        t: impl AsRef<[f64]>,
        l: impl AsRef<[f64]>,
        r: impl AsRef<[f64]>,
    ) -> &mut Self {
        let (x, y) = barycentric_to_cartesian_slice(t.as_ref(), l.as_ref(), r.as_ref(), None);
        self.plot(&x, &y, None)
    }

    /// Draw a structured rounded callout card with `title` and `body` at `(x, y, w, h)`.
    ///
    /// # Arguments
    /// - `x`: Left coordinate of the card in data units.
    /// - `y`: Bottom coordinate of the card in data units.
    /// - `w`: Card width in data units.
    /// - `h`: Card height in data units.
    /// - `title`: Bold card header string.
    /// - `body`: Body text rendered inside the card.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .card(0.1, 0.5, 0.35, 0.3, "Fit Summary", "R^2 = 0.994")
    ///     .title("Calibration Summary");
    /// ```
    pub fn card(
        &mut self,
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        title: impl Into<String>,
        body: impl Into<String>,
    ) -> &mut Self {
        let mut spec = CardSpec::new(x, y, w, h);
        let t = title.into();
        let b = body.into();
        if !t.is_empty() {
            spec.title = Some(t);
        }
        if !b.is_empty() {
            spec.body = Some(b);
        }
        self.card_spec(spec)
    }

    /// Draw a fully customized [`CardSpec`] callout card natively on this subplot.
    ///
    /// # Arguments
    /// - `card`: Complete [`CardSpec`] geometry, colors, and typography.
    ///
    /// # Examples
    /// ```
    /// use plotato::{CardSpec, subplots};
    ///
    /// let mut card = CardSpec::new(0.1, 0.5, 0.4, 0.3);
    /// card.title = Some("Telemetry".into());
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).card_spec(card);
    /// ```
    pub fn card_spec(&mut self, card: CardSpec) -> &mut Self {
        let dark = is_dark_theme(&self.spec.effective_theme());
        apply_card(self.spec_mut(), &card, dark);
        self
    }

    /// Draw a rounded rectangle polygon patch using the next color in the active cycle.
    ///
    /// # Arguments
    /// - `x`: Left edge in data coordinates.
    /// - `y`: Bottom edge in data coordinates.
    /// - `w`: Rectangle width in data units.
    /// - `h`: Rectangle height in data units.
    /// - `radius`: Corner fillet radius in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .rounded_rect(1.0, 0.5, 2.5, 1.4, 0.15)
    ///     .xlim(0.0, 5.0);
    /// ```
    pub fn rounded_rect(&mut self, x: f64, y: f64, w: f64, h: f64, radius: f64) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let fc = ax.next_cycle_color(&theme);
        add_rounded_rect(
            ax,
            x,
            y,
            w,
            h,
            radius,
            fc,
            Some(theme.patch_edgecolor),
            theme.patch_linewidth,
            0.9,
            12,
        );
        self
    }

    /// Draw a quadratic-Bezier curved arrow from `start` to `end` with curvature `rad`.
    ///
    /// # Arguments
    /// - `start`: Starting data coordinate `(x0, y0)`.
    /// - `end`: Arrowhead tip coordinate `(x1, y1)`.
    /// - `rad`: Signed curvature factor (`0.0` = straight, positive/negative bows left/right).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .curved_arrow((0.5, 0.4), (3.5, 1.8), 0.25)
    ///     .xlim(0.0, 4.0);
    /// ```
    pub fn curved_arrow(&mut self, start: (f64, f64), end: (f64, f64), rad: f64) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        add_curved_arrow(
            ax,
            start,
            end,
            rad,
            color,
            theme.line_width,
            0.0,
            0.0,
            0.95,
            24,
        );
        self
    }

    /// Add a deterministic collision-avoiding beeswarm plot for labeled sample groups.
    ///
    /// # Arguments
    /// - `groups`: Slice of `(group_label, observations)` pairs.
    /// - `cfg`: Dot radius, jitter width, and orientation [`BeeswarmConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BeeswarmConfig, subplots};
    ///
    /// let a = [4.2, 4.5, 4.6, 4.9, 5.1];
    /// let b = [5.7, 6.0, 6.1, 6.4, 6.8];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).beeswarm(&[("Control", &a), ("Drug", &b)], &BeeswarmConfig::default());
    /// ```
    pub fn beeswarm(&mut self, groups: &[(&str, &[f64])], cfg: &BeeswarmConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_beeswarm_with_theme(self.spec_mut(), groups, cfg, &theme);
        self
    }

    /// Add a dodged grouped boxplot across `categories` and `hue_groups` `(hue_label, per_category_samples)`.
    ///
    /// # Arguments
    /// - `categories`: Ordered primary category labels along the category axis.
    /// - `hue_groups`: Slice of `(hue_label, samples_per_category)` dodged series.
    /// - `cfg`: Dodging width, flier display, and styling [`GroupedBoxConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GroupedBoxConfig, subplots};
    ///
    /// let a1 = [1.2, 1.5, 1.8, 2.0];
    /// let a2 = [2.1, 2.4, 2.7, 3.0];
    /// let b1 = [1.9, 2.2, 2.5, 2.8];
    /// let b2 = [3.1, 3.5, 3.8, 4.1];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).grouped_boxplot(
    ///     &["Day 1", "Day 7"],
    ///     &[("Vehicle", &[&a1, &a2]), ("Active", &[&b1, &b2])],
    ///     &GroupedBoxConfig::default(),
    /// );
    /// ```
    pub fn grouped_boxplot(
        &mut self,
        categories: &[&str],
        hue_groups: &[(&str, &[&[f64]])],
        cfg: &GroupedBoxConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_grouped_boxplot(self.spec_mut(), categories, hue_groups, cfg, &theme);
        self
    }

    /// Add a dodged grouped violin plot across `categories` and `hue_groups` `(hue_label, per_category_samples)`.
    ///
    /// # Arguments
    /// - `categories`: Ordered primary category labels.
    /// - `hue_groups`: Slice of `(hue_label, samples_per_category)` dodged series.
    /// - `cfg`: Split-violin, quartile overlay, and styling [`GroupedViolinConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GroupedViolinConfig, subplots};
    ///
    /// let a1 = [1.2, 1.5, 1.8, 2.1, 2.4];
    /// let a2 = [2.0, 2.3, 2.6, 2.9, 3.2];
    /// let b1 = [1.8, 2.2, 2.6, 3.0, 3.4];
    /// let b2 = [3.0, 3.4, 3.8, 4.1, 4.5];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).grouped_violin(
    ///     &["Pre", "Post"],
    ///     &[("Placebo", &[&a1, &a2]), ("Drug", &[&b1, &b2])],
    ///     &GroupedViolinConfig::default(),
    /// );
    /// ```
    pub fn grouped_violin(
        &mut self,
        categories: &[&str],
        hue_groups: &[(&str, &[&[f64]])],
        cfg: &GroupedViolinConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_grouped_violin(self.spec_mut(), categories, hue_groups, cfg, &theme);
        self
    }

    /// Add a publication-grade raincloud plot (half-KDE cloud + compact quartile boxplot + beeswarm rain).
    ///
    /// # Arguments
    /// - `groups`: Slice of `(group_label, observations)` pairs.
    /// - `cfg`: Cloud bandwidth, box offset, and rain styling [`RaincloudConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{RaincloudConfig, subplots};
    ///
    /// let g1 = [14.2, 15.1, 15.8, 16.4, 17.0, 17.6];
    /// let g2 = [18.5, 19.2, 20.1, 20.8, 21.4, 22.3];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).raincloud(&[("Baseline", &g1), ("Follow-up", &g2)], &RaincloudConfig::default());
    /// ```
    pub fn raincloud(&mut self, groups: &[(&str, &[f64])], cfg: &RaincloudConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_raincloud(self.spec_mut(), groups, cfg, &theme);
        self
    }

    /// Add a stacked overlapping KDE ridgeline (joy) plot.
    ///
    /// # Arguments
    /// - `groups`: Slice of `(row_label, observations)` pairs stacked vertically.
    /// - `cfg`: Overlap factor, colormap, and quantile lines [`RidgelineConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{RidgelineConfig, subplots};
    ///
    /// let jan = [-2.1, -0.8, 0.4, 1.2, 2.0];
    /// let apr = [8.5, 10.2, 11.4, 12.6, 14.1];
    /// let jul = [19.4, 21.2, 22.8, 24.0, 25.6];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).ridgeline(&[("Jan", &jan), ("Apr", &apr), ("Jul", &jul)], &RidgelineConfig::default());
    /// ```
    pub fn ridgeline(&mut self, groups: &[(&str, &[f64])], cfg: &RidgelineConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        let mut resolved_cfg = cfg.clone();
        if resolved_cfg.colors.is_none()
            && let Some(ref cmap_name) = resolved_cfg.colormap
            && let Ok(cm) = self.spec.resolve_colormap(cmap_name)
            && !groups.is_empty()
        {
            let n = groups.len();
            let cols = (0..n)
                .map(|i| {
                    let t = if n == 1 {
                        0.5
                    } else {
                        0.08 + 0.84 * (i as f64 / (n - 1) as f64)
                    };
                    cm.sample(t)
                })
                .collect();
            resolved_cfg.colors = Some(cols);
        }
        apply_ridgeline(self.spec_mut(), groups, &resolved_cfg, &theme);
        self
    }
}
