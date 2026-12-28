use super::*;

impl Figure {
    /// Set the figure publication [`Theme`].
    ///
    /// # Arguments
    /// - `theme`: Base [`Theme`] providing typography, colors, ticks, and margins.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Theme, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.theme(Theme::nature());
    /// fig.axes(0).title("Nature Preset");
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn theme(&mut self, theme: Theme) -> &mut Self {
        self.spec.theme = theme;
        self.invalidate_layout_cache();
        self
    }

    /// Apply per-figure [`ThemeOverride`] customizations on top of the active theme.
    ///
    /// # Arguments
    /// - `ov`: Optional field overrides layered over the base theme.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ThemeOverride, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let ov = ThemeOverride { font_size: Some(10.0), ..ThemeOverride::default() };
    /// fig.theme_override(ov);
    /// fig.axes(0).title("Custom Typography");
    /// ```
    pub fn theme_override(&mut self, ov: ThemeOverride) -> &mut Self {
        self.spec.theme_override = Some(ov);
        self.invalidate_layout_cache();
        self
    }

    /// Set an explicit figure canvas size `(width_in, height_in)` in inches.
    ///
    /// # Arguments
    /// - `width_in`: Total figure width in inches.
    /// - `height_in`: Total figure height in inches.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.size_in(7.2, 3.4);
    /// assert_eq!(fig.spec().size_in, Some((7.2, 3.4)));
    /// ```
    pub fn size_in(&mut self, width_in: f64, height_in: f64) -> &mut Self {
        self.spec.size_in = Some((width_in, height_in));
        self.invalidate_layout_cache();
        self
    }

    /// Set the default rasterization DPI used by [`Figure::save`] for `.png` files.
    ///
    /// # Arguments
    /// - `dpi`: Output resolution in dots per inch (e.g. `300.0` for print).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.dpi(300.0);
    /// assert_eq!(fig.spec().dpi, 300.0);
    /// ```
    pub fn dpi(&mut self, dpi: f64) -> &mut Self {
        self.spec.dpi = dpi;
        self.invalidate_layout_cache();
        self
    }

    /// Set the figure super-title (`suptitle`) displayed above the entire subplot grid.
    ///
    /// # Arguments
    /// - `s`: Super-title text string.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.suptitle("Enzyme Kinetics Across Temperatures ($T$)");
    /// fig.axes(0).xlabel("Substrate ($[S]$, mM)");
    /// assert_eq!(fig.spec().suptitle.as_deref(), Some("Enzyme Kinetics Across Temperatures ($T$)"));
    /// ```
    pub fn suptitle(&mut self, s: impl Into<String>) -> &mut Self {
        self.spec.suptitle = Some(s.into());
        self.invalidate_layout_cache();
        self
    }

    /// Set the figure text interpretation mode (`TextMode::MathText`, `TextMode::Typst`, or `TextMode::Plain`).
    ///
    /// # Arguments
    /// - `mode`: Markup parser used for titles, labels, tick labels, and annotations.
    ///
    /// # Examples
    /// ```
    /// use plotato::{TextMode, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.text_mode(TextMode::MathText);
    /// fig.axes(0).xlabel("Energy ($E$, eV)");
    /// assert_eq!(fig.spec().text_mode, TextMode::MathText);
    /// ```
    pub fn text_mode(&mut self, mode: TextMode) -> &mut Self {
        self.spec.text_mode = mode;
        self.invalidate_layout_cache();
        self
    }

    /// Set an optional Typst preamble injected after `#set page(...)` and `#set text(...)`.
    ///
    /// # Arguments
    /// - `preamble`: Typst header markup (empty/whitespace clears the preamble).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.typst_preamble("#set math.equation(numbering: none)");
    /// fig.axes(0).title("Hamiltonian Spectrum");
    /// assert!(fig.spec().typst_preamble.is_some());
    /// ```
    pub fn typst_preamble(&mut self, preamble: impl Into<String>) -> &mut Self {
        let s = preamble.into();
        self.spec.typst_preamble = if s.trim().is_empty() { None } else { Some(s) };
        self.invalidate_layout_cache();
        self
    }

    /// Enable automatic panel lettering (e.g. `"a"`, `"(a)"`, `"A."`).
    ///
    /// # Arguments
    /// - `style`: Label format template applied sequentially across subplots.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.abc("(a)");
    /// fig.axes(0).title("Control");
    /// assert!(fig.spec().abc.is_some());
    /// ```
    pub fn abc(&mut self, style: impl Into<String>) -> &mut Self {
        self.spec.abc = Some(AbcConfig {
            style: style.into(),
            ..AbcConfig::default()
        });
        self.invalidate_layout_cache();
        self
    }

    /// Set x-axis limit and tick-label sharing mode across subplots.
    ///
    /// # Arguments
    /// - `mode`: Sharing policy ([`ShareMode::None`], `Auto`, `All`, `Row`, or `Col`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{ShareMode, subplots};
    ///
    /// let mut fig = subplots(2, 1);
    /// fig.share_x(ShareMode::Col);
    /// fig.axes(1).xlabel("Elapsed Time ($t$, s)");
    /// assert_eq!(fig.spec().grid.share_x, ShareMode::Col);
    /// ```
    pub fn share_x(&mut self, mode: ShareMode) -> &mut Self {
        self.spec.grid.share_x = mode;
        self.invalidate_layout_cache();
        self
    }

    /// Set y-axis limit and tick-label sharing mode across subplots.
    ///
    /// # Arguments
    /// - `mode`: Sharing policy ([`ShareMode::None`], `Auto`, `All`, `Row`, or `Col`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{ShareMode, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.share_y(ShareMode::Row);
    /// fig.axes(0).ylabel("Normalized Yield ($y$)");
    /// assert_eq!(fig.spec().grid.share_y, ShareMode::Row);
    /// ```
    pub fn share_y(&mut self, mode: ShareMode) -> &mut Self {
        self.spec.grid.share_y = mode;
        self.invalidate_layout_cache();
        self
    }

    /// Set both x-axis and y-axis sharing modes across subplots.
    ///
    /// # Arguments
    /// - `mode`: Sharing policy applied simultaneously to both axes.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ShareMode, subplots};
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.share(ShareMode::All);
    /// fig.all_axes().grid(true);
    /// assert_eq!(fig.spec().grid.share_x, ShareMode::All);
    /// ```
    pub fn share(&mut self, mode: ShareMode) -> &mut Self {
        self.spec.grid.share_x = mode;
        self.spec.grid.share_y = mode;
        self.invalidate_layout_cache();
        self
    }

    /// Set horizontal spacing (`wspace`) between subplot columns in typographic points.
    ///
    /// # Arguments
    /// - `pt`: Column gutter width in typographic points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.wspace(18.0);
    /// fig.axes(0).title("Baseline");
    /// assert_eq!(fig.spec().grid.wspace_pt, Some(18.0));
    /// ```
    pub fn wspace(&mut self, pt: f64) -> &mut Self {
        self.spec.grid.wspace_pt = Some(pt);
        self.invalidate_layout_cache();
        self
    }

    /// Set vertical spacing (`hspace`) between subplot rows in typographic points.
    ///
    /// # Arguments
    /// - `pt`: Row gutter height in typographic points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 1);
    /// fig.hspace(16.0);
    /// fig.axes(0).title("Upper Band");
    /// assert_eq!(fig.spec().grid.hspace_pt, Some(16.0));
    /// ```
    pub fn hspace(&mut self, pt: f64) -> &mut Self {
        self.spec.grid.hspace_pt = Some(pt);
        self.invalidate_layout_cache();
        self
    }

    /// Set both horizontal and vertical spacing between subplots in typographic points.
    ///
    /// # Arguments
    /// - `pt`: Uniform column and row gutter spacing in typographic points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.space(14.0);
    /// fig.all_axes().grid(true);
    /// assert_eq!(fig.spec().grid.wspace_pt, Some(14.0));
    /// ```
    pub fn space(&mut self, pt: f64) -> &mut Self {
        self.spec.grid.wspace_pt = Some(pt);
        self.spec.grid.hspace_pt = Some(pt);
        self.invalidate_layout_cache();
        self
    }

    /// Set relative column width ratios for the subplot grid.
    ///
    /// # Arguments
    /// - `ratios`: Positive column weights matching `grid.ncols`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.width_ratios([2.0, 1.0]);
    /// fig.axes(0).title("Main Spectrum");
    /// assert_eq!(fig.spec().grid.width_ratios, vec![2.0, 1.0]);
    /// ```
    pub fn width_ratios(&mut self, ratios: impl Into<Vec<f64>>) -> &mut Self {
        self.spec.grid.width_ratios = ratios.into();
        self.invalidate_layout_cache();
        self
    }

    /// Set relative row height ratios for the subplot grid.
    ///
    /// # Arguments
    /// - `ratios`: Positive row weights matching `grid.nrows`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 1);
    /// fig.height_ratios([3.0, 1.0]);
    /// fig.axes(1).ylabel("Residual ($r$)");
    /// assert_eq!(fig.spec().grid.height_ratios, vec![3.0, 1.0]);
    /// ```
    pub fn height_ratios(&mut self, ratios: impl Into<Vec<f64>>) -> &mut Self {
        self.spec.grid.height_ratios = ratios.into();
        self.invalidate_layout_cache();
        self
    }

    /// Set outer row labels along the left side of the subplot grid.
    ///
    /// # Arguments
    /// - `labels`: Row label strings aligned with grid rows from top to bottom.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.left_labels(["Control", "Treated"]);
    /// fig.all_axes().grid(true);
    /// assert_eq!(fig.spec().grid.left_labels.len(), 2);
    /// ```
    pub fn left_labels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec.grid.left_labels = labels.into_iter().map(Into::into).collect();
        self.invalidate_layout_cache();
        self
    }

    /// Set outer row labels along the right side of the subplot grid.
    ///
    /// # Arguments
    /// - `labels`: Row label strings aligned with grid rows from top to bottom.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.right_labels(["298 K", "340 K"]);
    /// fig.all_axes().grid(true);
    /// assert_eq!(fig.spec().grid.right_labels.len(), 2);
    /// ```
    pub fn right_labels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec.grid.right_labels = labels.into_iter().map(Into::into).collect();
        self.invalidate_layout_cache();
        self
    }

    /// Set outer column labels along the top of the subplot grid.
    ///
    /// # Arguments
    /// - `labels`: Column label strings aligned with grid columns from left to right.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.top_labels(["Model A", "Model B"]);
    /// fig.all_axes().xlabel("Time ($t$, s)");
    /// assert_eq!(fig.spec().grid.top_labels.len(), 2);
    /// ```
    pub fn top_labels(&mut self, labels: impl IntoIterator<Item = impl Into<String>>) -> &mut Self {
        self.spec.grid.top_labels = labels.into_iter().map(Into::into).collect();
        self.invalidate_layout_cache();
        self
    }

    /// Set outer column labels along the bottom of the subplot grid.
    ///
    /// # Arguments
    /// - `labels`: Column label strings aligned with grid columns from left to right.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.bottom_labels(["Low Noise", "High Noise"]);
    /// fig.all_axes().ylabel("SNR (dB)");
    /// assert_eq!(fig.spec().grid.bottom_labels.len(), 2);
    /// ```
    pub fn bottom_labels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec.grid.bottom_labels = labels.into_iter().map(Into::into).collect();
        self.invalidate_layout_cache();
        self
    }

    /// Attach a figure-level outer legend on `side` collecting entries across all subplots.
    ///
    /// # Arguments
    /// - `side`: Outer figure edge ([`Side::Top`], `Bottom`, `Left`, or `Right`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Side, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.axes(0).plot(&[0.0, 2.5, 5.0], &[1.0, 0.6, 0.35], Some("Decay"));
    /// fig.legend(Side::Bottom);
    /// ```
    pub fn legend(&mut self, side: Side) -> &mut Self {
        self.spec.add_legend(
            GuideTarget::Figure,
            side_to_outer_legend_loc(side),
            None,
            None,
        );
        self.invalidate_layout_cache();
        self
    }

    /// Attach a spanning outer legend across grid cells `(row_start..=row_end, col_start..=col_end)`
    /// placed on `side`.
    ///
    /// # Arguments
    /// - `row_start`: First zero-based row covered by the legend span.
    /// - `row_end`: Last zero-based row (inclusive) covered by the legend span.
    /// - `col_start`: First zero-based column covered by the legend span.
    /// - `col_end`: Last zero-based column (inclusive) covered by the legend span.
    /// - `side`: Outer edge along which the spanning legend is docked.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Side, subplots};
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.axes(0).plot(&[0.0, 1.0, 2.0], &[0.2, 0.7, 0.5], Some("Run A"));
    /// fig.legend_span(0, 0, 0, 1, Side::Top);
    /// assert_eq!(fig.spec().axes.len(), 4);
    /// ```
    pub fn legend_span(
        &mut self,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
        side: Side,
    ) -> &mut Self {
        self.spec.add_legend(
            GuideTarget::GridSpan {
                row_start,
                row_end,
                col_start,
                col_end,
            },
            side_to_outer_legend_loc(side),
            None,
            None,
        );
        self.invalidate_layout_cache();
        self
    }

    /// Attach a figure-level outer colorbar on `side`.
    ///
    /// # Arguments
    /// - `side`: Outer figure edge where the colorbar is placed.
    /// - `cmap`: Colormap name (e.g. `"Viridis"`, `"IceFire"`).
    /// - `vmin`: Minimum scalar value mapped to the bottom/left of the colorbar.
    /// - `vmax`: Maximum scalar value mapped to the top/right of the colorbar.
    /// - `label`: Optional physical quantity label displayed along the colorbar.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Side, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.colorbar(Side::Right, "Viridis", -2.0, 2.0, Some("Anomaly ($\\Delta T$, K)"));
    /// fig.all_axes().xlabel("Longitude ($\\lambda$, deg)");
    /// assert_eq!(fig.spec().axes.len(), 2);
    /// ```
    pub fn colorbar(
        &mut self,
        side: Side,
        cmap: impl Into<String>,
        vmin: f64,
        vmax: f64,
        label: Option<&str>,
    ) -> &mut Self {
        self.spec
            .add_colorbar(GuideTarget::Figure, side, cmap, vmin, vmax, label);
        self.invalidate_layout_cache();
        self
    }

    /// Attach a spanning outer colorbar across grid cells `(row_start..=row_end, col_start..=col_end)`
    /// placed on `side`.
    ///
    /// # Arguments
    /// - `row_start`: First zero-based row covered by the colorbar span.
    /// - `row_end`: Last zero-based row (inclusive) covered by the colorbar span.
    /// - `col_start`: First zero-based column covered by the colorbar span.
    /// - `col_end`: Last zero-based column (inclusive) covered by the colorbar span.
    /// - `side`: Outer edge along which the spanning colorbar is docked.
    /// - `cmap`: Colormap name (e.g. `"Magma"`, `"IceFire"`).
    /// - `vmin`: Lower scalar bound of the color mapping.
    /// - `vmax`: Upper scalar bound of the color mapping.
    /// - `label`: Optional physical quantity label displayed alongside the bar.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Side, subplots};
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.colorbar_span(0, 1, 1, 1, Side::Right, "Magma", 0.0, 100.0, Some("Flux ($F$)"));
    /// fig.all_axes().grid(true);
    /// assert_eq!(fig.spec().axes.len(), 4);
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn colorbar_span(
        &mut self,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
        side: Side,
        cmap: impl Into<String>,
        vmin: f64,
        vmax: f64,
        label: Option<&str>,
    ) -> &mut Self {
        self.spec.add_colorbar(
            GuideTarget::GridSpan {
                row_start,
                row_end,
                col_start,
                col_end,
            },
            side,
            cmap,
            vmin,
            vmax,
            label,
        );
        self.invalidate_layout_cache();
        self
    }
}
