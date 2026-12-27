use plotato_core::{FigureSpec, FormatterSpec, LegendLocation, LocatorSpec, ScaleKind};

use crate::axes::AxesHandle;

/// Chainable broadcasting handle across a group of subplots (all axes, a row, a column, or a slice).
///
/// Returned by [`Figure::all_axes`](crate::Figure::all_axes), [`Figure::row`](crate::Figure::row),
/// [`Figure::col`](crate::Figure::col), and [`Figure::axes_slice`](crate::Figure::axes_slice) to
/// apply consistent labels, limits, ticks, and styling across multiple panels at once.
///
/// # Examples
/// ```
/// use plotato::subplots;
///
/// let mut fig = subplots(2, 2);
/// fig.all_axes()
///     .xlabel("Frequency ($f$, Hz)")
///     .ylabel("Gain ($|H|$, dB)")
///     .grid(true);
/// assert_eq!(fig.all_axes().len(), 4);
/// ```
pub struct AxesGroup<'a> {
    pub(crate) spec: &'a mut FigureSpec,
    pub(crate) axes_ids: Vec<usize>,
}

impl<'a> AxesGroup<'a> {
    /// Return the number of subplots targeted by this broadcasting handle.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 3);
    /// let all_count = fig.all_axes().len();
    /// let row_count = fig.row(0).len();
    /// assert_eq!((all_count, row_count), (6, 3));
    /// ```
    pub fn len(&self) -> usize {
        self.axes_ids.len()
    }

    /// Return `true` if no subplots matched the selector.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// assert!(!fig.all_axes().is_empty());
    /// assert!(fig.row(5).is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.axes_ids.is_empty()
    }

    /// Apply a custom closure to each subplot handle in this group.
    ///
    /// # Arguments
    /// - `f`: Closure receiving each [`AxesHandle`] in subplot order.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// let time: Vec<f64> = (0..40).map(|i| i as f64 * 0.1).collect();
    /// fig.all_axes().each(|ax| {
    ///     let signal: Vec<f64> = time.iter().map(|t| (-0.2 * t).exp() * (2.0 * t).sin()).collect();
    ///     ax.plot(&time, &signal, Some("Damped response"));
    /// });
    /// ```
    pub fn each(&mut self, mut f: impl FnMut(&mut AxesHandle<'_>)) -> &mut Self {
        for &axes_id in &self.axes_ids {
            let mut handle = AxesHandle {
                spec: self.spec,
                axes_id,
            };
            f(&mut handle);
        }
        self
    }

    /// Broadcast a subplot title across all subplots in this group.
    ///
    /// # Arguments
    /// - `title`: Title string applied to every subplot in the group.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .title("Thermal Relaxation ($T$)")
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn title(&mut self, title: impl Into<String>) -> &mut Self {
        let title = title.into();
        self.each(|ax| {
            ax.title(title.clone());
        })
    }

    /// Broadcast an x-axis label across all subplots in this group.
    ///
    /// # Arguments
    /// - `xlabel`: Horizontal axis label text (e.g. `"Time ($t$, s)"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .xlabel("Time ($t$, s)")
    ///     .ylabel("Amplitude ($A$, mV)");
    /// ```
    pub fn xlabel(&mut self, xlabel: impl Into<String>) -> &mut Self {
        let xlabel = xlabel.into();
        self.each(|ax| {
            ax.xlabel(xlabel.clone());
        })
    }

    /// Broadcast a y-axis label across all subplots in this group.
    ///
    /// # Arguments
    /// - `ylabel`: Vertical axis label text (e.g. `"Potential ($V$, mV)"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .ylabel("Potential ($V$, mV)")
    ///     .xlabel("Time ($t$, ms)");
    /// ```
    pub fn ylabel(&mut self, ylabel: impl Into<String>) -> &mut Self {
        let ylabel = ylabel.into();
        self.each(|ax| {
            ax.ylabel(ylabel.clone());
        })
    }

    /// Broadcast explicit horizontal axis limits across all subplots in this group.
    ///
    /// # Arguments
    /// - `lo`: Lower x-axis bound in data units.
    /// - `hi`: Upper x-axis bound in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .xlim(0.0, 25.0)
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn xlim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.each(|ax| {
            ax.xlim(lo, hi);
        })
    }

    /// Broadcast explicit vertical axis limits across all subplots in this group.
    ///
    /// # Arguments
    /// - `lo`: Lower y-axis bound in data units.
    /// - `hi`: Upper y-axis bound in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .ylim(-1.25, 1.25)
    ///     .ylabel("Normalized Flux ($\\Phi$)");
    /// ```
    pub fn ylim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.each(|ax| {
            ax.ylim(lo, hi);
        })
    }

    /// Broadcast an x-axis coordinate scale across all subplots in this group.
    ///
    /// # Arguments
    /// - `scale`: Coordinate [`ScaleKind`] applied to every x-axis in the group.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ScaleKind, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .xscale(ScaleKind::Log { base: 10.0 })
    ///     .xlabel("Frequency ($f$, Hz)");
    /// ```
    pub fn xscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.each(|ax| {
            ax.xscale(scale.clone());
        })
    }

    /// Broadcast a y-axis coordinate scale across all subplots in this group.
    ///
    /// # Arguments
    /// - `scale`: Coordinate [`ScaleKind`] applied to every y-axis in the group.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ScaleKind, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .yscale(ScaleKind::Log { base: 10.0 })
    ///     .ylabel("Spectral Density ($S$, $\\mathrm{W/Hz}$)");
    /// ```
    pub fn yscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.each(|ax| {
            ax.yscale(scale.clone());
        })
    }

    /// Broadcast an x-axis tick locator across all subplots in this group.
    ///
    /// # Arguments
    /// - `loc`: Major tick placement [`LocatorSpec`] applied to every x-axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{LocatorSpec, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .xlocator(LocatorSpec::Multiple { base: 5.0, offset: 0.0 })
    ///     .xlabel("Distance ($x$, km)");
    /// ```
    pub fn xlocator(&mut self, loc: LocatorSpec) -> &mut Self {
        self.each(|ax| {
            ax.xlocator(loc.clone());
        })
    }

    /// Broadcast a y-axis tick locator across all subplots in this group.
    ///
    /// # Arguments
    /// - `loc`: Major tick placement [`LocatorSpec`] applied to every y-axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{LocatorSpec, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .ylocator(LocatorSpec::MaxN { nbins: 5 })
    ///     .ylabel("Conductance ($G$, mS)");
    /// ```
    pub fn ylocator(&mut self, loc: LocatorSpec) -> &mut Self {
        self.each(|ax| {
            ax.ylocator(loc.clone());
        })
    }

    /// Broadcast an x-axis tick label formatter across all subplots in this group.
    ///
    /// # Arguments
    /// - `fmt`: Tick label [`FormatterSpec`] applied to every x-axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{FormatterSpec, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .xformatter(FormatterSpec::SigFig { sigfig: 3, base: 1.0, zerotrim: true })
    ///     .xlabel("Wavelength ($\\lambda$, nm)");
    /// ```
    pub fn xformatter(&mut self, fmt: FormatterSpec) -> &mut Self {
        self.each(|ax| {
            ax.xformatter(fmt.clone());
        })
    }

    /// Broadcast a y-axis tick label formatter across all subplots in this group.
    ///
    /// # Arguments
    /// - `fmt`: Tick label [`FormatterSpec`] applied to every y-axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{FormatterSpec, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .yformatter(FormatterSpec::Percent { xmax: 1.0, decimals: Some(0), symbol: "%".into() })
    ///     .ylabel("Conversion Yield ($\\eta$)");
    /// ```
    pub fn yformatter(&mut self, fmt: FormatterSpec) -> &mut Self {
        self.each(|ax| {
            ax.yformatter(fmt.clone());
        })
    }

    /// Broadcast horizontal axis inversion across all subplots in this group.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .xlabel("Wavenumber ($\\tilde{\\nu}$, $\\mathrm{cm}^{-1}$)")
    ///     .invert_x();
    /// ```
    pub fn invert_x(&mut self) -> &mut Self {
        self.each(|ax| {
            ax.invert_x();
        })
    }

    /// Broadcast vertical axis inversion across all subplots in this group.
    ///
    /// Useful for oceanography depth profiles or astronomical magnitude scales.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .ylabel("Pressure ($p$, hPa)")
    ///     .invert_y();
    /// ```
    pub fn invert_y(&mut self) -> &mut Self {
        self.each(|ax| {
            ax.invert_y();
        })
    }

    /// Broadcast explicit spine visibility across all subplots in this group.
    ///
    /// # Arguments
    /// - `top`: Whether to draw the top spine.
    /// - `right`: Whether to draw the right spine.
    /// - `bottom`: Whether to draw the bottom spine.
    /// - `left`: Whether to draw the left spine.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .spines(false, false, true, true)
    ///     .grid(true);
    /// ```
    pub fn spines(&mut self, top: bool, right: bool, bottom: bool, left: bool) -> &mut Self {
        self.each(|ax| {
            ax.spines(top, right, bottom, left);
        })
    }

    /// Broadcast a fixed data aspect ratio across all subplots in this group.
    ///
    /// # Arguments
    /// - `ratio`: Target `dy / dx` data-to-pixel aspect ratio (e.g. `1.0` for equal aspect).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .aspect(1.0)
    ///     .xlabel("Easting ($x$, km)");
    /// ```
    pub fn aspect(&mut self, ratio: f64) -> &mut Self {
        self.each(|ax| {
            ax.aspect(ratio);
        })
    }

    /// Broadcast a `chrono` date/time x-axis tick format across all subplots in this group.
    ///
    /// # Arguments
    /// - `fmt`: `strftime`-style format string (e.g. `"%Y-%m-%d"`).
    /// - `tz_offset_secs`: Fixed UTC timezone offset in seconds (`0` for UTC).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .xdate_format("%Y-%m-%d", 0)
    ///     .xlabel("Observation Date ($t$)");
    /// ```
    pub fn xdate_format(&mut self, fmt: impl Into<String>, tz_offset_secs: i32) -> &mut Self {
        let fmt = fmt.into();
        self.each(|ax| {
            ax.xdate_format(fmt.clone(), tz_offset_secs);
        })
    }

    /// Broadcast a horizontal reference line across all subplots in this group.
    ///
    /// # Arguments
    /// - `y`: Vertical data coordinate where the reference line is drawn.
    /// - `color`: Optional hex or named color string (`None` uses theme foreground).
    /// - `linewidth`: Stroke width in typographic points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .axhline(0.0, Some("#64748b"), 0.8)
    ///     .ylabel("Residual ($r$)");
    /// ```
    pub fn axhline(&mut self, y: f64, color: Option<&str>, linewidth: f64) -> &mut Self {
        self.each(|ax| {
            ax.axhline(y, color, linewidth);
        })
    }

    /// Broadcast a vertical reference line across all subplots in this group.
    ///
    /// # Arguments
    /// - `x`: Horizontal data coordinate where the reference line is drawn.
    /// - `color`: Optional hex or named color string (`None` uses theme foreground).
    /// - `linewidth`: Stroke width in typographic points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .axvline(12.5, Some("#dc2626"), 1.0)
    ///     .xlabel("Elapsed Time ($t$, s)");
    /// ```
    pub fn axvline(&mut self, x: f64, color: Option<&str>, linewidth: f64) -> &mut Self {
        self.each(|ax| {
            ax.axvline(x, color, linewidth);
        })
    }

    /// Broadcast major gridline visibility across all subplots in this group.
    ///
    /// # Arguments
    /// - `visible`: `true` to show major gridlines, `false` to hide them.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .grid(true)
    ///     .xlabel("Position ($x$, mm)");
    /// ```
    pub fn grid(&mut self, visible: bool) -> &mut Self {
        self.each(|ax| {
            ax.grid(visible);
        })
    }

    /// Broadcast an automatic legend across all subplots in this group.
    ///
    /// # Arguments
    /// - `loc`: Placement [`LegendLocation`] for each subplot's legend.
    ///
    /// # Examples
    /// ```
    /// use plotato::{LegendLocation, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.all_axes()
    ///     .legend(LegendLocation::UpperRight)
    ///     .grid(true);
    /// ```
    pub fn legend(&mut self, loc: LegendLocation) -> &mut Self {
        self.each(|ax| {
            ax.legend(loc);
        })
    }
}
