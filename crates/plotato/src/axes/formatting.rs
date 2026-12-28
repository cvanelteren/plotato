#[allow(unused_imports)]
use super::*;

impl<'a> AxesHandle<'a> {
    /// Append a fully customized [`SeriesSpec`] directly to this axes.
    ///
    /// # Arguments
    /// - `series`: Complete [`SeriesSpec`] variant to append to this subplot.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Color, SeriesSpec, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).add_series(SeriesSpec::Stem {
    ///     x: vec![0.0, 0.5, 1.0, 1.5],
    ///     y: vec![1.0, -0.6, 0.35, -0.2],
    ///     baseline: 0.0,
    ///     line_color: Color::from_rgba8(37, 99, 235, 255),
    ///     marker_color: Color::from_rgba8(37, 99, 235, 255),
    ///     linewidth: 1.2,
    ///     markersize: 5.0,
    ///     alpha: 1.0,
    ///     label: Some("Impulse".into()),
    ///     zorder: 0,
    /// });
    /// ```
    pub fn add_series(&mut self, series: SeriesSpec) -> &mut Self {
        self.spec_mut().add_series(series);
        self
    }

    // ── `chrono` DateTime Convenience Overloads ──────────────────────────────

    /// Plot a time-series line against [`chrono::NaiveDate`] values (UTC midnight),
    /// automatically setting the x-axis scale to [`ScaleKind::DateTime`].
    ///
    /// # Arguments
    /// - `dates`: Slice of calendar [`chrono::NaiveDate`] points.
    /// - `y`: Vertical time-series values matching `dates.len()`.
    /// - `label`: Optional legend label for the time series.
    ///
    /// # Examples
    /// ```
    /// use plotato::chrono::NaiveDate;
    /// use plotato::subplots;
    ///
    /// let dates = [
    ///     NaiveDate::from_ymd_opt(2025, 1, 1).unwrap(),
    ///     NaiveDate::from_ymd_opt(2025, 2, 1).unwrap(),
    ///     NaiveDate::from_ymd_opt(2025, 3, 1).unwrap(),
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot_dates(&dates, &[418.2, 420.5, 422.1], Some("CO2 (ppm)"));
    /// ```
    pub fn plot_dates(
        &mut self,
        dates: &[chrono::NaiveDate],
        y: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let xs: Vec<f64> = dates.iter().copied().map(naive_date_to_unix_secs).collect();
        self.spec_mut().config.xscale = ScaleKind::DateTime;
        self.plot(&xs, y, label)
    }

    /// Plot a time-series line against [`chrono::DateTime`] values in any timezone `Tz`,
    /// automatically setting the x-axis scale to [`ScaleKind::DateTime`].
    ///
    /// # Arguments
    /// - `times`: Slice of timezone-aware [`chrono::DateTime`] timestamps.
    /// - `y`: Vertical time-series values matching `times.len()`.
    /// - `label`: Optional legend label for the time series.
    ///
    /// # Examples
    /// ```
    /// use plotato::chrono::{TimeZone, Utc};
    /// use plotato::subplots;
    ///
    /// let times = [
    ///     Utc.with_ymd_and_hms(2025, 6, 1, 0, 0, 0).unwrap(),
    ///     Utc.with_ymd_and_hms(2025, 6, 1, 6, 0, 0).unwrap(),
    ///     Utc.with_ymd_and_hms(2025, 6, 1, 12, 0, 0).unwrap(),
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot_datetimes(&times, &[14.2, 18.6, 23.4], Some("Temp (C)"));
    /// ```
    pub fn plot_datetimes<Tz: chrono::TimeZone>(
        &mut self,
        times: &[chrono::DateTime<Tz>],
        y: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let xs: Vec<f64> = times.iter().map(datetime_to_unix_secs).collect();
        self.spec_mut().config.xscale = ScaleKind::DateTime;
        self.plot(&xs, y, label)
    }

    /// Set x-axis limits from [`chrono::NaiveDate`] bounds (UTC midnight) and enable
    /// [`ScaleKind::DateTime`] on the x-axis.
    ///
    /// # Arguments
    /// - `start`: Lower calendar date bound.
    /// - `end`: Upper calendar date bound.
    ///
    /// # Examples
    /// ```
    /// use plotato::chrono::NaiveDate;
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).xlim_dates(
    ///     NaiveDate::from_ymd_opt(2025, 1, 1).unwrap(),
    ///     NaiveDate::from_ymd_opt(2025, 12, 31).unwrap(),
    /// );
    /// ```
    pub fn xlim_dates(&mut self, start: chrono::NaiveDate, end: chrono::NaiveDate) -> &mut Self {
        self.spec_mut().config.xscale = ScaleKind::DateTime;
        self.xlim(naive_date_to_unix_secs(start), naive_date_to_unix_secs(end))
    }

    /// Configure the x-axis tick formatter as [`FormatterSpec::DateTime`] using `chrono`
    /// `strftime` syntax (e.g. `"%Y-%m-%d"`, `"%H:%M"`) and a UTC offset in seconds.
    ///
    /// # Arguments
    /// - `fmt`: `strftime` date/time format pattern (empty string selects automatic precision).
    /// - `tz_offset_secs`: Fixed UTC offset in seconds (`0` for UTC).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xdate_format("%Y-%m-%d", 0)
    ///     .xlabel("Observation Date ($t$)");
    /// ```
    pub fn xdate_format(&mut self, fmt: impl Into<String>, tz_offset_secs: i32) -> &mut Self {
        let fmt = fmt.into();
        self.spec_mut().config.x_formatter = Some(FormatterSpec::DateTime {
            format: if fmt.is_empty() { None } else { Some(fmt) },
            tz_offset_secs,
        });
        self
    }

    // ── Formatting, Ticks, Spines & Annotations ──────────────────────────────

    /// Set the subplot title displayed above the axes.
    ///
    /// # Arguments
    /// - `title`: Title text string.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .title("Phase Space Portrait")
    ///     .xlabel("Position ($q$, m)");
    /// ```
    pub fn title(&mut self, title: impl Into<String>) -> &mut Self {
        self.spec_mut().set_title(title);
        self
    }

    /// Set the horizontal x-axis label.
    ///
    /// # Arguments
    /// - `xlabel`: X-axis label text (e.g. `"Time ($t$, s)"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xlabel("Time ($t$, s)")
    ///     .ylabel("Displacement ($x$, mm)");
    /// ```
    pub fn xlabel(&mut self, xlabel: impl Into<String>) -> &mut Self {
        self.spec_mut().set_xlabel(xlabel);
        self
    }

    /// Set the vertical y-axis label.
    ///
    /// # Arguments
    /// - `ylabel`: Y-axis label text (e.g. `"Potential ($V$, mV)"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ylabel("Potential ($V$, mV)")
    ///     .xlabel("Time ($t$, ms)");
    /// ```
    pub fn ylabel(&mut self, ylabel: impl Into<String>) -> &mut Self {
        self.spec_mut().set_ylabel(ylabel);
        self
    }

    /// Set explicit horizontal data limits `(lo, hi)`.
    ///
    /// # Arguments
    /// - `lo`: Lower x-axis limit in data units.
    /// - `hi`: Upper x-axis limit in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xlim(0.0, 10.0)
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn xlim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().set_xlim(lo, hi);
        self
    }

    /// Set explicit vertical data limits `(lo, hi)`.
    ///
    /// # Arguments
    /// - `lo`: Lower y-axis limit in data units.
    /// - `hi`: Upper y-axis limit in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ylim(-1.5, 1.5)
    ///     .ylabel("Normalized Amplitude ($A$)");
    /// ```
    pub fn ylim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().set_ylim(lo, hi);
        self
    }

    /// Set Tufte-style X spine clipping bounds `(lo, hi)` without altering data `xlim`.
    ///
    /// # Arguments
    /// - `lo`: Lower drawn x-spine bound in data units.
    /// - `hi`: Upper drawn x-spine bound in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xlim(0.0, 12.0)
    ///     .xbounds(2.0, 10.0);
    /// ```
    pub fn xbounds(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().config.x_bounds = Some((lo, hi));
        self
    }

    /// Set Tufte-style Y spine clipping bounds `(lo, hi)` without altering data `ylim`.
    ///
    /// # Arguments
    /// - `lo`: Lower drawn y-spine bound in data units.
    /// - `hi`: Upper drawn y-spine bound in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ylim(0.0, 100.0)
    ///     .ybounds(10.0, 90.0);
    /// ```
    pub fn ybounds(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().config.y_bounds = Some((lo, hi));
        self
    }

    /// Enable or disable 1D in-bounds auto-scaling when one axis has explicit limits.
    ///
    /// # Arguments
    /// - `enabled`: `true` to compute auto bounds strictly from in-bounds data points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xlim(2.0, 5.0)
    ///     .inbounds(true);
    /// ```
    pub fn inbounds(&mut self, enabled: bool) -> &mut Self {
        self.spec_mut().config.inbounds = enabled;
        self
    }

    /// Set the x-axis scale (e.g. `ScaleKind::Linear`, `ScaleKind::Log { base: 10.0 }`).
    ///
    /// # Arguments
    /// - `scale`: Coordinate [`ScaleKind`] applied to the horizontal axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ScaleKind, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xscale(ScaleKind::Log { base: 10.0 })
    ///     .xlabel("Frequency ($f$, Hz)");
    /// ```
    pub fn xscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.spec_mut().config.xscale = scale;
        self
    }

    /// Set the y-axis scale.
    ///
    /// # Arguments
    /// - `scale`: Coordinate [`ScaleKind`] applied to the vertical axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ScaleKind, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .yscale(ScaleKind::Log { base: 10.0 })
    ///     .ylabel("Power Spectral Density ($S$)");
    /// ```
    pub fn yscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.spec_mut().config.yscale = scale;
        self
    }

    /// Set a declarative tick locator on the x-axis.
    ///
    /// # Arguments
    /// - `loc`: Major tick placement [`LocatorSpec`] for the horizontal axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{LocatorSpec, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xlocator(LocatorSpec::Multiple { base: 2.0, offset: 0.0 })
    ///     .xlabel("Distance ($x$, m)");
    /// ```
    pub fn xlocator(&mut self, loc: LocatorSpec) -> &mut Self {
        self.spec_mut().config.x_locator = Some(loc);
        self
    }

    /// Set a declarative tick locator on the y-axis.
    ///
    /// # Arguments
    /// - `loc`: Major tick placement [`LocatorSpec`] for the vertical axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{LocatorSpec, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ylocator(LocatorSpec::MaxN { nbins: 5 })
    ///     .ylabel("Conductance ($G$, mS)");
    /// ```
    pub fn ylocator(&mut self, loc: LocatorSpec) -> &mut Self {
        self.spec_mut().config.y_locator = Some(loc);
        self
    }

    /// Set a declarative tick formatter on the x-axis.
    ///
    /// # Arguments
    /// - `fmt`: Tick label [`FormatterSpec`] for the horizontal axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{FormatterSpec, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xformatter(FormatterSpec::SigFig { sigfig: 3, base: 1.0, zerotrim: true })
    ///     .xlabel("Wavelength ($\\lambda$, nm)");
    /// ```
    pub fn xformatter(&mut self, fmt: FormatterSpec) -> &mut Self {
        self.spec_mut().config.x_formatter = Some(fmt);
        self
    }

    /// Set a declarative tick formatter on the y-axis.
    ///
    /// # Arguments
    /// - `fmt`: Tick label [`FormatterSpec`] for the vertical axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{FormatterSpec, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .yformatter(FormatterSpec::Percent { xmax: 1.0, decimals: Some(0), symbol: "%".into() })
    ///     .ylabel("Efficiency ($\\eta$)");
    /// ```
    pub fn yformatter(&mut self, fmt: FormatterSpec) -> &mut Self {
        self.spec_mut().config.y_formatter = Some(fmt);
        self
    }

    /// Set explicit major tick positions on the x-axis.
    ///
    /// # Arguments
    /// - `ticks`: Horizontal tick locations in data coordinates.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xticks([0.0, 2.5, 5.0, 7.5, 10.0])
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn xticks(&mut self, ticks: impl Into<Vec<f64>>) -> &mut Self {
        self.spec_mut().config.xticks = Some(ticks.into());
        self
    }

    /// Set explicit major tick positions on the y-axis.
    ///
    /// # Arguments
    /// - `ticks`: Vertical tick locations in data coordinates.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ///     .ylabel("Probability ($P$)");
    /// ```
    pub fn yticks(&mut self, ticks: impl Into<Vec<f64>>) -> &mut Self {
        self.spec_mut().config.yticks = Some(ticks.into());
        self
    }

    /// Set explicit major tick labels on the x-axis.
    ///
    /// # Arguments
    /// - `labels`: Tick label strings matching `xticks`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xticks([0.0, 1.0, 2.0])
    ///     .xticklabels(["WT", "Het", "KO"]);
    /// ```
    pub fn xticklabels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec_mut().config.xticklabels = Some(labels.into_iter().map(Into::into).collect());
        self
    }

    /// Set explicit major tick labels on the y-axis.
    ///
    /// # Arguments
    /// - `labels`: Tick label strings matching `yticks`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .yticks([0.0, 0.5, 1.0])
    ///     .yticklabels(["Low", "Mid", "High"]);
    /// ```
    pub fn yticklabels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec_mut().config.yticklabels = Some(labels.into_iter().map(Into::into).collect());
        self
    }

    /// Invert the x-axis direction (high values on the left).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xlabel("Chemical Shift ($\\delta$, ppm)")
    ///     .invert_x();
    /// ```
    pub fn invert_x(&mut self) -> &mut Self {
        self.spec_mut().config.invert_x = true;
        self
    }

    /// Invert the y-axis direction (high values at the bottom).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ylabel("Ocean Depth ($z$, m)")
    ///     .invert_y();
    /// ```
    pub fn invert_y(&mut self) -> &mut Self {
        self.spec_mut().config.invert_y = true;
        self
    }

    /// Set a fixed data aspect ratio (`dy / dx`, e.g. `1.0` for equal aspect).
    ///
    /// # Arguments
    /// - `ratio`: Target vertical-to-horizontal pixel-per-data-unit ratio.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .aspect(1.0)
    ///     .xlabel("Easting ($x$, km)");
    /// ```
    pub fn aspect(&mut self, ratio: f64) -> &mut Self {
        self.spec_mut().config.aspect = Some(ratio);
        self
    }

    /// Set explicit visibility for the top, right, bottom, and left axes spines.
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
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .spines(false, false, true, true)
    ///     .grid(true);
    /// ```
    pub fn spines(&mut self, top: bool, right: bool, bottom: bool, left: bool) -> &mut Self {
        self.spec_mut().config.spines = Some(SpineVisibility {
            top,
            right,
            bottom,
            left,
        });
        self
    }

    /// Toggle major grid lines on both x and y axes.
    ///
    /// # Arguments
    /// - `visible`: `true` to enable major gridlines, `false` to hide them.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .grid(true)
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn grid(&mut self, visible: bool) -> &mut Self {
        let ax = self.spec_mut();
        ax.config.grid_x = Some(visible);
        ax.config.grid_y = Some(visible);
        self
    }
}
