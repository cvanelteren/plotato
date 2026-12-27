//! Optional native Rust [`polars_core`] integration for [`AxesHandle`].
//!
//! Enabled via the `polars` Cargo feature (`plotato = { features = ["polars"] }`).

use plotato_core::{CoreError, ScaleKind, SeriesSpec};
use plotato_style::HatchPattern;
use polars_core::prelude::{DataFrame, DataType, Series, TimeUnit};

use crate::axes::AxesHandle;
use crate::error::PlotatoError;

const SECONDS_PER_DAY: f64 = 86_400.0;

/// Convert a Polars [`Series`] into `(values, is_datetime)`.
///
/// - Numeric dtypes (`Float64`, `Float32`, `Int64`, `Int32`, `Int16`, `Int8`,
///   `UInt64`, `UInt32`, `UInt16`, `UInt8`) are converted to `f64`, mapping nulls to `f64::NAN`.
/// - `DataType::Date` (days since Unix epoch) is converted to Unix seconds (`* 86400.0`)
///   with `is_datetime = true`.
/// - `DataType::Datetime(unit, _)` (`Nanoseconds`, `Microseconds`, `Milliseconds`) is
///   converted to Unix seconds with `is_datetime = true`.
/// - Unsupported dtypes (such as `DataType::String` or `DataType::Boolean`) return
///   [`PlotatoError::UnsupportedPolarsDtype`].
///
/// # Arguments
/// - `s`: Borrowed Polars [`Series`] to convert into `f64` coordinates.
///
/// # Examples
/// ```no_run
/// use plotato::polars_core::prelude::*;
/// use plotato::series_to_f64;
///
/// let temps = Series::new("temp_k".into(), &[Some(293.15_f64), None, Some(301.40)]);
/// let (values, is_datetime) = series_to_f64(&temps).unwrap();
/// assert!(!is_datetime);
/// assert!(values[1].is_nan());
/// ```
pub fn series_to_f64(s: &Series) -> Result<(Vec<f64>, bool), PlotatoError> {
    match s.dtype() {
        DataType::Float64 => Ok((
            s.f64()?
                .into_iter()
                .map(|v| v.unwrap_or(f64::NAN))
                .collect(),
            false,
        )),
        DataType::Float32 => Ok((
            s.f32()?
                .into_iter()
                .map(|v| v.map(f64::from).unwrap_or(f64::NAN))
                .collect(),
            false,
        )),
        DataType::Int64 => Ok((
            s.i64()?
                .into_iter()
                .map(|v| v.map(|x| x as f64).unwrap_or(f64::NAN))
                .collect(),
            false,
        )),
        DataType::Int32 => Ok((
            s.i32()?
                .into_iter()
                .map(|v| v.map(f64::from).unwrap_or(f64::NAN))
                .collect(),
            false,
        )),
        DataType::Int16 => Ok((
            s.i16()?
                .into_iter()
                .map(|v| v.map(f64::from).unwrap_or(f64::NAN))
                .collect(),
            false,
        )),
        DataType::Int8 => Ok((
            s.i8()?
                .into_iter()
                .map(|v| v.map(f64::from).unwrap_or(f64::NAN))
                .collect(),
            false,
        )),
        DataType::UInt64 => Ok((
            s.u64()?
                .into_iter()
                .map(|v| v.map(|x| x as f64).unwrap_or(f64::NAN))
                .collect(),
            false,
        )),
        DataType::UInt32 => Ok((
            s.u32()?
                .into_iter()
                .map(|v| v.map(f64::from).unwrap_or(f64::NAN))
                .collect(),
            false,
        )),
        DataType::UInt16 => Ok((
            s.u16()?
                .into_iter()
                .map(|v| v.map(f64::from).unwrap_or(f64::NAN))
                .collect(),
            false,
        )),
        DataType::UInt8 => Ok((
            s.u8()?
                .into_iter()
                .map(|v| v.map(f64::from).unwrap_or(f64::NAN))
                .collect(),
            false,
        )),
        DataType::Date => Ok((
            s.date()?
                .physical()
                .into_iter()
                .map(|v| {
                    v.map(|d| f64::from(d) * SECONDS_PER_DAY)
                        .unwrap_or(f64::NAN)
                })
                .collect(),
            true,
        )),
        DataType::Datetime(unit, _tz) => {
            let divisor = match unit {
                TimeUnit::Nanoseconds => 1e9,
                TimeUnit::Microseconds => 1e6,
                TimeUnit::Milliseconds => 1e3,
            };
            Ok((
                s.datetime()?
                    .physical()
                    .into_iter()
                    .map(|v| v.map(|t| (t as f64) / divisor).unwrap_or(f64::NAN))
                    .collect(),
                true,
            ))
        }
        other => Err(PlotatoError::UnsupportedPolarsDtype {
            column: s.name().to_string(),
            dtype: other.to_string(),
        }),
    }
}

impl<'a> AxesHandle<'a> {
    fn set_xlabel_if_unset(&mut self, label: &str) {
        if !label.is_empty() && self.spec().config.xlabel.is_none() {
            self.spec_mut().set_xlabel(label);
        }
    }

    fn set_ylabel_if_unset(&mut self, label: &str) {
        if !label.is_empty() && self.spec().config.ylabel.is_none() {
            self.spec_mut().set_ylabel(label);
        }
    }

    /// Plot a 2D line series directly from two columns of a Polars [`DataFrame`].
    ///
    /// Automatically sets `xscale` (or `yscale`) to [`ScaleKind::DateTime`] when the
    /// corresponding column has `Date` or `Datetime` dtype, and sets `xlabel` / `ylabel`
    /// from the column names if not already set.
    ///
    /// # Arguments
    /// - `df`: Source Polars [`DataFrame`].
    /// - `x_col`: Column name providing horizontal coordinates.
    /// - `y_col`: Column name providing vertical values.
    /// - `label`: Optional legend label for the line series.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    /// use plotato::polars_core::prelude::*;
    ///
    /// let df = DataFrame::new(vec![
    ///     Column::new("time_s".into(), &[0.0_f64, 0.5, 1.0, 1.5, 2.0]),
    ///     Column::new("temp_k".into(), &[295.0_f64, 298.4, 304.2, 309.1, 312.6]),
    /// ]).unwrap();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot_df(&df, "time_s", "temp_k", Some("Reactor A")).unwrap();
    /// ```
    pub fn plot_df(
        &mut self,
        df: &DataFrame,
        x_col: &str,
        y_col: &str,
        label: Option<&str>,
    ) -> Result<&mut Self, PlotatoError> {
        let x_series = df.column(x_col)?.as_materialized_series();
        let y_series = df.column(y_col)?.as_materialized_series();
        let (xs, x_is_dt) = series_to_f64(x_series)?;
        let (ys, y_is_dt) = series_to_f64(y_series)?;
        if x_is_dt {
            self.spec_mut().config.xscale = ScaleKind::DateTime;
        }
        if y_is_dt {
            self.spec_mut().config.yscale = ScaleKind::DateTime;
        }
        self.plot(&xs, &ys, label);
        self.set_xlabel_if_unset(x_col);
        self.set_ylabel_if_unset(y_col);
        Ok(self)
    }

    /// Fallible alias for [`AxesHandle::plot_df`].
    ///
    /// # Arguments
    /// - `df`: Source Polars [`DataFrame`].
    /// - `x_col`: Column name providing horizontal coordinates.
    /// - `y_col`: Column name providing vertical values.
    /// - `label`: Optional legend label for the line series.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    /// use plotato::polars_core::prelude::*;
    ///
    /// let df = DataFrame::new(vec![
    ///     Column::new("time_s".into(), &[0.0_f64, 0.5, 1.0, 1.5]),
    ///     Column::new("flux".into(), &[1.2_f64, 1.8, 1.5, 2.3]),
    /// ]).unwrap();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_plot_df(&df, "time_s", "flux", Some("Sensor")).unwrap();
    /// ```
    pub fn try_plot_df(
        &mut self,
        df: &DataFrame,
        x_col: &str,
        y_col: &str,
        label: Option<&str>,
    ) -> Result<&mut Self, PlotatoError> {
        self.plot_df(df, x_col, y_col, label)
    }

    /// Plot a 2D scatter series directly from two columns of a Polars [`DataFrame`].
    ///
    /// Automatically sets `xscale` (or `yscale`) to [`ScaleKind::DateTime`] when the
    /// corresponding column has `Date` or `Datetime` dtype, and sets `xlabel` / `ylabel`
    /// from the column names if not already set.
    ///
    /// # Arguments
    /// - `df`: Source Polars [`DataFrame`].
    /// - `x_col`: Column name providing horizontal coordinates.
    /// - `y_col`: Column name providing vertical coordinates.
    /// - `label`: Optional legend label for the scatter series.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    /// use plotato::polars_core::prelude::*;
    ///
    /// let df = DataFrame::new(vec![
    ///     Column::new("mass_g".into(), &[12.4_f64, 15.1, 18.7, 21.3]),
    ///     Column::new("rate_mw".into(), &[4.2_f64, 5.1, 6.0, 6.9]),
    /// ]).unwrap();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).scatter_df(&df, "mass_g", "rate_mw", Some("Cohort")).unwrap();
    /// ```
    pub fn scatter_df(
        &mut self,
        df: &DataFrame,
        x_col: &str,
        y_col: &str,
        label: Option<&str>,
    ) -> Result<&mut Self, PlotatoError> {
        let x_series = df.column(x_col)?.as_materialized_series();
        let y_series = df.column(y_col)?.as_materialized_series();
        let (xs, x_is_dt) = series_to_f64(x_series)?;
        let (ys, y_is_dt) = series_to_f64(y_series)?;
        if x_is_dt {
            self.spec_mut().config.xscale = ScaleKind::DateTime;
        }
        if y_is_dt {
            self.spec_mut().config.yscale = ScaleKind::DateTime;
        }
        self.scatter(&xs, &ys, label);
        self.set_xlabel_if_unset(x_col);
        self.set_ylabel_if_unset(y_col);
        Ok(self)
    }

    /// Fallible alias for [`AxesHandle::scatter_df`].
    ///
    /// # Arguments
    /// - `df`: Source Polars [`DataFrame`].
    /// - `x_col`: Column name providing horizontal coordinates.
    /// - `y_col`: Column name providing vertical coordinates.
    /// - `label`: Optional legend label for the scatter series.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    /// use plotato::polars_core::prelude::*;
    ///
    /// let df = DataFrame::new(vec![
    ///     Column::new("conc_um".into(), &[0.5_f64, 1.5, 4.0, 12.0]),
    ///     Column::new("absorbance".into(), &[0.12_f64, 0.34, 0.78, 1.45]),
    /// ]).unwrap();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_scatter_df(&df, "conc_um", "absorbance", Some("Calibration")).unwrap();
    /// ```
    pub fn try_scatter_df(
        &mut self,
        df: &DataFrame,
        x_col: &str,
        y_col: &str,
        label: Option<&str>,
    ) -> Result<&mut Self, PlotatoError> {
        self.scatter_df(df, x_col, y_col, label)
    }

    /// Plot a vertical bar series from two columns of a Polars [`DataFrame`].
    ///
    /// Supports both numeric/temporal `x_col` and categorical `String` `x_col` (automatically
    /// attaching `category_labels` for clean axis tick labeling). Auto-sets `xlabel` / `ylabel`
    /// from column names if not already set.
    ///
    /// # Arguments
    /// - `df`: Source Polars [`DataFrame`].
    /// - `x_col`: Numeric, temporal, or string category column name.
    /// - `y_col`: Numeric column name providing bar heights.
    /// - `label`: Optional legend label for the bar series.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    /// use plotato::polars_core::prelude::*;
    ///
    /// let df = DataFrame::new(vec![
    ///     Column::new("assay".into(), &["WT", "KO-A", "KO-B", "Rescue"]),
    ///     Column::new("yield_pct".into(), &[84.2_f64, 41.5, 53.8, 79.4]),
    /// ]).unwrap();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).bar_df(&df, "assay", "yield_pct", Some("Yield")).unwrap();
    /// ```
    pub fn bar_df(
        &mut self,
        df: &DataFrame,
        x_col: &str,
        y_col: &str,
        label: Option<&str>,
    ) -> Result<&mut Self, PlotatoError> {
        let x_series = df.column(x_col)?.as_materialized_series();
        let y_series = df.column(y_col)?.as_materialized_series();
        let (ys, y_is_dt) = series_to_f64(y_series)?;

        if matches!(x_series.dtype(), DataType::String) {
            let labels: Vec<String> = x_series
                .str()?
                .into_iter()
                .map(|opt| opt.unwrap_or("").to_string())
                .collect();
            let positions: Vec<f64> = (0..labels.len()).map(|i| i as f64).collect();
            let theme = self.spec.effective_theme();
            let ax = self.spec_mut();
            let color = ax.next_cycle_color(&theme);
            let zorder = ax.series.len() as i32;
            ax.series.push(SeriesSpec::Bar {
                positions,
                heights: ys,
                bottoms: None,
                width: 0.8,
                horizontal: false,
                color,
                edgecolor: Some(theme.patch_edgecolor),
                edgewidth: theme.patch_linewidth,
                alpha: 1.0,
                label: label.map(ToString::to_string),
                category_labels: Some(labels),
                hatch: HatchPattern::None,
                zorder,
            });
        } else {
            let (xs, x_is_dt) = series_to_f64(x_series)?;
            if x_is_dt {
                self.spec_mut().config.xscale = ScaleKind::DateTime;
            }
            self.bar(&xs, &ys, label);
        }

        if y_is_dt {
            self.spec_mut().config.yscale = ScaleKind::DateTime;
        }
        self.set_xlabel_if_unset(x_col);
        self.set_ylabel_if_unset(y_col);
        Ok(self)
    }

    /// Fallible alias for [`AxesHandle::bar_df`].
    ///
    /// # Arguments
    /// - `df`: Source Polars [`DataFrame`].
    /// - `x_col`: Numeric, temporal, or string category column name.
    /// - `y_col`: Numeric column name providing bar heights.
    /// - `label`: Optional legend label for the bar series.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    /// use plotato::polars_core::prelude::*;
    ///
    /// let df = DataFrame::new(vec![
    ///     Column::new("condition".into(), &["Baseline", "Low", "High"]),
    ///     Column::new("score".into(), &[1.8_f64, 3.4, 5.1]),
    /// ]).unwrap();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_bar_df(&df, "condition", "score", None).unwrap();
    /// ```
    pub fn try_bar_df(
        &mut self,
        df: &DataFrame,
        x_col: &str,
        y_col: &str,
        label: Option<&str>,
    ) -> Result<&mut Self, PlotatoError> {
        self.bar_df(df, x_col, y_col, label)
    }

    /// Plot a histogram from a single numeric or temporal column of a Polars [`DataFrame`].
    ///
    /// Auto-sets `xlabel` from `col` if not already set.
    ///
    /// # Arguments
    /// - `df`: Source Polars [`DataFrame`].
    /// - `col`: Column name providing sample values to bin.
    /// - `bins`: Number of equal-width histogram bins.
    /// - `label`: Optional legend label for the histogram.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    /// use plotato::polars_core::prelude::*;
    ///
    /// let df = DataFrame::new(vec![
    ///     Column::new("latency_ms".into(), &[11.2_f64, 12.8, 13.1, 14.5, 13.9, 15.2, 12.4]),
    /// ]).unwrap();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).hist_df(&df, "latency_ms", 12, Some("Latency")).unwrap();
    /// ```
    pub fn hist_df(
        &mut self,
        df: &DataFrame,
        col: &str,
        bins: usize,
        label: Option<&str>,
    ) -> Result<&mut Self, PlotatoError> {
        let series = df.column(col)?.as_materialized_series();
        let (vals, is_dt) = series_to_f64(series)?;
        if is_dt {
            self.spec_mut().config.xscale = ScaleKind::DateTime;
        }
        self.histogram(&vals, bins, label);
        self.set_xlabel_if_unset(col);
        Ok(self)
    }

    /// Fallible alias for [`AxesHandle::hist_df`].
    ///
    /// # Arguments
    /// - `df`: Source Polars [`DataFrame`].
    /// - `col`: Column name providing sample values to bin.
    /// - `bins`: Number of equal-width histogram bins.
    /// - `label`: Optional legend label for the histogram.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    /// use plotato::polars_core::prelude::*;
    ///
    /// let df = DataFrame::new(vec![
    ///     Column::new("residual".into(), &[-0.8_f64, -0.2, 0.1, 0.3, 0.6, -0.4]),
    /// ]).unwrap();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_hist_df(&df, "residual", 10, Some("Residuals")).unwrap();
    /// ```
    pub fn try_hist_df(
        &mut self,
        df: &DataFrame,
        col: &str,
        bins: usize,
        label: Option<&str>,
    ) -> Result<&mut Self, PlotatoError> {
        self.hist_df(df, col, bins, label)
    }

    /// Plot a 2D line series directly from two Polars [`Series`].
    ///
    /// Automatically sets `ScaleKind::DateTime` for temporal series and sets `xlabel`/`ylabel`
    /// from non-empty series names if not already set.
    ///
    /// # Arguments
    /// - `x`: Horizontal coordinate [`Series`].
    /// - `y`: Vertical value [`Series`] matching `x.len()`.
    /// - `label`: Optional legend label for the line series.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    /// use plotato::polars_core::prelude::*;
    ///
    /// let x = Series::new("wavelength_nm".into(), &[420.0_f64, 480.0, 540.0, 600.0]);
    /// let y = Series::new("transmittance".into(), &[0.24_f64, 0.68, 0.91, 0.45]);
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot_series(&x, &y, Some("Filter A")).unwrap();
    /// ```
    pub fn plot_series(
        &mut self,
        x: &Series,
        y: &Series,
        label: Option<&str>,
    ) -> Result<&mut Self, PlotatoError> {
        let (xs, x_is_dt) = series_to_f64(x)?;
        let (ys, y_is_dt) = series_to_f64(y)?;
        if xs.len() != ys.len() {
            return Err(CoreError::DataLengthMismatch(format!(
                "plot_series: x length ({}) != y length ({})",
                xs.len(),
                ys.len()
            ))
            .into());
        }
        if x_is_dt {
            self.spec_mut().config.xscale = ScaleKind::DateTime;
        }
        if y_is_dt {
            self.spec_mut().config.yscale = ScaleKind::DateTime;
        }
        self.plot(&xs, &ys, label);
        self.set_xlabel_if_unset(x.name().as_str());
        self.set_ylabel_if_unset(y.name().as_str());
        Ok(self)
    }

    /// Fallible alias for [`AxesHandle::plot_series`].
    ///
    /// # Arguments
    /// - `x`: Horizontal coordinate [`Series`].
    /// - `y`: Vertical value [`Series`] matching `x.len()`.
    /// - `label`: Optional legend label for the line series.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    /// use plotato::polars_core::prelude::*;
    ///
    /// let x = Series::new("t_s".into(), &[0.0_f64, 0.5, 1.0, 1.5]);
    /// let y = Series::new("v_mv".into(), &[0.0_f64, 4.2, 7.1, 8.9]);
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_plot_series(&x, &y, Some("Trace")).unwrap();
    /// ```
    pub fn try_plot_series(
        &mut self,
        x: &Series,
        y: &Series,
        label: Option<&str>,
    ) -> Result<&mut Self, PlotatoError> {
        self.plot_series(x, y, label)
    }

    /// Plot a 2D scatter series directly from two Polars [`Series`].
    ///
    /// Automatically sets `ScaleKind::DateTime` for temporal series and sets `xlabel`/`ylabel`
    /// from non-empty series names if not already set.
    ///
    /// # Arguments
    /// - `x`: Horizontal coordinate [`Series`].
    /// - `y`: Vertical value [`Series`] matching `x.len()`.
    /// - `label`: Optional legend label for the scatter series.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    /// use plotato::polars_core::prelude::*;
    ///
    /// let x = Series::new("pressure_kpa".into(), &[101.0_f64, 145.0, 198.0, 250.0]);
    /// let y = Series::new("density_kg_m3".into(), &[1.22_f64, 1.74, 2.38, 3.01]);
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).scatter_series(&x, &y, Some("Gas Samples")).unwrap();
    /// ```
    pub fn scatter_series(
        &mut self,
        x: &Series,
        y: &Series,
        label: Option<&str>,
    ) -> Result<&mut Self, PlotatoError> {
        let (xs, x_is_dt) = series_to_f64(x)?;
        let (ys, y_is_dt) = series_to_f64(y)?;
        if xs.len() != ys.len() {
            return Err(CoreError::DataLengthMismatch(format!(
                "scatter_series: x length ({}) != y length ({})",
                xs.len(),
                ys.len()
            ))
            .into());
        }
        if x_is_dt {
            self.spec_mut().config.xscale = ScaleKind::DateTime;
        }
        if y_is_dt {
            self.spec_mut().config.yscale = ScaleKind::DateTime;
        }
        self.scatter(&xs, &ys, label);
        self.set_xlabel_if_unset(x.name().as_str());
        self.set_ylabel_if_unset(y.name().as_str());
        Ok(self)
    }

    /// Fallible alias for [`AxesHandle::scatter_series`].
    ///
    /// # Arguments
    /// - `x`: Horizontal coordinate [`Series`].
    /// - `y`: Vertical value [`Series`] matching `x.len()`.
    /// - `label`: Optional legend label for the scatter series.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    /// use plotato::polars_core::prelude::*;
    ///
    /// let x = Series::new("temp_c".into(), &[18.0_f64, 22.0, 26.0, 30.0]);
    /// let y = Series::new("flux".into(), &[2.4_f64, 3.1, 3.9, 4.8]);
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_scatter_series(&x, &y, Some("Runs")).unwrap();
    /// ```
    pub fn try_scatter_series(
        &mut self,
        x: &Series,
        y: &Series,
        label: Option<&str>,
    ) -> Result<&mut Self, PlotatoError> {
        self.scatter_series(x, y, label)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LegendLocation, subplots};
    use polars_core::prelude::NamedFrom;

    #[test]
    fn series_to_f64_handles_all_numeric_dtypes_and_nulls() {
        let s_f64 = Series::new("f64".into(), &[Some(1.5_f64), None, Some(3.25)]);
        let (v, dt) = series_to_f64(&s_f64).unwrap();
        assert!(!dt);
        assert_eq!(v.len(), 3);
        assert_eq!(v[0], 1.5);
        assert!(v[1].is_nan());
        assert_eq!(v[2], 3.25);

        let s_f32 = Series::new("f32".into(), &[Some(2.0_f32), None]);
        let (v, dt) = series_to_f64(&s_f32).unwrap();
        assert!(!dt);
        assert_eq!(v[0], 2.0);
        assert!(v[1].is_nan());

        let s_i64 = Series::new("i64".into(), &[Some(-10_i64), None, Some(42)]);
        let (v, dt) = series_to_f64(&s_i64).unwrap();
        assert!(!dt);
        assert_eq!(v[0], -10.0);
        assert!(v[1].is_nan());
        assert_eq!(v[2], 42.0);

        let s_i32 = Series::new("i32".into(), &[1_i32, 2, 3]);
        assert_eq!(series_to_f64(&s_i32).unwrap(), (vec![1.0, 2.0, 3.0], false));

        let s_i16 = Series::new("i16".into(), &[-5_i16, 7]);
        assert_eq!(series_to_f64(&s_i16).unwrap(), (vec![-5.0, 7.0], false));

        let s_i8 = Series::new("i8".into(), &[-1_i8, 4]);
        assert_eq!(series_to_f64(&s_i8).unwrap(), (vec![-1.0, 4.0], false));

        let s_u64 = Series::new("u64".into(), &[10_u64, 20]);
        assert_eq!(series_to_f64(&s_u64).unwrap(), (vec![10.0, 20.0], false));

        let s_u32 = Series::new("u32".into(), &[3_u32, 6]);
        assert_eq!(series_to_f64(&s_u32).unwrap(), (vec![3.0, 6.0], false));

        let s_u16 = Series::new("u16".into(), &[8_u16, 16]);
        assert_eq!(series_to_f64(&s_u16).unwrap(), (vec![8.0, 16.0], false));

        let s_u8 = Series::new("u8".into(), &[0_u8, 255]);
        assert_eq!(series_to_f64(&s_u8).unwrap(), (vec![0.0, 255.0], false));
    }

    #[test]
    fn series_to_f64_handles_date_and_datetime_units() {
        // 2020-01-01 is day 18262 since 1970-01-01 (1577836800 seconds)
        let days = Series::new("day".into(), &[Some(18262_i32), None, Some(18263)])
            .cast(&DataType::Date)
            .unwrap();
        let (v, is_dt) = series_to_f64(&days).unwrap();
        assert!(is_dt);
        assert_eq!(v[0], 1_577_836_800.0);
        assert!(v[1].is_nan());
        assert_eq!(v[2], 1_577_923_200.0);

        // Milliseconds
        let dt_ms = Series::new("ts_ms".into(), &[1_577_836_800_000_i64])
            .cast(&DataType::Datetime(TimeUnit::Milliseconds, None))
            .unwrap();
        let (v_ms, is_dt_ms) = series_to_f64(&dt_ms).unwrap();
        assert!(is_dt_ms);
        assert_eq!(v_ms, vec![1_577_836_800.0]);

        // Microseconds
        let dt_us = Series::new("ts_us".into(), &[1_577_836_800_500_000_i64])
            .cast(&DataType::Datetime(TimeUnit::Microseconds, None))
            .unwrap();
        let (v_us, is_dt_us) = series_to_f64(&dt_us).unwrap();
        assert!(is_dt_us);
        assert!((v_us[0] - 1_577_836_800.5).abs() < 1e-6);

        // Nanoseconds
        let dt_ns = Series::new("ts_ns".into(), &[1_577_836_800_250_000_000_i64])
            .cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
            .unwrap();
        let (v_ns, is_dt_ns) = series_to_f64(&dt_ns).unwrap();
        assert!(is_dt_ns);
        assert!((v_ns[0] - 1_577_836_800.25).abs() < 1e-6);
    }

    #[test]
    fn series_to_f64_rejects_unsupported_dtypes() {
        let s_str = Series::new("labels".into(), &["a", "b", "c"]);
        let err = series_to_f64(&s_str).unwrap_err();
        assert!(matches!(
            err,
            PlotatoError::UnsupportedPolarsDtype { ref column, .. } if column == "labels"
        ));

        let s_bool = Series::new("flags".into(), &[true, false]);
        assert!(matches!(
            series_to_f64(&s_bool),
            Err(PlotatoError::UnsupportedPolarsDtype { .. })
        ));
    }

    #[test]
    fn numeric_dataframe_plot_scatter_and_null_handling() {
        let df = DataFrame::new(vec![
            Series::new("time_s".into(), &[0.0_f64, 1.0, 2.0, 3.0]).into(),
            Series::new("counts".into(), &[Some(10_i64), None, Some(30), Some(40)]).into(),
        ])
        .unwrap();

        let mut fig = subplots(1, 2);
        fig.axes(0)
            .plot_df(&df, "time_s", "counts", Some("Trace"))
            .unwrap()
            .legend(LegendLocation::UpperLeft);

        // Pre-set xlabel should not be overwritten by auto-labeling
        fig.axes(1)
            .xlabel("Custom X")
            .scatter_df(&df, "time_s", "counts", Some("Points"))
            .unwrap();

        assert_eq!(fig[0].config.xlabel.as_deref(), Some("time_s"));
        assert_eq!(fig[0].config.ylabel.as_deref(), Some("counts"));
        assert_eq!(fig[0].config.xscale, ScaleKind::Linear);
        assert_eq!(fig[1].config.xlabel.as_deref(), Some("Custom X"));
        assert_eq!(fig[1].config.ylabel.as_deref(), Some("counts"));

        match &fig[0].series[0] {
            SeriesSpec::Line { x, y, .. } => {
                assert_eq!(x, &[0.0, 1.0, 2.0, 3.0]);
                assert_eq!(y[0], 10.0);
                assert!(y[1].is_nan());
                assert_eq!(y[2], 30.0);
                assert_eq!(y[3], 40.0);
            }
            other => panic!("expected Line series, got {other:?}"),
        }

        let svg = fig.to_svg().expect("numeric polars SVG export");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("time_s"));
        assert!(svg.contains("counts"));
        assert!(svg.contains("Custom X"));
    }

    #[test]
    fn date_and_datetime_dataframe_auto_datetime_axis_and_svg() {
        let dates = Series::new("date".into(), &[18262_i32, 18263, 18264, 18265])
            .cast(&DataType::Date)
            .unwrap();
        let vals = Series::new("temp_c".into(), &[12.0_f64, 14.5, 13.2, 15.8]);
        let df_date = DataFrame::new(vec![dates.into(), vals.into()]).unwrap();

        let ts_us = Series::new(
            "timestamp".into(),
            &[
                1_700_000_000_000_000_i64,
                1_700_003_600_000_000,
                1_700_007_200_000_000,
            ],
        )
        .cast(&DataType::Datetime(TimeUnit::Microseconds, None))
        .unwrap();
        let load = Series::new("load".into(), &[0.4_f64, 0.7, 0.55]);
        let df_dt = DataFrame::new(vec![ts_us.into(), load.into()]).unwrap();

        let mut fig = subplots(1, 2);
        fig.axes(0)
            .plot_df(&df_date, "date", "temp_c", Some("Daily"))
            .unwrap()
            .xdate_format("%Y-%m-%d", 0)
            .title("Date Series");
        fig.axes(1)
            .scatter_df(&df_dt, "timestamp", "load", Some("Hourly"))
            .unwrap()
            .title("Datetime Series");

        assert_eq!(fig[0].config.xscale, ScaleKind::DateTime);
        assert_eq!(fig[1].config.xscale, ScaleKind::DateTime);
        assert_eq!(fig[0].config.xlabel.as_deref(), Some("date"));
        assert_eq!(fig[1].config.xlabel.as_deref(), Some("timestamp"));

        let svg = fig.to_svg().expect("datetime polars SVG export");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("Date Series"));
        assert!(svg.contains("Datetime Series"));
        assert!(svg.contains("2020-01"));
        assert!(svg.contains(":00"));
    }

    #[test]
    fn categorical_bar_df_and_hist_df_export_svg() {
        let df_bar = DataFrame::new(vec![
            Series::new("region".into(), &["North", "South", "East", "West"]).into(),
            Series::new("sales".into(), &[42.0_f64, 58.5, 31.0, 49.0]).into(),
        ])
        .unwrap();

        let df_hist = DataFrame::new(vec![
            Series::new(
                "latency_ms".into(),
                &[
                    12.0_f64, 15.0, 14.0, 19.0, 22.0, 18.0, 16.0, 25.0, 13.0, 17.0,
                ],
            )
            .into(),
        ])
        .unwrap();

        let mut fig = subplots(1, 2);
        fig.axes(0)
            .bar_df(&df_bar, "region", "sales", Some("Q1"))
            .unwrap()
            .title("Regional Sales");
        fig.axes(1)
            .hist_df(&df_hist, "latency_ms", 5, Some("Requests"))
            .unwrap()
            .title("Latency");

        match &fig[0].series[0] {
            SeriesSpec::Bar {
                positions,
                heights,
                category_labels,
                ..
            } => {
                assert_eq!(positions, &[0.0, 1.0, 2.0, 3.0]);
                assert_eq!(heights, &[42.0, 58.5, 31.0, 49.0]);
                assert_eq!(
                    category_labels.as_deref(),
                    Some(
                        &[
                            "North".to_string(),
                            "South".to_string(),
                            "East".to_string(),
                            "West".to_string()
                        ][..]
                    )
                );
            }
            other => panic!("expected Bar series, got {other:?}"),
        }

        assert_eq!(fig[0].config.xlabel.as_deref(), Some("region"));
        assert_eq!(fig[0].config.ylabel.as_deref(), Some("sales"));
        assert_eq!(fig[1].config.xlabel.as_deref(), Some("latency_ms"));

        let svg = fig.to_svg().expect("bar_df and hist_df SVG export");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("North"));
        assert!(svg.contains("West"));
        assert!(svg.contains("Regional Sales"));
        assert!(svg.contains("Latency"));
    }

    #[test]
    fn plot_series_scatter_series_and_error_cases() {
        let sx = Series::new("step".into(), &[1_i32, 2, 3, 4]);
        let sy = Series::new("loss".into(), &[0.9_f64, 0.6, 0.35, 0.2]);
        let short_y = Series::new("short".into(), &[0.9_f64, 0.6]);
        let bad_x = Series::new("names".into(), &["a", "b", "c", "d"]);

        let mut fig = subplots(1, 2);
        fig.axes(0)
            .plot_series(&sx, &sy, Some("Train"))
            .unwrap()
            .try_scatter_series(&sx, &sy, Some("Checkpoints"))
            .unwrap();

        assert_eq!(fig[0].config.xlabel.as_deref(), Some("step"));
        assert_eq!(fig[0].config.ylabel.as_deref(), Some("loss"));
        assert_eq!(fig[0].series.len(), 2);

        // Length mismatch returns CoreError::DataLengthMismatch
        assert!(matches!(
            fig.axes(1).plot_series(&sx, &short_y, None),
            Err(PlotatoError::Core(CoreError::DataLengthMismatch(_)))
        ));

        // Non-numeric Series returns UnsupportedPolarsDtype
        assert!(matches!(
            fig.axes(1).plot_series(&bad_x, &sy, None),
            Err(PlotatoError::UnsupportedPolarsDtype { ref column, .. }) if column == "names"
        ));

        // Missing column in DataFrame returns PlotatoError::Polars
        let df = DataFrame::new(vec![sx.into(), sy.into()]).unwrap();
        assert!(matches!(
            fig.axes(1).try_plot_df(&df, "missing", "loss", None),
            Err(PlotatoError::Polars(_))
        ));
    }
}
