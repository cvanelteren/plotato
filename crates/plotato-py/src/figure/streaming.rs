//! PyO3 streaming telemetry bindings on [`FigureHandle`].

use super::FigureHandle;
use super::helpers::prelude::*;
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use plotato_core::{
    AutoscaleY, DEFAULT_STREAM_MAX_POINTS, DEFAULT_Y_HYSTERESIS, DEFAULT_Y_PAD_FRAC,
    DownsampleMethod, StreamChannelConfig, StreamConfig, TextMode, parse_stream_color,
};
use plotato_layout::solve_layout_with_text_mode;

#[inline]
fn native_fallback_text_mode(mode: TextMode) -> TextMode {
    match mode {
        TextMode::Typst => TextMode::Plain,
        other => other,
    }
}

impl FigureHandle {
    fn ensure_stream_layout(&mut self, target_points: Option<usize>) -> PyResult<()> {
        if self.streams.is_dirty() {
            let report = self
                .streams
                .sync_into_spec(&mut self.spec, target_points)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            if report.layout_dirty {
                self.cached_stream_layout = None;
            }
        }
        if self.cached_stream_layout.is_none() {
            let mode = native_fallback_text_mode(self.spec.text_mode);
            let layout = solve_layout_with_text_mode(&self.spec, mode)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            self.cached_stream_layout = Some(layout);
            self.stream_layout_solves = self.stream_layout_solves.wrapping_add(1);
        }
        Ok(())
    }
}
#[pymethods]
impl FigureHandle {
    #[pyo3(signature = (
        axes_id,
        capacity = 4096,
        window = None,
        channels = 1,
        labels = None,
        colors = None,
        linewidth = None,
        linestyle = None,
        alpha = 1.0,
        autoscale_y = true,
        y_pad = 0.08,
        y_hysteresis = 0.2,
        ylim = None,
        downsample = Some("minmax"),
        max_points = 2048
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn register_stream(
        &mut self,
        axes_id: usize,
        capacity: usize,
        window: Option<f64>,
        channels: usize,
        labels: Option<Vec<Option<String>>>,
        colors: Option<Vec<Option<String>>>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: f64,
        autoscale_y: bool,
        y_pad: f64,
        y_hysteresis: f64,
        ylim: Option<(f64, f64)>,
        downsample: Option<&str>,
        max_points: usize,
    ) -> PyResult<u64> {
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(PyValueError::new_err(format!(
                "alpha must be finite and in [0.0, 1.0], got {alpha}"
            )));
        }
        if let Some(lw) = linewidth
            && (!lw.is_finite() || lw <= 0.0)
        {
            return Err(PyValueError::new_err(format!(
                "linewidth must be positive and finite, got {lw}"
            )));
        }
        let n_channels = channels
            .max(labels.as_ref().map_or(0, Vec::len))
            .max(colors.as_ref().map_or(0, Vec::len))
            .max(1);
        let parsed_ls = match linestyle {
            Some(ls) if !ls.trim().is_empty() => parse_linestyle(ls)?,
            _ => LineStyle::Solid,
        };
        let ds_method = match downsample {
            Some(name) if !name.trim().is_empty() => DownsampleMethod::from_name(name)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            _ => DownsampleMethod::MinMax,
        };
        let budget = if max_points == 0 {
            DEFAULT_STREAM_MAX_POINTS
        } else {
            max_points
        };

        let y_policy = if let Some((lo, hi)) = ylim {
            AutoscaleY::Fixed(lo, hi)
        } else if !autoscale_y {
            let existing = self
                .spec
                .axes_ref(axes_id)
                .and_then(|ax| ax.config.ylim)
                .unwrap_or((-1.0, 1.0));
            AutoscaleY::Fixed(existing.0, existing.1)
        } else {
            AutoscaleY::Auto {
                pad_frac: if y_pad.is_finite() {
                    y_pad.max(0.0)
                } else {
                    DEFAULT_Y_PAD_FRAC
                },
                hysteresis: if y_hysteresis.is_finite() {
                    y_hysteresis.clamp(0.0, 0.99)
                } else {
                    DEFAULT_Y_HYSTERESIS
                },
            }
        };

        let mut ch_configs = Vec::with_capacity(n_channels);
        for idx in 0..n_channels {
            let lbl = labels
                .as_ref()
                .and_then(|v| v.get(idx))
                .and_then(|o| o.clone());
            let col_str = colors
                .as_ref()
                .and_then(|v| v.get(idx))
                .and_then(|o| o.as_deref());
            let parsed_col = parse_stream_color(&self.spec, axes_id, col_str)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            ch_configs.push(StreamChannelConfig {
                label: lbl,
                color: parsed_col,
                linewidth,
                linestyle: parsed_ls,
                alpha: alpha as f32,
            });
        }

        let cfg = StreamConfig {
            capacity,
            window_width: window,
            autoscale_y: y_policy,
            downsample: ds_method,
            max_points: budget,
            channels: ch_configs,
        };

        let id = self
            .streams
            .register_stream(&mut self.spec, axes_id, cfg)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.cached_stream_layout = None;
        Ok(id)
    }

    pub fn stream_push(&mut self, stream_id: u64, x: f64, y: f64) -> PyResult<()> {
        self.streams
            .push(stream_id, x, y)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    pub fn stream_push_multi(
        &mut self,
        stream_id: u64,
        x: f64,
        ys: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let ys_borrowed = borrow_1d_f64(ys)?;
        self.streams
            .push_multi(stream_id, x, ys_borrowed.as_slice())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    pub fn stream_push_batch(
        &mut self,
        stream_id: u64,
        xs: &Bound<'_, PyAny>,
        ys: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let xs_b = borrow_1d_f64(xs)?;
        let ys_b = borrow_1d_f64(ys)?;
        self.streams
            .push_batch(stream_id, xs_b.as_slice(), ys_b.as_slice())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    pub fn stream_push_batch_multi(
        &mut self,
        stream_id: u64,
        xs: &Bound<'_, PyAny>,
        ys: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let xs_b = borrow_1d_f64(xs)?;
        let x_slice = xs_b.as_slice();
        let n_samples = x_slice.len();
        let n_channels = self
            .streams
            .get(stream_id)
            .ok_or_else(|| PyValueError::new_err(format!("unknown stream id {stream_id}")))?
            .channel_count();

        // Fast zero-copy path for C-contiguous 2D float64 NumPy array of shape (n_channels, n_samples).
        if let Ok(arr2) = ys.extract::<PyReadonlyArray2<'_, f64>>() {
            let view = arr2.as_array();
            let (nrows, ncols) = view.dim();
            if nrows == n_channels && ncols == n_samples {
                if arr2.is_c_contiguous()
                    && let Ok(flat) = arr2.as_slice()
                {
                    let mut row_slices: Vec<&[f64]> = Vec::with_capacity(n_channels);
                    for c in 0..n_channels {
                        row_slices.push(&flat[c * n_samples..(c + 1) * n_samples]);
                    }
                    return self
                        .streams
                        .push_batch_multi(stream_id, x_slice, &row_slices)
                        .map_err(|e| PyValueError::new_err(e.to_string()));
                }
                let owned: Vec<Vec<f64>> = (0..n_channels)
                    .map(|c| view.row(c).iter().copied().collect())
                    .collect();
                let refs: Vec<&[f64]> = owned.iter().map(Vec::as_slice).collect();
                return self
                    .streams
                    .push_batch_multi(stream_id, x_slice, &refs)
                    .map_err(|e| PyValueError::new_err(e.to_string()));
            }
            if nrows == n_samples && ncols == n_channels {
                let owned: Vec<Vec<f64>> = (0..n_channels)
                    .map(|c| view.column(c).iter().copied().collect())
                    .collect();
                let refs: Vec<&[f64]> = owned.iter().map(Vec::as_slice).collect();
                return self
                    .streams
                    .push_batch_multi(stream_id, x_slice, &refs)
                    .map_err(|e| PyValueError::new_err(e.to_string()));
            }
            return Err(PyValueError::new_err(format!(
                "expected 2D array of shape ({n_channels}, {n_samples}) or ({n_samples}, {n_channels}), got ({nrows}, {ncols})"
            )));
        }

        // General 2D array or sequence of per-channel 1D arrays.
        if let Ok(seq) = ys.cast::<PySequence>() {
            let seq_len = seq.len()?;
            if seq_len == n_channels {
                let mut borrowed = Vec::with_capacity(n_channels);
                for idx in 0..n_channels {
                    let item = seq.get_item(idx)?;
                    borrowed.push(borrow_1d_f64(&item)?);
                }
                let refs: Vec<&[f64]> = borrowed.iter().map(|b| b.as_slice()).collect();
                return self
                    .streams
                    .push_batch_multi(stream_id, x_slice, &refs)
                    .map_err(|e| PyValueError::new_err(e.to_string()));
            }
        }

        let (flat, nrows, ncols) = extract_2d_f64(ys)?;
        if nrows == n_channels && ncols == n_samples {
            let mut row_slices: Vec<&[f64]> = Vec::with_capacity(n_channels);
            for c in 0..n_channels {
                row_slices.push(&flat[c * n_samples..(c + 1) * n_samples]);
            }
            return self
                .streams
                .push_batch_multi(stream_id, x_slice, &row_slices)
                .map_err(|e| PyValueError::new_err(e.to_string()));
        }
        if nrows == n_samples && ncols == n_channels {
            let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(n_samples); n_channels];
            for r in 0..n_samples {
                for c in 0..n_channels {
                    cols[c].push(flat[r * n_channels + c]);
                }
            }
            let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
            return self
                .streams
                .push_batch_multi(stream_id, x_slice, &refs)
                .map_err(|e| PyValueError::new_err(e.to_string()));
        }
        Err(PyValueError::new_err(format!(
            "expected multi-channel batch of shape ({n_channels}, {n_samples}) or ({n_samples}, {n_channels}), got ({nrows}, {ncols})"
        )))
    }

    pub fn stream_clear(&mut self, stream_id: u64) -> PyResult<()> {
        self.streams
            .clear_stream(stream_id)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.cached_stream_layout = None;
        Ok(())
    }

    pub fn stream_len(&self, stream_id: u64) -> PyResult<usize> {
        self.streams
            .get(stream_id)
            .map(|s| s.len())
            .ok_or_else(|| PyValueError::new_err(format!("unknown stream id {stream_id}")))
    }

    pub fn stream_capacity(&self, stream_id: u64) -> PyResult<usize> {
        self.streams
            .get(stream_id)
            .map(|s| s.capacity())
            .ok_or_else(|| PyValueError::new_err(format!("unknown stream id {stream_id}")))
    }

    pub fn stream_channel_count(&self, stream_id: u64) -> PyResult<usize> {
        self.streams
            .get(stream_id)
            .map(|s| s.channel_count())
            .ok_or_else(|| PyValueError::new_err(format!("unknown stream id {stream_id}")))
    }

    pub fn stream_generation(&self, stream_id: u64) -> PyResult<u64> {
        self.streams
            .get(stream_id)
            .map(|s| s.generation())
            .ok_or_else(|| PyValueError::new_err(format!("unknown stream id {stream_id}")))
    }

    pub fn stream_total_pushed(&self, stream_id: u64) -> PyResult<u64> {
        self.streams
            .get(stream_id)
            .map(|s| s.total_pushed())
            .ok_or_else(|| PyValueError::new_err(format!("unknown stream id {stream_id}")))
    }

    #[allow(clippy::type_complexity)]
    pub fn stream_window_bounds(
        &mut self,
        stream_id: u64,
    ) -> PyResult<Option<((f64, f64), (f64, f64))>> {
        let s = self
            .streams
            .get_mut(stream_id)
            .ok_or_else(|| PyValueError::new_err(format!("unknown stream id {stream_id}")))?;
        Ok(s.window_bounds().map(|b| (b.xlim, b.ylim)))
    }

    #[pyo3(signature = (target_points = None))]
    pub fn stream_sync(&mut self, target_points: Option<usize>) -> PyResult<(bool, bool, u64)> {
        let report = self
            .streams
            .sync_into_spec(&mut self.spec, target_points)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if report.layout_dirty {
            self.cached_stream_layout = None;
        }
        Ok((report.any_updated, report.layout_dirty, report.generation))
    }

    #[pyo3(signature = (target_points = None))]
    pub fn stream_frame_delta_json(&mut self, target_points: Option<usize>) -> PyResult<String> {
        let batch = self
            .streams
            .take_frame_deltas(&mut self.spec, target_points)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if batch.layout_dirty {
            self.cached_stream_layout = None;
        }
        batch
            .to_json()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature = (dpi = None, target_points = None))]
    pub fn stream_render_rgba<'py>(
        &mut self,
        py: Python<'py>,
        dpi: Option<f64>,
        target_points: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let eff_dpi = dpi.unwrap_or(self.spec.dpi);
        if !eff_dpi.is_finite() || eff_dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        self.ensure_stream_layout(target_points)?;
        let spec = &self.spec;
        let layout = self.cached_stream_layout.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("cached stream layout was not populated after sync")
        })?;
        let img = py
            .detach(|| {
                plotato_render_wgpu::render_rgba_cpu_with_layout(spec, layout, eff_dpi)
                    .map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        let arr1 = PyArray1::from_vec(py, img.pixels);
        arr1.reshape([img.height as usize, img.width as usize, 4])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature = (dpi = None, target_points = None))]
    pub fn stream_render_png(
        &mut self,
        py: Python<'_>,
        dpi: Option<f64>,
        target_points: Option<usize>,
    ) -> PyResult<Py<PyBytes>> {
        let eff_dpi = dpi.unwrap_or(self.spec.dpi);
        if !eff_dpi.is_finite() || eff_dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        self.ensure_stream_layout(target_points)?;
        let spec = &self.spec;
        let layout = self.cached_stream_layout.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("cached stream layout was not populated after sync")
        })?;
        let bytes = py
            .detach(|| {
                plotato_render_wgpu::render_png_cpu_with_layout(spec, layout, eff_dpi)
                    .map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyBytes::new(py, &bytes).unbind())
    }

    #[pyo3(signature = (target_points = None))]
    pub fn stream_render_svg(
        &mut self,
        py: Python<'_>,
        target_points: Option<usize>,
    ) -> PyResult<String> {
        self.ensure_stream_layout(target_points)?;
        let spec = &self.spec;
        let layout = self.cached_stream_layout.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("cached stream layout was not populated after sync")
        })?;
        py.detach(|| {
            plotato_export_svg::render_svg_with_layout(spec, layout).map_err(|e| e.to_string())
        })
        .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (stream_id, target_points = None))]
    pub fn stream_snapshot_data(
        &mut self,
        stream_id: u64,
        target_points: Option<usize>,
    ) -> PyResult<(Vec<f64>, Vec<Vec<f64>>)> {
        let s = self
            .streams
            .get_mut(stream_id)
            .ok_or_else(|| PyValueError::new_err(format!("unknown stream id {stream_id}")))?;
        if s.is_empty() {
            return Ok((Vec::new(), vec![Vec::new(); s.channel_count()]));
        }
        let _ = s.prepare_frame(target_points);
        let x = s
            .channels()
            .first()
            .map(|c| c.prepared_x().to_vec())
            .unwrap_or_default();
        let ys = s
            .channels()
            .iter()
            .map(|c| c.prepared_y().to_vec())
            .collect();
        Ok((x, ys))
    }

    pub fn stream_layout_solve_count(&self) -> u64 {
        self.stream_layout_solves
    }

    pub fn stream_invalidate_layout(&mut self) {
        self.cached_stream_layout = None;
    }
}
