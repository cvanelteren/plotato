use std::collections::BTreeMap;

use plotato_style::{Color, parse_color_with_cycle};

use crate::CoreError;
use crate::spec::{FigureSpec, SeriesSpec};

use super::ring::bounds_close;
use super::{StreamConfig, StreamDeltaBatch, StreamSeries};

/// Per-axes dirty and generation tracking inside a [`StreamRegistry`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AxesStreamState {
    pub data_generation: u64,
    pub layout_generation: u64,
    pub dirty: bool,
    pub layout_dirty: bool,
}

/// Summary returned by [`StreamRegistry::sync_into_spec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistrySyncReport {
    pub any_updated: bool,
    pub layout_dirty: bool,
    pub updated_axes: Vec<usize>,
    pub layout_dirty_axes: Vec<usize>,
    pub generation: u64,
}

type AxisBounds2D = ((f64, f64), (f64, f64));

/// Registry managing all active [`StreamSeries`] bound to a figure with per-axes dirty tracking.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StreamRegistry {
    streams: Vec<StreamSeries>,
    next_stream_id: u64,
    global_generation: u64,
    axes_state: BTreeMap<usize, AxesStreamState>,
    applied_axes_bounds: BTreeMap<usize, AxisBounds2D>,
}
impl StreamRegistry {
    /// Create an empty [`StreamRegistry`].
    pub fn new() -> Self {
        Self {
            streams: Vec::new(),
            next_stream_id: 1,
            global_generation: 0,
            axes_state: BTreeMap::new(),
            applied_axes_bounds: BTreeMap::new(),
        }
    }

    /// Number of registered streams.
    #[inline]
    pub fn len(&self) -> usize {
        self.streams.len()
    }

    /// Returns `true` if no streams are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.streams.is_empty()
    }

    /// Monotonic global mutation counter across all registered streams.
    #[inline]
    pub fn global_generation(&self) -> u64 {
        self.global_generation
    }

    /// Returns `true` if any registered stream has un-synced mutations.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.streams.iter().any(StreamSeries::is_dirty)
    }

    /// Return the sorted list of axes IDs that currently have dirty streams.
    pub fn dirty_axes(&self) -> Vec<usize> {
        self.axes_state
            .iter()
            .filter_map(|(&aid, st)| st.dirty.then_some(aid))
            .collect()
    }

    /// Return per-axes generation/dirty state, if any streams are attached to `axes_id`.
    #[inline]
    pub fn axes_state(&self, axes_id: usize) -> Option<AxesStreamState> {
        self.axes_state.get(&axes_id).copied()
    }

    /// Register a new stream on `axes_id`, attaching pre-allocated `SeriesSpec::Line` entries
    /// to `spec` and returning its unique `stream_id`.
    pub fn register_stream(
        &mut self,
        spec: &mut FigureSpec,
        axes_id: usize,
        config: StreamConfig,
    ) -> Result<u64, CoreError> {
        let id = self.next_stream_id;
        let mut stream = StreamSeries::try_new(id, axes_id, config)?;
        stream.attach_to_spec(spec)?;
        self.next_stream_id = self.next_stream_id.wrapping_add(1).max(1);
        self.streams.push(stream);
        let st = self.axes_state.entry(axes_id).or_default();
        st.layout_dirty = true;
        st.layout_generation = st.layout_generation.wrapping_add(1);
        self.global_generation = self.global_generation.wrapping_add(1);
        Ok(id)
    }

    /// Borrow a registered stream by `stream_id`.
    #[inline]
    pub fn get(&self, stream_id: u64) -> Option<&StreamSeries> {
        self.streams.iter().find(|s| s.id == stream_id)
    }

    /// Mutably borrow a registered stream by `stream_id`.
    #[inline]
    pub fn get_mut(&mut self, stream_id: u64) -> Option<&mut StreamSeries> {
        self.streams.iter_mut().find(|s| s.id == stream_id)
    }

    fn mark_axes_dirty(&mut self, axes_id: usize) {
        self.global_generation = self.global_generation.wrapping_add(1);
        let st = self.axes_state.entry(axes_id).or_default();
        st.data_generation = st.data_generation.wrapping_add(1);
        st.dirty = true;
    }

    /// Push a single `(x, y)` sample to a single-channel stream.
    #[inline]
    pub fn push(&mut self, stream_id: u64, x: f64, y: f64) -> Result<(), CoreError> {
        let axes_id = {
            let s = self
                .get_mut(stream_id)
                .ok_or_else(|| CoreError::InvalidSpec(format!("unknown stream id {stream_id}")))?;
            s.push(x, y)?;
            s.axes_id
        };
        self.mark_axes_dirty(axes_id);
        Ok(())
    }

    /// Push one multi-channel sample `(x, ys)` to a stream.
    #[inline]
    pub fn push_multi(&mut self, stream_id: u64, x: f64, ys: &[f64]) -> Result<(), CoreError> {
        let axes_id = {
            let s = self
                .get_mut(stream_id)
                .ok_or_else(|| CoreError::InvalidSpec(format!("unknown stream id {stream_id}")))?;
            s.push_multi(x, ys)?;
            s.axes_id
        };
        self.mark_axes_dirty(axes_id);
        Ok(())
    }

    /// Push a batch of `(xs, ys)` samples to a single-channel stream.
    #[inline]
    pub fn push_batch(&mut self, stream_id: u64, xs: &[f64], ys: &[f64]) -> Result<(), CoreError> {
        let axes_id = {
            let s = self
                .get_mut(stream_id)
                .ok_or_else(|| CoreError::InvalidSpec(format!("unknown stream id {stream_id}")))?;
            s.push_batch(xs, ys)?;
            s.axes_id
        };
        if !xs.is_empty() {
            self.mark_axes_dirty(axes_id);
        }
        Ok(())
    }

    /// Push synchronized channel batches to a multi-channel stream.
    #[inline]
    pub fn push_batch_multi(
        &mut self,
        stream_id: u64,
        xs: &[f64],
        channels_ys: &[&[f64]],
    ) -> Result<(), CoreError> {
        let axes_id = {
            let s = self
                .get_mut(stream_id)
                .ok_or_else(|| CoreError::InvalidSpec(format!("unknown stream id {stream_id}")))?;
            s.push_batch_multi(xs, channels_ys)?;
            s.axes_id
        };
        if !xs.is_empty() {
            self.mark_axes_dirty(axes_id);
        }
        Ok(())
    }

    /// Clear a registered stream.
    pub fn clear_stream(&mut self, stream_id: u64) -> Result<(), CoreError> {
        let axes_id = {
            let s = self
                .get_mut(stream_id)
                .ok_or_else(|| CoreError::InvalidSpec(format!("unknown stream id {stream_id}")))?;
            s.clear();
            s.axes_id
        };
        self.mark_axes_dirty(axes_id);
        if let Some(st) = self.axes_state.get_mut(&axes_id) {
            st.layout_dirty = true;
            st.layout_generation = st.layout_generation.wrapping_add(1);
        }
        self.applied_axes_bounds.remove(&axes_id);
        Ok(())
    }

    /// Sync all dirty streams into `spec` in-place, skipping untouched streams and untouched axes.
    ///
    /// When multiple streams share an axes, their bounds are merged cleanly so every stream
    /// remains visible.
    pub fn sync_into_spec(
        &mut self,
        spec: &mut FigureSpec,
        target_points: Option<usize>,
    ) -> Result<RegistrySyncReport, CoreError> {
        let mut updated_axes: Vec<usize> = Vec::new();
        let mut layout_dirty_axes: Vec<usize> = Vec::new();

        for s in &mut self.streams {
            if !s.is_dirty() {
                continue;
            }
            let _ = s.prepare_frame(target_points);
            let ax = spec
                .axes_mut(s.axes_id)
                .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes id {}", s.axes_id)))?;
            for ch in &s.channels {
                if let Some(s_idx) = ch.series_idx
                    && let Some(SeriesSpec::Line { x, y, .. }) = ax.series.get_mut(s_idx)
                {
                    x.clear();
                    x.extend_from_slice(&ch.scratch_x);
                    y.clear();
                    y.extend_from_slice(&ch.scratch_y);
                }
            }
            s.rendered_generation = s.generation;
            s.bounds_dirty = false;
            if !updated_axes.contains(&s.axes_id) {
                updated_axes.push(s.axes_id);
            }
        }

        // Merge window bounds per updated axes across all streams on that axes.
        for &aid in &updated_axes {
            let mut merged_x: Option<(f64, f64)> = None;
            let mut merged_y: Option<(f64, f64)> = None;
            for s in self.streams.iter().filter(|s| s.axes_id == aid) {
                if let Some(b) = s.last_bounds {
                    merged_x = Some(match merged_x {
                        Some((a, c)) => (a.min(b.xlim.0), c.max(b.xlim.1)),
                        None => b.xlim,
                    });
                    merged_y = Some(match merged_y {
                        Some((a, c)) => (a.min(b.ylim.0), c.max(b.ylim.1)),
                        None => b.ylim,
                    });
                }
            }

            let mut axes_layout_changed = self
                .axes_state
                .get(&aid)
                .map(|st| st.layout_dirty)
                .unwrap_or(false);

            if let (Some(xlim), Some(ylim)) = (merged_x, merged_y) {
                let prev = self.applied_axes_bounds.get(&aid).copied();
                let changed = match prev {
                    Some((px, py)) => !bounds_close(px, xlim) || !bounds_close(py, ylim),
                    None => true,
                };
                if changed {
                    axes_layout_changed = true;
                    self.applied_axes_bounds.insert(aid, (xlim, ylim));
                }
                if let Some(ax) = spec.axes_mut(aid) {
                    ax.config.xlim = Some(xlim);
                    ax.config.ylim = Some(ylim);
                }
            }

            if let Some(st) = self.axes_state.get_mut(&aid) {
                st.dirty = false;
                st.layout_dirty = false;
                if axes_layout_changed {
                    st.layout_generation = st.layout_generation.wrapping_add(1);
                }
            }
            if axes_layout_changed {
                layout_dirty_axes.push(aid);
            }
        }

        updated_axes.sort_unstable();
        layout_dirty_axes.sort_unstable();

        Ok(RegistrySyncReport {
            any_updated: !updated_axes.is_empty(),
            layout_dirty: !layout_dirty_axes.is_empty(),
            updated_axes,
            layout_dirty_axes,
            generation: self.global_generation,
        })
    }

    /// Sync dirty streams into `spec` and return a compact incremental [`StreamDeltaBatch`]
    /// containing only the streams whose data changed since the previous sync.
    pub fn take_frame_deltas(
        &mut self,
        spec: &mut FigureSpec,
        target_points: Option<usize>,
    ) -> Result<StreamDeltaBatch, CoreError> {
        let dirty_ids: Vec<u64> = self
            .streams
            .iter()
            .filter(|s| s.is_dirty())
            .map(|s| s.id)
            .collect();
        let report = self.sync_into_spec(spec, target_points)?;
        let mut deltas = Vec::with_capacity(dirty_ids.len());
        for sid in dirty_ids {
            if let Some(s) = self.get(sid) {
                let ax_layout_dirty = report.layout_dirty_axes.contains(&s.axes_id);
                let mut delta = s.build_frame_delta(ax_layout_dirty);
                if let Some(&(xlim, ylim)) = self.applied_axes_bounds.get(&s.axes_id) {
                    delta.xlim = Some(xlim);
                    delta.ylim = Some(ylim);
                }
                deltas.push(delta);
            }
        }
        Ok(StreamDeltaBatch {
            protocol_version: 1,
            generation: report.generation,
            layout_dirty: report.layout_dirty,
            streams: deltas,
        })
    }
}

/// Parse an optional color string against a figure's theme/axes color cycle.
pub fn parse_stream_color(
    spec: &FigureSpec,
    axes_id: usize,
    color_str: Option<&str>,
) -> Result<Option<Color>, CoreError> {
    let Some(s) = color_str else {
        return Ok(None);
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let theme = spec.effective_theme_cow();
    let cycle = spec
        .axes_ref(axes_id)
        .and_then(|ax| ax.config.cycle.as_ref())
        .unwrap_or(&theme.cycle);
    let color = parse_color_with_cycle(trimmed, cycle)?;
    Ok(Some(color))
}
