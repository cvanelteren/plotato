//! Generic binary-buffer [`LayerSpec`] PyO3 entrypoint on [`FigureHandle`].
//!
//! Large numeric arrays (positions, indices, volumes, image cubes) cross from Python as raw
//! byte buffers (`bytes`, `bytearray`, `memoryview`, or C-contiguous `numpy.ndarray`) and
//! never pass through JSON.

use plotato_core::{LayerSpec, SeriesSpec};
use pyo3::exceptions::PyTypeError;
use pyo3::types::{PyByteArray, PyBytes, PyDict};

use super::FigureHandle;
use super::helpers::prelude::*;

fn extract_buffer_bytes(val: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(b) = val.cast::<PyBytes>() {
        return Ok(b.as_bytes().to_vec());
    }
    if let Ok(ba) = val.cast::<PyByteArray>() {
        return Ok(ba.to_vec());
    }
    if let Ok(raw) = val.call_method0("tobytes")
        && let Ok(b) = raw.cast::<PyBytes>()
    {
        return Ok(b.as_bytes().to_vec());
    }
    // Support any Python buffer-protocol object (memoryview, array.array, numpy.ndarray)
    // while remaining fully compatible with abi3-py310.
    let py = val.py();
    if let Ok(builtins) = py.import("builtins")
        && let Ok(mv) = builtins.getattr("memoryview")?.call1((val,))
        && let Ok(raw) = mv.call_method0("tobytes")
        && let Ok(b) = raw.cast::<PyBytes>()
    {
        return Ok(b.as_bytes().to_vec());
    }
    Err(PyTypeError::new_err(
        "layer buffer values must be bytes, bytearray, memoryview, or buffer-protocol arrays",
    ))
}

#[pymethods]
impl FigureHandle {
    /// Attach a 3D or multidimensional [`LayerSpec`] decoded from JSON metadata and named
    /// raw little-endian binary buffers, returning the new series index on `axes_id`.
    pub fn add_layer(
        &mut self,
        axes_id: usize,
        meta_json: &str,
        buffers: &Bound<'_, PyDict>,
    ) -> PyResult<usize> {
        let mut owned: Vec<(String, Vec<u8>)> = Vec::with_capacity(buffers.len());
        for (k, v) in buffers.iter() {
            let name: String = k.extract()?;
            let bytes = extract_buffer_bytes(&v)?;
            owned.push((name, bytes));
        }
        let borrowed: Vec<(&str, &[u8])> = owned
            .iter()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
            .collect();
        let layer = LayerSpec::from_meta_and_buffers(meta_json, &borrowed)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let ax = self.axes_mut(axes_id)?;
        let idx = ax.series.len();
        ax.series.push(SeriesSpec::Layer(Box::new(layer)));
        Ok(idx)
    }
}
