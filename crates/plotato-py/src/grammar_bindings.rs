//! PyO3 bindings for the Rust-native Arrow declarative grammar & `FacetGrid` engine.
//!
//! Supports zero-copy/direct Arrow C Stream ingestion (`__arrow_c_stream__` on
//! PyArrow, Polars, DuckDB, and Arrow-backed DataFrames) as well as typed NumPy
//! / Python column dict extraction.

use std::ffi::CStr;

use numpy::PyReadonlyArray1;
use plotato_grammar::{ArrowArrayStream, Column, Table, compile_grammar_json};
use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::FigureHandle;

const ARROW_STREAM_CAPSULE_NAME: &CStr = c"arrow_array_stream";

/// Try to ingest a Python tabular object via the Apache Arrow PyCapsule C Stream protocol
/// (`obj.__arrow_c_stream__()`). Returns `Ok(Some(Table))` when supported, `Ok(None)` when
/// the object does not expose `__arrow_c_stream__` or fails to produce a valid capsule, and
/// propagates the Arrow error once a valid `'arrow_array_stream'` capsule has been obtained.
fn try_table_from_arrow_c_stream(obj: &Bound<'_, PyAny>) -> PyResult<Option<Table>> {
    let has_stream = obj.hasattr("__arrow_c_stream__")?;
    if !has_stream {
        return Ok(None);
    }
    let capsule = match obj.call_method0("__arrow_c_stream__") {
        Ok(cap) => cap,
        Err(_) => return Ok(None),
    };
    let raw_ptr = capsule.as_ptr();
    let is_valid =
        unsafe { ffi::PyCapsule_IsValid(raw_ptr, ARROW_STREAM_CAPSULE_NAME.as_ptr()) != 0 };
    if !is_valid {
        return Ok(None);
    }
    let stream_ptr = unsafe {
        ffi::PyCapsule_GetPointer(raw_ptr, ARROW_STREAM_CAPSULE_NAME.as_ptr())
            as *mut ArrowArrayStream
    };
    if stream_ptr.is_null() {
        return Ok(None);
    }
    unsafe { Table::from_arrow_c_stream(stream_ptr) }
        .map(Some)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn extract_column_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Column> {
    // Fast paths for contiguous/readable 1D NumPy arrays.
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let vals = if let Some(slice) = arr.as_slice().ok() {
            slice.to_vec()
        } else {
            arr.as_array().iter().copied().collect()
        };
        return Ok(Column::from_f64(vals));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        let vals: Vec<f64> = arr.as_array().iter().map(|&v| f64::from(v)).collect();
        return Ok(Column::from_f64(vals));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let vals = if let Some(slice) = arr.as_slice().ok() {
            slice.to_vec()
        } else {
            arr.as_array().iter().copied().collect()
        };
        return Ok(Column::from_i64(vals));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        let vals: Vec<i64> = arr.as_array().iter().map(|&v| i64::from(v)).collect();
        return Ok(Column::from_i64(vals));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i16>>() {
        let vals: Vec<i64> = arr.as_array().iter().map(|&v| i64::from(v)).collect();
        return Ok(Column::from_i64(vals));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i8>>() {
        let vals: Vec<i64> = arr.as_array().iter().map(|&v| i64::from(v)).collect();
        return Ok(Column::from_i64(vals));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u64>>() {
        let vals: Vec<f64> = arr.as_array().iter().map(|&v| v as f64).collect();
        return Ok(Column::from_f64(vals));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u32>>() {
        let vals: Vec<f64> = arr.as_array().iter().map(|&v| f64::from(v)).collect();
        return Ok(Column::from_f64(vals));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u16>>() {
        let vals: Vec<f64> = arr.as_array().iter().map(|&v| f64::from(v)).collect();
        return Ok(Column::from_f64(vals));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u8>>() {
        let vals: Vec<f64> = arr.as_array().iter().map(|&v| f64::from(v)).collect();
        return Ok(Column::from_f64(vals));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, bool>>() {
        let vals: Vec<Option<bool>> = arr.as_array().iter().map(|&b| Some(b)).collect();
        return Ok(Column::Bool(vals.into()));
    }

    // Generic Python sequence / NumPy string or object array: iterate once and classify.
    let seq_obj = if obj.hasattr("tolist")? {
        obj.call_method0("tolist")?
    } else {
        obj.clone()
    };
    let iter = seq_obj.try_iter()?;
    let mut items: Vec<Bound<'_, PyAny>> = Vec::new();
    let mut saw_str = false;
    let mut saw_float = false;
    let mut saw_int = false;
    let mut saw_bool = false;

    for item_res in iter {
        let item = item_res?;
        if !item.is_none() {
            if item.is_instance_of::<pyo3::types::PyBool>() {
                saw_bool = true;
            } else if item.is_instance_of::<pyo3::types::PyString>() {
                saw_str = true;
            } else if item.is_instance_of::<pyo3::types::PyInt>() {
                saw_int = true;
            } else if item.is_instance_of::<pyo3::types::PyFloat>() {
                saw_float = true;
            } else if item.extract::<f64>().is_ok() {
                saw_float = true;
            } else {
                saw_str = true;
            }
        }
        items.push(item);
    }

    if saw_str || (saw_bool && (saw_int || saw_float)) {
        let mut out = Vec::with_capacity(items.len());
        for item in &items {
            if item.is_none() {
                out.push(None);
            } else if let Ok(v) = item.extract::<f64>()
                && v.is_nan()
            {
                out.push(None);
            } else if let Ok(s) = item.extract::<String>() {
                out.push(Some(s));
            } else {
                out.push(Some(item.str()?.to_string()));
            }
        }
        Ok(Column::Utf8(out.into()))
    } else if saw_float {
        let mut out = Vec::with_capacity(items.len());
        for item in &items {
            if item.is_none() {
                out.push(f64::NAN);
            } else {
                out.push(item.extract::<f64>().unwrap_or(f64::NAN));
            }
        }
        Ok(Column::from_f64(out))
    } else if saw_int {
        let mut out = Vec::with_capacity(items.len());
        for item in &items {
            if item.is_none() {
                out.push(None);
            } else {
                out.push(item.extract::<i64>().ok());
            }
        }
        Ok(Column::from_opt_i64(out))
    } else if saw_bool {
        let mut out = Vec::with_capacity(items.len());
        for item in &items {
            if item.is_none() {
                out.push(None);
            } else {
                out.push(item.extract::<bool>().ok());
            }
        }
        Ok(Column::Bool(out.into()))
    } else {
        Ok(Column::from_f64(vec![f64::NAN; items.len()]))
    }
}

fn table_from_py_dict(dict: &Bound<'_, PyDict>) -> PyResult<Table> {
    let mut table = Table::new();
    for (k, v) in dict.iter() {
        let name = k.str()?.to_string();
        let col = extract_column_from_py(&v)?;
        table
            .add_column(name, col)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    }
    Ok(table)
}

/// Compile a declarative grammar JSON specification against an Arrow C Stream producer
/// (PyArrow, Polars, DuckDB, pandas Arrow) or a `{column_name: 1d_array}` dict directly
/// in Rust, returning a native [`FigureHandle`].
#[pyfunction]
#[pyo3(signature = (spec_json, data = None))]
pub fn compile_grammar_py(
    py: Python<'_>,
    spec_json: &str,
    data: Option<&Bound<'_, PyAny>>,
) -> PyResult<FigureHandle> {
    let table: Option<Table> = if let Some(obj) = data {
        if let Some(arrow_tbl) = try_table_from_arrow_c_stream(obj)? {
            Some(arrow_tbl)
        } else if let Ok(dict) = obj.cast::<PyDict>() {
            Some(table_from_py_dict(dict)?)
        } else {
            return Err(PyValueError::new_err(
                "data must implement __arrow_c_stream__ or be a dict mapping column names to 1D arrays",
            ));
        }
    } else {
        None
    };

    let spec_owned = spec_json.to_string();
    let fig_spec = py
        .detach(move || compile_grammar_json(&spec_owned, table.as_ref()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    Ok(FigureHandle::from_spec(fig_spec))
}

pub fn register_grammar_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compile_grammar_py, m)?)?;
    Ok(())
}
