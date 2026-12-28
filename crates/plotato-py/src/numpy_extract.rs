//! Zero-copy NumPy and Python sequence extraction helpers.

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

/// Extract a 1D vector of `f64` from a NumPy 1D array (`f64`, `f32`, `i64`, `i32`)
/// using zero-copy slice access when contiguous, falling back to Python sequences.
pub fn extract_1d_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if (obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>())
        && let Ok(seq) = obj.extract::<Vec<f64>>()
    {
        return Ok(seq);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(match arr.as_slice() {
            Ok(slice) => slice.to_vec(),
            Err(_) => arr.as_array().iter().copied().collect(),
        });
    }
    if obj.is_instance_of::<PyUntypedArray>() {
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
            return Ok(match arr.as_slice() {
                Ok(slice) => slice.iter().map(|&v| v as f64).collect(),
                Err(_) => arr.as_array().iter().map(|&v| v as f64).collect(),
            });
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
            return Ok(match arr.as_slice() {
                Ok(slice) => slice.iter().map(|&v| v as f64).collect(),
                Err(_) => arr.as_array().iter().map(|&v| v as f64).collect(),
            });
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
            return Ok(match arr.as_slice() {
                Ok(slice) => slice.iter().map(|&v| v as f64).collect(),
                Err(_) => arr.as_array().iter().map(|&v| v as f64).collect(),
            });
        }
    }
    if let Ok(seq) = obj.extract::<Vec<f64>>() {
        return Ok(seq);
    }
    Err(PyValueError::new_err(
        "expected a 1D NumPy array (float64/float32/int64/int32) or sequence of numbers",
    ))
}

/// Extract a scalar `f64` broadcast to `len`, or a 1D `f64` vector of matching length.
pub fn extract_scalar_or_1d_f64(obj: &Bound<'_, PyAny>, len: usize) -> PyResult<Vec<f64>> {
    if let Ok(scalar) = obj.extract::<f64>() {
        return Ok(vec![scalar; len]);
    }
    extract_1d_f64(obj)
}

/// Extract a 2D array into `(row_major_vec, nrows, ncols)` from a NumPy 2D array
/// (`f64`, `f32`, `i64`, `i32`) or nested Python sequence of sequences.
pub fn extract_2d_f64(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, usize, usize)> {
    if (obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>())
        && let Ok(rows) = obj.extract::<Vec<Vec<f64>>>()
    {
        let nrows = rows.len();
        if nrows == 0 {
            return Ok((Vec::new(), 0, 0));
        }
        let ncols = rows[0].len();
        let mut flat = Vec::with_capacity(nrows * ncols);
        for (r_idx, row) in rows.into_iter().enumerate() {
            if row.len() != ncols {
                return Err(PyValueError::new_err(format!(
                    "ragged 2D sequence at row {r_idx}: expected {ncols} columns, got {}",
                    row.len()
                )));
            }
            flat.extend(row);
        }
        return Ok((flat, nrows, ncols));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let view = arr.as_array();
        let (nrows, ncols) = view.dim();
        let data = if arr.is_c_contiguous() {
            match arr.as_slice() {
                Ok(slice) => slice.to_vec(),
                Err(_) => view.iter().copied().collect(),
            }
        } else {
            view.iter().copied().collect()
        };
        return Ok((data, nrows, ncols));
    }
    if obj.is_instance_of::<PyUntypedArray>() {
        if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
            let view = arr.as_array();
            let (nrows, ncols) = view.dim();
            let data = if arr.is_c_contiguous() {
                match arr.as_slice() {
                    Ok(slice) => slice.iter().map(|&v| v as f64).collect(),
                    Err(_) => view.iter().map(|&v| v as f64).collect(),
                }
            } else {
                view.iter().map(|&v| v as f64).collect()
            };
            return Ok((data, nrows, ncols));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i64>>() {
            let view = arr.as_array();
            let (nrows, ncols) = view.dim();
            let data = if arr.is_c_contiguous() {
                match arr.as_slice() {
                    Ok(slice) => slice.iter().map(|&v| v as f64).collect(),
                    Err(_) => view.iter().map(|&v| v as f64).collect(),
                }
            } else {
                view.iter().map(|&v| v as f64).collect()
            };
            return Ok((data, nrows, ncols));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i32>>() {
            let view = arr.as_array();
            let (nrows, ncols) = view.dim();
            let data = if arr.is_c_contiguous() {
                match arr.as_slice() {
                    Ok(slice) => slice.iter().map(|&v| v as f64).collect(),
                    Err(_) => view.iter().map(|&v| v as f64).collect(),
                }
            } else {
                view.iter().map(|&v| v as f64).collect()
            };
            return Ok((data, nrows, ncols));
        }
    }
    if let Ok(rows) = obj.extract::<Vec<Vec<f64>>>() {
        let nrows = rows.len();
        if nrows == 0 {
            return Ok((Vec::new(), 0, 0));
        }
        let ncols = rows[0].len();
        let mut flat = Vec::with_capacity(nrows * ncols);
        for (r_idx, row) in rows.into_iter().enumerate() {
            if row.len() != ncols {
                return Err(PyValueError::new_err(format!(
                    "ragged 2D sequence at row {r_idx}: expected {ncols} columns, got {}",
                    row.len()
                )));
            }
            flat.extend(row);
        }
        return Ok((flat, nrows, ncols));
    }
    Err(PyValueError::new_err(
        "expected a 2D NumPy array (float64/float32/int64/int32) or 2D sequence of numbers",
    ))
}

/// Extract a 1D or 2D array flattened in row-major order into `Vec<f64>`.
pub fn extract_1d_or_2d_flat_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        return match untyped.ndim() {
            1 => extract_1d_f64(obj),
            2 => extract_2d_f64(obj).map(|(v, _, _)| v),
            _ => Err(PyValueError::new_err(
                "expected a 1D or 2D NumPy array or sequence of numbers",
            )),
        };
    }
    if let Ok(v) = extract_1d_f64(obj) {
        return Ok(v);
    }
    if let Ok((v, _, _)) = extract_2d_f64(obj) {
        return Ok(v);
    }
    Err(PyValueError::new_err(
        "expected a 1D or 2D NumPy array or sequence of numbers",
    ))
}

/// Extract 2D polygon vertices of shape `(N, 2)` into `Vec<[f64; 2]>`.
pub fn extract_points_2d(obj: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 2]>> {
    let (flat, nrows, ncols) = extract_2d_f64(obj)?;
    if nrows > 0 && ncols != 2 {
        return Err(PyValueError::new_err(format!(
            "polygon points must have shape (N, 2), got ({nrows}, {ncols})"
        )));
    }
    Ok(flat.as_chunks::<2>().0.to_vec())
}

/// Extract mesh vertices of shape `(N, 3)` into `Vec<[f64; 3]>`.
pub fn extract_mesh_vertices(obj: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 3]>> {
    let (flat, nrows, ncols) = extract_2d_f64(obj)?;
    if nrows > 0 && ncols != 3 {
        return Err(PyValueError::new_err(format!(
            "mesh vertices must have shape (N, 3), got ({nrows}, {ncols})"
        )));
    }
    Ok(flat.as_chunks::<3>().0.to_vec())
}

/// Extract triangle indices of shape `(M, 3)` into `Vec<[u32; 3]>`.
pub fn extract_mesh_indices(obj: &Bound<'_, PyAny>) -> PyResult<Vec<[u32; 3]>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, u32>>() {
        let view = arr.as_array();
        let (nrows, ncols) = view.dim();
        if nrows > 0 && ncols != 3 {
            return Err(PyValueError::new_err(format!(
                "mesh indices must have shape (M, 3), got ({nrows}, {ncols})"
            )));
        }
        let mut out = Vec::with_capacity(nrows);
        for row in view.rows() {
            out.push([row[0], row[1], row[2]]);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i64>>() {
        let view = arr.as_array();
        let (nrows, ncols) = view.dim();
        if nrows > 0 && ncols != 3 {
            return Err(PyValueError::new_err(format!(
                "mesh indices must have shape (M, 3), got ({nrows}, {ncols})"
            )));
        }
        let mut out = Vec::with_capacity(nrows);
        for row in view.rows() {
            let a = u32::try_from(row[0])
                .map_err(|_| PyValueError::new_err("negative or out-of-range vertex index"))?;
            let b = u32::try_from(row[1])
                .map_err(|_| PyValueError::new_err("negative or out-of-range vertex index"))?;
            let c = u32::try_from(row[2])
                .map_err(|_| PyValueError::new_err("negative or out-of-range vertex index"))?;
            out.push([a, b, c]);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i32>>() {
        let view = arr.as_array();
        let (nrows, ncols) = view.dim();
        if nrows > 0 && ncols != 3 {
            return Err(PyValueError::new_err(format!(
                "mesh indices must have shape (M, 3), got ({nrows}, {ncols})"
            )));
        }
        let mut out = Vec::with_capacity(nrows);
        for row in view.rows() {
            let a = u32::try_from(row[0])
                .map_err(|_| PyValueError::new_err("negative or out-of-range vertex index"))?;
            let b = u32::try_from(row[1])
                .map_err(|_| PyValueError::new_err("negative or out-of-range vertex index"))?;
            let c = u32::try_from(row[2])
                .map_err(|_| PyValueError::new_err("negative or out-of-range vertex index"))?;
            out.push([a, b, c]);
        }
        return Ok(out);
    }
    if let Ok(rows) = obj.extract::<Vec<[u32; 3]>>() {
        return Ok(rows);
    }
    Err(PyValueError::new_err(
        "expected 2D integer array or sequence of [i0, i1, i2] triangle indices",
    ))
}

enum Borrow1DF64Inner<'py> {
    Borrowed(PyReadonlyArray1<'py, f64>),
    Owned(Vec<f64>),
}

/// Zero-copy borrow of a contiguous 1D `float64` NumPy array, with automatic owned
/// conversion fallback for `float32`, integer arrays, strided views, or Python sequences.
pub struct Borrow1DF64<'py>(Borrow1DF64Inner<'py>);

impl<'py> Borrow1DF64<'py> {
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        match &self.0 {
            Borrow1DF64Inner::Borrowed(arr) => {
                // `borrow_1d_f64` verifies `arr.as_slice().is_ok()` before constructing `Borrowed`.
                arr.as_slice().unwrap_or(&[])
            }
            Borrow1DF64Inner::Owned(v) => v.as_slice(),
        }
    }
}

/// Borrow a 1D `f64` slice zero-copy when `obj` is a contiguous `ndarray[float64]`,
/// otherwise convert cleanly from `float32`/integer/strided arrays or sequences.
pub fn borrow_1d_f64<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Borrow1DF64<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        if arr.as_slice().is_ok() {
            return Ok(Borrow1DF64(Borrow1DF64Inner::Borrowed(arr)));
        }
        return Ok(Borrow1DF64(Borrow1DF64Inner::Owned(
            arr.as_array().iter().copied().collect(),
        )));
    }
    Ok(Borrow1DF64(Borrow1DF64Inner::Owned(extract_1d_f64(obj)?)))
}

enum Borrow1DU32Inner<'py> {
    Borrowed(PyReadonlyArray1<'py, u32>),
    Owned(Vec<u32>),
}

/// Zero-copy borrow of a contiguous 1D `uint32` NumPy array, with automatic owned
/// conversion fallback for other integer arrays or Python sequences.
pub struct Borrow1DU32<'py>(Borrow1DU32Inner<'py>);

impl<'py> Borrow1DU32<'py> {
    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        match &self.0 {
            Borrow1DU32Inner::Borrowed(arr) => {
                // `borrow_1d_u32` verifies `arr.as_slice().is_ok()` before constructing `Borrowed`.
                arr.as_slice().unwrap_or(&[])
            }
            Borrow1DU32Inner::Owned(v) => v.as_slice(),
        }
    }
}

/// Borrow a 1D `u32` category array zero-copy when contiguous, with fallback conversions.
pub fn borrow_1d_u32<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Borrow1DU32<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, u32>>() {
        if arr.as_slice().is_ok() {
            return Ok(Borrow1DU32(Borrow1DU32Inner::Borrowed(arr)));
        }
        return Ok(Borrow1DU32(Borrow1DU32Inner::Owned(
            arr.as_array().iter().copied().collect(),
        )));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, i32>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array().iter() {
            let u = u32::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("negative category index {v} is not allowed"))
            })?;
            out.push(u);
        }
        return Ok(Borrow1DU32(Borrow1DU32Inner::Owned(out)));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, i64>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array().iter() {
            let u = u32::try_from(v)
                .map_err(|_| PyValueError::new_err(format!("out-of-range category index {v}")))?;
            out.push(u);
        }
        return Ok(Borrow1DU32(Borrow1DU32Inner::Owned(out)));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, u8>>() {
        return Ok(Borrow1DU32(Borrow1DU32Inner::Owned(
            arr.as_array().iter().map(|&v| v as u32).collect(),
        )));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, u16>>() {
        return Ok(Borrow1DU32(Borrow1DU32Inner::Owned(
            arr.as_array().iter().map(|&v| v as u32).collect(),
        )));
    }
    if let Ok(seq) = obj.extract::<Vec<u32>>() {
        return Ok(Borrow1DU32(Borrow1DU32Inner::Owned(seq)));
    }
    Err(PyValueError::new_err(
        "expected a 1D non-negative integer NumPy array or sequence for categories",
    ))
}
