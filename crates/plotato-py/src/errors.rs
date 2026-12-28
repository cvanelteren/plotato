//! Cached PyO3 bridge mapping Rust errors to `plotato.errors.Plotato*Error` subclasses.
//!
//! Each exception class is imported once from `plotato.errors` into a [`PyOnceLock`]
//! cache. If the native `_plotato` extension is ever invoked without the Python
//! `plotato` package on `sys.path`, every constructor falls back cleanly to the
//! corresponding Python stdlib exception (`ValueError`, `RuntimeError`, `OSError`,
//! `FileNotFoundError`, or `ImportError`).

use std::io::ErrorKind;

use plotato::PlotatoError;
use plotato_core::CoreError;
use pyo3::exceptions::{
    PyException, PyFileNotFoundError, PyImportError, PyOSError, PyRuntimeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyType;

static PLOTATO_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static PLOTATO_SPEC_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static PLOTATO_DATA_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static PLOTATO_LAYOUT_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static PLOTATO_BACKEND_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static PLOTATO_EXPORT_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static PLOTATO_IO_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static PLOTATO_FILE_NOT_FOUND_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static PLOTATO_PLUGIN_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static PLOTATO_DEPENDENCY_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();

fn lookup_error_type<'py>(
    py: Python<'py>,
    cell: &'static PyOnceLock<Py<PyType>>,
    class_name: &str,
) -> Option<&'py Bound<'py, PyType>> {
    cell.get_or_try_init(py, || -> PyResult<Py<PyType>> {
        let module = py.import("plotato.errors")?;
        let cls = module.getattr(class_name)?.cast_into::<PyType>()?;
        Ok(cls.unbind())
    })
    .ok()
    .map(|ty| ty.bind(py))
}

fn make_err<F>(
    py: Python<'_>,
    cell: &'static PyOnceLock<Py<PyType>>,
    class_name: &str,
    msg: String,
    fallback: F,
) -> PyErr
where
    F: FnOnce(String) -> PyErr,
{
    if let Some(ty) = lookup_error_type(py, cell, class_name) {
        PyErr::from_type(ty.clone(), (msg,))
    } else {
        fallback(msg)
    }
}

/// Construct a `PlotatoError` (fallback: `Exception`).
#[allow(dead_code)]
pub(crate) fn plotato_err(py: Python<'_>, msg: impl Into<String>) -> PyErr {
    make_err(
        py,
        &PLOTATO_ERROR,
        "PlotatoError",
        msg.into(),
        PyException::new_err,
    )
}

/// Construct a `PlotatoSpecError` (subclasses `PlotatoError` and `ValueError`).
pub(crate) fn spec_err(py: Python<'_>, msg: impl Into<String>) -> PyErr {
    make_err(
        py,
        &PLOTATO_SPEC_ERROR,
        "PlotatoSpecError",
        msg.into(),
        PyValueError::new_err,
    )
}

/// Construct a `PlotatoDataError` (subclasses `PlotatoError` and `ValueError`).
pub(crate) fn data_err(py: Python<'_>, msg: impl Into<String>) -> PyErr {
    make_err(
        py,
        &PLOTATO_DATA_ERROR,
        "PlotatoDataError",
        msg.into(),
        PyValueError::new_err,
    )
}

/// Construct a `PlotatoLayoutError` (subclasses `PlotatoError` and `RuntimeError`).
pub(crate) fn layout_err(py: Python<'_>, msg: impl Into<String>) -> PyErr {
    make_err(
        py,
        &PLOTATO_LAYOUT_ERROR,
        "PlotatoLayoutError",
        msg.into(),
        PyRuntimeError::new_err,
    )
}

/// Construct a `PlotatoBackendError` (subclasses `PlotatoError` and `RuntimeError`).
pub(crate) fn backend_err(py: Python<'_>, msg: impl Into<String>) -> PyErr {
    make_err(
        py,
        &PLOTATO_BACKEND_ERROR,
        "PlotatoBackendError",
        msg.into(),
        PyRuntimeError::new_err,
    )
}

/// Construct a `PlotatoExportError` (subclasses `PlotatoBackendError` and `RuntimeError`).
pub(crate) fn export_err(py: Python<'_>, msg: impl Into<String>) -> PyErr {
    make_err(
        py,
        &PLOTATO_EXPORT_ERROR,
        "PlotatoExportError",
        msg.into(),
        PyRuntimeError::new_err,
    )
}

/// Construct a `PlotatoIOError` (subclasses `PlotatoError` and `OSError`).
pub(crate) fn io_err(py: Python<'_>, msg: impl Into<String>) -> PyErr {
    make_err(
        py,
        &PLOTATO_IO_ERROR,
        "PlotatoIOError",
        msg.into(),
        PyOSError::new_err,
    )
}

/// Construct a `PlotatoFileNotFoundError` (subclasses `PlotatoIOError` and `FileNotFoundError`).
pub(crate) fn file_not_found_err(py: Python<'_>, msg: impl Into<String>) -> PyErr {
    make_err(
        py,
        &PLOTATO_FILE_NOT_FOUND_ERROR,
        "PlotatoFileNotFoundError",
        msg.into(),
        PyFileNotFoundError::new_err,
    )
}

/// Construct a `PlotatoPluginError` (subclasses `PlotatoError` and `RuntimeError`).
#[allow(dead_code)]
pub(crate) fn plugin_err(py: Python<'_>, msg: impl Into<String>) -> PyErr {
    make_err(
        py,
        &PLOTATO_PLUGIN_ERROR,
        "PlotatoPluginError",
        msg.into(),
        PyRuntimeError::new_err,
    )
}

/// Construct a `PlotatoDependencyError` (subclasses `PlotatoError` and `ImportError`).
#[allow(dead_code)]
pub(crate) fn dependency_err(py: Python<'_>, msg: impl Into<String>) -> PyErr {
    make_err(
        py,
        &PLOTATO_DEPENDENCY_ERROR,
        "PlotatoDependencyError",
        msg.into(),
        PyImportError::new_err,
    )
}

/// Map a [`std::io::Error`] to `PlotatoFileNotFoundError` or `PlotatoIOError`.
pub(crate) fn map_io_err(py: Python<'_>, err: &std::io::Error) -> PyErr {
    if err.kind() == ErrorKind::NotFound {
        file_not_found_err(py, err.to_string())
    } else {
        io_err(py, err.to_string())
    }
}

/// Map a [`plotato_core::CoreError`] to `PlotatoSpecError` or `PlotatoDataError`.
pub(crate) fn map_core_err(py: Python<'_>, err: CoreError) -> PyErr {
    match err {
        CoreError::DataLengthMismatch(_) => data_err(py, err.to_string()),
        CoreError::InvalidSpec(_) | CoreError::Serde(_) | CoreError::Style(_) => {
            spec_err(py, err.to_string())
        }
    }
}

fn is_animation_spec_message(msg: &str) -> bool {
    msg.contains("fps must be")
        || msg.contains("representable range")
        || msg.contains("dpi must be")
        || msg.contains("0 frames")
        || msg.contains("0 figure")
        || msg.contains("do not match")
        || msg.contains("unknown animation backend")
}

/// Map a [`plotato::PlotatoError`] to the corresponding `Plotato*Error` Python subclass.
pub(crate) fn map_plotato_err(py: Python<'_>, err: PlotatoError) -> PyErr {
    match err {
        PlotatoError::Core(core_err) => map_core_err(py, core_err),
        PlotatoError::Grammar(_)
        | PlotatoError::Style(_)
        | PlotatoError::InvalidAxes(_)
        | PlotatoError::InvalidAxesCell { .. }
        | PlotatoError::UnsupportedFormat(_) => spec_err(py, err.to_string()),
        PlotatoError::Layout(_) | PlotatoError::Lint(_) => layout_err(py, err.to_string()),
        PlotatoError::Svg(_)
        | PlotatoError::Pdf(_)
        | PlotatoError::Typst(_)
        | PlotatoError::Html(_) => export_err(py, err.to_string()),
        PlotatoError::Wgpu(_) => backend_err(py, err.to_string()),
        PlotatoError::Io(ref io_e) => map_io_err(py, io_e),
        PlotatoError::Animation(msg) => {
            if is_animation_spec_message(&msg) {
                spec_err(py, msg)
            } else {
                export_err(py, msg)
            }
        }
        #[allow(unreachable_patterns)]
        other => backend_err(py, other.to_string()),
    }
}
