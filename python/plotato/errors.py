"""Structured Plotato exception hierarchy with stdlib backward compatibility.

Every Plotato exception inherits from :class:`PlotatoError` alongside the
appropriate Python built-in exception (``ValueError``, ``RuntimeError``,
``OSError``, ``FileNotFoundError``, or ``ImportError``). Existing ``except``
clauses targeting standard library exceptions continue to work unchanged while
callers can catch :class:`PlotatoError` or any fine-grained subclass.

Examples
--------
>>> import plotato as plt
>>> try:
...     raise plt.PlotatoSpecError("unknown scale name 'hyperbolic'")
... except (plt.PlotatoError, ValueError) as exc:
...     assert isinstance(exc, plt.PlotatoSpecError)
...     assert isinstance(exc, plt.PlotatoError)
...     assert isinstance(exc, ValueError)
"""

from __future__ import annotations


class PlotatoError(Exception):
    """Base exception for all Plotato specification, data, layout, backend, and plugin errors.

    Catching ``PlotatoError`` intercepts any structured error raised by Plotato's
    Python wrapper or compiled Rust extension without catching unrelated Python
    runtime failures.

    See Also
    --------
    PlotatoSpecError, PlotatoDataError, PlotatoLayoutError, PlotatoBackendError

    Examples
    --------
    >>> import plotato as plt
    >>> err = plt.PlotatoError("rendering pipeline aborted")
    >>> assert isinstance(err, Exception)
    >>> assert str(err) == "rendering pipeline aborted"
    """


class PlotatoSpecError(PlotatoError, ValueError):
    """Invalid figure, axes, series, scale, norm, color, or formatting specification.

    Subclasses both :class:`PlotatoError` and :class:`ValueError` so existing
    ``except ValueError`` handlers remain fully compatible.

    See Also
    --------
    PlotatoError, PlotatoDataError

    Examples
    --------
    >>> import plotato as plt
    >>> err = plt.PlotatoSpecError("unknown colormap 'not_a_cmap'")
    >>> assert isinstance(err, plt.PlotatoError)
    >>> assert isinstance(err, ValueError)
    """


class PlotatoDataError(PlotatoError, ValueError):
    """Invalid input data shape, length mismatch, non-finite domain, or missing column.

    Subclasses both :class:`PlotatoError` and :class:`ValueError` so existing
    ``except ValueError`` handlers remain fully compatible.

    See Also
    --------
    PlotatoError, PlotatoSpecError

    Examples
    --------
    >>> import plotato as plt
    >>> err = plt.PlotatoDataError("x and y lengths differ (12 vs 10)")
    >>> assert isinstance(err, plt.PlotatoError)
    >>> assert isinstance(err, ValueError)
    """


class PlotatoLayoutError(PlotatoError, RuntimeError):
    """Failure in geometric layout solving or publication lint validation.

    Subclasses both :class:`PlotatoError` and :class:`RuntimeError` so existing
    ``except RuntimeError`` handlers remain fully compatible.

    See Also
    --------
    PlotatoError, PlotatoBackendError

    Examples
    --------
    >>> import plotato as plt
    >>> err = plt.PlotatoLayoutError("layout solver did not converge for margins")
    >>> assert isinstance(err, plt.PlotatoError)
    >>> assert isinstance(err, RuntimeError)
    """


class PlotatoBackendError(PlotatoError, RuntimeError):
    """Failure in SVG, PDF, Typst, CPU, WGPU, HTML/WASM, or desktop window rendering.

    Subclasses both :class:`PlotatoError` and :class:`RuntimeError` so existing
    ``except RuntimeError`` handlers remain fully compatible.

    See Also
    --------
    PlotatoError, PlotatoExportError, PlotatoLayoutError

    Examples
    --------
    >>> import plotato as plt
    >>> err = plt.PlotatoBackendError("GPU adapter initialization failed")
    >>> assert isinstance(err, plt.PlotatoError)
    >>> assert isinstance(err, RuntimeError)
    """


class PlotatoExportError(PlotatoBackendError):
    """Failure exporting or encoding a figure to an output format or destination.

    Subclasses :class:`PlotatoBackendError` (and therefore :class:`PlotatoError`
    and :class:`RuntimeError`).

    See Also
    --------
    PlotatoBackendError, PlotatoIOError

    Examples
    --------
    >>> import plotato as plt
    >>> err = plt.PlotatoExportError("APNG encoder received incompatible frame dimensions")
    >>> assert isinstance(err, plt.PlotatoBackendError)
    >>> assert isinstance(err, plt.PlotatoError)
    >>> assert isinstance(err, RuntimeError)
    """


class PlotatoIOError(PlotatoError, OSError):
    """Filesystem, font, or geospatial file I/O failure.

    Subclasses both :class:`PlotatoError` and :class:`OSError` so existing
    ``except OSError`` handlers remain fully compatible.

    See Also
    --------
    PlotatoError, PlotatoFileNotFoundError

    Examples
    --------
    >>> import plotato as plt
    >>> err = plt.PlotatoIOError("cannot write output figure to read-only directory")
    >>> assert isinstance(err, plt.PlotatoError)
    >>> assert isinstance(err, OSError)
    """


class PlotatoFileNotFoundError(PlotatoIOError, FileNotFoundError):
    """Missing input data, font, theme, or asset file.

    Subclasses both :class:`PlotatoIOError` and :class:`FileNotFoundError` (and
    therefore :class:`PlotatoError` and :class:`OSError`).

    See Also
    --------
    PlotatoIOError, PlotatoError

    Examples
    --------
    >>> import plotato as plt
    >>> err = plt.PlotatoFileNotFoundError("theme file 'custom.toml' not found")
    >>> assert isinstance(err, plt.PlotatoIOError)
    >>> assert isinstance(err, plt.PlotatoError)
    >>> assert isinstance(err, FileNotFoundError)
    >>> assert isinstance(err, OSError)
    """


class PlotatoPluginError(PlotatoError, RuntimeError):
    """Failure loading, validating, or executing a third-party Plotato plugin or recipe.

    Subclasses both :class:`PlotatoError` and :class:`RuntimeError` so existing
    ``except RuntimeError`` handlers remain fully compatible.

    See Also
    --------
    PlotatoError, PlotatoSpecError

    Examples
    --------
    >>> import plotato as plt
    >>> err = plt.PlotatoPluginError("entry point 'my_plugin' raised during registration")
    >>> assert isinstance(err, plt.PlotatoError)
    >>> assert isinstance(err, RuntimeError)
    """


class PlotatoDependencyError(PlotatoError, ImportError):
    """Optional third-party dependency required for a feature is not installed.

    Subclasses both :class:`PlotatoError` and :class:`ImportError` so existing
    ``except ImportError`` handlers remain fully compatible.

    See Also
    --------
    PlotatoError, PlotatoPluginError

    Examples
    --------
    >>> import plotato as plt
    >>> err = plt.PlotatoDependencyError("install 'pyarrow' to read GeoParquet files")
    >>> assert isinstance(err, plt.PlotatoError)
    >>> assert isinstance(err, ImportError)
    """


__all__ = [
    "PlotatoBackendError",
    "PlotatoDataError",
    "PlotatoDependencyError",
    "PlotatoError",
    "PlotatoExportError",
    "PlotatoFileNotFoundError",
    "PlotatoIOError",
    "PlotatoLayoutError",
    "PlotatoPluginError",
    "PlotatoSpecError",
]
