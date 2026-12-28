"""Standardized deprecation helpers and warnings for Plotato."""

from __future__ import annotations

import warnings

from .rosti import rosti_warning


class PlotatoDeprecationWarning(DeprecationWarning):
    """Warning category for deprecated Plotato APIs, arguments, and behaviors.

    Subclasses Python's built-in ``DeprecationWarning`` so callers can filter
    Plotato deprecation notices independently of third-party libraries.

    Examples
    --------
    >>> import warnings
    >>> import plotato as plt
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always", plt.PlotatoDeprecationWarning)
    ...     warnings.warn("legacy option", plt.PlotatoDeprecationWarning)
    ...     assert len(caught) == 1
    ...     assert issubclass(caught[0].category, plt.PlotatoDeprecationWarning)
    """


def _format_deprecation_message(
    old: str,
    *,
    new: str | None = None,
    since: str | None = None,
    remove_in: str | None = None,
) -> str:
    msg = f"{old!r} is deprecated"
    if since:
        msg += f" since {since}"
    if remove_in:
        msg += f" and will be removed in {remove_in}"
    msg += "."
    if new:
        msg += f" Use {new!r} instead."
    return msg


def warn_deprecated(
    old: str,
    *,
    new: str | None = None,
    since: str | None = None,
    remove_in: str | None = None,
    stacklevel: int = 2,
) -> None:
    """Emit a ``PlotatoDeprecationWarning`` formatted with ``rosti_warning``.

    Parameters
    ----------
    old : str
        Name of the deprecated symbol, parameter, or behavior.
    new : str, optional
        Recommended replacement symbol or keyword name.
    since : str, optional
        Release version in which ``old`` was deprecated.
    remove_in : str, optional
        Release version in which ``old`` is scheduled to be removed.
    stacklevel : int, default: 2
        Stack frame offset relative to the caller of ``warn_deprecated``.

    Examples
    --------
    >>> import warnings
    >>> import plotato as plt
    >>> from plotato.deprecations import warn_deprecated
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always", plt.PlotatoDeprecationWarning)
    ...     warn_deprecated(
    ...         "legacy_cmap",
    ...         new="cmap",
    ...         since="0.7.0",
    ...         remove_in="1.0.0",
    ...     )
    ...     assert "legacy_cmap" in str(caught[0].message)
    """
    msg = _format_deprecation_message(old, new=new, since=since, remove_in=remove_in)
    warnings.warn(
        rosti_warning("deprecation", msg),
        category=PlotatoDeprecationWarning,
        stacklevel=stacklevel + 1,
    )


__all__ = [
    "PlotatoDeprecationWarning",
    "warn_deprecated",
]
