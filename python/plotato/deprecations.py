"""Standardized deprecation helpers and warnings for Plotato."""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import Any, TypeVar

from .rosti import rosti_warning

F = TypeVar("F", bound=Callable[..., object])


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
    ...     plt.warn_deprecated("old_param", new="new_param", since="0.7.0")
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
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always", plt.PlotatoDeprecationWarning)
    ...     plt.warn_deprecated(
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


def deprecated(
    *,
    since: str | None = None,
    remove_in: str | None = None,
    alternative: str | None = None,
    name: str | None = None,
) -> Callable[[F], F]:
    """Decorator marking a function or method as deprecated.

    Preserves wrapped metadata via ``functools.wraps`` and emits a
    ``PlotatoDeprecationWarning`` each time the wrapped callable is invoked.

    Parameters
    ----------
    since : str, optional
        Release version in which the decorated callable was deprecated.
    remove_in : str, optional
        Release version in which the decorated callable is scheduled for removal.
    alternative : str, optional
        Recommended replacement function, method, or workflow name.
    name : str, optional
        Explicit display name for the deprecated callable. When ``None``, the
        qualified name (``__qualname__``) or ``__name__`` of the wrapped function
        is used automatically.

    Returns
    -------
    Callable[[F], F]
        A decorator that wraps a callable so each call emits
        ``PlotatoDeprecationWarning`` before forwarding arguments unchanged.

    Examples
    --------
    >>> import warnings
    >>> import plotato as plt
    >>> @plt.deprecated(since="0.7.0", remove_in="1.0.0", alternative="compute_flux")
    ... def legacy_flux(intensity, area):
    ...     return intensity * area
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always", plt.PlotatoDeprecationWarning)
    ...     val = legacy_flux(12.5, 4.0)
    ...     assert val == 50.0 and len(caught) == 1
    """

    def decorator(fn: F) -> F:
        if name is not None:
            target_name = name
        else:
            qualname = getattr(fn, "__qualname__", "")
            if qualname and "<locals>" not in qualname:
                target_name = qualname
            else:
                target_name = getattr(fn, "__name__", repr(fn))

        @functools.wraps(fn)
        def wrapper(*args: object, **kwargs: object) -> Any:
            warn_deprecated(
                target_name,
                new=alternative,
                since=since,
                remove_in=remove_in,
                stacklevel=2,
            )
            return fn(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


def rename_kwarg(
    old: str,
    new: str,
    kwargs: dict[str, Any],
    *,
    since: str | None = None,
    remove_in: str | None = None,
) -> Any:
    """Pop a deprecated keyword argument ``old`` from ``kwargs`` and forward it to ``new``.

    If both ``old`` and ``new`` are present in ``kwargs``, raises ``TypeError``.
    If only ``old`` is present, removes ``old`` from ``kwargs``, emits a
    ``PlotatoDeprecationWarning`` via ``warn_deprecated``, stores the value
    under ``kwargs[new]``, and returns it. Otherwise returns ``kwargs.get(new)``.

    Parameters
    ----------
    old : str
        Deprecated keyword argument name to inspect and remove from ``kwargs``.
    new : str
        Canonical replacement keyword argument name to populate in ``kwargs``.
    kwargs : dict[str, Any]
        Mutable keyword-argument mapping passed into the caller; modified in
        place when ``old`` is present.
    since : str, optional
        Release version in which ``old`` was deprecated.
    remove_in : str, optional
        Release version in which ``old`` is scheduled to be removed.

    Returns
    -------
    Any
        The resolved value stored under ``kwargs[new]``, or ``None`` if neither
        ``old`` nor ``new`` was provided.

    Raises
    ------
    TypeError
        If both ``old`` and ``new`` are supplied simultaneously in ``kwargs``.

    Examples
    --------
    >>> import warnings
    >>> from plotato.deprecations import PlotatoDeprecationWarning, rename_kwarg
    >>> opts = {"lw_old": 1.8}
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always", PlotatoDeprecationWarning)
    ...     width = rename_kwarg("lw_old", "linewidth", opts, since="0.7.0")
    ...     assert width == 1.8 and opts == {"linewidth": 1.8} and len(caught) == 1
    """
    if old in kwargs:
        if new in kwargs:
            raise TypeError(
                f"Cannot specify both deprecated keyword argument {old!r} and {new!r}."
            )
        value = kwargs.pop(old)
        warn_deprecated(
            old,
            new=new,
            since=since,
            remove_in=remove_in,
            stacklevel=3,
        )
        kwargs[new] = value
        return value
    return kwargs.get(new)


__all__ = [
    "PlotatoDeprecationWarning",
    "warn_deprecated",
    "deprecated",
    "rename_kwarg",
]
