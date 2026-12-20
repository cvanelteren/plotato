"""Standardized deprecation helpers and warnings for Plotato."""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import Any, TypeVar

from .rosti import rosti_warning

F = TypeVar("F", bound=Callable[..., Any])


class PlotatoDeprecationWarning(DeprecationWarning):
    """Warning category for deprecated Plotato APIs, arguments, and behaviors."""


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
        Recommended replacement.
    since : str, optional
        Version in which ``old`` was deprecated.
    remove_in : str, optional
        Version in which ``old`` is scheduled to be removed.
    stacklevel : int, default: 2
        Stack frame offset relative to the caller of ``warn_deprecated``.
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
        def wrapper(*args: Any, **kwargs: Any) -> Any:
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
    ``PlotatoDeprecationWarning`` via :func:`warn_deprecated`, stores the value
    under ``kwargs[new]``, and returns it. Otherwise returns ``kwargs.get(new)``.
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
