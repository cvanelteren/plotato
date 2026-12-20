"""Friendly Rösti-voiced error and warning helpers (toggleable via `rc['rosti_messages']`)."""

from __future__ import annotations

import difflib
import warnings
from collections.abc import Iterable
from typing import Any


def _rosti_enabled() -> bool:
    try:
        from .rc import rc

        return bool(rc.get("rosti_messages", True))
    except Exception:
        return True


def _closest_match(value: Any, candidates: Iterable[str] | None) -> str | None:
    if value is None or candidates is None:
        return None
    pool = [str(c) for c in candidates if c]
    if not pool:
        return None
    target = str(value)
    matches = difflib.get_close_matches(target, pool, n=1, cutoff=0.5)
    if matches:
        return matches[0]
    lower_map = {c.lower(): c for c in pool}
    matches_ci = difflib.get_close_matches(
        target.lower(), list(lower_map.keys()), n=1, cutoff=0.5
    )
    return lower_map[matches_ci[0]] if matches_ci else None


def rosti_error(
    kind: str,
    technical: str,
    *,
    value: Any = None,
    candidates: Iterable[str] | None = None,
) -> str:
    """Format an error message with optional Rösti personality and close-match suggestion.

    Always preserves ``technical`` so programmatic error checks and CI assertions remain intact.
    Set ``rosti_messages: false`` in ``plotatorc`` (or ``plt.rc['rosti_messages'] = False``)
    for dry output.
    """
    if not _rosti_enabled():
        return technical

    suggestion = _closest_match(value, candidates)
    did_you_mean = f" Did you mean {suggestion!r}?" if suggestion else ""

    if kind == "backend":
        return f"Rösti doesn't know backend {value!r} yet.{did_you_mean} ({technical})"
    if kind == "colormap":
        return f"Rösti couldn't find colormap {value!r}.{did_you_mean} ({technical})"
    if kind == "projection":
        return f"Rösti got lost looking for projection {value!r}.{did_you_mean} ({technical})"
    if kind == "shape":
        return f"Rösti tripped over mismatched shapes: {technical}"
    return f"Rösti ran into a snag:{did_you_mean} {technical}"


def rosti_warning(kind: str, technical: str) -> str:
    """Format a warning message with optional Rösti personality.

    Always preserves ``technical`` so programmatic warning checks and CI assertions remain intact.
    Set ``rosti_messages: false`` in ``plotatorc`` (or ``plt.rc['rosti_messages'] = False``)
    for dry output.
    """
    if not _rosti_enabled():
        return technical

    if kind == "deprecation":
        return f"Rösti heads-up: {technical}"
    return f"Rösti noticed: {technical}"


def rosti_warn(
    message: str,
    category: type[Warning] = UserWarning,
    stacklevel: int = 2,
) -> None:
    """Emit a warning with an optional Rösti prefix controlled by `rc['rosti_messages']`."""
    text = rosti_warning("general", message)
    warnings.warn(text, category=category, stacklevel=stacklevel + 1)


__all__ = ["rosti_error", "rosti_warn", "rosti_warning"]
