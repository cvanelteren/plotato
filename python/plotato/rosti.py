"""Friendly Rösti-voiced error and warning helpers (toggleable via `rc['rosti_messages']`)."""

from __future__ import annotations

import difflib
from collections.abc import Iterable


def _rosti_enabled() -> bool:
    try:
        from .rc import rc

        return bool(rc.get("rosti_messages", True))
    except (ImportError, AttributeError, KeyError, TypeError, ValueError):
        return True


def _closest_match(value: object, candidates: Iterable[str] | None) -> str | None:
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
    value: object = None,
    candidates: Iterable[str] | None = None,
) -> str:
    """Format an error message with optional Rösti personality and close-match suggestion.

    Always preserves ``technical`` so programmatic error checks and CI assertions remain intact.
    Set ``rosti_messages: false`` in ``plotatorc`` (or ``plt.rc['rosti_messages'] = False``)
    for dry output.

    Parameters
    ----------
    kind : {'backend', 'colormap', 'projection', 'shape'} or str
        Error category selecting the friendly Rösti phrasing template.
    technical : str
        Exact machine-checkable technical error message always preserved in the output.
    value : Any, optional
        Invalid user-supplied identifier or parameter value (e.g. misspelled colormap
        or backend name) matched against ``candidates`` for did-you-mean hints.
    candidates : iterable of str, optional
        Known valid option names searched via fuzzy matching to suggest a close correction.

    Returns
    -------
    str
        Formatted error message string (either Rösti-voiced or raw ``technical`` when
        ``rc['rosti_messages']`` is ``False``).

    Examples
    --------
    >>> from plotato.rosti import rosti_error
    >>> msg = rosti_error("colormap", "Unknown colormap 'virids'", value="virids", candidates=["viridis", "plasma", "magma"])
    >>> assert "Unknown colormap 'virids'" in msg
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

    Parameters
    ----------
    kind : {'deprecation', 'general'} or str
        Warning category controlling the optional friendly prefix.
    technical : str
        Exact technical warning text always preserved verbatim in the returned string.

    Returns
    -------
    str
        Formatted warning string (with Rösti prefix when ``rc['rosti_messages']`` is enabled).

    Examples
    --------
    >>> from plotato.rosti import rosti_warning
    >>> text = rosti_warning("deprecation", "Old keyword 'lw' will be superseded by 'linewidth'.")
    >>> assert "Old keyword 'lw'" in text
    """
    if not _rosti_enabled():
        return technical

    if kind == "deprecation":
        return f"Rösti heads-up: {technical}"
    return f"Rösti noticed: {technical}"


__all__ = ["rosti_error", "rosti_warning"]
