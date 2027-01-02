"""Cartopy-style projection constructors, style loaders, journal presets, and ``adjust_text``."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._figure_grid_axes import Proj
from ._plotato import journal_preset_info as _journal_preset_info
from .axes import Axes
from .rc import rc


def _make_proj_constructor(canonical_name: str, display_name: str):
    def _ctor(*args: object, **kwargs: object) -> Proj:
        if args:
            if (
                len(args) == 1
                and "central_longitude" not in kwargs
                and "lon_0" not in kwargs
            ):
                kwargs["central_longitude"] = args[0]
            else:
                raise TypeError(
                    f"{display_name}() accepts at most 1 positional argument (central_longitude), got {len(args)}"
                )
        return Proj(canonical_name, **kwargs)

    _ctor.__name__ = display_name
    _ctor.__qualname__ = display_name
    _ctor.__doc__ = (
        f"Return a `Proj({canonical_name!r}, **kwargs)` specification ({display_name})."
    )
    return _ctor


PlateCarree = _make_proj_constructor("platecarree", "PlateCarree")


Mercator = _make_proj_constructor("mercator", "Mercator")


Robinson = _make_proj_constructor("robinson", "Robinson")


Mollweide = _make_proj_constructor("mollweide", "Mollweide")


Orthographic = _make_proj_constructor("orthographic", "Orthographic")


EqualEarth = _make_proj_constructor("equal_earth", "EqualEarth")


NorthPolarStereo = _make_proj_constructor("npstere", "NorthPolarStereo")


SouthPolarStereo = _make_proj_constructor("spstere", "SouthPolarStereo")


LambertConformal = _make_proj_constructor("lcc", "LambertConformal")


AlbersEqualArea = _make_proj_constructor("aea", "AlbersEqualArea")


Stereographic = _make_proj_constructor("stere", "Stereographic")


KavrayskiyVII = _make_proj_constructor("kav7", "KavrayskiyVII")


WinkelTripel = _make_proj_constructor("wintri", "WinkelTripel")


AzimuthalEquidistant = _make_proj_constructor("aeqd", "AzimuthalEquidistant")


LambertAzimuthalEqualArea = _make_proj_constructor("laea", "LambertAzimuthalEqualArea")


TransverseMercator = _make_proj_constructor("tmerc", "TransverseMercator")


Miller = _make_proj_constructor("mill", "Miller")


Geostationary = _make_proj_constructor("geos", "Geostationary")


RotatedPole = _make_proj_constructor("rotpole", "RotatedPole")


EckertIV = _make_proj_constructor("eck4", "EckertIV")


def _style_search_dirs() -> list[Path]:
    """Return ordered user style directories for ``use_style()`` discovery."""
    dirs: list[Path] = []
    env_dirs = os.environ.get("PLOTATO_STYLE_DIR", "").strip()
    if env_dirs:
        for raw in env_dirs.split(os.pathsep):
            entry = raw.strip()
            if entry:
                dirs.append(Path(entry).expanduser())
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg_config:
        dirs.append(Path(xdg_config).expanduser() / "plotato" / "styles")
    else:
        dirs.append(Path.home() / ".config" / "plotato" / "styles")
    return dirs


def _resolve_style_file(style: str | os.PathLike[str]) -> Path | None:
    """Resolve ``style`` to an existing ``.json`` style file, or return ``None`` for built-in themes."""
    if isinstance(style, os.PathLike):
        p = Path(style).expanduser()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Style file not found: {p}")

    raw = str(style).strip()
    if not raw:
        return None

    has_sep = "/" in raw or "\\" in raw or os.sep in raw
    if raw.lower().endswith(".json"):
        p = Path(raw).expanduser()
        if p.is_file():
            return p
        if has_sep:
            raise FileNotFoundError(f"Style file not found: {p}")
        stem = raw[:-5]
    else:
        if has_sep:
            return None
        stem = raw

    if not stem or "/" in stem or "\\" in stem or ".." in stem:
        return None

    for style_dir in _style_search_dirs():
        cand = style_dir / f"{stem}.json"
        if cand.is_file():
            return cand
    return None


def _load_style_json(path: Path) -> Mapping[str, object]:
    """Read a JSON style file, returning its ``rc`` sub-dict if present or the top-level dict."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Style file {path} must contain a JSON object, got {type(payload).__name__}"
        )
    sub_rc = payload.get("rc")
    if isinstance(sub_rc, Mapping):
        return sub_rc
    return payload


_BUILTIN_THEMES: frozenset[str] = frozenset(
    {
        "ultraplot",
        "default",
        "nature_minimal",
        "minimal",
        "dark",
        "dark_background",
        "publication",
        "nature",
    }
)

_STYLE_THEME_ALIASES: dict[str, str] = {
    "dark_background": "dark",
}


def _apply_style_entry(
    style: str | os.PathLike[str] | Mapping[str, Any] | Sequence[Any],
) -> str:
    if isinstance(style, Mapping):
        rc.update(style)
        return str(rc["theme"])
    if isinstance(style, (list, tuple)):
        last = str(rc["theme"])
        for entry in style:
            last = _apply_style_entry(entry)
        return last
    from ._figure_grid import _load_style_json, _resolve_style_file

    style_arg: str | os.PathLike[str] = (
        style if isinstance(style, os.PathLike) else str(style)
    )
    style_path = _resolve_style_file(style_arg)
    if style_path is not None:
        rc.update(_load_style_json(style_path))
        return str(rc["theme"])
    raw_name = str(style).strip()
    norm_name = raw_name.lower()
    if norm_name not in _BUILTIN_THEMES:
        valid = ", ".join(sorted(_BUILTIN_THEMES))
        raise ValueError(
            f"unknown style or theme {raw_name!r}; expected a style file path, rc mapping, "
            f"or built-in theme ({valid})"
        )
    resolved_theme = _STYLE_THEME_ALIASES.get(norm_name, norm_name)
    rc["theme"] = resolved_theme
    return str(rc["theme"])


def use_style(
    style: str | os.PathLike[str] | Mapping[str, object] | Sequence[object],
) -> str:
    """Apply a Plotato theme, rc mapping, JSON style file, or style sequence.

    Applies ``style`` immediately on call and returns a ``str``-compatible context
    manager equal to the active theme name. Use directly for session-wide styling
    or inside a ``with plt.use_style(...):`` block to restore prior ``rc`` values
    automatically on exit.

    When ``style`` is a ``Path`` or string, resolution checks in order:
    1. Existing ``.json`` file path (applying its ``rc`` sub-dict if present, else the top-level dict).
    2. ``<dir>/<name>.json`` inside ``$PLOTATO_STYLE_DIR`` (if set) or
       ``$XDG_CONFIG_HOME/plotato/styles/`` (falling back to ``~/.config/plotato/styles/``).
    3. Built-in Plotato theme names via ``rc['theme'] = str(style)``.

    Parameters
    ----------
    style : str, os.PathLike, Mapping[str, Any], or Sequence[Any]
        Theme name (e.g. ``"dark"``, ``"publication"``), path to a JSON style file,
        mapping of ``rc`` key-value overrides, or ordered sequence of styles.

    Returns
    -------
    str
        Active theme name as a ``str`` subclass implementing ``__enter__`` and
        ``__exit__`` so ``with plt.use_style(...):`` restores prior ``rc`` settings.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(7)
    >>> x = np.linspace(0.0, 2.0 * np.pi, 120)
    >>> y = np.sin(x) + 0.08 * rng.normal(size=x.size)
    >>> with plt.use_style(["dark", {"grid.alpha": 0.25}]):
    ...     fig, ax = plt.subplots()
    ...     ax.plot(x, y, label="Signal ($y$)")
    ...     ax.format(xlabel="Phase ($\\theta$, rad)", ylabel="Amplitude ($A$)")
    """
    from .rc import _StyleContext

    saved_values = dict.copy(rc)
    saved_explicit = set(rc._explicit)
    try:
        theme_name = _apply_style_entry(style)
    except BaseException:
        dict.clear(rc)
        dict.update(rc, saved_values)
        rc._explicit = saved_explicit
        object.__setattr__(rc, "_theme_override_cache", None)
        raise
    return _StyleContext(theme_name, rc, saved_values, saved_explicit)


def journal_preset(
    name: str,
    *,
    columns: float = 1.0,
    aspect: float | None = None,
) -> dict[str, Any]:
    """Return exact physical layout and typography metadata for a publication journal preset.

    Parameters
    ----------
    name : str
        Canonical journal name (``"nature"``, ``"science"``, ``"pnas"``, ``"ieee"``,
        ``"aps"``, ``"cell"``, ``"lancet"``, ``"nejm"``) or alias (e.g. ``"prl"``).
    columns : float, default 1.0
        Column span (typically ``1``, ``1.5``, or ``2``).
    aspect : float, optional
        Optional figure width-to-height ratio (``width / height``).

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``name``, ``display_name``, ``columns``, ``width_mm``,
        ``width_in``, ``height_in``, ``aspect``, ``dpi``, ``font_family``,
        ``font_families``, ``font_size``, ``label_size``, ``title_size``,
        ``suptitle_size``, ``tick_label_size``, ``legend_fontsize``, ``abc_size``,
        ``abc_bold``, ``linewidth``, ``axes_linewidth``, ``tick_major_size``,
        ``tick_minor_size``, and ``marker_size``.

    Examples
    --------
    >>> import plotato as plt
    >>> spec = plt.journal_preset("nature", columns=2)
    >>> assert spec["width_mm"] == 183.0 and spec["dpi"] == 300.0
    """
    return dict(
        _journal_preset_info(
            str(name),
            columns=float(columns),
            aspect=float(aspect) if aspect is not None else None,
        )
    )


def adjust_text(
    ax: Axes,
    x: object,
    y: object,
    labels: Sequence[str],
    **kwargs: Any,
) -> list[dict[str, object]]:
    """Top-level convenience wrapper for ``ax.adjust_text(x, y, labels, **kwargs)``.

    Parameters
    ----------
    ax : Axes
        Target subplot axes receiving the non-overlapping annotations.
    x : array-like of float
        1D sequence or NumPy array of horizontal anchor coordinates in data space
        aligned with ``labels``.
    y : array-like of float
        1D sequence or NumPy array of vertical anchor coordinates in data space
        aligned with ``labels``.
    labels : sequence of str
        Label strings corresponding element-wise to each ``(x, y)`` data point.
    **kwargs : Any
        Additional collision-avoidance, font, and leader-line options forwarded to
        :meth:`Axes.adjust_text`.

    Returns
    -------
    list[dict[str, Any]]
        Placed label metadata dictionaries returned by :meth:`Axes.adjust_text`.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(19)
    >>> x = rng.normal(0.0, 1.0, 12)
    >>> y = 0.6 * x + rng.normal(0.0, 0.3, 12)
    >>> names = [f"Gene-{i + 1}" for i in range(x.size)]
    >>> fig, ax = plt.subplots()
    >>> ax.scatter(x, y, s=24, color="#2563eb")
    >>> placed = plt.adjust_text(ax, x, y, names)
    >>> assert len(placed) == len(names)
    """
    if not isinstance(ax, Axes):
        raise TypeError(
            f"adjust_text() expects an Axes instance, got {type(ax).__name__}"
        )
    return ax.adjust_text(x, y, labels, **kwargs)
