"""Mappable artist proxy and format-string/tick helpers for Plotato Axes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any
import numpy as np
from .colors import Colormap, Cycle
from .rc import rc

if TYPE_CHECKING:
    pass
from ._axes_helpers_coercion import _unwrap_plotato_spec


class Mappable:
    """Color-mapped artist handle returned by `imshow`, `pcolormesh`, `contour`, `contourf`, `scatter`, and `plot_surface`.

    Parameters
    ----------
    colormap : str
        Name of the registered Plotato colormap associated with this artist.
    vmin : float
        Lower data bound mapped to the start of the colormap.
    vmax : float
        Upper data bound mapped to the end of the colormap.
    axes_id : int
        Internal identifier of the parent ``Axes`` owning this mappable.
    levels : list of float, optional
        Discrete contour or boundary level edges when the artist uses
        discretized color bins.
    norm : Normalize or None, optional
        Optional normalization object mapping scalar values into ``[0, 1]``.
    extend : {'neither', 'min', 'max', 'both'} or None, optional
        Colorbar out-of-range triangular extension indicator.
    cbar_label : str or None, optional
        Default colorbar label propagated automatically when calling
        ``ax.colorbar(mappable)`` without an explicit ``label`` argument.
    array : array-like or None, optional
        Underlying numeric data array backing the color-mapped artist.
    edgecolors : array-like or None, optional
        Optional RGBA edge color array for scatter or mesh artists.
    sizes : array-like or None, optional
        Optional marker area array (in points squared) for scatter artists.
    discrete : bool or None, optional
        Whether the artist explicitly requested discrete (``True``) or
        continuous (``False``) color mapping, or ``None`` for default behavior.
    """

    def __init__(
        self,
        colormap: str,
        vmin: float,
        vmax: float,
        axes_id: int,
        *,
        levels: list[float] | None = None,
        norm: object = None,
        extend: str | None = None,
        cbar_label: str | None = None,
        array: object = None,
        edgecolors: object = None,
        sizes: object = None,
        discrete: bool | None = None,
    ) -> None:
        self.colormap = str(colormap)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.axes_id = int(axes_id)
        self.levels: list[float] | None = list(levels) if levels is not None else None
        self.norm: Any = norm
        self.extend: str | None = extend
        self.cbar_label: str | None = cbar_label
        self._discrete: bool | None = discrete
        self._array = None if array is None else np.asarray(array)
        self._edgecolors = edgecolors
        self._sizes = sizes
        self.total_binned: int | None = None
        self.basemap_info: dict[str, object] | None = None
        self._path_effects: list[object] = []
        self._bound_colorbars: list[tuple[Any, bool, bool, bool, bool]] = []

    def _bind_colorbar(
        self,
        proxy: object,
        *,
        explicit_cmap: bool = False,
        explicit_vmin: bool = False,
        explicit_vmax: bool = False,
        explicit_norm: bool = False,
    ) -> None:
        self._bound_colorbars.append(
            (proxy, explicit_cmap, explicit_vmin, explicit_vmax, explicit_norm)
        )

    def _sync_bound_colorbars(self) -> None:
        if self.norm is not None:
            norm_spec = _unwrap_plotato_spec(self.norm)
            slot_norm = norm_spec
        elif self.levels is not None and len(self.levels) >= 2:
            norm_spec = ("boundary", [float(v) for v in self.levels])
            slot_norm = norm_spec
        else:
            norm_spec = "linear"
            slot_norm = None
        for proxy, exp_cmap, exp_vmin, exp_vmax, exp_norm in self._bound_colorbars:
            if getattr(proxy, "_cb_id", None) is not None:
                proxy._fig._handle.update_colorbar_by_id(
                    proxy._cb_id,
                    vmin=None if exp_vmin else float(self.vmin),
                    vmax=None if exp_vmax else float(self.vmax),
                    colormap=None if exp_cmap else str(self.colormap),
                    norm=None if exp_norm else norm_spec,
                )
            elif getattr(proxy, "_slot_ref", None) is not None:
                kw = proxy._slot_ref.setdefault("kw", {})
                if not exp_vmin:
                    kw["vmin"] = float(self.vmin)
                if not exp_vmax:
                    kw["vmax"] = float(self.vmax)
                if not exp_cmap:
                    kw["colormap"] = str(self.colormap)
                if not exp_norm:
                    kw["norm"] = slot_norm

    @property
    def lines(self) -> list[object]:
        """Return contour or artist line primitives associated with this mappable.

        Returns
        -------
        list
            Empty list for raster/mesh mappables or line artist proxies when
            present.
        """
        return []

    def set_path_effects(self, path_effects: Any) -> Mappable:
        """Attach Matplotlib-compatible path effects metadata to this mappable.

        Parameters
        ----------
        path_effects : sequence of path effect objects or None
            Sequence of stroke/shadow path-effect descriptors stored on this
            mappable for Matplotlib API compatibility; pass ``None`` to clear.

        Returns
        -------
        Mappable
            This mappable instance for fluent method chaining.
        """
        self._path_effects = list(path_effects) if path_effects is not None else []
        return self

    def get_path_effects(self) -> list[object]:
        """Return a copy of the path effects attached to this mappable.

        Returns
        -------
        list
            Shallow copy of the stored path-effect sequence.
        """
        return list(self._path_effects)

    def get_cmap(self) -> Colormap:
        """Return the ``Colormap`` object associated with this mappable.

        Returns
        -------
        Colormap
            Resolved Plotato ``Colormap`` constructed from ``self.colormap``.
        """
        return Colormap(self.colormap)

    def get_clim(self) -> tuple[float, float]:
        """Return the ``(vmin, vmax)`` color-normalization limits.

        Returns
        -------
        tuple of (float, float)
            Lower and upper scalar limits mapped to the colormap endpoints.
        """
        return (self.vmin, self.vmax)

    def get_array(self) -> np.ndarray | None:
        """Return the underlying numeric data array, if recorded.

        Returns
        -------
        numpy.ndarray or None
            Cached NumPy array passed when constructing this mappable, or
            ``None`` if no array was attached.
        """
        return self._array

    def get_edgecolors(self) -> np.ndarray:
        """Return the stored RGBA edge colors array.

        Returns
        -------
        numpy.ndarray
            Array of edge colors if provided, or an empty ``(0, 4)`` float64
            array when unset.
        """
        if self._edgecolors is not None:
            return np.asarray(self._edgecolors)
        return np.empty((0, 4), dtype=np.float64)

    def get_sizes(self) -> np.ndarray:
        """Return marker sizes in points squared as a 1D float64 array.

        Returns
        -------
        numpy.ndarray
            Flattened array of marker areas (defaults to ``[36.0]`` when unset
            or empty).
        """
        if self._sizes is None:
            return np.asarray([36.0], dtype=np.float64)
        arr = np.asarray(self._sizes, dtype=np.float64).ravel()
        return arr if arr.size > 0 else np.asarray([36.0], dtype=np.float64)

    def __repr__(self) -> str:
        return (
            f"Mappable(colormap={self.colormap!r}, vmin={self.vmin}, "
            f"vmax={self.vmax}, axes_id={self.axes_id})"
        )


def _finite_minmax(arr: object) -> tuple[float, float]:
    np_arr = np.asarray(arr, dtype=np.float64)
    finite = np_arr[np.isfinite(np_arr)]
    if finite.size == 0:
        return 0.0, 1.0
    return float(np.min(finite)), float(np.max(finite))


def _parse_mpl_fmt(fmt: str) -> tuple[str | None, str | None, str | None]:
    """Parse a Matplotlib shorthand format string like `'ro--'` or `'C0'` into `(color, marker, linestyle)`."""
    if not fmt:
        return None, None, None
    s = fmt.strip()
    if not s or s.lower() == "none":
        return None, None, "none"
    linestyle = None
    for ls in ("-.", "--", ":", "-"):
        if ls in s:
            linestyle = ls
            s = s.replace(ls, "", 1)
            break
    color = None
    marker = None
    # Handle Matplotlib cycle shorthand like 'C0', 'C1', ...
    import re as _re

    m_cn = _re.search(r"C(\d+)", s)
    if m_cn:
        try:
            idx = int(m_cn.group(1))
            color = Cycle(rc["cycle"]).color_at(idx)
        except (KeyError, TypeError, ValueError):
            color = f"C{m_cn.group(1)}"
        s = s[: m_cn.start()] + s[m_cn.end() :]
    color_chars = set("rgbcmykw")
    marker_map = {
        "o": "o",
        ".": ".",
        ",": ",",
        "s": "s",
        "^": "^",
        "v": "v",
        "<": "<",
        ">": ">",
        "1": "1",
        "2": "2",
        "3": "3",
        "4": "4",
        "8": "8",
        "D": "D",
        "d": "d",
        "+": "+",
        "x": "x",
        "X": "X",
        "*": "*",
        "p": "p",
        "P": "P",
        "h": "h",
        "H": "H",
        "|": "|",
        "_": "_",
    }
    for ch in s:
        if color is None and ch in color_chars:
            color = ch
        elif marker is None and ch in marker_map:
            marker = marker_map[ch]
    return color, marker, linestyle


def _normalize_linestyle_and_dashes(
    linestyle: object,
    dashes: object = None,
) -> tuple[str | None, list[float] | None, float | None]:
    """Normalize Matplotlib ``linestyle`` / ``ls`` / ``dashes`` into
    ``(linestyle_str, dash_pattern, dash_offset)``.
    """
    dash_pattern: list[float] | None = None
    dash_offset: float | None = None
    ls_out: str | None = None

    if isinstance(linestyle, (tuple, list)):
        if len(linestyle) == 2 and (
            linestyle[1] is None or isinstance(linestyle[1], (tuple, list, np.ndarray))
        ):
            off_raw, seq_raw = linestyle
            if seq_raw is None or len(seq_raw) == 0:
                ls_out = "-"
            else:
                dash_offset = 0.0 if off_raw is None else float(off_raw)
                dash_pattern = [float(v) for v in seq_raw]
                ls_out = "-"
        elif len(linestyle) == 0:
            ls_out = "-"
        else:
            dash_offset = 0.0
            dash_pattern = [float(v) for v in linestyle]
            ls_out = "-"
    elif linestyle is not None:
        ls_out = str(linestyle)

    if dashes is not None:
        if isinstance(dashes, (tuple, list, np.ndarray)):
            seq = list(dashes)
            if len(seq) == 0 or all(v is None for v in seq):
                ls_out = "-"
                dash_pattern = None
                dash_offset = None
            elif len(seq) == 2 and isinstance(seq[1], (tuple, list, np.ndarray)):
                dash_offset = 0.0 if seq[0] is None else float(seq[0])
                dash_pattern = [float(v) for v in seq[1]]
                ls_out = "-"
            else:
                dash_offset = 0.0
                dash_pattern = [float(v) for v in seq]
                ls_out = "-"

    return ls_out, dash_pattern, dash_offset


def _centers_to_edges(centers: np.ndarray) -> np.ndarray:
    """Convert 1D cell center coordinates of length N to edge coordinates of length N + 1."""
    c = np.asarray(centers, dtype=np.float64)
    n = c.size
    if n == 0:
        return np.array([0.0, 1.0], dtype=np.float64)
    if n == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5], dtype=np.float64)
    mids = 0.5 * (c[:-1] + c[1:])
    first = c[0] - 0.5 * (c[1] - c[0])
    last = c[-1] + 0.5 * (c[-1] - c[-2])
    return np.concatenate(([first], mids, [last]))


def _compute_nice_ticks(
    lo: float, hi: float, target_count: int = 6
) -> tuple[list[float], float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [0.0, 1.0], 1.0
    if lo > hi:
        lo, hi = hi, lo
    span = hi - lo
    if span <= 1e-15 * max(1.0, abs(lo), abs(hi)):
        return [lo], 1.0
    raw_step = span / max(1, target_count - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        mult = 1.0
    elif norm <= 2.0:
        mult = 2.0
    elif norm <= 2.5:
        mult = 2.5
    elif norm <= 5.0:
        mult = 5.0
    else:
        mult = 10.0
    step = mult * mag
    eps = 1e-9 * span
    k_start = math.ceil((lo - eps) / step)
    k_end = math.floor((hi + eps) / step)
    ticks = [k * step for k in range(k_start, k_end + 1)]
    if not ticks:
        ticks = [lo, hi]
    return ticks, step


def _format_nice_tick(val: float, step: float) -> str:
    if abs(val) < 1e-12 * max(1.0, abs(step)):
        val = 0.0
    if val == 0.0:
        return "0"
    if abs(val) >= 1e5 or abs(val) < 1e-3:
        return f"{val:.4g}"
    if step > 0.0 and math.isfinite(step):
        exp = math.floor(math.log10(step))
        decimals = max(0, -exp)
        norm = step / (10.0**exp)
        if abs(norm - 2.5) < 0.15:
            decimals += 1
        s = f"{val:.{decimals}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s
    return f"{val:g}"
