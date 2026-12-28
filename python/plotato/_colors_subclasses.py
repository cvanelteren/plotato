"""Continuous and discrete ``Colormap`` subclasses."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._colors_cmap import Colormap
from ._colors_cmap_helpers import _interpolate_stops
from ._colors_convert import _clamp01, parse_color_rgba, rgba_to_hex


def _eval_segment_channel(spec: object, xs: np.ndarray) -> np.ndarray:
    if callable(spec):
        vals = np.asarray(spec(xs), dtype=np.float64)
        return np.clip(vals, 0.0, 1.0)
    arr = np.asarray(spec, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(
            "segmentdata entries must be callables or (N, 2)/(N, 3) arrays"
        )
    xp = arr[:, 0]
    if arr.shape[1] == 2:
        fp = arr[:, 1]
        return np.clip(np.interp(xs, xp, fp), 0.0, 1.0)
    # Matplotlib 3-column (x, y0, y1) segment format
    y0 = arr[:, 1]
    y1 = arr[:, 2]
    out = np.empty_like(xs)
    for idx, x_val in enumerate(xs):
        if x_val <= xp[0]:
            out[idx] = y1[0]
        elif x_val >= xp[-1]:
            out[idx] = y0[-1]
        else:
            hi = int(np.searchsorted(xp, x_val, side="right"))
            lo = max(0, hi - 1)
            span = xp[hi] - xp[lo]
            frac = (x_val - xp[lo]) / span if span > 0 else 0.0
            out[idx] = y1[lo] + frac * (y0[hi] - y1[lo])
    return np.clip(out, 0.0, 1.0)


def _normalize_segmentdata(segmentdata: Mapping[str, object]) -> dict[str, object]:
    alias = {
        "r": "red",
        "red": "red",
        "g": "green",
        "green": "green",
        "b": "blue",
        "blue": "blue",
        "a": "alpha",
        "alpha": "alpha",
    }
    out: dict[str, object] = {}
    for key, val in segmentdata.items():
        canon = alias.get(str(key).lower())
        if canon is None:
            raise ValueError(f"Invalid segmentdata key: {key!r}")
        out[canon] = val
    for req in ("red", "green", "blue"):
        if req not in out:
            raise ValueError(f"segmentdata missing required channel {req!r}")
    return out


class ContinuousColormap(Colormap):
    """Linearly segmented continuous colormap supporting segment dicts or color lists.

    Parameters
    ----------
    segmentdata : Mapping[str, Any] or Sequence[Any]
        Either a channel mapping with ``red``, ``green``, ``blue`` (and optional
        ``alpha``) segment tables/callables, a sequence of color specs, or a
        sequence of ``(position, color)`` pairs.
    name : str, default: "custom"
        Colormap name.
    N : int, default: 256
        Number of LUT quantization samples (must be ``>= 2``).
    gamma : float, default: 1.0
        Gamma exponent warping ``linspace(0, 1, N) ** gamma``.
    alpha : float, optional
        Optional uniform opacity override in ``[0.0, 1.0]``.
    cyclic : bool, default: False
        Mark colormap as cyclic.
    left : float, default: 0.0
        Lower fractional slice bound in ``[0.0, 1.0)``.
    right : float, default: 1.0
        Upper fractional slice bound in ``(0.0, 1.0]``.
    reverse : bool, default: False
        If ``True``, reverse colormap direction.
    discrete : int, optional
        Optional discrete bin count.
    """

    def __init__(
        self,
        segmentdata: Mapping[str, Any] | Sequence[Any],
        name: str = "custom",
        N: int = 256,
        gamma: float = 1.0,
        alpha: float | None = None,
        cyclic: bool = False,
        left: float = 0.0,
        right: float = 1.0,
        reverse: bool = False,
        discrete: int | None = None,
    ) -> None:
        n_lut = int(N)
        if n_lut < 2:
            raise ValueError(f"N must be >= 2, got {N!r}")
        self.N = n_lut
        self.gamma = float(gamma)
        self.cyclic = bool(cyclic)
        self._cyclic = self.cyclic

        if isinstance(segmentdata, Mapping):
            norm_seg = _normalize_segmentdata(segmentdata)
            xs = np.linspace(0.0, 1.0, n_lut) ** self.gamma
            reds = _eval_segment_channel(norm_seg["red"], xs)
            greens = _eval_segment_channel(norm_seg["green"], xs)
            blues = _eval_segment_channel(norm_seg["blue"], xs)
            if "alpha" in norm_seg:
                alphas = _eval_segment_channel(norm_seg["alpha"], xs)
            else:
                alphas = np.ones(n_lut, dtype=np.float64)
            stops = [
                (float(r), float(g), float(b), float(a))
                for r, g, b, a in zip(reds, greens, blues, alphas)
            ]
        elif isinstance(segmentdata, Sequence) and not isinstance(
            segmentdata, (str, bytes)
        ):
            if len(segmentdata) == 0:
                raise ValueError("ContinuousColormap color list must not be empty")
            # Support either [c0, c1, ...] or [(pos0, c0), (pos1, c1), ...]
            if (
                isinstance(segmentdata[0], (tuple, list))
                and len(segmentdata[0]) == 2
                and isinstance(segmentdata[0][0], (int, float, np.number))
            ):
                pairs = sorted(
                    [(float(p), parse_color_rgba(c)) for p, c in segmentdata],
                    key=lambda item: item[0],
                )
                xp = np.array([p for p, _ in pairs], dtype=np.float64)
                rgba_arr = np.array([c for _, c in pairs], dtype=np.float64)
                xs = np.linspace(0.0, 1.0, n_lut) ** self.gamma
                stops = [
                    (
                        float(np.interp(x, xp, rgba_arr[:, 0])),
                        float(np.interp(x, xp, rgba_arr[:, 1])),
                        float(np.interp(x, xp, rgba_arr[:, 2])),
                        float(np.interp(x, xp, rgba_arr[:, 3])),
                    )
                    for x in xs
                ]
            else:
                raw_stops = [parse_color_rgba(c) for c in segmentdata]
                xs = np.linspace(0.0, 1.0, n_lut) ** self.gamma
                stops = [_interpolate_stops(raw_stops, float(x)) for x in xs]
        else:
            raise TypeError(
                "ContinuousColormap expects a segmentdata dict or sequence of colors"
            )

        if alpha is not None:
            a_val = _clamp01(float(alpha))
            stops = [(r, g, b, a_val) for r, g, b, _ in stops]

        self.base_name = str(name)
        self._stops = stops
        self._is_builtin = False
        self.left = float(left)
        self.right = float(right)
        if not (0.0 <= self.left < self.right <= 1.0):
            raise ValueError("left and right must satisfy 0.0 <= left < right <= 1.0")
        self.reverse = bool(reverse)
        self.discrete = int(discrete) if discrete is not None else None
        self.shift = 0.0
        self.cut_val = None
        self._alpha = alpha
        self.listmode = None
        self._under = None
        self._over = None
        self._bad = None
        self.name = f"{self.base_name}_r" if self.reverse else self.base_name

    @classmethod
    def from_list(
        cls,
        name: str | Sequence[object],
        colors: Sequence[object] | None = None,
        N: int = 256,
        gamma: float = 1.0,
        alpha: float | None = None,
        cyclic: bool = False,
    ) -> ContinuousColormap:
        """Build a ``ContinuousColormap`` from a sequence of colors or ``(position, color)`` pairs.

        Parameters
        ----------
        name : str or Sequence[Any]
            Colormap name, or the color sequence itself when ``colors`` is omitted.
        colors : Sequence[Any], optional
            Sequence of color specifications or ``(position, color)`` tuples.
        N : int, default: 256
            Number of LUT samples.
        gamma : float, default: 1.0
            Gamma exponent applied to the normalized ramp.
        alpha : float, optional
            Optional uniform opacity override in ``[0.0, 1.0]``.
        cyclic : bool, default: False
            Mark colormap as cyclic.

        Returns
        -------
        ContinuousColormap
            Interpolated continuous colormap.
        """
        if colors is None and not isinstance(name, str):
            colors = name
            name = "custom"
        elif colors is None:
            raise TypeError("from_list() missing required 'colors' sequence")
        return cls(colors, name=str(name), N=N, gamma=gamma, alpha=alpha, cyclic=cyclic)

    def reversed(self) -> ContinuousColormap:
        """Return a reversed copy of this ``ContinuousColormap``.

        Returns
        -------
        ContinuousColormap
            New ``ContinuousColormap`` with flipped sampling direction.
        """
        cm = object.__new__(ContinuousColormap)
        cm.N = self.N
        cm.gamma = self.gamma
        cm.cyclic = self.cyclic
        cm.base_name = self.base_name
        cm._stops = list(self._stops)
        cm._is_builtin = False
        cm.left = self.left
        cm.right = self.right
        cm.reverse = not self.reverse
        cm.discrete = self.discrete
        cm.shift = self.shift
        cm.cut_val = self.cut_val
        cm._alpha = self._alpha
        cm.listmode = self.listmode
        cm._under = self._under
        cm._over = self._over
        cm._bad = self._bad
        cm.name = f"{cm.base_name}_r" if cm.reverse else cm.base_name
        return cm


class DiscreteColormap(Colormap):
    """Listed discrete colormap that maps normalized coordinates to discrete bins.

    Parameters
    ----------
    colors : Sequence[Any] or str
        Non-empty sequence of color specifications (or a single color string).
    name : str, default: "custom"
        Colormap name.
    N : int, optional
        Number of discrete entries (cycles or truncates ``colors``; defaults to
        ``len(colors)``).
    alpha : float, optional
        Optional uniform opacity override in ``[0.0, 1.0]``.
    left : float, default: 0.0
        Lower normalized slice bound in ``[0.0, 1.0)``.
    right : float, default: 1.0
        Upper normalized slice bound in ``(0.0, 1.0]``.
    reverse : bool, default: False
        If ``True``, reverse discrete bin order.
    """

    def __init__(
        self,
        colors: Sequence[object] | str,
        name: str = "custom",
        N: int | None = None,
        alpha: float | None = None,
        left: float = 0.0,
        right: float = 1.0,
        reverse: bool = False,
    ) -> None:
        if isinstance(colors, str):
            raw_list: list[object] = [colors]
        elif isinstance(colors, Sequence):
            raw_list = list(colors)
        else:
            raw_list = list(colors)
        if len(raw_list) == 0:
            raise ValueError("DiscreteColormap requires at least 1 color")

        count = int(N) if N is not None else len(raw_list)
        if count < 1:
            raise ValueError(f"N must be >= 1, got {N!r}")

        cycled = list(itertools.islice(itertools.cycle(raw_list), count))
        stops = [parse_color_rgba(c) for c in cycled]
        if alpha is not None:
            a_val = _clamp01(float(alpha))
            stops = [(r, g, b, a_val) for r, g, b, _ in stops]

        self.N = count
        self.base_name = str(name)
        self._stops = stops
        self._is_builtin = False
        self.left = float(left)
        self.right = float(right)
        if not (0.0 <= self.left < self.right <= 1.0):
            raise ValueError("left and right must satisfy 0.0 <= left < right <= 1.0")
        self.reverse = bool(reverse)
        self.discrete = count
        self.gamma = 1.0
        self.shift = 0.0
        self.cut_val = None
        self._alpha = alpha
        self.cyclic = False
        self._cyclic = False
        self.listmode = "discrete"
        self._under = None
        self._over = None
        self._bad = None
        self.name = f"{self.base_name}_r" if self.reverse else self.base_name
        self.monochrome = all(s == stops[0] for s in stops)

    def sample_rgba(self, t: float) -> tuple[float, float, float, float]:
        """Sample the discrete bin RGBA tuple at normalized position ``t``.

        Parameters
        ----------
        t : float
            Normalized coordinate in ``[0.0, 1.0]``.

        Returns
        -------
        tuple[float, float, float, float]
            Discrete bin ``(r, g, b, a)`` tuple in ``[0.0, 1.0]``.
        """
        u = 0.0 if not np.isfinite(t) else min(1.0, max(0.0, float(t)))
        if self.reverse:
            u = 1.0 - u
        u = self.left + (self.right - self.left) * u
        idx = min(len(self._stops) - 1, int(u * len(self._stops)))
        return self._stops[idx]

    def colors(self, n: int | None = None) -> list[str]:
        """Return hex colors for all discrete bins (or ``n`` resampled colors).

        Parameters
        ----------
        n : int, optional
            Optional sample count; returns the exact bin list when ``None``.

        Returns
        -------
        list[str]
            Hex color strings representing the discrete bins.
        """
        if n is None:
            seq = list(reversed(self._stops)) if self.reverse else list(self._stops)
            return [rgba_to_hex(c, include_alpha=(c[3] < 1.0)) for c in seq]
        return super().colors(n)

    def copy(self, name: str | None = None) -> DiscreteColormap:
        """Return an independent copy of this ``DiscreteColormap``.

        Parameters
        ----------
        name : str, optional
            Optional replacement name for the copy.

        Returns
        -------
        DiscreteColormap
            Copied discrete colormap.
        """
        return DiscreteColormap(
            [rgba_to_hex(c, include_alpha=True) for c in self._stops],
            name=name if name is not None else self.base_name,
            N=self.N,
            left=self.left,
            right=self.right,
            reverse=self.reverse,
        )

    def truncate(
        self,
        left: float | None = None,
        right: float | None = None,
        name: str | None = None,
    ) -> DiscreteColormap:
        """Return a sliced ``DiscreteColormap`` retaining bins within ``[left, right]``.

        Parameters
        ----------
        left : float, optional
            Lower normalized slice bound in ``[0.0, 1.0)`` (defaults to ``0.0``).
        right : float, optional
            Upper normalized slice bound in ``(0.0, 1.0]`` (defaults to ``1.0``).
        name : str, optional
            Optional replacement name.

        Returns
        -------
        DiscreteColormap
            Truncated discrete colormap.
        """
        l_val = 0.0 if left is None else max(0.0, float(left))
        r_val = 1.0 if right is None else min(1.0, float(right))
        if not (0.0 <= l_val < r_val <= 1.0):
            raise ValueError(
                f"truncate requires 0.0 <= left < right <= 1.0, got left={l_val}, right={r_val}"
            )
        seq = list(reversed(self._stops)) if self.reverse else list(self._stops)
        n = len(seq)
        lo_idx = min(n - 1, int(math.floor(l_val * n)))
        hi_idx = max(lo_idx + 1, int(math.ceil(r_val * n)))
        sliced = seq[lo_idx:hi_idx]
        return DiscreteColormap(
            [rgba_to_hex(c, include_alpha=True) for c in sliced],
            name=name if name is not None else self.base_name,
        )

    def cut(
        self,
        cut: float | None = 0.1,
        left: float | None = None,
        right: float | None = None,
        name: str | None = None,
    ) -> DiscreteColormap:
        """Drop a central ``cut`` fraction of bins from this ``DiscreteColormap``.

        Parameters
        ----------
        cut : float, optional
            Central fraction of bins to remove (defaults to ``0.1``).
        left : float, optional
            Optional lower slice bound applied prior to cutting.
        right : float, optional
            Optional upper slice bound applied prior to cutting.
        name : str, optional
            Optional replacement name.

        Returns
        -------
        DiscreteColormap
            New discrete colormap with central bins excised.
        """
        truncated = self.truncate(left=left, right=right, name=name)
        c_val = 0.1 if cut is None else float(cut)
        if c_val <= 0.0 or len(truncated._stops) <= 2:
            return truncated
        n = len(truncated._stops)
        drop = max(0, int(round(c_val * n)))
        mid = n // 2
        lo = max(1, mid - drop // 2)
        hi = min(n - 1, lo + drop)
        kept = truncated._stops[:lo] + truncated._stops[hi:]
        if not kept:
            kept = [truncated._stops[0], truncated._stops[-1]]
        return DiscreteColormap(
            [rgba_to_hex(c, include_alpha=True) for c in kept],
            name=name if name is not None else f"{self.base_name}_cut",
        )

    def shifted(
        self, shift: float = 180.0, name: str | None = None
    ) -> DiscreteColormap:
        """Return a cyclically rotated copy of this ``DiscreteColormap``.

        Parameters
        ----------
        shift : float, default: 180.0
            Rotation angle in degrees modulo ``360``.
        name : str, optional
            Optional replacement name.

        Returns
        -------
        DiscreteColormap
            Rotated discrete colormap.
        """
        s_deg = float(shift) % 360.0
        if s_deg == 0.0:
            return self.copy(name=name)
        seq = list(reversed(self._stops)) if self.reverse else list(self._stops)
        k = int(round((s_deg / 360.0) * len(seq))) % len(seq)
        rotated = seq[k:] + seq[:k]
        return DiscreteColormap(
            [rgba_to_hex(c, include_alpha=True) for c in rotated],
            name=name if name is not None else f"{self.base_name}_s",
        )

    def append(
        self,
        *others: object,
        ratios: Sequence[float] | None = None,
        name: str | None = None,
    ) -> Colormap:
        """Concatenate this discrete colormap with ``others``.

        Parameters
        ----------
        *others : DiscreteColormap, Colormap, str, or Sequence
            Additional colormaps appended sequentially.
        ratios : Sequence[float], optional
            Optional positive weighting ratios (falls back to continuous merge
            when specified or when mixing continuous colormaps).
        name : str, optional
            Optional name for the merged colormap.

        Returns
        -------
        Colormap
            ``DiscreteColormap`` when concatenating discrete colormaps without
            custom ratios, otherwise a continuous ``Colormap``.
        """
        if not others:
            return self.copy(name=name)
        if ratios is None and all(isinstance(o, DiscreteColormap) for o in others):
            cmaps = [self, *others]
            cols = [
                rgba_to_hex(c, include_alpha=True)
                for cm in cmaps
                for c in (reversed(cm._stops) if cm.reverse else cm._stops)
            ]
            merged_name = (
                str(name) if name is not None else "_" + "_".join(c.name for c in cmaps)
            )
            return DiscreteColormap(cols, name=merged_name)
        return super().append(*others, ratios=ratios, name=name)

    def to_discrete(
        self, n: int | Sequence[float] = 10, name: str | None = None
    ) -> DiscreteColormap:
        """Resample or resize this discrete colormap to ``n`` entries.

        Parameters
        ----------
        n : int or Sequence[float], default: 10
            Target discrete bin count or sequence of normalized sample positions.
        name : str, optional
            Optional name for the resulting ``DiscreteColormap``.

        Returns
        -------
        DiscreteColormap
            Resized discrete colormap.
        """
        if isinstance(n, Sequence) and not isinstance(n, (str, bytes)):
            return super().to_discrete(n, name=name)
        return DiscreteColormap(
            [
                rgba_to_hex(c, include_alpha=True)
                for c in (reversed(self._stops) if self.reverse else self._stops)
            ],
            name=name if name is not None else self.base_name,
            N=int(n),
        )

    def reversed(self) -> DiscreteColormap:
        """Return a reversed copy of this ``DiscreteColormap``.

        Returns
        -------
        DiscreteColormap
            Discrete colormap with reversed bin order.
        """
        return DiscreteColormap(
            [rgba_to_hex(c, include_alpha=True) for c in self._stops],
            name=self.base_name,
            N=self.N,
            left=self.left,
            right=self.right,
            reverse=not self.reverse,
        )
