"""Sampling, LUT export, and transformation mixin methods for ``Colormap``."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np

from ._colors_cmap_helpers import (
    _format_cmap_suffixes,
    _make_colormap_from_stops,
)
from ._colors_convert import _clamp01, rgba_to_hex

if TYPE_CHECKING:
    from ._colors_cmap import Colormap
    from ._colors_subclasses import DiscreteColormap

    class _ColormapMixinHost:
        name: str
        base_name: str
        _stops: list[tuple[float, float, float, float]]
        _is_builtin: bool
        left: float
        right: float
        reverse: bool
        discrete: int | None
        listmode: str | None
        gamma: float
        shift: float
        _shifted_180: bool
        cut_val: float | None
        _alpha: float | Sequence[float] | None
        _under: tuple[float, float, float, float] | None
        _over: tuple[float, float, float, float] | None
        _bad: tuple[float, float, float, float] | None
        cyclic: bool

        def sample_rgba(self, t: float) -> tuple[float, float, float, float]: ...

    _MixinBase = _ColormapMixinHost
else:
    _MixinBase = object


class _ColormapOpsMixin(_MixinBase):
    """Sampling, LUT generation, slicing, and dunder operations for ``Colormap``."""

    def sample(self, t: float) -> str:
        """Sample a ``#rrggbb`` hex color at normalized position ``t`` in ``[0, 1]``.

        Parameters
        ----------
        t : float
            Normalized position in ``[0.0, 1.0]``.

        Returns
        -------
        str
            Hexadecimal color string.
        """
        return rgba_to_hex(self.sample_rgba(t))

    def colors(self, n: int | None = None) -> list[str]:
        """Return ``n`` evenly sampled hex colors from this colormap.

        Parameters
        ----------
        n : int, optional
            Number of colors to sample (defaults to ``self.discrete`` or ``256``).

        Returns
        -------
        list[str]
            List of ``n`` hexadecimal color strings.

        Raises
        ------
        ValueError
            If the resolved sample count is ``< 1``.
        """
        count = (
            int(n)
            if n is not None
            else (self.discrete if self.discrete is not None else 256)
        )
        if count < 1:
            raise ValueError(f"sample count must be >= 1, got {count}")
        if count == 1:
            return [self.sample(0.5)]
        return [self.sample(i / float(count - 1)) for i in range(count)]

    def to_discrete_cyclic_lut(self, n_bins: int, n: int = 256) -> list[list[int]]:
        """Build a crisp non-interpolated stepped RGBA8 LUT cycling ``self._stops`` over ``n_bins`` bins.

        Parameters
        ----------
        n_bins : int
            Number of discrete stepped color intervals (clamped to ``>= 1``).
        n : int, default: 256
            Total lookup-table resolution passed to the Rust renderer (clamped to ``>= 2``).

        Returns
        -------
        list[list[int]]
            List of ``n`` ``[r, g, b, a]`` 8-bit integer entries in ``0..255``.
        """
        nb = max(1, int(n_bins))
        count = max(2, int(n))
        stops = list(reversed(self._stops)) if self.reverse else list(self._stops)
        if not stops:
            stops = [(0.0, 0.0, 0.0, 1.0)]
        lut: list[list[int]] = []
        for i in range(count):
            t = i / float(count - 1)
            b = min(nb - 1, int(math.floor(t * nb)))
            r, g, bl, a = stops[b % len(stops)]
            lut.append(
                [
                    int(round(_clamp01(r) * 255.0)),
                    int(round(_clamp01(g) * 255.0)),
                    int(round(_clamp01(bl) * 255.0)),
                    int(round(_clamp01(a) * 255.0)),
                ]
            )
        return lut

    def to_lut(self, n: int = 256) -> list[list[int]]:
        """Return an ``n``-entry RGBA8 ``[[r, g, b, a], ...]`` lookup table for Rust.

        Parameters
        ----------
        n : int, default: 256
            Number of LUT entries to sample (must be ``>= 1``).

        Returns
        -------
        list[list[int]]
            List of ``n`` ``[r, g, b, a]`` integer quads in ``0..255``.

        Raises
        ------
        ValueError
            If ``n < 1``.
        """
        count = int(n)
        if count < 1:
            raise ValueError(f"LUT size n must be >= 1, got {n!r}")
        if count == 1:
            ts = [0.5]
        else:
            ts = [i / float(count - 1) for i in range(count)]
        lut: list[list[int]] = []
        for t in ts:
            r, g, b, a = self.sample_rgba(t)
            lut.append(
                [
                    int(round(_clamp01(r) * 255.0)),
                    int(round(_clamp01(g) * 255.0)),
                    int(round(_clamp01(b) * 255.0)),
                    int(round(_clamp01(a) * 255.0)),
                ]
            )
        return lut

    def is_custom_or_sliced(self) -> bool:
        """Return ``True`` if this colormap requires transferring a custom RGBA LUT to Rust.

        Returns
        -------
        bool
            ``True`` when the colormap is custom, sliced, cut, alpha-modified,
            gamma-warped, discrete, or non-180-degree shifted; ``False`` when a
            built-in Rust name suffices.
        """
        shift_mod = self.shift % 360.0
        has_custom_shift = shift_mod != 0.0 and not (
            self._shifted_180 and math.isclose(shift_mod, 180.0, abs_tol=1e-9)
        )
        return (
            (not self._is_builtin)
            or self.listmode == "discrete"
            or self.left != 0.0
            or self.right != 1.0
            or self.discrete is not None
            or self.gamma != 1.0
            or self._alpha is not None
            or has_custom_shift
            or (self.cut_val is not None and self.cut_val != 0.0)
        )

    def copy(self, name: str | None = None) -> Colormap:
        """Return an independent copy of this colormap.

        Parameters
        ----------
        name : str, optional
            Optional replacement name for the copied colormap.

        Returns
        -------
        Colormap
            Deep-copied ``Colormap`` preserving stops, slicing, alpha, and
            under/over/bad colors.
        """
        new_base = str(name) if name is not None else self.base_name
        cm = _make_colormap_from_stops(
            self._stops,
            new_base,
            left=self.left,
            right=self.right,
            reverse=self.reverse,
            discrete=self.discrete,
            gamma=self.gamma,
            shift=self.shift,
            shifted_180=self._shifted_180,
            cut_val=self.cut_val,
            alpha=self._alpha,
            cyclic=self.cyclic,
            is_builtin=self._is_builtin and name is None,
        )
        if name is not None:
            cm.name = str(name)
        cm.listmode = getattr(self, "listmode", None)
        cm._under = self._under
        cm._over = self._over
        cm._bad = self._bad
        return cm

    def truncate(
        self,
        left: float | None = None,
        right: float | None = None,
        name: str | None = None,
    ) -> Colormap:
        """Return a truncated copy sliced to ``[left, right]`` in ``[0, 1]``.

        Parameters
        ----------
        left : float, optional
            Lower normalized slice bound in ``[0.0, 1.0)`` (defaults to ``0.0``).
        right : float, optional
            Upper normalized slice bound in ``(0.0, 1.0]`` (defaults to ``1.0``).
        name : str, optional
            Optional name for the truncated colormap.

        Returns
        -------
        Colormap
            Truncated colormap covering ``[left, right]`` of this colormap.

        Raises
        ------
        ValueError
            If ``left`` and ``right`` do not satisfy ``0.0 <= left < right <= 1.0``.
        """
        l_val = 0.0 if left is None else max(0.0, float(left))
        r_val = 1.0 if right is None else min(1.0, float(right))
        if not (0.0 <= l_val < r_val <= 1.0):
            raise ValueError(
                f"truncate requires 0.0 <= left < right <= 1.0, got left={l_val}, right={r_val}"
            )
        if l_val == 0.0 and r_val == 1.0:
            return self.copy(name=name)
        cm = self.copy(name=name)
        cm.left = self.left + (self.right - self.left) * l_val
        cm.right = self.left + (self.right - self.left) * r_val
        cm._is_builtin = False
        return cm

    def cut(
        self,
        cut: float | None = 0.1,
        left: float | None = None,
        right: float | None = None,
        name: str | None = None,
    ) -> Colormap:
        """Punch out (or expand when negative) the central ``cut`` fraction of the colormap.

        Parameters
        ----------
        cut : float, optional
            Central fraction removed when positive (default ``0.1``) or padded
            with the midpoint color when negative. ``0.0`` performs truncation
            only.
        left : float, optional
            Optional lower normalized slice bound before cutting.
        right : float, optional
            Optional upper normalized slice bound before cutting.
        name : str, optional
            Optional name for the resulting colormap.

        Returns
        -------
        Colormap
            New colormap with its central band removed or expanded.

        Raises
        ------
        ValueError
            If ``left``, ``right``, or ``cut`` lie outside valid bounds.
        """
        l_val = 0.0 if left is None else max(0.0, float(left))
        r_val = 1.0 if right is None else min(1.0, float(right))
        if not (0.0 <= l_val < r_val <= 1.0):
            raise ValueError(
                f"cut requires 0.0 <= left < right <= 1.0, got left={l_val}, right={r_val}"
            )
        c_val = 0.1 if cut is None else float(cut)
        if c_val == 0.0:
            return self.truncate(left=l_val, right=r_val, name=name)

        n_lut = 256
        if c_val > 0.0:
            offset = 0.5 * c_val
            if 0.5 - offset < l_val or 0.5 + offset > r_val:
                raise ValueError(
                    f"Invalid cut={c_val} for left={l_val} and right={r_val}"
                )
            half = n_lut // 2
            ts_left = np.linspace(l_val, 0.5 - offset, half)
            ts_right = np.linspace(0.5 + offset, r_val, n_lut - half)
            stops = [self.sample_rgba(float(t)) for t in ts_left] + [
                self.sample_rgba(float(t)) for t in ts_right
            ]
        else:
            pad_frac = min(1.0, abs(c_val))
            flank_frac = 0.5 * (1.0 - pad_frac)
            n_mid = max(2, int(round(n_lut * pad_frac)))
            n_left = max(1, int(round(n_lut * flank_frac)))
            n_right = max(1, n_lut - n_left - n_mid)
            mid_rgba = self.sample_rgba(0.5)
            ts_left = np.linspace(l_val, 0.5, n_left)
            ts_right = np.linspace(0.5, r_val, n_right)
            stops = (
                [self.sample_rgba(float(t)) for t in ts_left]
                + [mid_rgba] * n_mid
                + [self.sample_rgba(float(t)) for t in ts_right]
            )

        new_base = str(name) if name is not None else f"{self.base_name}_cut"
        cm = _make_colormap_from_stops(
            stops,
            new_base,
            discrete=self.discrete,
            cut_val=c_val,
            cyclic=self.cyclic,
            is_builtin=False,
        )
        if name is not None:
            cm.name = str(name)
        cm.listmode = getattr(self, "listmode", None)
        cm._under = self._under
        cm._over = self._over
        cm._bad = self._bad
        return cm

    def shifted(self, shift: float = 180.0, name: str | None = None) -> Colormap:
        """Return a cyclically phase-shifted copy rotated by ``shift`` degrees.

        Parameters
        ----------
        shift : float, default: 180.0
            Phase rotation angle in degrees modulo ``360``.
        name : str, optional
            Optional name for the shifted colormap.

        Returns
        -------
        Colormap
            Cyclically shifted colormap instance.
        """
        s_deg = float(shift) % 360.0
        if s_deg == 0.0:
            return self.copy(name=name)
        frac = s_deg / 360.0
        n_lut = 256
        stops = [
            self.sample_rgba((i / float(n_lut - 1) + frac) % 1.0) for i in range(n_lut)
        ]
        new_base = str(name) if name is not None else f"{self.base_name}_s"
        cm = _make_colormap_from_stops(
            stops,
            new_base,
            discrete=self.discrete,
            shift=(self.shift + s_deg) % 360.0,
            cyclic=True,
            is_builtin=False,
        )
        if name is not None:
            cm.name = str(name)
        cm.listmode = getattr(self, "listmode", None)
        cm._under = self._under
        cm._over = self._over
        cm._bad = self._bad
        return cm

    def set_alpha(self, alpha: float | Sequence[float]) -> Colormap:
        """Set a uniform opacity or multi-stop opacity ramp across the colormap.

        Parameters
        ----------
        alpha : float or Sequence[float]
            Single opacity in ``[0.0, 1.0]`` or a non-empty sequence of opacity
            stops linearly interpolated across the colormap range.

        Returns
        -------
        Colormap
            This colormap instance (mutated in place for chaining).

        Raises
        ------
        ValueError
            If ``alpha`` is an empty sequence.
        """
        from ._colors_subclasses import DiscreteColormap

        if isinstance(alpha, Sequence) and not isinstance(alpha, (str, bytes)):
            alphas = [_clamp01(float(a)) for a in alpha]
            if len(alphas) == 0:
                raise ValueError("alpha sequence must not be empty")
            if len(alphas) == 1:
                a_val = alphas[0]
                self._stops = [(r, g, b, a_val) for r, g, b, _ in self._stops]
            else:
                if len(self._stops) < 256 and not isinstance(self, DiscreteColormap):
                    self._stops = [self.sample_rgba(i / 255.0) for i in range(256)]
                    self.left = 0.0
                    self.right = 1.0
                    self.reverse = False
                    self.gamma = 1.0
                xp = np.linspace(0.0, 1.0, len(alphas))
                ts = np.linspace(0.0, 1.0, len(self._stops))
                interp_a = np.interp(ts, xp, np.asarray(alphas, dtype=np.float64))
                self._stops = [
                    (r, g, b, _clamp01(float(a_i)))
                    for (r, g, b, _), a_i in zip(self._stops, interp_a)
                ]
            self._alpha = tuple(alphas)
        else:
            a_val = _clamp01(float(alpha))
            self._stops = [(r, g, b, a_val) for r, g, b, _ in self._stops]
            self._alpha = a_val
        self._is_builtin = False
        return cast("Colormap", self)

    def append(
        self,
        *others: object,
        ratios: Sequence[float] | None = None,
        name: str | None = None,
    ) -> Colormap:
        """Concatenate this colormap with ``others``, optionally weighted by ``ratios``.

        Parameters
        ----------
        *others : str, Colormap, or Sequence
            Additional colormaps (or colormap specifications) appended in order.
        ratios : Sequence[float], optional
            Strictly positive relative weights matching ``1 + len(others)``
            controlling each segment's share of the combined colormap.
        name : str, optional
            Optional name for the concatenated colormap.

        Returns
        -------
        Colormap
            Merged colormap spanning all input colormaps sequentially.

        Raises
        ------
        ValueError
            If ``ratios`` length does not match or contains non-positive values.
        """
        if not others:
            return self.copy(name=name)
        from ._colors_cmap import Colormap

        cmaps = [self] + [o if isinstance(o, Colormap) else Colormap(o) for o in others]
        if ratios is None:
            weights = np.ones(len(cmaps), dtype=np.float64)
        else:
            weights = np.asarray([float(w) for w in ratios], dtype=np.float64)
            if weights.size != len(cmaps) or np.any(weights <= 0.0):
                raise ValueError(
                    "ratios must match number of colormaps and be strictly positive"
                )
        weights = weights / np.sum(weights)

        total_n = max(256, sum(max(16, len(c._stops)) for c in cmaps))
        counts = [max(2, int(round(w * total_n))) for w in weights]
        counts[-1] = max(2, total_n - sum(counts[:-1]))

        stops: list[tuple[float, float, float, float]] = []
        for cm, cnt in zip(cmaps, counts):
            for i in range(cnt):
                t = i / float(max(1, cnt - 1))
                stops.append(cm.sample_rgba(t))

        merged_name = (
            str(name) if name is not None else "_" + "_".join(c.name for c in cmaps)
        )
        cm_out = _make_colormap_from_stops(
            stops,
            merged_name,
            is_builtin=False,
        )
        cm_out.name = merged_name
        return cm_out

    def to_discrete(
        self, n: int | Sequence[float] = 10, name: str | None = None
    ) -> DiscreteColormap:
        """Convert this colormap into a ``DiscreteColormap`` by sampling ``n`` colors.

        Parameters
        ----------
        n : int or Sequence[float], default: 10
            Number of evenly spaced samples (``>= 1``), or an explicit sequence
            of normalized positions in ``[0.0, 1.0]`` to sample.
        name : str, optional
            Optional name for the resulting ``DiscreteColormap``.

        Returns
        -------
        DiscreteColormap
            Discrete stepped colormap containing the sampled colors.

        Raises
        ------
        ValueError
            If an integer ``n < 1`` is provided.
        """
        if isinstance(n, Sequence) and not isinstance(n, (str, bytes)):
            cols = [
                rgba_to_hex(self.sample_rgba(float(t)), include_alpha=True) for t in n
            ]
        else:
            count = int(n)
            if count < 1:
                raise ValueError(f"n must be >= 1, got {n!r}")
            cols = (
                [rgba_to_hex(self.sample_rgba(0.5), include_alpha=True)]
                if count == 1
                else [
                    rgba_to_hex(
                        self.sample_rgba(i / float(count - 1)), include_alpha=True
                    )
                    for i in range(count)
                ]
            )
        from ._colors_subclasses import DiscreteColormap

        return DiscreteColormap(cols, name=name or self.base_name)

    def reversed(self) -> Colormap:
        """Return a reversed copy of this colormap.

        Returns
        -------
        Colormap
            New ``Colormap`` with inverted sampling direction.
        """
        from ._colors_cmap import Colormap

        return Colormap(self, reverse=True)

    def to_plotato_name(self) -> str:
        """Return the canonical Plotato colormap name (with ``_r`` / ``_s`` suffixes).

        Returns
        -------
        str
            Canonical colormap identifier string.
        """
        if self._is_builtin:
            return _format_cmap_suffixes(
                self.base_name,
                self.reverse,
                180.0 if self._shifted_180 else 0.0,
            )
        return self.name

    def __call__(self, t: float | Sequence[float] | np.ndarray) -> str | list[str]:
        if isinstance(t, (int, float, np.number)):
            return self.sample(float(t))
        return [self.sample(float(v)) for v in np.asarray(t, dtype=np.float64).ravel()]

    def __str__(self) -> str:
        return self.to_plotato_name()

    def __repr__(self) -> str:
        return (
            f"Colormap({self.base_name!r}, left={self.left}, right={self.right}, "
            f"reverse={self.reverse}, discrete={self.discrete!r})"
        )
