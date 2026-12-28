"""Core ``Colormap`` class definition and constructor."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any
from ._typing import ColorLike, ColorSequence

import numpy as np

from ._colors_cmap_helpers import (
    _format_cmap_suffixes,
    _interpolate_stops,
    _is_scalar_num,
    _lookup_builtin_stops,
    _lookup_custom_cmap,
    _scalar_cmap_opt,
    _split_cmap_suffixes,
)
from ._colors_cmap_ops import _ColormapOpsMixin
from ._colors_convert import _clamp01, parse_color_rgba


class Colormap(_ColormapOpsMixin):
    r"""UltraPlot-style colormap helper with composition, slicing, cut, shift, alpha, and discretization.

    Constructs continuous, perceptual, discrete, or concatenated colormaps from
    built-in names, color sequences, ``Cycle`` objects, or multiple colormaps
    merged sequentially.

    Parameters
    ----------
    *args : str, Colormap, Cycle, or Sequence
        One or more built-in/registered colormap names, color specifications,
        ``Colormap``/``Cycle`` instances, or color lists to construct or merge.
        Also supports legacy positional slicing ``Colormap(name, left, right)``.
    name : str, optional
        Explicit name assigned to the resulting colormap.
    left : float or Sequence[float], default: 0.0
        Lower fractional truncation bound in ``[0.0, 1.0)`` (or per-input
        sequence when merging multiple colormaps).
    right : float or Sequence[float], default: 1.0
        Upper fractional truncation bound in ``(0.0, 1.0]`` (or per-input
        sequence when merging multiple colormaps).
    cut : float or Sequence[float | None], optional
        Central fraction to punch out (positive) or expand (negative) from a
        diverging colormap.
    reverse : bool or Sequence[bool], default: False
        If ``True``, reverse colormap direction (or per-input booleans when
        merging).
    shift : float or Sequence[float], default: 0.0
        Cyclic phase rotation in degrees (``0`` to ``360``).
    discrete : int or bool, optional
        Optional number of discrete color bins (``True`` defaults to ``10``).
    listmode : {"continuous", "perceptual", "discrete"}, optional
        Interpolation mode used when constructing from an explicit color list.
    alpha : float or Sequence[float], optional
        Uniform opacity or alpha ramp applied across the colormap.
    gamma : float, default: 1.0
        Strictly positive finite gamma exponent warping the sampling coordinate
        ``t ** gamma``.
    samples : int or Sequence[int | float], optional
        Number of sampled bins or per-component sample counts.
    cyclic : bool, default: False
        Mark this colormap as cyclic (endpoints wrap smoothly).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(-2.5, 2.5, 40)
    >>> X, Y = np.meshgrid(x, x)
    >>> Z = np.sin(X) * np.cos(Y) + 0.35 * np.exp(-(X**2 + Y**2))
    >>> cmap = plt.Colormap("viridis", left=0.1, right=0.92).cut(0.0)
    >>> fig, ax = plt.subplots(refwidth=3.5)
    >>> m = ax.pcolormesh(X, Y, Z, cmap=cmap)
    >>> ax.colorbar(m, label=r"Potential ($\Phi$)")
    >>> ax.format(xlabel="Coordinate ($x$)", ylabel="Coordinate ($y$)", title="Sliced Colormap Field")
    >>> svg = fig.to_svg()
    """

    _shifted_180: bool = False

    def __init__(
        self,
        *args: Any,
        name: str | None = None,
        left: float | Sequence[float] = 0.0,
        right: float | Sequence[float] = 1.0,
        cut: float | Sequence[float | None] | None = None,
        reverse: bool | Sequence[bool] = False,
        shift: float | Sequence[float] = 0.0,
        discrete: int | bool | None = None,
        listmode: str | None = None,
        alpha: float | Sequence[float] | None = None,
        gamma: float = 1.0,
        samples: int | Sequence[int | float] | None = None,
        cyclic: bool = False,
    ) -> None:
        self.listmode: str | None = (
            str(listmode).strip().lower() if listmode is not None else None
        )
        if len(args) == 0:
            raise ValueError(
                "Colormap requires at least one colormap or color argument"
            )

        # Backward compatibility: Colormap(name, left, right) positional form
        if len(args) in (2, 3) and all(_is_scalar_num(a) for a in args[1:]):
            left = float(args[1])
            if len(args) == 3:
                right = float(args[2])
            args = (args[0],)

        gamma_f = float(gamma)
        if not math.isfinite(gamma_f) or gamma_f <= 0.0:
            raise ValueError(f"gamma must be finite and > 0, got {gamma!r}")

        is_seq_samples = isinstance(samples, Sequence) and not isinstance(
            samples, (str, bytes)
        )
        samples_scalar: Any = samples
        if discrete is True:
            disc_n: int | None = (
                int(samples_scalar)
                if (samples_scalar is not None and not is_seq_samples)
                else 10
            )
        elif discrete is False or discrete is None:
            disc_n = (
                int(samples_scalar)
                if (samples_scalar is not None and not is_seq_samples)
                else None
            )
        else:
            disc_n = int(discrete)
        if disc_n is not None and disc_n < 1:
            raise ValueError(f"discrete/samples must be >= 1, got {disc_n!r}")

        self.gamma = 1.0
        self._stops: list[tuple[float, float, float, float]] = []
        self.shift = 0.0
        self._shifted_180 = False
        self.cut_val: float | None = None
        self._alpha: float | Sequence[float] | None = None
        self._under: tuple[float, float, float, float] | None = None
        self._over: tuple[float, float, float, float] | None = None
        self._bad: tuple[float, float, float, float] | None = None
        self.cyclic = bool(cyclic)
        self._cyclic = self.cyclic

        if len(args) > 1:
            # Multi-argument merging: expand per-arg options when sequences match len(args)
            n_args = len(args)

            def _per_arg(opt: object, default: object) -> list[object]:
                if (
                    isinstance(opt, Sequence)
                    and not isinstance(opt, (str, bytes))
                    and len(opt) == n_args
                ):
                    return list(opt)
                return [default] * n_args

            lefts = _per_arg(left, 0.0)
            rights = _per_arg(right, 1.0)
            cuts = _per_arg(cut, None)
            revs = _per_arg(reverse, False)
            shifts = _per_arg(shift, 0.0)
            sampless = _per_arg(samples, None) if is_seq_samples else [None] * n_args
            parts = [
                Colormap(
                    a,
                    left=l_i,
                    right=r_i,
                    cut=c_i,
                    reverse=rv_i,
                    shift=sh_i,
                    samples=sp_i,
                    listmode=self.listmode,
                )
                for a, l_i, r_i, c_i, rv_i, sh_i, sp_i in zip(
                    args, lefts, rights, cuts, revs, shifts, sampless
                )
            ]
            merged = parts[0].append(*parts[1:], name=name)
            self.base_name = merged.base_name
            self._stops = list(merged._stops)
            self._is_builtin = False
            self.left = 0.0
            self.right = 1.0
            self.reverse = False
            self.discrete = disc_n
            self.gamma = gamma_f
            if not (isinstance(left, Sequence) and not isinstance(left, (str, bytes))):
                left_scalar: Any = left
                right_scalar: Any = right
                l_val = float(left_scalar)
                r_val = float(right_scalar)
                if not (0.0 <= l_val < r_val <= 1.0):
                    raise ValueError(
                        f"Colormap slice requires 0.0 <= left < right <= 1.0, got left={l_val}, right={r_val}"
                    )
                self.left = l_val
                self.right = r_val
            if not (
                isinstance(reverse, Sequence) and not isinstance(reverse, (str, bytes))
            ) and bool(reverse):
                self.reverse = True
            if (
                not (isinstance(cut, Sequence) and not isinstance(cut, (str, bytes)))
                and cut is not None
                and float(cut) != 0.0
            ):
                cut_cm = self.cut(cut=float(cut), left=self.left, right=self.right)
                self._stops = cut_cm._stops
                self.left = 0.0
                self.right = 1.0
                self.cut_val = float(cut)
            if (
                not (
                    isinstance(shift, Sequence) and not isinstance(shift, (str, bytes))
                )
                and float(shift) % 360.0 != 0.0
            ):
                sh_cm = self.shifted(float(shift))
                self._stops = sh_cm._stops
                self.shift = float(shift) % 360.0
            if alpha is not None:
                self.set_alpha(alpha)
            if name is not None:
                self.base_name = str(name)
                self.name = str(name)
            else:
                self.name = f"{self.base_name}_r" if self.reverse else self.base_name
            return

        args_tuple: tuple[Any, ...] = args
        src = args_tuple[0]
        left_f = float(_scalar_cmap_opt(left, 0.0))
        right_f = float(_scalar_cmap_opt(right, 1.0))
        if not (0.0 <= left_f < right_f <= 1.0):
            raise ValueError(
                f"Colormap slice requires 0.0 <= left < right <= 1.0, got left={left_f}, right={right_f}"
            )
        rev = bool(_scalar_cmap_opt(reverse, False))
        cut_raw = _scalar_cmap_opt(cut, None)
        cut_f = float(cut_raw) if cut_raw is not None else None
        shift_f = float(_scalar_cmap_opt(shift, 0.0)) % 360.0

        if isinstance(src, Colormap):
            self.base_name = src.base_name
            self._stops = list(src._stops)
            self._is_builtin = src._is_builtin
            self.left = src.left + (src.right - src.left) * left_f
            self.right = src.left + (src.right - src.left) * right_f
            self.reverse = src.reverse ^ rev
            self.discrete = disc_n if disc_n is not None else src.discrete
            if self.listmode is None:
                self.listmode = getattr(src, "listmode", None)
            self.gamma = src.gamma * gamma_f
            self.shift = src.shift
            self._shifted_180 = bool(getattr(src, "_shifted_180", False))
            self.cut_val = src.cut_val
            self._alpha = src._alpha
            self._under = getattr(src, "_under", None)
            self._over = getattr(src, "_over", None)
            self._bad = getattr(src, "_bad", None)
            self.cyclic = src.cyclic or bool(cyclic)
            self._cyclic = self.cyclic
        elif isinstance(src, str):
            raw_base, suffix_rev, suffix_shift = _split_cmap_suffixes(src)
            if not raw_base:
                from ._plotato import available_colormaps as _avail_cmaps
                from .rosti import rosti_error as _rosti_error

                raise ValueError(
                    _rosti_error(
                        "colormap",
                        f"Unknown colormap: {src!r}",
                        value=src,
                        candidates=_avail_cmaps(),
                    )
                )
            custom = _lookup_custom_cmap(raw_base)
            if custom is not None:
                self.base_name = custom.base_name
                self._stops = list(custom._stops)
                self._is_builtin = custom._is_builtin
                self.left = custom.left + (custom.right - custom.left) * left_f
                self.right = custom.left + (custom.right - custom.left) * right_f
                self.reverse = custom.reverse ^ suffix_rev ^ rev
                self.discrete = disc_n if disc_n is not None else custom.discrete
                from ._colors_subclasses import DiscreteColormap

                if isinstance(custom, DiscreteColormap) and self.listmode is None:
                    self.listmode = "discrete"
                self.gamma = custom.gamma * gamma_f
                self._shifted_180 = (
                    bool(getattr(custom, "_shifted_180", False)) ^ suffix_shift
                )
                self.shift = (custom.shift + (180.0 if suffix_shift else 0.0)) % 360.0
                self.cut_val = custom.cut_val
                self._alpha = custom._alpha
                self._under = getattr(custom, "_under", None)
                self._over = getattr(custom, "_over", None)
                self._bad = getattr(custom, "_bad", None)
                self.cyclic = custom.cyclic or bool(cyclic) or suffix_shift
                self._cyclic = self.cyclic
            elif (builtin := _lookup_builtin_stops(raw_base)) is not None:
                canon, rgba_stops, is_cyclic = builtin
                self.base_name = canon
                self._stops = rgba_stops
                self._is_builtin = True
                self.left = left_f
                self.right = right_f
                self.reverse = suffix_rev ^ rev
                self._shifted_180 = suffix_shift
                self.shift = 180.0 if suffix_shift else 0.0
                self.discrete = disc_n
                self.gamma = gamma_f
                if is_cyclic or suffix_shift:
                    self.cyclic = True
                    self._cyclic = True
            else:
                loaded_mpl = False
                try:
                    from matplotlib import colormaps as mpl_cmaps

                    mpl_cm = mpl_cmaps[raw_base]
                    self.base_name = raw_base
                    self._stops = [
                        (float(c[0]), float(c[1]), float(c[2]), float(c[3]))
                        for c in (mpl_cm(u) for u in np.linspace(0.0, 1.0, 256))
                    ]
                    self._is_builtin = False
                    loaded_mpl = True
                except (ImportError, KeyError, TypeError, ValueError):
                    loaded_mpl = False

                if not loaded_mpl:
                    # Single-color monochrome perceptual colormap (e.g. Colormap('red') or Colormap('#2b5b84'))
                    try:
                        mono_rgba = parse_color_rgba(raw_base)
                    except (ValueError, TypeError) as exc:
                        from ._plotato import available_colormaps as _avail_cmaps
                        from .rosti import rosti_error as _rosti_error

                        raise ValueError(
                            _rosti_error(
                                "colormap",
                                f"Unknown colormap: {src!r}",
                                value=src,
                                candidates=_avail_cmaps(),
                            )
                        ) from exc
                    from ._colors_perceptual import PerceptualColormap

                    mono = PerceptualColormap.from_color(raw_base, mono_rgba)
                    self.base_name = mono.base_name
                    self._stops = list(mono._stops)
                    self._is_builtin = False
                self.left = left_f
                self.right = right_f
                self.reverse = suffix_rev ^ rev
                self._shifted_180 = suffix_shift
                self.shift = 180.0 if suffix_shift else 0.0
                if suffix_shift:
                    self.cyclic = True
                    self._cyclic = True
                self.discrete = disc_n
                self.gamma = gamma_f
        elif isinstance(src, Mapping):
            from ._colors_perceptual import PerceptualColormap
            from ._colors_subclasses import ContinuousColormap

            if any(
                str(k).lower() in ("r", "red", "g", "green", "b", "blue") for k in src
            ):
                built: Colormap = ContinuousColormap(src, name=name or "custom")
            else:
                built = PerceptualColormap.from_hsl(name or "custom", **src)
            self.base_name = built.base_name
            self._stops = list(built._stops)
            self._is_builtin = False
            self.left = left_f
            self.right = right_f
            self.reverse = rev
            self.discrete = disc_n
            self.gamma = gamma_f
        elif isinstance(src, Sequence):
            if len(src) == 0:
                raise ValueError("Colormap stop sequence must not be empty")
            if all(isinstance(item, Colormap) for item in src):
                merged = src[0].append(*src[1:], name=name)
                self.base_name = merged.base_name
                self._stops = list(merged._stops)
                self._is_builtin = False
            elif (
                isinstance(src[0], (tuple, list))
                and len(src[0]) == 2
                and _is_scalar_num(src[0][0])
            ):
                from ._colors_subclasses import ContinuousColormap

                built = ContinuousColormap(src, name=name or "custom")
                self.base_name = built.base_name
                self._stops = list(built._stops)
                self._is_builtin = False
            else:
                self.base_name = "custom"
                self._stops = [parse_color_rgba(c) for c in src]
                self._is_builtin = False
                if self.listmode == "discrete" and disc_n is None:
                    disc_n = len(self._stops)
            self.left = left_f
            self.right = right_f
            self.reverse = rev
            self.discrete = disc_n
            self.gamma = gamma_f
        elif callable(src) and hasattr(src, "name"):
            raw_name = str(getattr(src, "name", "custom"))
            self.base_name = raw_name
            src_fn: Any = src
            self._stops = [
                (float(c[0]), float(c[1]), float(c[2]), float(c[3]))
                for c in (src_fn(float(u)) for u in np.linspace(0.0, 1.0, 256))
            ]
            self._is_builtin = False
            self.left = left_f
            self.right = right_f
            self.reverse = rev
            self.discrete = disc_n
            self.gamma = gamma_f
        else:
            raise TypeError(
                f"Colormap name must be str, Colormap, or sequence, got {type(src).__name__}"
            )

        if is_seq_samples and isinstance(samples, Sequence):
            sample_vals = [float(t) for t in samples]
            if (
                len(sample_vals) == 1
                and isinstance(samples[0], (int, np.integer))
                and int(samples[0]) > 1
            ):
                self.discrete = int(samples[0])
            elif len(sample_vals) > 0:
                self._stops = [self.sample_rgba(t) for t in sample_vals]
                self._is_builtin = False
                self.left = 0.0
                self.right = 1.0
                self.reverse = False
                self._shifted_180 = False
                self.discrete = len(self._stops)
                self.listmode = "discrete"

        if cut_f is not None and cut_f != 0.0:
            cut_cm = self.cut(cut=cut_f, left=self.left, right=self.right)
            self._stops = cut_cm._stops
            self._is_builtin = False
            self.left = 0.0
            self.right = 1.0
            self.reverse = False
            self._shifted_180 = False
            self.cut_val = cut_f

        if shift_f != 0.0:
            sh_cm = self.shifted(shift_f)
            self._stops = sh_cm._stops
            self._is_builtin = False
            self.left = 0.0
            self.right = 1.0
            self.reverse = False
            self._shifted_180 = False
            self.shift = (self.shift + shift_f) % 360.0

        if alpha is not None:
            self.set_alpha(alpha)

        if name is not None:
            self.base_name = str(name)
            self.name = str(name)
        else:
            self.name = _format_cmap_suffixes(
                self.base_name, self.reverse, 180.0 if self._shifted_180 else 0.0
            )

    def _map_t(self, t: float) -> float:
        u = 0.0 if not np.isfinite(t) else min(1.0, max(0.0, float(t)))
        if self.discrete is not None:
            if self.discrete == 1:
                u = 0.5
            else:
                idx = min(self.discrete - 1, int(u * self.discrete))
                u = idx / float(self.discrete - 1)
        if self.gamma != 1.0:
            u = u**self.gamma
        if self.reverse:
            u = 1.0 - u
        u = self.left + (self.right - self.left) * u
        if self._shifted_180:
            u = (u + 0.5) % 1.0
        return u

    def sample_rgba(self, t: float) -> tuple[float, float, float, float]:
        """Sample an ``[0, 1]`` RGBA tuple at normalized position ``t``.

        Parameters
        ----------
        t : float
            Normalized position in ``[0.0, 1.0]`` (clamped; non-finite maps to ``0.0``).

        Returns
        -------
        tuple[float, float, float, float]
            Sampled ``(r, g, b, a)`` tuple in ``[0.0, 1.0]``.
        """
        if (
            self.listmode == "discrete"
            and self.discrete is not None
            and self.discrete == len(self._stops)
            and self.gamma == 1.0
            and len(self._stops) > 0
        ):
            u = 0.0 if not np.isfinite(t) else min(1.0, max(0.0, float(t)))
            if self.reverse:
                u = 1.0 - u
            u = self.left + (self.right - self.left) * u
            if self._shifted_180:
                u = (u + 0.5) % 1.0
            idx = min(len(self._stops) - 1, int(u * len(self._stops)))
            return self._stops[idx]
        return _interpolate_stops(self._stops, self._map_t(t))

    def set_under(
        self, color: ColorLike | ColorSequence = "k", alpha: float | None = None
    ) -> Colormap:
        """Set the color for out-of-range low values below ``vmin``.

        Parameters
        ----------
        color : str, tuple, or array-like, default: "k"
            Color specification used for under-range values.
        alpha : float, optional
            Optional opacity override in ``[0.0, 1.0]``.

        Returns
        -------
        Colormap
            This colormap instance (mutated in place for chaining).
        """
        r, g, b, a = parse_color_rgba(color)
        if alpha is not None:
            a = _clamp01(float(alpha))
        self._under = (r, g, b, a)
        return self

    def set_over(
        self, color: ColorLike | ColorSequence = "k", alpha: float | None = None
    ) -> Colormap:
        """Set the color for out-of-range high values above ``vmax``.

        Parameters
        ----------
        color : str, tuple, or array-like, default: "k"
            Color specification used for over-range values.
        alpha : float, optional
            Optional opacity override in ``[0.0, 1.0]``.

        Returns
        -------
        Colormap
            This colormap instance (mutated in place for chaining).
        """
        r, g, b, a = parse_color_rgba(color)
        if alpha is not None:
            a = _clamp01(float(alpha))
        self._over = (r, g, b, a)
        return self

    def set_bad(
        self,
        color: ColorLike | ColorSequence = (0.0, 0.0, 0.0, 0.0),
        alpha: float | None = None,
    ) -> Colormap:
        """Set the color for masked or ``NaN`` values.

        Parameters
        ----------
        color : str, tuple, or array-like, default: (0.0, 0.0, 0.0, 0.0)
            Color specification used for invalid/missing values.
        alpha : float, optional
            Optional opacity override in ``[0.0, 1.0]``.

        Returns
        -------
        Colormap
            This colormap instance (mutated in place for chaining).
        """
        r, g, b, a = parse_color_rgba(color)
        if alpha is not None:
            a = _clamp01(float(alpha))
        self._bad = (r, g, b, a)
        return self

    def get_under(self) -> tuple[float, float, float, float]:
        """Return the RGBA tuple used for under-range values.

        Returns
        -------
        tuple[float, float, float, float]
            Configured under-range RGBA tuple, or ``sample_rgba(0.0)`` if unset.
        """
        return self._under if self._under is not None else self.sample_rgba(0.0)

    def get_over(self) -> tuple[float, float, float, float]:
        """Return the RGBA tuple used for over-range values.

        Returns
        -------
        tuple[float, float, float, float]
            Configured over-range RGBA tuple, or ``sample_rgba(1.0)`` if unset.
        """
        return self._over if self._over is not None else self.sample_rgba(1.0)

    def get_bad(self) -> tuple[float, float, float, float]:
        """Return the RGBA tuple used for masked or ``NaN`` values.

        Returns
        -------
        tuple[float, float, float, float]
            Configured bad-value RGBA tuple, or transparent black if unset.
        """
        return self._bad if self._bad is not None else (0.0, 0.0, 0.0, 0.0)
