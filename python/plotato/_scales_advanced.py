"""Exponential, inverse, cutoff, function, geographic latitude, and datetime scale descriptors."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any
from ._typing import ArrayLike, NumericScalar

import numpy as np

from ._scales_basic import BaseScale, _apply_array_or_scalar


class ExpScale(BaseScale):
    """Exponential axis scale ``c * a ** (b * x)`` (or its inverse when ``inverse=True``).

    Parameters
    ----------
    a : float, default: math.e
        Strictly positive finite exponential base (``1.0`` aliases ``math.e``).
    b : float, default: 1.0
        Non-zero finite exponent multiplier.
    c : float, default: 1.0
        Non-zero finite prefactor multiplying the exponential term.
    inverse : bool, default: False
        If ``True``, swap forward and inverse directions so ``forward`` applies
        the logarithmic inverse.

    Raises
    ------
    ValueError
        If any parameter is non-finite, ``a <= 0``, or ``b == 0`` or ``c == 0``.
    """

    kind = "exp"
    name = "exp"

    def __init__(
        self,
        a: float = math.e,
        b: float = 1.0,
        c: float = 1.0,
        inverse: bool = False,
    ) -> None:
        fa = float(a)
        fb = float(b)
        fc = float(c)
        if not (math.isfinite(fa) and math.isfinite(fb) and math.isfinite(fc)):
            raise ValueError("ExpScale parameters must be finite")
        if fa <= 0.0:
            raise ValueError(f"ExpScale base 'a' must be > 0, got {a!r}")
        if fb == 0.0 or fc == 0.0:
            raise ValueError("ExpScale parameters 'b' and 'c' must be non-zero")
        self.a = fa
        self.b = fb
        self.c = fc
        self.inverse_mode = bool(inverse)

    def _eff_base(self) -> float:
        return math.e if self.a == 1.0 else self.a

    def _fwd_exp(self, x: NumericScalar | ArrayLike) -> object:
        base = self._eff_base()
        return _apply_array_or_scalar(
            x, lambda arr: self.c * np.power(base, self.b * arr)
        )

    def _inv_exp(self, y: NumericScalar | ArrayLike) -> object:
        base = self._eff_base()
        log_b = math.log(base)

        def _inv(arr: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = arr / self.c
                safe = np.where(ratio > 0.0, ratio, np.nan)
                return np.log(safe) / (self.b * log_b)

        return _apply_array_or_scalar(y, _inv)

    def forward(self, x: NumericScalar | ArrayLike) -> Any:
        """Apply the forward exponential (or logarithmic when ``inverse=True``) transform.

        Parameters
        ----------
        x : float or array-like of float
            Scalar or array of data coordinate(s) to transform into scale space.

        Returns
        -------
        float or numpy.ndarray
            Transformed coordinate(s) in scale space.
        """
        return self._inv_exp(x) if self.inverse_mode else self._fwd_exp(x)

    def inverse(self, y: ArrayLike) -> Any:
        """Invert the exponential (or logarithmic when ``inverse=True``) transform.

        Parameters
        ----------
        y : float or array-like of float
            Scalar or array of scaled coordinate(s) to invert back into data space.

        Returns
        -------
        float or numpy.ndarray
            Recovered data-space coordinate(s).
        """
        return self._fwd_exp(y) if self.inverse_mode else self._inv_exp(y)

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this exponential scale to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``kind="exp"``, ``a``, ``b``, ``c``, and ``inverse``.
        """
        return {
            "kind": "exp",
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "inverse": self.inverse_mode,
        }

    def __repr__(self) -> str:
        return f"ExpScale(a={self.a!r}, b={self.b!r}, c={self.c!r}, inverse={self.inverse_mode!r})"


class InverseScale(BaseScale):
    """Reciprocal axis scale ``1 / x`` (self-inverse for non-zero ``x``)."""

    kind = "inverse"
    name = "inverse"

    def forward(self, x: NumericScalar | ArrayLike) -> Any:
        """Transform data coordinates via ``1 / x`` with ``0`` mapped to ``NaN``.

        Parameters
        ----------
        x : float or array-like of float
            Non-zero data coordinate(s) to reciprocate.

        Returns
        -------
        float or numpy.ndarray
            Reciprocal value(s) ``1 / x``, or ``NaN`` at ``0``.
        """

        def _fwd(arr: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(arr != 0.0, 1.0 / arr, np.nan)

        return _apply_array_or_scalar(x, _fwd)

    def inverse(self, y: ArrayLike) -> Any:
        """Invert ``InverseScale`` by applying ``1 / y`` again.

        Parameters
        ----------
        y : float or array-like of float
            Scaled reciprocal coordinate(s) to invert.

        Returns
        -------
        float or numpy.ndarray
            Recovered data-space coordinate(s) ``1 / y``.
        """
        return self.forward(y)

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this reciprocal scale to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "inverse"}``.
        """
        return {"kind": "inverse"}


class CutoffScale(BaseScale):
    """Piecewise cutoff scale supporting alternating ``(thresh1, scale1, ...)`` or ``(thresholds, scales)``.

    Compresses, expands, or excises (via ``math.inf``) selected coordinate
    intervals along an axis while maintaining monotonicity across thresholds.

    Parameters
    ----------
    *args : float or Sequence
        Either alternating ``(thresh_1, scale_1, thresh_2, scale_2, ...)``
        floats (with an optional trailing threshold assuming unit scale ``1.0``
        above it), or a legacy pair ``(thresholds, scales)`` of sequences where
        ``scales`` has length ``len(thresholds) + 1`` and holds ``BaseScale``
        names/instances.

    Raises
    ------
    ValueError
        If no threshold is provided, thresholds are out of order, any scale is
        negative, or the final scale is zero or non-finite.
    """

    kind = "cutoff"
    name = "cutoff"

    def __init__(self, *args: Any) -> None:
        if len(args) == 0:
            raise ValueError("CutoffScale requires at least 1 threshold argument")

        # Backward-compat: CutoffScale(thresholds_seq, scales_seq) where scales_seq holds BaseScale or len==len+1
        if (
            len(args) == 2
            and isinstance(args[0], Sequence)
            and not isinstance(args[0], (str, bytes))
            and isinstance(args[1], Sequence)
            and not isinstance(args[1], (str, bytes))
        ):
            th = [float(v) for v in args[0]]
            if len(th) == 0:
                raise ValueError("CutoffScale requires at least 1 threshold")
            if any(th[i] >= th[i + 1] for i in range(len(th) - 1)):
                raise ValueError("CutoffScale thresholds must be strictly increasing")
            raw_scales = list(args[1])
            if len(raw_scales) == len(th) + 1 and any(
                isinstance(s, (BaseScale, str)) for s in raw_scales
            ):
                from .scales import Scale

                self._legacy_scales: list[BaseScale] | None = [
                    Scale(s) for s in raw_scales
                ]
                self.thresholds = th
                self.scales: list[Any] = list(self._legacy_scales)
                self._dists = np.array([], dtype=np.float64)
                return

        self._legacy_scales = None
        flat = list(args)
        if len(flat) % 2 == 1:
            flat.append(1.0)
        th = [float(v) for v in flat[::2]]
        sc_vals = [float(s) for s in flat[1::2]]
        if any(s < 0.0 for s in sc_vals):
            raise ValueError("CutoffScale scales must be non-negative")
        if not math.isfinite(sc_vals[-1]) or sc_vals[-1] == 0.0:
            raise ValueError("Final CutoffScale scale must be finite and > 0")
        if any(th[i] > th[i + 1] for i in range(len(th) - 1)):
            raise ValueError(
                "CutoffScale thresholds must be monotonically non-decreasing"
            )

        self.thresholds = th
        self.scales = sc_vals
        diffs = np.diff(np.asarray(th, dtype=np.float64))
        with np.errstate(divide="ignore", invalid="ignore"):
            seg_dists = diffs / np.asarray(sc_vals[:-1], dtype=np.float64)
        self._dists = np.concatenate((np.asarray([th[0]], dtype=np.float64), seg_dists))

    def forward(self, x: NumericScalar | ArrayLike) -> Any:
        """Apply the piecewise cutoff transformation to data coordinates ``x``.

        Parameters
        ----------
        x : float or array-like of float
            Data coordinate(s) to transform across cutoff intervals.

        Returns
        -------
        float or numpy.ndarray
            Piecewise-scaled coordinate(s).
        """
        if self._legacy_scales is not None:

            def _fwd_legacy(arr: np.ndarray) -> np.ndarray:
                out = np.empty_like(arr, dtype=np.float64)
                offset = 0.0
                for idx, sc in enumerate(self._legacy_scales or []):
                    lo = -np.inf if idx == 0 else self.thresholds[idx - 1]
                    hi = (
                        np.inf
                        if idx == len(self._legacy_scales or []) - 1
                        else self.thresholds[idx]
                    )
                    if idx == 0:
                        mask = arr <= hi
                    elif idx == len(self._legacy_scales or []) - 1:
                        mask = arr > lo
                    else:
                        mask = (arr > lo) & (arr <= hi)
                    anchor_lo = 0.0 if idx == 0 else float(sc.forward(lo))
                    if np.any(mask):
                        vals = np.asarray(sc.forward(arr[mask]), dtype=np.float64)
                        out[mask] = offset + (vals - anchor_lo)
                    if idx < len(self.thresholds):
                        anchor_hi = float(sc.forward(hi))
                        offset += anchor_hi - anchor_lo
                return out

            return _apply_array_or_scalar(x, _fwd_legacy)

        threshs = np.asarray(self.thresholds, dtype=np.float64)
        scales = np.asarray(self.scales, dtype=np.float64)
        cum_dists = np.cumsum(self._dists)

        def _fwd(arr: np.ndarray) -> np.ndarray:
            out = arr.copy()
            j = np.asarray(np.searchsorted(threshs, arr))
            mask = j > 0
            if np.any(mask):
                idx = j[mask] - 1
                with np.errstate(divide="ignore", invalid="ignore"):
                    out[mask] = (
                        cum_dists[idx] + (arr[mask] - threshs[idx]) / scales[idx]
                    )
            return out

        return _apply_array_or_scalar(x, _fwd)

    def inverse(self, y: ArrayLike) -> Any:
        """Invert the piecewise cutoff transformation from scaled coordinates ``y``.

        Parameters
        ----------
        y : float or array-like of float
            Scaled coordinate(s) to map back to data space.

        Returns
        -------
        float or numpy.ndarray
            Recovered data-space coordinate(s).
        """
        if self._legacy_scales is not None:
            y_thresh: list[float] = []
            offset = 0.0
            for idx in range(len(self.thresholds)):
                sc = self._legacy_scales[idx]
                lo = 0.0 if idx == 0 else float(sc.forward(self.thresholds[idx - 1]))
                hi = float(sc.forward(self.thresholds[idx]))
                offset += hi - lo
                y_thresh.append(offset)

            def _inv_legacy(arr: np.ndarray) -> np.ndarray:
                out = np.empty_like(arr, dtype=np.float64)
                seg_offset = 0.0
                for idx, sc in enumerate(self._legacy_scales or []):
                    lo_y = -np.inf if idx == 0 else y_thresh[idx - 1]
                    hi_y = (
                        np.inf
                        if idx == len(self._legacy_scales or []) - 1
                        else y_thresh[idx]
                    )
                    if idx == 0:
                        mask = arr <= hi_y
                    elif idx == len(self._legacy_scales or []) - 1:
                        mask = arr > lo_y
                    else:
                        mask = (arr > lo_y) & (arr <= hi_y)
                    anchor_x = (
                        0.0 if idx == 0 else float(sc.forward(self.thresholds[idx - 1]))
                    )
                    if np.any(mask):
                        local = (arr[mask] - seg_offset) + anchor_x
                        out[mask] = np.asarray(sc.inverse(local), dtype=np.float64)
                    if idx < len(y_thresh):
                        seg_offset = y_thresh[idx]
                return out

            return _apply_array_or_scalar(y, _inv_legacy)

        y_thresh_arr = np.cumsum(self._dists)
        inv_scales = 1.0 / np.asarray(self.scales, dtype=np.float64)
        orig_thresh = np.asarray(self.thresholds, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_diffs = np.diff(y_thresh_arr) / inv_scales[:-1]
        # Preserve exact jumps when a forward scale was infinite
        for i, sc_val in enumerate(self.scales[:-1]):
            if not math.isfinite(sc_val):
                inv_diffs[i] = orig_thresh[i + 1] - orig_thresh[i]
        inv_dists = np.concatenate(
            (np.asarray([y_thresh_arr[0]], dtype=np.float64), inv_diffs)
        )
        cum_inv_dists = np.cumsum(inv_dists)

        def _inv(arr: np.ndarray) -> np.ndarray:
            out = arr.copy()
            j = np.asarray(np.searchsorted(y_thresh_arr, arr))
            mask = j > 0
            if np.any(mask):
                idx = j[mask] - 1
                with np.errstate(divide="ignore", invalid="ignore"):
                    out[mask] = (
                        cum_inv_dists[idx]
                        + (arr[mask] - y_thresh_arr[idx]) / inv_scales[idx]
                    )
            return out

        return _apply_array_or_scalar(y, _inv)

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this cutoff scale to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary containing ``kind="cutoff"``, ``thresholds``, and ``scales``.
        """
        return {
            "kind": "cutoff",
            "thresholds": list(self.thresholds),
            "scales": [
                s.to_plotato_spec() if isinstance(s, BaseScale) else float(s)
                for s in self.scales
            ],
        }

    def __repr__(self) -> str:
        return f"CutoffScale(thresholds={self.thresholds!r}, scales={self.scales!r})"


class FuncScale(BaseScale):
    """User-defined arbitrary forward/inverse function axis scale.

    Parameters
    ----------
    functions : tuple[Callable[[Any], Any], Callable[[Any], Any]]
        Two-element tuple ``(forward, inverse)`` of callables implementing the
        monotonic coordinate transform and its inverse.

    Raises
    ------
    ValueError
        If ``functions`` is not a 2-element tuple or list.
    TypeError
        If either element of ``functions`` is not callable.
    """

    kind = "function"
    name = "function"

    def __init__(
        self, functions: tuple[Callable[[Any], object], Callable[[Any], object]]
    ) -> None:
        if not isinstance(functions, (tuple, list)) or len(functions) != 2:
            raise ValueError(
                "FuncScale expects a 2-tuple (forward, inverse) of callables"
            )
        fwd, inv = functions
        if not callable(fwd) or not callable(inv):
            raise TypeError("FuncScale forward and inverse functions must be callable")
        self._forward_fn = fwd
        self._inverse_fn = inv
        self.functions = (fwd, inv)

    def forward(self, x: NumericScalar | ArrayLike) -> Any:
        """Apply the user-supplied forward transform to ``x``.

        Parameters
        ----------
        x : float or array-like
            Data coordinate(s) passed to ``functions[0]``.

        Returns
        -------
        Any
            Output of ``functions[0](x)``.
        """
        return self._forward_fn(x)

    def inverse(self, y: ArrayLike) -> Any:
        """Apply the user-supplied inverse transform to ``y``.

        Parameters
        ----------
        y : float or array-like
            Scaled coordinate(s) passed to ``functions[1]``.

        Returns
        -------
        Any
            Output of ``functions[1](y)``.
        """
        return self._inverse_fn(y)

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this custom function scale to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "function"}``.
        """
        return {"kind": "function"}

    def __repr__(self) -> str:
        return f"FuncScale(({self._forward_fn!r}, {self._inverse_fn!r}))"


class MercatorLatitudeScale(BaseScale):
    """Mercator latitude scale ``ln(tan(pi/4 + lat/2))`` for degrees in ``(-thresh, thresh)``.

    Parameters
    ----------
    thresh : float, default: 85.0
        Maximum absolute latitude in degrees strictly within ``(0, 90)`` at
        which input latitudes are clipped before transformation.

    Raises
    ------
    ValueError
        If ``thresh`` is not strictly between ``0`` and ``90`` degrees.
    """

    kind = "mercator"
    name = "mercator"

    def __init__(self, thresh: float = 85.0) -> None:
        t = float(thresh)
        if not (0.0 < t < 90.0):
            raise ValueError(f"thresh must be in (0, 90), got {thresh!r}")
        self.thresh = t

    def forward(self, x: NumericScalar | ArrayLike) -> Any:
        """Transform latitude degrees ``x`` to Mercator y-coordinates.

        Parameters
        ----------
        x : float or array-like of float
            Latitude value(s) in degrees (clipped to ``[-thresh, thresh]``).

        Returns
        -------
        float or numpy.ndarray
            Mercator-projected coordinate(s).
        """
        t = self.thresh

        def _fwd(arr: np.ndarray) -> np.ndarray:
            clipped = np.clip(arr, -t, t)
            return np.log(np.tan(np.pi / 4.0 + np.deg2rad(clipped) / 2.0))

        return _apply_array_or_scalar(x, _fwd)

    def inverse(self, y: ArrayLike) -> Any:
        """Transform Mercator y-coordinates ``y`` back to latitude degrees.

        Parameters
        ----------
        y : float or array-like of float
            Mercator-projected coordinate(s) to invert.

        Returns
        -------
        float or numpy.ndarray
            Latitude value(s) in degrees.
        """
        return _apply_array_or_scalar(
            y, lambda a: np.rad2deg(2.0 * np.arctan(np.exp(a)) - np.pi / 2.0)
        )

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this Mercator latitude scale to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "mercator", "thresh": self.thresh}``.
        """
        return {"kind": "mercator", "thresh": self.thresh}

    def __repr__(self) -> str:
        return f"MercatorLatitudeScale(thresh={self.thresh!r})"


class SineLatitudeScale(BaseScale):
    """Equal-area sine latitude scale ``sin(deg2rad(lat))``."""

    kind = "sine"
    name = "sine"

    def forward(self, x: NumericScalar | ArrayLike) -> Any:
        """Transform latitude degrees ``x`` into equal-area ``sin(lat)`` coordinates.

        Parameters
        ----------
        x : float or array-like of float
            Latitude value(s) in degrees (clipped to ``[-90, 90]``).

        Returns
        -------
        float or numpy.ndarray
            Sine-latitude coordinate(s) in ``[-1, 1]``.
        """
        return _apply_array_or_scalar(
            x, lambda a: np.sin(np.deg2rad(np.clip(a, -90.0, 90.0)))
        )

    def inverse(self, y: ArrayLike) -> Any:
        """Transform ``sin(lat)`` coordinates ``y`` back into latitude degrees.

        Parameters
        ----------
        y : float or array-like of float
            Sine-latitude coordinate(s) in ``[-1, 1]``.

        Returns
        -------
        float or numpy.ndarray
            Latitude value(s) in degrees.
        """
        return _apply_array_or_scalar(
            y, lambda a: np.rad2deg(np.arcsin(np.clip(a, -1.0, 1.0)))
        )

    def to_plotato_spec(self) -> dict[str, Any]:
        """Serialize this sine latitude scale to a Plotato specification dictionary.

        Returns
        -------
        dict[str, Any]
            Dictionary ``{"kind": "sine"}``.
        """
        return {"kind": "sine"}


class DatetimeScale(BaseScale):
    """Datetime axis scale descriptor for Unix-epoch timestamp coordinates."""

    kind = "datetime"
    name = "datetime"

    def to_plotato_spec(self) -> str:
        """Serialize this datetime scale to the ``"datetime"`` specification string.

        Returns
        -------
        str
            The literal specification identifier ``"datetime"``.
        """
        return "datetime"
