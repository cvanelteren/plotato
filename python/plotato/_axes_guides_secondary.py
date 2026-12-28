"""Secondary/dual axes, hawkeye, curved text, and zoom indicator methods for Plotato Axes."""

from __future__ import annotations

import logging

import json
import math
from collections.abc import Callable, Sequence
from typing import Any, TYPE_CHECKING, cast
import numpy as np
from ._axes_helpers import (
    _compute_nice_ticks,
    _find_axes_layout_entry,
    _format_nice_tick,
)

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _AxesGuidesSecondaryMixin(_MixinBase):
    """Secondary/dual axes, hawkeye, curved text, and zoom indicator methods for Plotato Axes."""

    def _secondary_axis_impl(
        self,
        axis_kind: str,
        location: str,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None,
        ticks: Sequence[float] | None,
        labels: Sequence[str] | None,
        label: str | None,
    ) -> Axes:
        loc_norm = location.strip().lower()
        if axis_kind == "x" and loc_norm not in ("top", "t", "bottom", "b"):
            raise ValueError(
                f"secondary_xaxis location must be 'top' or 'bottom', got {location!r}"
            )
        if axis_kind == "y" and loc_norm not in ("right", "r", "left", "l"):
            raise ValueError(
                f"secondary_yaxis location must be 'right' or 'left', got {location!r}"
            )

        if functions is not None:
            if not isinstance(functions, Sequence) or len(functions) != 2:
                raise ValueError(
                    "functions must be a (forward, inverse) 2-tuple of callables"
                )
            fwd, inv = functions
            if not callable(fwd) or not callable(inv):
                raise TypeError("functions=(fwd, inv) elements must both be callable")

            layout = json.loads(self._handle.layout_json())
            ax_layout = _find_axes_layout_entry(layout, self._id)
            if ax_layout is None:
                raise ValueError(f"Axes id {self._id} not found in solved layout")
            bounds_key = "x_bounds" if axis_kind == "x" else "y_bounds"
            h_lo, h_hi = (
                float(ax_layout[bounds_key][0]),
                float(ax_layout[bounds_key][1]),
            )
            if h_lo > h_hi:
                h_lo, h_hi = h_hi, h_lo
            span = max(1e-12, abs(h_hi - h_lo))
            eps = 1e-9 * span

            if ticks is None:
                samples = np.linspace(h_lo, h_hi, 65)
                sec_vals: list[float] = []
                for s in samples:
                    try:
                        v = float(fwd(float(s)))
                        if math.isfinite(v):
                            sec_vals.append(v)
                    except (ArithmeticError, TypeError, ValueError) as _exc:
                        _LOGGER.debug(
                            "_axes_guides_secondary._secondary_axis_impl: suppressed %s: %s",
                            type(_exc).__name__,
                            _exc,
                        )
                        continue
                if not sec_vals:
                    raise ValueError(
                        "secondary axis forward function produced no finite values"
                    )
                s_lo, s_hi = min(sec_vals), max(sec_vals)
                sec_ticks, step = _compute_nice_ticks(s_lo, s_hi, target_count=6)
            else:
                sec_ticks = [float(v) for v in ticks]
                step = (
                    (max(sec_ticks) - min(sec_ticks)) / max(1, len(sec_ticks) - 1)
                    if len(sec_ticks) > 1
                    else 1.0
                )

            host_ticks: list[float] = []
            tick_labels: list[str] = []
            for idx, s_val in enumerate(sec_ticks):
                try:
                    h_val = float(inv(float(s_val)))
                except (ArithmeticError, TypeError, ValueError) as _exc:
                    _LOGGER.debug(
                        "_axes_guides_secondary._secondary_axis_impl: suppressed %s: %s",
                        type(_exc).__name__,
                        _exc,
                    )
                    continue
                if not math.isfinite(h_val):
                    continue
                if ticks is None and not (h_lo - eps <= h_val <= h_hi + eps):
                    continue
                host_ticks.append(h_val)
                if labels is not None and idx < len(labels):
                    tick_labels.append(str(labels[idx]))
                else:
                    tick_labels.append(_format_nice_tick(s_val, step))
        else:
            host_ticks = [float(v) for v in ticks] if ticks is not None else []
            if labels is not None:
                tick_labels = [str(lbl) for lbl in labels]
            else:
                tick_labels = [f"{v:g}" for v in host_ticks]

        self._handle.add_secondary_axis(
            self._id,
            side=location,
            tick_values=host_ticks,
            tick_labels=tick_labels,
            label=label,
        )
        return cast("Axes", self)

    def secondary_xaxis(
        self,
        location: str = "top",
        *,
        functions: tuple[Callable[[Any], object], Callable[[Any], object]]
        | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
    ) -> Axes:
        """Add a secondary X axis on ``'top'`` or ``'bottom'``, optionally mapped via ``functions=(fwd, inv)``.

        Parameters
        ----------
        location : {'top', 'bottom', 't', 'b'}, default 'top'
            Edge of the axes where the secondary horizontal axis is drawn.
        functions : tuple of (callable, callable), optional
            Pair ``(forward, inverse)`` mapping host x-data values to secondary-axis
            units and back.
        ticks : sequence of float, optional
            Explicit tick positions (in secondary units when ``functions`` is set,
            otherwise in host data coordinates).
        labels : sequence of str, optional
            Explicit tick label strings aligned with ``ticks``.
        label : str, optional
            Axis label string for the secondary x-axis.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> temp_c = np.linspace(0.0, 100.0, 80)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(temp_c, np.exp(0.03 * temp_c), color="#2563eb")
        >>> ax.secondary_xaxis("top", functions=(lambda c: c + 273.15, lambda k: k - 273.15), label="Temperature ($T$, K)")
        >>> assert len(fig.to_svg()) > 0
        """
        return self._secondary_axis_impl("x", location, functions, ticks, labels, label)

    def secondary_yaxis(
        self,
        location: str = "right",
        *,
        functions: tuple[Callable[[Any], object], Callable[[Any], object]]
        | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
    ) -> Axes:
        """Add a secondary Y axis on ``'right'`` or ``'left'``, optionally mapped via ``functions=(fwd, inv)``.

        Parameters
        ----------
        location : {'right', 'left', 'r', 'l'}, default 'right'
            Edge of the axes where the secondary vertical axis is drawn.
        functions : tuple of (callable, callable), optional
            Pair ``(forward, inverse)`` mapping host y-data values to secondary-axis
            units and back.
        ticks : sequence of float, optional
            Explicit tick positions (in secondary units when ``functions`` is set,
            otherwise in host data coordinates).
        labels : sequence of str, optional
            Explicit tick label strings aligned with ``ticks``.
        label : str, optional
            Axis label string for the secondary y-axis.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 80)
        >>> meters = 100.0 * (1.0 - np.exp(-0.25 * t))
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, meters, color="#0f766e")
        >>> ax.secondary_yaxis("right", functions=(lambda m: m * 3.28084, lambda ft: ft / 3.28084), label="Height ($h$, ft)")
        >>> assert len(fig.to_svg()) > 0
        """
        return self._secondary_axis_impl("y", location, functions, ticks, labels, label)

    def dualx(
        self,
        funcscale: object = "top",
        *,
        location: str | None = None,
        functions: tuple[Callable[[Any], object], Callable[[Any], object]]
        | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Add a dual X axis (UltraPlot shorthand for :meth:`secondary_xaxis`).

        Parameters
        ----------
        funcscale : str, callable, or tuple of (callable, callable), default 'top'
            Either an edge location string (``"top"``/``"bottom"``), a ``(forward, inverse)``
            transform pair, or a self-inverse callable mapping host x to dual x.
        location : {'top', 'bottom', 't', 'b'}, optional
            Explicit edge placement overriding the default ``"top"``.
        functions : tuple of (callable, callable), optional
            Explicit ``(forward, inverse)`` transform pair overriding ``funcscale``.
        ticks : sequence of float, optional
            Explicit tick positions along the dual x-axis.
        labels : sequence of str, optional
            Explicit tick labels corresponding to ``ticks``.
        label : str, optional
            Dual x-axis label text.
        **kwargs : Any
            Additional formatting options forwarded to :meth:`Axes.format`.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x_km = np.linspace(0.0, 50.0, 80)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x_km, np.sin(0.2 * x_km), color="#2563eb")
        >>> ax.dualx((lambda km: km * 0.621371, lambda mi: mi / 0.621371), label="Distance ($d$, mi)")
        >>> assert len(fig.to_svg()) > 0
        """
        if isinstance(funcscale, str):
            loc = funcscale if location is None else location
            funcs = functions
        else:
            loc = "top" if location is None else location
            if functions is not None:
                funcs = functions
            elif isinstance(funcscale, (tuple, list)) and len(funcscale) == 2:
                funcs = (funcscale[0], funcscale[1])
            elif callable(funcscale):
                funcs = (funcscale, funcscale)
            else:
                funcs = None
        ax2 = self._secondary_axis_impl("x", loc, funcs, ticks, labels, label)
        if kwargs:
            ax2.format(**kwargs)
        return ax2

    def dualy(
        self,
        funcscale: object = "right",
        *,
        location: str | None = None,
        functions: tuple[Callable[[Any], object], Callable[[Any], object]]
        | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Add a dual Y axis (UltraPlot shorthand for :meth:`secondary_yaxis`).

        Parameters
        ----------
        funcscale : str, callable, or tuple of (callable, callable), default 'right'
            Either an edge location string (``"right"``/``"left"``), a ``(forward, inverse)``
            transform pair, or a self-inverse callable mapping host y to dual y.
        location : {'right', 'left', 'r', 'l'}, optional
            Explicit edge placement overriding the default ``"right"``.
        functions : tuple of (callable, callable), optional
            Explicit ``(forward, inverse)`` transform pair overriding ``funcscale``.
        ticks : sequence of float, optional
            Explicit tick positions along the dual y-axis.
        labels : sequence of str, optional
            Explicit tick labels corresponding to ``ticks``.
        label : str, optional
            Dual y-axis label text.
        **kwargs : Any
            Additional formatting options forwarded to :meth:`Axes.format`.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 80)
        >>> temp_c = 20.0 + 15.0 * np.sin(0.5 * t)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, temp_c, color="#dc2626")
        >>> ax.dualy((lambda c: c * 1.8 + 32.0, lambda f: (f - 32.0) / 1.8), label="Temperature ($T$, F)")
        >>> assert len(fig.to_svg()) > 0
        """
        if isinstance(funcscale, str):
            loc = funcscale if location is None else location
            funcs = functions
        else:
            loc = "right" if location is None else location
            if functions is not None:
                funcs = functions
            elif isinstance(funcscale, (tuple, list)) and len(funcscale) == 2:
                funcs = (funcscale[0], funcscale[1])
            elif callable(funcscale):
                funcs = (funcscale, funcscale)
            else:
                funcs = None
        ax2 = self._secondary_axis_impl("y", loc, funcs, ticks, labels, label)
        if kwargs:
            ax2.format(**kwargs)
        return ax2

    def hawkeye(self, extent: Any, **kwargs: Any) -> Axes:
        """Add an inset geographic overview map highlighting ``extent``.

        Parameters
        ----------
        extent : sequence of 4 float
            Geographic bounding box ``[lon_min, lon_max, lat_min, lat_max]`` in degrees
            highlighted inside the overview inset map.
        **kwargs : Any
            Placement and styling options forwarded to :func:`plotato.extra_plots.hawkeye`.

        Returns
        -------
        Axes
            Created overview inset :class:`Axes`.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(proj="platecarree")
        >>> ax.format(coast=True, lonlim=(-10.0, 30.0), latlim=(35.0, 65.0))
        >>> overview = ax.hawkeye((-10.0, 30.0, 35.0, 65.0))
        >>> assert len(fig.to_svg()) > 0
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.hawkeye(self, extent, **kwargs)

    def curvedtext(self, x: Any, y: Any, text: str, **kwargs: Any) -> Axes:
        """Place text characters along a polyline curve ``(x, y)`` in data space.

        Parameters
        ----------
        x : array-like of float
            1D sequence or NumPy array of x-coordinates defining the guide curve.
        y : array-like of float
            1D sequence or NumPy array of y-coordinates defining the guide curve.
        text : str
            Label text whose characters are distributed tangentially along ``(x, y)``.
        **kwargs : Any
            Typography and offset options forwarded to :func:`plotato.extra_plots.curvedtext`.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, np.pi, 80)
        >>> y = np.sin(x)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, y, color="#2563eb")
        >>> ax.curvedtext(x, y + 0.05, "Resonance Arc", fontsize=9.0)
        >>> assert len(fig.to_svg()) > 0
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.curvedtext(self, x, y, text, **kwargs)

    def auto_align_text(self, texts_or_points: Any = None, **kwargs: Any) -> Axes:
        """Iteratively repel overlapping text labels and optionally draw leader arrows.

        Parameters
        ----------
        texts_or_points : sequence of tuple or None, optional
            Sequence of ``(x, y, label)`` tuples or text items to lay out without
            overlap (or ``None`` to operate on existing annotations on this axes).
        **kwargs : Any
            Layout and styling options forwarded to :func:`plotato.extra_plots.align_text`.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(9)
        >>> pts = [(float(rng.normal()), float(rng.normal()), f"S{i + 1}") for i in range(6)]
        >>> fig, ax = plt.subplots()
        >>> ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=22, color="#2563eb")
        >>> ax.auto_align_text(pts)
        >>> assert len(fig.to_svg()) > 0
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.align_text(self, texts_or_points, **kwargs)

    def indicate_inset_zoom(self, inset_ax: object = None, **kwargs: object) -> Axes:
        """Return ``self`` (zoom indicators are rendered natively by ``inset(..., zoom=True)``).

        Parameters
        ----------
        inset_ax : Axes or None, optional
            Target inset axes instance accepted for Matplotlib signature compatibility.
        **kwargs : Any
            Additional Matplotlib compatibility keyword arguments.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 150)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#2563eb")
        >>> ix = ax.inset_axes([0.55, 0.55, 0.38, 0.35], zoom=True)
        >>> ix.plot(x, np.sin(x), color="#2563eb")
        >>> ax.indicate_inset_zoom(ix)
        >>> assert len(fig.to_svg()) > 0
        """
        return cast("Axes", self)
