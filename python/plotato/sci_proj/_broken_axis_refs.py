"""Reference line and span methods for :class:`BrokenAxes`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast
from .._typing import ArrayLike, NumericScalar

from ..axes import _coerce_single_color
from ..data import coerce_coord_scalar
from ._broken_axis_format import _BrokenAxesFormatMixin
from ._broken_axis_segments import _pop_alias

if TYPE_CHECKING:
    from .broken_axis import BrokenAxes


class _BrokenAxesRefsMixin(_BrokenAxesFormatMixin):
    """Mixin providing ``axhline``, ``axvline``, ``axhspan``, and ``axvspan``."""

    def _emit_ref(
        self,
        kind: str,
        *coords: object,
        span_min: float,
        span_max: float,
        label: str | None,
        kwargs: dict[str, Any],
    ) -> BrokenAxes:
        is_h = kind in ("axhline", "axhspan")
        is_span = kind in ("axhspan", "axvspan")
        kw = dict(kwargs)
        if not is_span:
            kw["color"] = _coerce_single_color(_pop_alias(kw, "color", "c"))
            kw["linewidth"] = _pop_alias(kw, "linewidth", "lw")
            kw["linestyle"] = _pop_alias(kw, "linestyle", "ls")

        vals = [coerce_coord_scalar(c) for c in coords]
        if not all(math.isfinite(v) for v in vals):
            return cast("BrokenAxes", self)
        lo_v, hi_v = (min(vals), max(vals)) if is_span else (vals[0], vals[0])
        segs = self.ylims if is_h else self.xlims
        spans = self._spans("x" if is_h else "y", span_min, span_max)
        s0_key, s1_key = ("xmin", "xmax") if is_h else ("ymin", "ymax")

        labeled = False
        for i in range(self._nrows if is_h else self._ncols):
            if segs is not None:
                s_lo, s_hi = segs[i].bounds
                if is_span:
                    if hi_v < s_lo or lo_v > s_hi:
                        continue
                    call_coords: tuple[float, ...] = (max(lo_v, s_lo), min(hi_v, s_hi))
                else:
                    if not segs[i].contains(lo_v):
                        continue
                    call_coords = (lo_v,)
            else:
                call_coords = (lo_v, hi_v) if is_span else (lo_v,)
            for j, s0, s1 in spans:
                ax = self.axs[i, j] if is_h else self.axs[j, i]
                getattr(ax, kind)(
                    *call_coords,
                    **{s0_key: s0, s1_key: s1},
                    label=label if not labeled else None,
                    **kw,
                )
                if is_h:
                    self._record_unbroken_values(None, call_coords)
                else:
                    self._record_unbroken_values(call_coords, None)
                labeled = True
        self._sync_unbroken_limits()
        return cast("BrokenAxes", self)

    def axhline(
        self,
        y: NumericScalar | ArrayLike = 0.0,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        label: str | None = None,
        **kwargs: object,
    ) -> BrokenAxes:
        """Add a horizontal reference line across matching Y segments and all X segments.

        Parameters
        ----------
        y : float or sequence of float, default 0.0
            Y-coordinate(s) in data units where horizontal guide line(s) are
            drawn (emitted only in rows whose Y segment contains ``y``).
        xmin : float, default 0.0
            Starting horizontal fraction in ``[0, 1]`` within each matched panel.
        xmax : float, default 1.0
            Ending horizontal fraction in ``[0, 1]`` within each matched panel.
        label : str or None, optional
            Deduplicated legend label for the reference line.
        **kwargs : Any
            Additional line styling arguments forwarded to ``ax.axhline()``
            (such as ``color``, ``linestyle``, ``linewidth``, ``alpha``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.linspace(0.0, 10.0, 80)
        >>> y = np.where(x < 6.0, 1.5 + 0.3 * np.sin(x), 42.0 + 1.8 * np.cos(x))
        >>> bax = broken_axes(ylims=[(0.0, 4.0), (38.0, 46.0)], refwidth=4.2)
        >>> bax.plot(x, y, color="#1d4ed8")
        >>> bax.axhline(42.0, color="#dc2626", linestyle="--", label="Alert threshold")
        >>> bax.format(xlabel="Sample ($n$)", ylabel="Intensity ($I$)", legend="ur")
        >>> bax.save("broken_axes_axhline.svg")
        """
        return self._emit_ref(
            "axhline", y, span_min=xmin, span_max=xmax, label=label, kwargs=kwargs
        )

    def axvline(
        self,
        x: NumericScalar | ArrayLike = 0.0,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        label: str | None = None,
        **kwargs: object,
    ) -> BrokenAxes:
        """Add a vertical reference line across matching X segments and all Y segments.

        Parameters
        ----------
        x : float or sequence of float, default 0.0
            X-coordinate(s) in data units where vertical guide line(s) are
            drawn (emitted only in columns whose X segment contains ``x``).
        ymin : float, default 0.0
            Starting vertical fraction in ``[0, 1]`` within each matched panel.
        ymax : float, default 1.0
            Ending vertical fraction in ``[0, 1]`` within each matched panel.
        label : str or None, optional
            Deduplicated legend label for the reference line.
        **kwargs : Any
            Additional line styling arguments forwarded to ``ax.axvline()``
            (such as ``color``, ``linestyle``, ``linewidth``, ``alpha``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> t = np.concatenate([np.linspace(0.0, 8.0, 50), np.linspace(50.0, 60.0, 50)])
        >>> y = np.exp(-0.15 * t) + 0.1 * np.sin(t)
        >>> bax = broken_axes(xlims=[(0.0, 8.0), (50.0, 60.0)], refwidth=4.6)
        >>> bax.plot(t, y, color="#0f766e")
        >>> bax.axvline(4.0, color="#b45309", linestyle="--", label="Stimulus onset")
        >>> bax.format(xlabel="Time ($t$, s)", ylabel="Amplitude ($A$)", legend="ur")
        >>> bax.save("broken_axes_axvline.svg")
        """
        return self._emit_ref(
            "axvline", x, span_min=ymin, span_max=ymax, label=label, kwargs=kwargs
        )

    def axhspan(
        self,
        ymin: NumericScalar | ArrayLike,
        ymax: NumericScalar | ArrayLike,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        label: str | None = None,
        **kwargs: object,
    ) -> BrokenAxes:
        """Add a horizontal shaded span across matching Y segments and all X segments.

        Parameters
        ----------
        ymin : float or sequence of float
            Lower y-bound(s) of the horizontal shaded band(s) in data units.
        ymax : float or sequence of float
            Upper y-bound(s) of the horizontal shaded band(s) in data units.
        xmin : float, default 0.0
            Starting horizontal fraction in ``[0, 1]`` within each panel.
        xmax : float, default 1.0
            Ending horizontal fraction in ``[0, 1]`` within each panel.
        label : str or None, optional
            Deduplicated legend label for the shaded span.
        **kwargs : Any
            Additional patch styling arguments forwarded to ``ax.axhspan()``
            (such as ``color``, ``facecolor``, ``alpha``, ``edgecolor``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.linspace(0.0, 12.0, 60)
        >>> y = np.where(x < 6.0, 2.0 + 0.4 * np.cos(x), 48.0 + 1.5 * np.sin(x))
        >>> bax = broken_axes(ylims=[(0.0, 5.0), (44.0, 52.0)], refwidth=4.2)
        >>> bax.axhspan(46.0, 50.0, color="#f59e0b", alpha=0.22, label="Target band")
        >>> bax.plot(x, y, color="#1d4ed8")
        >>> bax.format(xlabel="Run index ($k$)", ylabel="Yield ($Y$, %)", legend="ur")
        >>> bax.save("broken_axes_axhspan.svg")
        """
        return self._emit_ref(
            "axhspan",
            ymin,
            ymax,
            span_min=xmin,
            span_max=xmax,
            label=label,
            kwargs=kwargs,
        )

    def axvspan(
        self,
        xmin: NumericScalar | ArrayLike,
        xmax: NumericScalar | ArrayLike,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        label: str | None = None,
        **kwargs: object,
    ) -> BrokenAxes:
        """Add a vertical shaded span across matching X segments and all Y segments.

        Parameters
        ----------
        xmin : float or sequence of float
            Lower x-bound(s) of the vertical shaded band(s) in data units.
        xmax : float or sequence of float
            Upper x-bound(s) of the vertical shaded band(s) in data units.
        ymin : float, default 0.0
            Starting vertical fraction in ``[0, 1]`` within each panel.
        ymax : float, default 1.0
            Ending vertical fraction in ``[0, 1]`` within each panel.
        label : str or None, optional
            Deduplicated legend label for the shaded span.
        **kwargs : Any
            Additional patch styling arguments forwarded to ``ax.axvspan()``
            (such as ``color``, ``facecolor``, ``alpha``, ``edgecolor``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> t = np.concatenate([np.linspace(0.0, 10.0, 50), np.linspace(40.0, 50.0, 50)])
        >>> y = 1.2 + 0.5 * np.sin(0.8 * t)
        >>> bax = broken_axes(xlims=[(0.0, 10.0), (40.0, 50.0)], refwidth=4.6)
        >>> bax.axvspan(2.0, 5.0, color="#10b981", alpha=0.20, label="Pulse window")
        >>> bax.plot(t, y, color="#1d4ed8")
        >>> bax.format(xlabel="Time ($t$, ms)", ylabel="Current ($I$, nA)", legend="ur")
        >>> bax.save("broken_axes_axvspan.svg")
        """
        return self._emit_ref(
            "axvspan",
            xmin,
            xmax,
            span_min=ymin,
            span_max=ymax,
            label=label,
            kwargs=kwargs,
        )
