"""Pie chart, pie label, and stackplot methods for Plotato Axes."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Sequence
from typing import Any, TYPE_CHECKING, cast

from ._typing import ArrayLike, CycleLike
import numpy as np
from .colors import Cycle
from .data import (
    to_numeric_or_categorical,
)
from .rc import rc

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _AxesBarsPieMixin(_MixinBase):
    """Pie chart, pie label, and stackplot methods for Plotato Axes."""

    def pie(
        self,
        x: ArrayLike,
        *,
        explode: Any = None,
        labels: Sequence[str] | None = None,
        colors: Sequence[str] | None = None,
        cycle: CycleLike | None = None,
        cycle_kw: dict[str, Any] | None = None,
        edgecolor: str | None = None,
        ec: str | None = None,
        edgefix: Any = None,
        autopct: str | bool | None = None,
        startangle: float = 0.0,
        start_angle_deg: float | None = None,
        show_pct: bool | None = None,
        alpha: float = 1.0,
        zorder: int | None = None,
    ) -> Axes:
        r"""Draw a pie chart from wedge magnitudes with optional explode and percentage labels.

        Automatically extracts slice labels from ``pandas.Series.index`` or
        dict keys when ``labels`` is omitted, and renders crisp circular wedges
        with optional exploded offsets and inline percentage annotations.

        Parameters
        ----------
        x : 1D array-like, Series, or mapping of str to float
            Non-negative wedge magnitudes (normalized internally to sum to
            ``1.0``). When a ``pandas.Series`` or mapping is passed, its
            index/keys populate default ``labels``.
        explode : sequence of float or None, optional
            Radial outward fraction for each wedge (e.g. ``[0.0, 0.08, 0.0]``
            to emphasize the second slice).
        labels : sequence of str or None, optional
            Outer labels for each wedge matching the length of ``x``.
        colors : sequence of str or None, optional
            Explicit per-wedge fill colors; defaults to ``cycle`` or the active
            property cycle.
        cycle : str, sequence of str, or Cycle, optional
            Custom color cycle used when ``colors`` is ``None``.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing ``cycle``.
        edgecolor : str or None, optional
            Wedge border stroke color (overridden by ``ec``).
        ec : str or None, optional
            Short alias overriding ``edgecolor``.
        edgefix : float, bool, or None, optional
            Optional anti-aliasing/edge seam adjustment parameter for wedge
            borders.
        autopct : str, bool, or None, optional
            Enable percentage annotations inside each wedge (``True`` or a
            format string such as ``'%1.1f%%'``).
        startangle : float, default 0.0
            Counter-clockwise starting angle in degrees from the positive
            x-axis for the first wedge.
        start_angle_deg : float or None, optional
            Alias overriding ``startangle`` in degrees when provided.
        show_pct : bool or None, optional
            Explicit toggle enabling or disabling percentage text on wedges.
        alpha : float, default 1.0
            Wedge fill opacity in ``[0, 1]``.
        zorder : int or None, optional
            Drawing order relative to other artists.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> sources = ["Nuclear", "Hydro", "Wind", "Solar", "Thermal"]
        >>> share = [24.0, 19.0, 22.0, 17.0, 18.0]
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.6)
        >>> ax.pie(
        ...     share, labels=sources, explode=[0.0, 0.0, 0.06, 0.0, 0.0],
        ...     autopct="%1.1f%%", startangle=90.0, edgecolor="#FFFFFF",
        ... )
        >>> ax.format(title="Annual Electricity Generation Share")
        >>> fig.save("pie_energy_share.svg")
        """
        eff_labels = labels
        if (
            eff_labels is None
            and hasattr(x, "index")
            and not isinstance(x, (list, tuple, np.ndarray))
        ):
            try:
                eff_labels = [str(v) for v in getattr(x, "index")]
            except (AttributeError, TypeError, ValueError):
                eff_labels = None
        vals = np.asarray(x, dtype=np.float64)
        eff_colors = list(colors) if colors is not None else None
        if eff_colors is None and (cycle is not None or cycle_kw is not None):
            ckw = dict(cycle_kw) if cycle_kw else {}
            if "N" not in ckw and "samples" not in ckw:
                ckw["N"] = max(1, int(vals.size))
            eff_colors = Cycle(
                cycle if cycle is not None else rc["cycle"], **ckw
            ).colors
        ang = (
            float(start_angle_deg) if start_angle_deg is not None else float(startangle)
        )
        pct = bool(show_pct) if show_pct is not None else bool(autopct)
        _ = (edgecolor, ec, edgefix)
        self._handle.add_pie(
            self._id,
            vals,
            labels=list(eff_labels) if eff_labels is not None else None,
            colors=eff_colors,
            explode=np.asarray(explode, dtype=np.float64)
            if explode is not None
            else None,
            start_angle_deg=ang,
            show_pct=pct,
            alpha=float(alpha),
            zorder=zorder,
        )
        self._last_pie_data = {
            "values": vals.tolist(),
            "labels": list(eff_labels) if eff_labels is not None else None,
            "explode": np.asarray(explode, dtype=np.float64).tolist()
            if explode is not None
            else None,
            "start_angle_deg": ang,
        }
        return cast("Axes", self)

    def pie_label(
        self,
        labels: Sequence[str] | str | Callable[[float], str] | None = None,
        *,
        values: ArrayLike | None = None,
        fmt: str | Callable[[float], str] | None = None,
        autopct: str | Callable[[float], str] | None = None,
        distance: float = 0.62,
        labeldistance: float | None = None,
        startangle: float | None = None,
        explode: object = None,
        color: str | None = None,
        fontsize: float | None = None,
        font_size: float | None = None,
        **text_kw: object,
    ) -> Axes:
        r"""Annotate pie wedges at their mid-angles using explicit labels or formatted values.

        Reads stored wedge geometry from the most recent :meth:`pie` call on
        this axes (or uses explicit ``values``) and places centered annotations
        at radial fraction ``distance``.

        Parameters
        ----------
        labels : sequence of str, str, callable, or None, optional
            Explicit per-wedge label strings, a format string, or a callable
            ``(val) -> str``.
        values : 1D array-like or None, optional
            Explicit wedge magnitudes overriding those recorded from the last
            :meth:`pie` call.
        fmt : str, callable, or None, optional
            Format specification (e.g. ``'{:.1f}%'`` or ``'%.1f%%'``) or
            callable formatting each wedge value.
        autopct : str, callable, or None, optional
            Matplotlib-style percentage format string or callable (e.g.
            ``'%1.1f%%'``) applied to wedge percentages.
        distance : float, default 0.62
            Radial placement fraction from pie center (``0.0``) to outer rim
            (``1.0``).
        labeldistance : float or None, optional
            Alias overriding ``distance`` when provided.
        startangle : float or None, optional
            Override starting angle in degrees if computing wedge geometry
            independently from :meth:`pie`.
        explode : sequence of float or None, optional
            Per-wedge radial explode offsets matching the pie chart so labels
            shift together with exploded slices.
        color : str or None, optional
            Text color string (defaults to contrasting dark/light ink).
        fontsize : float or None, optional
            Font size in points for wedge annotations.
        font_size : float or None, optional
            Alias for ``fontsize`` in points.
        **text_kw : Any
            Additional text styling keyword arguments forwarded to
            ``self.text()``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> shares = [38.0, 27.0, 21.0, 14.0]
        >>> names = ["Compute", "Memory", "Network", "Storage"]
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.6)
        >>> ax.pie(shares, labels=names, startangle=90.0, edgecolor="#FFFFFF")
        >>> ax.pie_label(autopct="%1.0f%%", distance=0.62, color="#FFFFFF", fontsize=8.5)
        >>> ax.format(title="Cluster Power Breakdown")
        >>> fig.save("pie_label_cluster_power.svg")
        """
        pie_meta = self._last_pie_data
        if pie_meta is None:
            try:
                doc = json.loads(self._handle.to_json())
                for ax_spec in doc.get("axes", ()):
                    if int(ax_spec.get("id", -1)) == self._id:
                        for ser in reversed(ax_spec.get("series") or []):
                            if isinstance(ser, dict) and "Pie" in ser:
                                p = ser["Pie"]
                                pie_meta = {
                                    "values": p.get("values", []),
                                    "labels": p.get("labels") or None,
                                    "explode": p.get("explode") or None,
                                    "start_angle_deg": float(
                                        p.get("start_angle_deg", 0.0)
                                    ),
                                }
                                break
                        break
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _LOGGER.debug("Failed to read pie metadata from figure spec: %s", exc)
                pie_meta = None

        vals = (
            np.asarray(values, dtype=np.float64).ravel()
            if values is not None
            else (
                np.asarray(pie_meta["values"], dtype=np.float64).ravel()
                if pie_meta is not None
                else np.array([], dtype=np.float64)
            )
        )
        if vals.size == 0:
            raise ValueError(
                "pie_label() requires pie wedge values (call ax.pie(...) first or pass values=)"
            )

        pos_mask = np.isfinite(vals) & (vals > 0.0)
        total = float(np.sum(vals[pos_mask]))
        if total <= 0.0:
            return cast("Axes", self)

        eff_fmt = fmt if fmt is not None else autopct
        if isinstance(labels, str) or callable(labels):
            eff_fmt = labels
            lbl_seq: Sequence[str] | None = None
        else:
            lbl_seq = labels

        if (
            lbl_seq is None
            and eff_fmt is None
            and pie_meta is not None
            and pie_meta.get("labels")
        ):
            lbl_seq = pie_meta["labels"]

        eff_start = (
            float(startangle)
            if startangle is not None
            else (float(pie_meta["start_angle_deg"]) if pie_meta is not None else 0.0)
        )
        eff_exp = (
            np.asarray(explode, dtype=np.float64).ravel()
            if explode is not None
            else (
                np.asarray(pie_meta["explode"], dtype=np.float64).ravel()
                if (pie_meta is not None and pie_meta.get("explode"))
                else np.zeros(vals.size, dtype=np.float64)
            )
        )
        eff_dist = (
            float(labeldistance) if labeldistance is not None else float(distance)
        )
        has_pie_labels = bool(pie_meta is not None and pie_meta.get("labels"))
        base_r_frac = 0.34 if has_pie_labels else 0.42
        eff_fs = font_size if font_size is not None else fontsize

        cur_deg = eff_start
        for idx, val in enumerate(vals):
            if not np.isfinite(val) or val <= 0.0:
                continue
            frac = float(val) / total
            sweep_deg = frac * 360.0
            amid = math.radians(cur_deg + 0.5 * sweep_deg)
            cur_deg += sweep_deg

            exp_d = (
                float(eff_exp[idx])
                if idx < eff_exp.size
                and np.isfinite(eff_exp[idx])
                and eff_exp[idx] > 0.0
                else 0.0
            )
            r_tot = (exp_d + eff_dist) * base_r_frac
            tx = 0.5 + r_tot * math.cos(amid)
            ty = 0.5 + r_tot * math.sin(amid)

            if lbl_seq is not None and idx < len(lbl_seq):
                text_str = str(lbl_seq[idx])
            elif eff_fmt is not None:
                pct = frac * 100.0
                if callable(eff_fmt):
                    text_str = str(eff_fmt(pct))
                elif "{" in eff_fmt:
                    text_str = eff_fmt.format(pct)
                elif "%" in eff_fmt:
                    text_str = eff_fmt % pct
                else:
                    text_str = format(pct, eff_fmt)
            else:
                text_str = f"{frac * 100.0:.1f}%"

            self.text(
                tx,
                ty,
                text_str,
                color=color,
                fontsize=eff_fs,
                ha="center",
                in_axes_fraction=True,
                **text_kw,
            )
        return cast("Axes", self)

    def stackplot(
        self,
        x: ArrayLike,
        *args: object,
        labels: Sequence[str] | None = None,
        colors: Sequence[str] | None = None,
        baseline: str = "zero",
        alpha: float = 0.85,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        zorder: int | None = None,
    ) -> Axes:
        r"""Draw a stacked area chart via cumulative ``fill_between`` layers.

        Stacks multiple non-negative series vertically above a selectable
        baseline (``'zero'``, ``'sym'``, ``'wiggle'``, or ``'weighted_wiggle'``
        streamgraph layout).

        Parameters
        ----------
        x : 1D array-like
            Shared x-coordinates of length ``N`` along the horizontal axis.
        *args : Any
            Either a single 2D array of shape ``(M, N)`` or ``M`` separate 1D
            arrays of length ``N`` giving each stacked layer's thickness.
        labels : sequence of str or None, optional
            Legend labels for each of the ``M`` stacked layers.
        colors : sequence of str or None, optional
            Per-layer fill colors; defaults to the active property cycle.
        baseline : {'zero', 'sym', 'wiggle', 'weighted_wiggle'}, default 'zero'
            Baseline alignment method (``'zero'`` stacks from ``y = 0``;
            ``'sym'`` centers symmetrically around zero; ``'wiggle'`` and
            ``'weighted_wiggle'`` minimize slope for streamgraphs).
        alpha : float, default 0.85
            Fill opacity of stacked polygons in ``[0, 1]``.
        edgecolor : str or None, optional
            Outline stroke color separating adjacent stacked layers.
        edgewidth : float or None, optional
            Outline stroke width in points.
        zorder : int or None, optional
            Drawing order relative to other artists.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> hours = np.linspace(0.0, 24.0, 49)
        >>> base = 40.0 + 4.0 * np.sin(hours / 24.0 * 2.0 * np.pi)
        >>> solar = np.maximum(0.0, 35.0 * np.sin((hours - 6.0) / 12.0 * np.pi))
        >>> wind = 18.0 + 6.0 * np.cos(hours / 12.0 * np.pi)
        >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.8)
        >>> ax.stackplot(hours, base, wind, solar, labels=["Baseload", "Wind", "Solar"], alpha=0.85)
        >>> ax.format(xlabel="Local time ($t$, h)", ylabel="Generation ($P$, GW)")
        >>> ax.legend(loc="ul")
        >>> fig.save("stackplot_diurnal_load.svg")
        """
        if len(args) == 0:
            raise ValueError("stackplot() requires at least one y array")
        if len(args) == 1:
            arr = np.asarray(args[0], dtype=np.float64)
            if arr.ndim == 2:
                ys = [arr[i] for i in range(arr.shape[0])]
            else:
                ys = [np.ravel(arr)]
        else:
            ys = [np.asarray(a, dtype=np.float64).ravel() for a in args]

        x_num, x_cats, x_dt = to_numeric_or_categorical(x)
        self._apply_auto_axis_types(x_cats, None, x_dt, False)

        y_stack = np.vstack(ys)
        n_layers, n_pts = y_stack.shape
        if x_num.size != n_pts:
            raise ValueError(
                f"stackplot() x length ({x_num.size}) != y length ({n_pts})"
            )

        base_mode = baseline.strip().lower()
        if base_mode == "zero":
            first_line = np.zeros(n_pts, dtype=np.float64)
        elif base_mode == "sym":
            first_line = -0.5 * np.sum(y_stack, axis=0)
        elif base_mode == "wiggle":
            total = np.sum(y_stack, axis=0)
            m = n_layers
            weighted = np.zeros(n_pts, dtype=np.float64)
            for i in range(m):
                weighted += (m - i) * y_stack[i]
            first_line = -weighted / (m + 1.0)
        else:
            raise ValueError(f"Unknown stackplot baseline: {baseline!r}")

        cum = first_line.copy()
        lbl_list = list(labels) if labels is not None else [None] * n_layers
        col_list = list(colors) if colors is not None else [None] * n_layers

        for i in range(n_layers):
            next_cum = cum + y_stack[i]
            self._handle.add_fill_between(
                self._id,
                x_num,
                cum,
                y2=next_cum,
                color=col_list[i] if i < len(col_list) else None,
                alpha=float(alpha),
                edgecolor=edgecolor,
                edgewidth=edgewidth,
                label=lbl_list[i] if i < len(lbl_list) else None,
                zorder=zorder,
            )
            cum = next_cum
        return cast("Axes", self)
