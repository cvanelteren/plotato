"""Log-scale plot shortcuts and scatter argument/style helpers for Plotato Axes."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING, cast
from ._typing import (
    AlphaLike,
    ArrayLike,
    ColorLike,
    ColorSequence,
    ColormapLike,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LabelLike,
    NormLike,
    SizeLike,
)
import numpy as np
from . import data as _mp_data
from ._axes_helpers import (
    Mappable,
    _coerce_single_color,
    _to_float_array,
)
from .colors import parse_color_rgba
from .data import (
    extract_1d_values,
    extract_xy,
)
from .rc import rc
from .wcs import _is_skycoord

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes1DScalesMixin(_MixinBase):
    """Log-scale plot shortcuts and scatter argument/style helpers for Plotato Axes."""

    def semilogx(self, *args: object, base: float = 10.0, **kwargs: object) -> Axes:
        r"""Plot 2D lines with a logarithmic x-axis scale.

        Calls :meth:`plot` with ``*args`` and ``**kwargs`` and switches the
        x-axis scale to ``'log'`` with base ``base``.

        Parameters
        ----------
        *args : Any
            Positional coordinate and format arguments forwarded to :meth:`plot`.
        base : float, default 10.0
            Logarithm base applied to the x-axis scale.
        **kwargs : Any
            Line styling keyword arguments forwarded to :meth:`plot`.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> freq = np.logspace(0.0, 4.0, 120)
        >>> gain_db = -10.0 * np.log10(1.0 + (freq / 250.0) ** 2)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.semilogx(freq, gain_db, color="#1d4ed8", linewidth=2.0, label="Low-pass")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Gain ($G$, dB)")
        >>> fig.save("semilogx_bode_gain.svg")
        """
        self.plot(*args, **kwargs)
        self.set_xscale("log", base=float(base))
        return cast("Axes", self)

    def semilogy(self, *args: object, base: float = 10.0, **kwargs: object) -> Axes:
        r"""Plot 2D lines with a logarithmic y-axis scale.

        Calls :meth:`plot` with ``*args`` and ``**kwargs`` and switches the
        y-axis scale to ``'log'`` with base ``base``.

        Parameters
        ----------
        *args : Any
            Positional coordinate and format arguments forwarded to :meth:`plot`.
        base : float, default 10.0
            Logarithm base applied to the y-axis scale.
        **kwargs : Any
            Line styling keyword arguments forwarded to :meth:`plot`.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 80)
        >>> activity = 1200.0 * np.exp(-0.48 * t)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.semilogy(t, activity, color="#dc2626", linewidth=2.0, label="Decay")
        >>> ax.format(xlabel="Time ($t$, h)", ylabel="Activity ($A$, Bq)")
        >>> fig.save("semilogy_radioactive_decay.svg")
        """
        self.plot(*args, **kwargs)
        self.set_yscale("log", base=float(base))
        return cast("Axes", self)

    def loglog(
        self,
        *args: object,
        basex: float | None = None,
        basey: float | None = None,
        base: float = 10.0,
        **kwargs: object,
    ) -> Axes:
        r"""Plot 2D lines with logarithmic x- and y-axis scales.

        Calls :meth:`plot` and configures both axes to logarithmic scaling
        using ``basex``/``basey`` (or shared ``base``).

        Parameters
        ----------
        *args : Any
            Positional coordinate and format arguments forwarded to :meth:`plot`.
        basex : float or None, optional
            Logarithm base for the x-axis (defaults to ``base``).
        basey : float or None, optional
            Logarithm base for the y-axis (defaults to ``base``).
        base : float, default 10.0
            Shared logarithm base when ``basex`` or ``basey`` is ``None``.
        **kwargs : Any
            Line styling keyword arguments forwarded to :meth:`plot`.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> k = np.logspace(0.0, 2.5, 90)
        >>> ek = 0.8 * k ** (-5.0 / 3.0)
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.8)
        >>> ax.loglog(k, ek, color="#0f766e", linewidth=2.0, label="Kolmogorov -5/3")
        >>> ax.format(xlabel="Wavenumber ($k$, m$^{-1}$)", ylabel="Energy spectrum ($E(k)$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("loglog_turbulence_spectrum.svg")
        """
        self.plot(*args, **kwargs)
        self.set_xscale("log", base=float(basex if basex is not None else base))
        self.set_yscale("log", base=float(basey if basey is not None else base))
        return cast("Axes", self)

    def _scatter_rasterize(
        self,
        args: tuple[object, ...],
        *,
        x: DataKeyOrArray,
        y: DataKeyOrArray,
        c: ColorLike | ColorSequence,
        data: DataContainer,
        color: ColorLike | ColorSequence,
        cmap: ColormapLike,
        colormap: ColormapLike,
        vmin: float | None,
        vmax: float | None,
        norm: NormLike,
        values: DataKeyOrArray,
        alpha: AlphaLike,
        label: LabelLike,
        labels: bool | LabelLike,
        zorder: int | None,
        colorbar: GuidePlacement,
        colorbar_kw: dict[str, object] | None,
        legend: GuidePlacement,
        legend_kw: dict[str, object] | None,
        extra_kwargs: dict[str, object],
    ) -> Mappable:
        """Delegate ``scatter(..., rasterize=True)`` to ``datashade(kind='points')``."""
        rx, ry, rc_val = x, y, c
        if len(args) >= 1 and rx is None:
            rx = args[0]
        if len(args) >= 2 and ry is None:
            ry = args[1]
        if len(args) >= 4 and rc_val is None:
            rc_val = args[3]
        ds_values: object = values
        if data is not None:
            rx, ry = extract_xy(data=data, x=rx, y=ry)
            if isinstance(rc_val, str) and rc_val in data:
                rc_val = data[rc_val]
            if isinstance(ds_values, str) and ds_values in data:
                ds_values = data[ds_values]
        if ry is None and rx is not None:
            ry = rx
            rx = np.arange(np.asarray(ry).shape[0], dtype=np.float64)
        if rx is None or ry is None:
            raise ValueError("scatter(..., rasterize=True) requires x and y data")

        n_pts = (
            rx.shape[0]
            if (isinstance(rx, np.ndarray) and rx.ndim == 1)
            else np.asarray(rx).ravel().shape[0]
        )
        ds_categories = extra_kwargs.pop("categories", None)
        ds_color_key = extra_kwargs.pop("color_key", None)

        from_color_kw = rc_val is None and color is not None
        color_source = rc_val if rc_val is not None else color

        if color_source is not None and ds_values is None and ds_categories is None:
            if isinstance(color_source, str):
                parse_color_rgba(color_source)
                ds_categories = np.zeros(n_pts, dtype=np.uint32)
                ds_color_key = [color_source]
            else:
                cs_arr = np.asarray(color_source)
                is_single_rgba = (
                    cs_arr.ndim == 1
                    and cs_arr.shape[0] in (3, 4)
                    and cs_arr.dtype.kind in ("f", "i", "u")
                    and (
                        from_color_kw
                        or (
                            isinstance(color_source, tuple) and n_pts != cs_arr.shape[0]
                        )
                    )
                )
                if is_single_rgba:
                    rgba_t = tuple(float(v) for v in cs_arr.tolist())
                    parse_color_rgba(rgba_t)
                    ds_categories = np.zeros(n_pts, dtype=np.uint32)
                    ds_color_key = [rgba_t]
                elif (
                    cs_arr.ndim == 2
                    and cs_arr.shape[0] == n_pts
                    and cs_arr.shape[1] in (3, 4)
                    and cs_arr.dtype.kind in ("f", "i", "u")
                ):
                    uniq_rgb: list[tuple[float, ...]] = []
                    seen_rgb: dict[tuple[float, ...], int] = {}
                    codes_rgb = np.empty(n_pts, dtype=np.uint32)
                    for idx_c, row in enumerate(cs_arr.tolist()):
                        key_t = tuple(float(v) for v in row)
                        parse_color_rgba(key_t)
                        ci = seen_rgb.get(key_t)
                        if ci is None:
                            ci = len(uniq_rgb)
                            seen_rgb[key_t] = ci
                            uniq_rgb.append(key_t)
                        codes_rgb[idx_c] = ci
                    ds_categories = codes_rgb
                    ds_color_key = uniq_rgb
                elif cs_arr.ndim == 1:
                    if cs_arr.shape[0] != n_pts:
                        raise ValueError(
                            f"scatter(..., rasterize=True) color/c length ({cs_arr.shape[0]}) != x length ({n_pts})"
                        )
                    if cs_arr.dtype.kind in ("f", "i", "u") and not from_color_kw:
                        ds_values = cs_arr
                    else:
                        uniq_order: list[object] = []
                        seen_map: dict[object, int] = {}
                        codes_arr = np.empty(n_pts, dtype=np.uint32)
                        for idx_c, item in enumerate(cs_arr.tolist()):
                            ci = seen_map.get(item)
                            if ci is None:
                                ci = len(uniq_order)
                                seen_map[item] = ci
                                uniq_order.append(item)
                            codes_arr[idx_c] = ci
                        all_colors = True
                        for item in uniq_order:
                            try:
                                parse_color_rgba(item)
                            except (ValueError, TypeError):
                                all_colors = False
                                break
                        ds_categories = codes_arr
                        if all_colors:
                            ds_color_key = uniq_order
                else:
                    raise ValueError(
                        f"scatter(..., rasterize=True) expected 1D c/color array or (N, 3|4) RGB(A) array matching x length ({n_pts}), got shape {cs_arr.shape}"
                    )

        ds_kw = self._pop_rasterize_datashade_kwargs(
            extra_kwargs,
            caller="scatter",
            has_values=ds_values is not None,
            cmap=cmap,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            norm=norm,
            pop_cmap_and_norm=False,
        )
        eff_alpha = float(alpha) if isinstance(alpha, (int, float, np.number)) else 1.0
        eff_lbl = (
            str(labels)
            if labels is not None
            else (str(label) if label is not None else None)
        )
        return self.datashade(
            rx,
            ry,
            values=ds_values,
            categories=ds_categories,
            color_key=ds_color_key,
            kind="points",
            alpha=eff_alpha,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
            zorder=zorder,
            label=eff_lbl,
            **ds_kw,
        )

    def _scatter_parse_positional_args(
        self,
        args: tuple[object, ...],
        *,
        data: DataContainer,
        x: object,
        y: object,
        s: object,
        c: ColorLike | ColorSequence,
    ) -> tuple[object, object, object, object, bool]:
        """Unpack ternary or Cartesian positional scatter arguments and 1-arg ``scatter(y)``."""
        if args:
            if (
                self._is_ternary
                and data is None
                and x is None
                and y is None
                and len(args) >= 3
            ):
                x, y = self._project_ternary(args[0], args[1], args[2])
                if len(args) >= 4 and s is None:
                    s = args[3]
                if len(args) >= 5 and c is None:
                    c = args[4]
                if len(args) > 5:
                    raise TypeError(
                        f"scatter() on ternary axes takes at most 5 positional args (t, l, r, s, c), got {len(args)}"
                    )
            else:
                if len(args) >= 1:
                    if x is not None:
                        raise TypeError(
                            "scatter() got multiple values for argument 'x'"
                        )
                    x = args[0]
                if len(args) >= 2:
                    if y is not None:
                        raise TypeError(
                            "scatter() got multiple values for argument 'y'"
                        )
                    y = args[1]
                if len(args) >= 3:
                    if s is not None:
                        raise TypeError(
                            "scatter() got multiple values for argument 's'"
                        )
                    s = args[2]
                if len(args) >= 4:
                    if c is not None:
                        raise TypeError(
                            "scatter() got multiple values for argument 'c'"
                        )
                    c = args[3]
                if len(args) > 4:
                    raise TypeError(
                        f"scatter() takes at most 4 positional arguments (x, y, s, c), got {len(args)}"
                    )

        auto_x_from_1arg = False
        if y is None and x is not None and data is None and not _is_skycoord(x):
            y = x
            y_probe = np.asarray(y)
            n_pts = (
                y_probe.shape[0] if y_probe.ndim >= 1 else _mp_data._to_numpy_1d(y).size
            )
            x = np.arange(n_pts, dtype=np.float64)
            auto_x_from_1arg = True
        return x, y, s, c, auto_x_from_1arg

    @staticmethod
    def _scatter_resolve_sizes(
        *,
        data: ArrayLike | DataContainer,
        s: SizeLike,
        size: SizeLike,
        sizes: SizeLike,
        ms: SizeLike,
        markersize: SizeLike,
        area_size: bool | None,
        absolute_size: bool | None,
        smin: float | None,
        smax: float | None,
        sc_call_entries: list[dict[str, object]] | None,
    ) -> Any:
        """Resolve scatter marker sizes with UltraPlot ``area_size``/``absolute_size`` scaling."""
        eff_s = s
        for cand_s in (size, sizes, ms, markersize):
            if eff_s is None and cand_s is not None:
                eff_s = cand_s
        if data is not None and isinstance(eff_s, str):
            eff_s = extract_1d_values(data=data, key_or_values=eff_s)
        default_ms = (
            float(rc["lines.markersize"]) if rc.is_explicit("lines.markersize") else 6.0
        )
        if eff_s is not None:
            s_arr_probe = _to_float_array(eff_s)
            eff_area = True if area_size is None else bool(area_size)
            finite_s = s_arr_probe[np.isfinite(s_arr_probe)]
            s_min_d = float(np.min(finite_s)) if finite_s.size > 0 else 0.0
            s_max_d = float(np.max(finite_s)) if finite_s.size > 0 else 0.0
            if absolute_size is not None:
                should_rescale = (
                    (not bool(absolute_size))
                    or (smin is not None)
                    or (smax is not None)
                )
            elif smin is not None or smax is not None:
                should_rescale = True
            elif not eff_area:
                should_rescale = False
            else:
                should_rescale = (
                    (s_arr_probe.size > 1)
                    and (s_max_d <= 1.0 + 1e-12)
                    and (s_min_d >= 0.0)
                )
            if should_rescale and finite_s.size > 0 and s_max_d > s_min_d:
                lo_s = 1.0 if smin is None else float(smin)
                hi_s = (
                    (default_ms**2 if eff_area else default_ms)
                    if smax is None
                    else float(smax)
                )
                s_arr_probe = lo_s + (s_arr_probe - s_min_d) / (s_max_d - s_min_d) * (
                    hi_s - lo_s
                )
            if not eff_area:
                s_arr_probe = np.square(s_arr_probe)
            return s_arr_probe
        if sc_call_entries is None or not any(
            k in sc_call_entries[0] for k in ("sizes", "s", "size", "markersize", "ms")
        ):
            return default_ms**2
        return eff_s

    @staticmethod
    def _scatter_resolve_colors(
        *,
        data: ArrayLike | DataContainer,
        c: ColorLike | ColorSequence,
        color: ColorLike | ColorSequence,
        eff_fc: object,
    ) -> tuple[object, object, list[str] | None]:
        """Resolve scatter ``color``/``facecolor``/``c`` into scalar color, numeric ``c_values``, or string list."""
        c_values = None
        per_point_str_colors: list[str] | None = None
        raw_color = color if color is not None else eff_fc
        resolved_color: object = None
        if (
            isinstance(raw_color, (list, tuple))
            and len(raw_color) > 0
            and all(isinstance(v, str) for v in raw_color)
        ):
            if len(raw_color) > 1:
                per_point_str_colors = [str(v) for v in raw_color]
            resolved_color = str(raw_color[0])
        elif (
            isinstance(raw_color, np.ndarray)
            and raw_color.size > 0
            and (
                raw_color.dtype.kind in ("U", "S", "T")
                or (
                    raw_color.dtype.kind == "O"
                    and all(isinstance(v, str) for v in raw_color.ravel().tolist())
                )
            )
        ):
            flat_strs = [str(v) for v in raw_color.ravel().tolist()]
            if len(flat_strs) > 1:
                per_point_str_colors = flat_strs
            resolved_color = flat_strs[0]
        elif (
            isinstance(raw_color, (list, tuple, np.ndarray))
            and not isinstance(raw_color, (str, bytes))
            and len(raw_color) > 0
            and isinstance(raw_color[0], (list, tuple, np.ndarray))
        ):
            arr_rc = np.asarray(raw_color, dtype=np.float64)
            if arr_rc.ndim == 2 and arr_rc.shape[1] in (3, 4):
                if c is None:
                    c_values = arr_rc
                else:
                    resolved_color = _coerce_single_color(raw_color)
            else:
                resolved_color = _coerce_single_color(raw_color)
        else:
            resolved_color = _coerce_single_color(raw_color)
        if isinstance(resolved_color, str) and resolved_color.strip().lower() == "none":
            resolved_color = "#00000000"

        if c is not None:
            if data is not None and isinstance(c, str):
                c_values = extract_1d_values(data=data, key_or_values=c)
            elif isinstance(c, str):
                resolved_color = c
            else:
                c_probe = np.asarray(c)
                if c_probe.dtype.kind in ("U", "S", "O"):
                    if c_probe.size > 0 and isinstance(c_probe.flat[0], str):
                        if c_probe.size > 1:
                            per_point_str_colors = [str(v) for v in c_probe.ravel()]
                        resolved_color = str(c_probe.flat[0])
                else:
                    c_values = _to_float_array(c_probe)
        return resolved_color, c_values, per_point_str_colors
