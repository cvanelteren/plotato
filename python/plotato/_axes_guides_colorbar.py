"""Axes colorbar placement method for Plotato Axes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast
from ._typing import FormatterLike, LocatorLike
from ._typing import ColormapLike, LevelsLike, NormLike
import numpy as np
from ._axes_helpers import (
    _INSET_COLORBAR_LOCS,
    _VALID_EXTEND,
    Mappable,
    _ArtistHandle,
    _coerce_colorbar_length,
    _coerce_colorbar_width_pt,
    _coerce_fontsize_pt,
    _coerce_unit_pt,
    _extract_formatter_spec,
    _extract_locator_spec,
    _normalize_guide_loc,
    _unwrap_plotato_spec,
)
from .colors import Colormap
from .units import edges as _compute_edges

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGuidesColorbarMixin(_MixinBase):
    """Axes colorbar placement method for Plotato Axes."""

    def colorbar(
        self,
        mappable: Mappable | str | Any | None = None,
        *,
        loc: str = "r",
        side: str | None = None,
        cmap: ColormapLike | None = None,
        cmap_kw: dict[str, object] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        label: str | None = None,
        labels: Sequence[str] | None = None,
        ticks: LocatorLike | None = None,
        ticklabels: Sequence[str] | None = None,
        width: float | str | None = None,
        pad: float | str | None = None,
        extend: str | None = None,
        length: float | str | None = None,
        shrink: float | str | None = None,
        drawedges: bool | None = None,
        reverse: bool | None = None,
        tickloc: str | None = None,
        ticklen: float | str | None = None,
        tickdir: str | None = None,
        minorticks: bool | None = None,
        tickminor: bool | None = None,
        linewidth: float | str | None = None,
        lw: float | str | None = None,
        labelloc: str | None = None,
        labelsize: float | str | None = None,
        ticklabelsize: float | str | None = None,
        labelweight: str | None = None,
        labelrotation: float | None = None,
        extendsize: float | str | None = None,
        extendfrac: float | None = None,
        extendrect: bool | None = None,
        values: LevelsLike | None = None,
        center_levels: bool | None = None,
        frame: bool | None = None,
        frameon: bool | None = None,
        framealpha: float | None = None,
        discrete: bool | None = None,
        levels: LevelsLike | None = None,
        norm: NormLike | None = None,
        locator: LocatorLike | None = None,
        formatter: FormatterLike | None = None,
        format: object = None,
        align: str | None = None,
        queue: bool = False,
        **extra_kwargs: object,
    ) -> Axes:
        """Add an outer or inset axes-level colorbar (auto-discrete for ``contourf``).

        Parameters
        ----------
        mappable : Mappable, str, sequence, or ScalarMappable, optional
            Color-mapped artist returned by ``imshow`` / ``pcolormesh`` / ``contourf`` /
            ``scatter``, a colormap name or :class:`Colormap`, a sequence of colors or
            artist handles, or a Matplotlib ``ScalarMappable``. Defaults to this axes'
            most recent mappable when omitted.
        loc : str, default 'r'
            Outer placement side (``"r"``, ``"l"``, ``"t"``, ``"b"``) or inset corner
            (``"ur"``, ``"ul"``, ``"lr"``, ``"ll"``, ``"uc"``, ``"lc"``).
        side : str, optional
            Explicit placement side taking precedence over ``loc``.
        cmap : str, Colormap, or sequence of color, optional
            Colormap name, :class:`Colormap`, or explicit color sequence overriding ``mappable``.
        cmap_kw : dict, optional
            Keyword arguments passed to :class:`Colormap` (e.g. ``left``, ``right``, ``reverse``).
        vmin : float, optional
            Lower scalar data limit overriding ``mappable.vmin``.
        vmax : float, optional
            Upper scalar data limit overriding ``mappable.vmax``.
        label : str, optional
            Colorbar axis label text (supports Plotato mathtext and Typst markup).
        labels : sequence of str, optional
            UltraPlot alias for ``ticklabels`` assigning explicit tick labels.
        ticks : sequence of float, optional
            Explicit numeric tick locations along the colorbar scale.
        ticklabels : sequence of str, optional
            Explicit string labels corresponding to ``ticks``.
        width : float or str, optional
            Bar thickness in points or unit string (e.g. ``"0.16in"`` or ``"12pt"``).
        pad : float or str, optional
            Gap between the colorbar and the host axes edge in points or unit string.
        extend : {'neither', 'min', 'max', 'both'}, optional
            Draw pointed or rectangular out-of-range end caps.
        length : float or str, optional
            Bar length as a normalized fraction of host axis span (outer) or explicit unit length.
        shrink : float or str, optional
            Matplotlib-compatible alias for ``length``.
        drawedges : bool, optional
            Draw dividing lines between discrete color bins.
        reverse : bool, optional
            Reverse the direction of the colorbar scale and ticks when ``True``.
        tickloc : {'left', 'right', 'top', 'bottom', 'both', 'none'}, optional
            Side of the colorbar where ticks and tick labels are placed.
        ticklen : float or str, optional
            Major tick length in points or unit string.
        tickdir : {'in', 'out', 'inout'}, optional
            Direction of colorbar tick marks relative to the bar border.
        minorticks : bool, float, sequence, or Locator, optional
            Enable minor ticks along the colorbar (accepts ``True``, step float, explicit
            locations, or a locator object).
        tickminor : bool, optional
            UltraPlot alias for ``minorticks``.
        linewidth : float or str, optional
            Stroke width of the colorbar frame and discrete bin edges in points.
        lw : float or str, optional
            Shorthand alias for ``linewidth``.
        labelloc : {'left', 'right', 'top', 'bottom'}, optional
            Side of the colorbar on which ``label`` is positioned.
        labelsize : float or str, optional
            Font size in points or named size for the colorbar axis label.
        ticklabelsize : float or str, optional
            Font size in points or named size for the colorbar tick labels.
        labelweight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``) for the colorbar label.
        labelrotation : float, optional
            Rotation angle in degrees for the colorbar label.
        extendsize : float or str, optional
            Length of out-of-range extension caps in points or unit string.
        extendfrac : float, optional
            Extension cap length as a fraction of bar length.
        extendrect : bool, optional
            Draw rectangular rather than triangular extension caps when ``True``.
        values : sequence of float, optional
            Explicit per-swatch scalar values used when building a colorbar from a
            sequence of 1D artist handles or colors.
        center_levels : bool, optional
            Center discrete tick marks at bin midpoints rather than bin edges.
        frame : bool, optional
            Draw a background box around inset colorbars.
        frameon : bool, optional
            Matplotlib-compatible alias for ``frame``.
        framealpha : float, optional
            Opacity in ``[0, 1]`` for inset colorbar background frames.
        discrete : bool, optional
            Force discrete color bins (``True``) or continuous shading (``False``).
        levels : int or sequence of float, optional
            Number of discrete bins or explicit monotonic boundary edges.
        norm : Norm or dict, optional
            Plotato normalization object (e.g. ``LogNorm``, ``DivergingNorm``) or spec dict.
        locator : Locator, str, or dict, optional
            Tick locator instance, preset name, or native locator spec dictionary.
        formatter : Formatter, str, or dict, optional
            Tick formatter instance, preset name (``"sci"``, ``"percent"``), or spec dict.
        format : Formatter, str, or dict, optional
            Matplotlib-compatible alias for ``formatter``.
        align : {'center', 'top', 'bottom', 'left', 'right'}, optional
            Alignment of a shortened outer colorbar along its host edge.
        queue : bool, default False
            Queue multiple colorbar calls targeting the same edge and flush together.
        **extra_kwargs : Any
            Additional Matplotlib compatibility options (e.g. ``orientation="horizontal"``).

        Returns
        -------
        ColorbarProxy
            Live colorbar proxy bound to ``mappable`` (also supporting ``Axes`` chaining).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.0, 2.0, 40)
        >>> y = np.linspace(-2.0, 2.0, 40)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.exp(-(X ** 2 + Y ** 2))
        >>> fig, ax = plt.subplots()
        >>> m = ax.imshow(Z, cmap="viridis", extent=(-2.0, 2.0, -2.0, 2.0))
        >>> ax.colorbar(m, loc="r", label="Intensity ($I$)")
        >>> assert len(fig.to_svg()) > 0
        """
        if ticklabels is None and labels is not None:
            ticklabels = labels
        if minorticks is None and tickminor is not None:
            minorticks = tickminor
        # Record minorlocator when numeric/locator/sequence minorticks is given
        if (
            minorticks is not None
            and minorticks is not False
            and not isinstance(minorticks, bool)
        ):
            if hasattr(minorticks, "tick_values"):
                self._minorlocator = minorticks
            elif isinstance(minorticks, (int, float, np.number)):
                try:
                    import matplotlib.ticker as _mticker

                    self._minorlocator = _mticker.MultipleLocator(float(minorticks))
                except (ImportError, TypeError, ValueError):
                    step_m = float(minorticks)

                    class _SimpleMultipleLocator:
                        def __init__(self, base: float) -> None:
                            self._base = base

                        def tick_values(self, lo: float, hi: float) -> np.ndarray:
                            k0 = math.floor(lo / self._base) - 1
                            k1 = math.ceil(hi / self._base) + 1
                            return np.arange(k0, k1 + 1, dtype=np.float64) * self._base

                    self._minorlocator = _SimpleMultipleLocator(step_m)
            elif isinstance(minorticks, (list, tuple, np.ndarray)):
                vals_m = np.asarray(minorticks, dtype=np.float64).ravel()

                class _SimpleFixedLocator:
                    def __init__(self, locs: np.ndarray) -> None:
                        self._locs = locs

                    def tick_values(self, lo: float, hi: float) -> np.ndarray:
                        return self._locs

                self._minorlocator = _SimpleFixedLocator(vals_m)

        # Distinguish a color-list mappable (e.g. ["r", "b", "g", "k", "w"]) and
        # an artist-handle list (e.g. hs = ax.line(data)) from a single Mappable.
        if isinstance(mappable, (list, tuple)):
            if len(mappable) == 0:
                mappable = None
            elif all(
                isinstance(item, str)
                or (
                    isinstance(item, (tuple, list))
                    and len(item) in (3, 4)
                    and all(isinstance(v, (int, float, np.number)) for v in item)
                )
                for item in mappable
            ):
                if cmap is None:
                    cmap = Colormap(list(mappable))
                mappable = None
            else:
                # Sequence of artist handles / mappables
                artist_colors = [
                    getattr(item, "_color", None)
                    for item in mappable
                    if getattr(item, "_color", None) is not None
                ]
                first_mappable = next(
                    (item for item in mappable if isinstance(item, Mappable)), None
                )
                if first_mappable is not None:
                    mappable = first_mappable
                elif artist_colors and cmap is None:
                    cmap = Colormap(artist_colors)
                    mappable = None
                else:
                    mappable = mappable[0]
        if extend is not None and str(extend).strip().lower() not in _VALID_EXTEND:
            raise ValueError(
                f"colorbar extend must be one of {sorted(_VALID_EXTEND)}, got {extend!r}"
            )
        if isinstance(mappable, str) or hasattr(mappable, "to_plotato_name"):
            if cmap is None:
                cmap = cast("ColormapLike", mappable)
            m = None
        elif isinstance(mappable, _ArtistHandle):
            if cmap is None and getattr(mappable, "_color", None) is not None:
                cmap = Colormap([mappable._color, mappable._color])
            m = self._last_mappable
        else:
            m = mappable if mappable is not None else self._last_mappable
        m_cmap = getattr(m, "colormap", None) if m is not None else None
        m_vmin = getattr(m, "vmin", None) if m is not None else None
        m_vmax = getattr(m, "vmax", None) if m is not None else None
        m_norm = getattr(m, "norm", None) if m is not None else None
        m_levels = getattr(m, "levels", None) if m is not None else None
        resolved_cmap = (
            self._register_cmap(cmap, cmap_kw=cmap_kw)
            if (cmap is not None or cmap_kw)
            else (m_cmap if m_cmap is not None else self._default_cmap())
        )
        resolved_vmin = (
            float(vmin)
            if vmin is not None
            else (float(m_vmin) if m_vmin is not None else 0.0)
        )
        resolved_vmax = (
            float(vmax)
            if vmax is not None
            else (float(m_vmax) if m_vmax is not None else 1.0)
        )
        eff_side = side if side is not None else loc
        is_inset = str(eff_side).strip().lower() in _INSET_COLORBAR_LOCS
        raw_len = _coerce_colorbar_length(
            length if length is not None else shrink, is_inset=is_inset
        )
        inset_length = raw_len if is_inset else None
        outer_length_frac = (
            max(0.05, min(1.0, float(raw_len)))
            if (not is_inset and raw_len is not None)
            else None
        )
        eff_frame = frameon if frameon is not None else frame

        cb_norm = _unwrap_plotato_spec(norm) if norm is not None else None
        eff_ticks = ticks
        if cb_norm is None:
            m_discrete = getattr(m, "_discrete", None) if m is not None else None
            eff_discrete = discrete if discrete is not None else m_discrete
            if values is not None:
                val_seq = (
                    values.ravel().tolist()
                    if isinstance(values, np.ndarray)
                    else np.asarray(values, dtype=object).ravel().tolist()
                )
                if len(val_seq) > 0 and any(isinstance(v, str) for v in val_seq):
                    if ticklabels is None:
                        ticklabels = [str(v) for v in val_seq]
                    val_arr = np.arange(len(val_seq), dtype=np.float64)
                    if eff_ticks is None:
                        eff_ticks = val_arr.tolist()
                else:
                    val_arr = np.asarray(values, dtype=np.float64).ravel()
                val_edges = _compute_edges(val_arr).tolist()
                if len(val_edges) >= 2:
                    cb_norm = {
                        "kind": "boundary",
                        "boundaries": [float(v) for v in val_edges],
                    }
                    if vmin is None:
                        resolved_vmin = float(val_edges[0])
                    if vmax is None:
                        resolved_vmax = float(val_edges[-1])
            elif levels is not None:
                if isinstance(levels, (int, np.integer)):
                    edges = np.linspace(
                        resolved_vmin, resolved_vmax, max(2, int(levels)) + 1
                    ).tolist()
                else:
                    edges = [
                        float(v)
                        for v in np.asarray(levels, dtype=np.float64).ravel()
                        if np.isfinite(v)
                    ]
                if len(edges) >= 2:
                    cb_norm = {"kind": "boundary", "boundaries": edges}
            elif discrete is True:
                if m_norm is not None and getattr(m_norm, "kind", None) in (
                    "boundary",
                    "discrete",
                ):
                    cb_norm = _unwrap_plotato_spec(m_norm)
                else:
                    edges = (
                        m_levels
                        if (m_levels is not None and len(m_levels) >= 2)
                        else np.linspace(resolved_vmin, resolved_vmax, 11).tolist()
                    )
                    if m_norm is not None:
                        cb_norm = {
                            "kind": "discrete",
                            "boundaries": edges,
                            "inner": _unwrap_plotato_spec(m_norm),
                        }
                    else:
                        cb_norm = {"kind": "boundary", "boundaries": edges}
            elif (
                eff_discrete is not False
                and m_norm is not None
                and getattr(m_norm, "kind", None) in ("boundary", "discrete")
            ):
                cb_norm = _unwrap_plotato_spec(m_norm)
            elif (
                eff_discrete is not False
                and m_levels is not None
                and len(m_levels) >= 2
            ):
                if m_norm is not None:
                    cb_norm = {
                        "kind": "discrete",
                        "boundaries": m_levels,
                        "inner": _unwrap_plotato_spec(m_norm),
                    }
                else:
                    cb_norm = {"kind": "boundary", "boundaries": m_levels}
            elif m_norm is not None:
                cb_norm = _unwrap_plotato_spec(m_norm)

        if isinstance(eff_ticks, (int, float, np.number)) and not isinstance(
            eff_ticks, bool
        ):
            step_t = float(eff_ticks)
            if step_t > 0.0 and resolved_vmax > resolved_vmin:
                k0 = math.ceil((resolved_vmin - 1e-9) / step_t)
                k1 = math.floor((resolved_vmax + 1e-9) / step_t)
                eff_ticks = [float(round(k * step_t, 10)) for k in range(k0, k1 + 1)]
            else:
                eff_ticks = None
        if (
            center_levels
            and eff_ticks is None
            and isinstance(cb_norm, dict)
            and "boundaries" in cb_norm
        ):
            b = cb_norm["boundaries"]
            if len(b) >= 2:
                eff_ticks = [
                    0.5 * (float(b[i]) + float(b[i + 1])) for i in range(len(b) - 1)
                ]

        cb_locator = None
        if locator is not None:
            cb_locator, cb_loc_obj = _extract_locator_spec(locator)
            if cb_locator is None and cb_loc_obj is not None and eff_ticks is None:
                eff_ticks = [
                    float(v)
                    for v in cb_loc_obj.tick_values(resolved_vmin, resolved_vmax)
                ]

        raw_formatter = formatter if formatter is not None else format
        cb_formatter: object = None
        if raw_formatter is not None:
            cb_formatter, _ = _extract_formatter_spec(raw_formatter)
        elif ticklabels is not None:
            cb_formatter = {"kind": "fixed", "labels": [str(s) for s in ticklabels]}

        eff_extend = (
            extend
            if extend is not None
            else (getattr(mappable, "extend", None) if mappable is not None else None)
        )
        eff_label = (
            label
            if label is not None
            else (
                getattr(mappable, "cbar_label", None) if mappable is not None else None
            )
        )
        cb_kw = {
            "side": eff_side,
            "colormap": resolved_cmap,
            "vmin": resolved_vmin,
            "vmax": resolved_vmax,
            "label": eff_label,
            "ticks": eff_ticks,
            "width_pt": _coerce_colorbar_width_pt(width),
            "pad_pt": _coerce_unit_pt(pad),
            "extend": str(eff_extend).strip().lower()
            if eff_extend is not None
            else None,
            "length": inset_length,
            "frameon": bool(eff_frame) if eff_frame is not None else None,
            "framealpha": float(framealpha) if framealpha is not None else None,
            "norm": cb_norm,
            "length_frac": outer_length_frac,
            "draw_edges": bool(drawedges) if drawedges is not None else None,
            "reverse": bool(reverse) if reverse is not None else None,
            "tick_loc": tickloc,
            "tick_len_pt": _coerce_unit_pt(ticklen),
            "tick_dir": str(tickdir) if tickdir is not None else None,
            "minor_ticks": bool(minorticks) if minorticks is not None else None,
            "label_loc": str(labelloc) if labelloc is not None else None,
            "label_size": _coerce_fontsize_pt(labelsize),
            "tick_label_size": _coerce_fontsize_pt(ticklabelsize),
            "label_weight": str(labelweight) if labelweight is not None else None,
            "label_rotation": float(labelrotation)
            if labelrotation is not None
            else None,
            "extend_size_pt": _coerce_unit_pt(extendsize)
            if extendsize is not None
            else (float(extendfrac) * 72.0 if extendfrac is not None else None),
            "extend_rect": bool(extendrect) if extendrect is not None else None,
            "locator": cb_locator,
            "formatter": cb_formatter,
            "align": str(align) if align is not None else None,
        }
        target_key = ("axes", self._id, None, None, None, None)
        norm_loc = _normalize_guide_loc(eff_side, "r")
        if self._figure is not None and hasattr(self._figure, "_handle_colorbar_queue"):
            cb_id, slot_ref = self._figure._handle_colorbar_queue(
                target_key=target_key,
                norm_loc=norm_loc,
                queue=bool(queue),
                cb_kw=cb_kw,
                explicit_cmap=(cmap is not None or bool(cmap_kw)),
                explicit_vmin=(vmin is not None),
                explicit_vmax=(vmax is not None),
            )
            proxy = self._figure._make_colorbar_proxy(
                cb_id, slot_ref, host_ax=self, fallback=self
            )
            if isinstance(m, Mappable):
                m._bind_colorbar(
                    proxy,
                    explicit_cmap=(cmap is not None or bool(cmap_kw)),
                    explicit_vmin=(vmin is not None),
                    explicit_vmax=(vmax is not None),
                    explicit_norm=(norm is not None or levels is not None),
                )
            return cast("Axes", proxy)
        self._handle.add_colorbar(
            target_kind="axes",
            axes_id=self._id,
            **cb_kw,
        )
        return cast("Axes", self)
