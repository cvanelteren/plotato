"""Axes and Mappable classes for Plotato."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from . import data as _mp_data
from ._axes_1d import _Axes1DMixin
from ._axes_2d import _Axes2DMixin
from ._axes_bars import _AxesBarsMixin
from ._axes_format import _AxesFormatMixin
from ._axes_geo_bio import _AxesGeoBioMixin
from ._axes_guides import _AxesGuidesMixin
from ._axes_helpers import (
    _INSET_COLORBAR_LOCS as _INSET_COLORBAR_LOCS,
    Mappable as Mappable,
    _Affine2D as _Affine2D,
    _ArtistBase as _ArtistBase,
    _ArtistHandle as _ArtistHandle,
    _ArtistList as _ArtistList,
    _AxesTransformProxy as _AxesTransformProxy,
    _AxisLabelProxy as _AxisLabelProxy,
    _AxisProxy as _AxisProxy,
    _Bbox as _Bbox,
    _build_legend_entries as _build_legend_entries,
    _classify_transform as _classify_transform,
    _coerce_colorbar_length as _coerce_colorbar_length,
    _coerce_colorbar_width_pt as _coerce_colorbar_width_pt,
    _coerce_fontsize_pt as _coerce_fontsize_pt,
    _coerce_single_color as _coerce_single_color,
    _coerce_unit_pt as _coerce_unit_pt,
    _CompositeTransform as _CompositeTransform,
    _ExternalContext as _ExternalContext,
    _find_axes_layout_and_bounds,
    _find_axes_layout_entry,
    _finite_minmax,
    _format_pint_label,
    _format_xarray_label as _format_xarray_label,
    _GeoFormatterProxy as _GeoFormatterProxy,
    _GeoModuleProxy as _GeoModuleProxy,
    _GridlinerProxy as _GridlinerProxy,
    _handle_to_entry_dict as _handle_to_entry_dict,
    _is_duck_pint_quantity,
    _is_duck_xarray_dataarray as _is_duck_xarray_dataarray,
    _normalize_guide_loc as _normalize_guide_loc,
    _parse_mpl_fmt as _parse_mpl_fmt,
    _resolve_text_style as _resolve_text_style,
    _SpineProxy as _SpineProxy,
    _StickyEdges as _StickyEdges,
    _TextProxy as _TextProxy,
    _TickLabelProxy as _TickLabelProxy,
    _to_float_array,
    _unwrap_plotato_spec,
    _validate_transform_object as _validate_transform_object,
    _validate_transform_owner as _validate_transform_owner,
)
from ._axes_stats import _AxesStatsMixin
from .colors import (
    Colormap,
    Cycle,
    _lookup_custom_cmap,
    parse_color_rgba,
    resolve_cmap_name,
    rgba_to_hex,
)
from .rc import rc

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._typing import ColorLike
    from .recipes import DisplayList, PlotRecipe, RecipeContext
    from .wcs import WcsCoordsProxy

Mappable.__module__ = __name__
geo = _GeoModuleProxy()


class Axes(
    _Axes1DMixin,
    _AxesBarsMixin,
    _Axes2DMixin,
    _AxesStatsMixin,
    _AxesGeoBioMixin,
    _AxesFormatMixin,
    _AxesGuidesMixin,
):
    """Single 2D, 3D, polar, ternary, or geographic subplot axes wrapping a ``FigureHandle`` slot.

    Usually created by :func:`plotato.subplots`, :meth:`Figure.add_subplot`, or
    :meth:`Figure.add_axes`.

    Parameters
    ----------
    figure : Figure or None
        Parent :class:`Figure` owning this subplot axes.
    handle : FigureHandle
        Native Rust figure specification handle storing axes state and series data.
    axes_id : int
        Native integer axes identifier within ``handle``.
    is_3d : bool, default False
        Whether this axes uses a 3D or Globe3D projection.
    _sync_rc : bool, default True
        Internal flag synchronizing initial ``rc["axes.axisbelow"]`` state to Rust.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 2.0 * np.pi, 120)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, np.sin(x), color="#2563eb", label="Sine")
    >>> ax.format(xlabel="Phase ($\\theta$, rad)", ylabel="Amplitude ($A$)")
    >>> assert ax.number == 1
    """

    def __init__(
        self,
        figure: Any,
        handle: Any,
        axes_id: int,
        is_3d: bool = False,
        *,
        _sync_rc: bool = True,
    ) -> None:
        self._figure = figure
        self._handle = handle
        self._id = int(axes_id)
        self._is_3d = bool(is_3d)
        self._is_ternary: bool = False
        self._ternary_cfg: dict[str, Any] = {}
        self._last_mappable: Mappable | None = None
        self._invert_x = False
        self._invert_y = False
        self._auto_inverted_x: bool = False
        self._auto_inverted_y: bool = False
        self._seen_non_decreasing_x: bool = False
        self._seen_non_decreasing_y: bool = False
        self._user_xlim: bool = False
        self._user_ylim: bool = False
        self._user_invert_x: bool = False
        self._user_invert_y: bool = False
        self._user_aspect: bool = False
        self._is_datetime_x: bool = False
        self._is_datetime_y: bool = False
        self._x_unit: Any = None
        self._y_unit: Any = None
        self._data_insets: list[tuple[Axes, tuple[float, float, float, float]]] = []
        self._datashade_layers: list[dict[str, Any]] = []
        self._custom_arrows: list[dict[str, Any]] = []
        self._fancy_arrows: list[dict[str, Any]] = []
        self._blended_annotations: list[dict[str, Any]] = []
        self._transformed_patches: list[dict[str, Any]] = []
        self._trans_data_proxy: _AxesTransformProxy | None = None
        self._trans_axes_proxy: _AxesTransformProxy | None = None
        self._xaxis_transform_proxy: _AxesTransformProxy | None = None
        self._yaxis_transform_proxy: _AxesTransformProxy | None = None
        self._insets: list[Axes] = []
        self._twins: list[Axes] = []
        self._color_norm_kind: str | None = None
        self._is_inset: bool = False
        self._call_cycle_state: tuple[Any, int] | None = None
        self._wcs_frame: str | None = None
        self._coords_proxy: WcsCoordsProxy | None = None
        self._yrotation: float | None = None
        self._format_meta: dict[str, Any] = {}
        self._tick_params_meta: dict[str, Any] = {}
        self._spine_offsets: dict[str, Any] = {}
        self._is_twin_x: bool = False
        self._is_twin_y: bool = False
        self._last_contour_data: tuple[Any, Any, Any, Any] | None = None
        self._last_tricontour_data: tuple[Any, ...] | None = None
        self._last_pie_data: dict[str, Any] | None = None
        self._last_legend_entries: list[dict[str, Any]] | None = None
        self._last_legend_ref: Any = None
        self._cmap_counter: int = 0
        self._registered_cmaps: dict[str, Colormap] = {}
        self._facecolor: str | None = None
        self._spines_proxy: dict[str, _SpineProxy] | None = None
        self._xaxis_proxy: _AxisProxy | None = None
        self._yaxis_proxy: _AxisProxy | None = None
        self._external: bool = False
        self._minorlocator: Any = None
        self._xticklen_pt: float = 4.0
        self._yticklen_pt: float = 4.0
        self._xtickwidth_pt: float = 0.8
        self._ytickwidth_pt: float = 0.8
        self.texts: list[_TextProxy] = []
        self.containers: list[Any] = []
        self.collections: list[Any] = []
        self.patches: list[Any] = []
        self.lines: list[Any] = []
        self._labeled_handles: list[_ArtistHandle] = []
        self._panel_dict: dict[str, list[Axes]] = {
            "left": [],
            "right": [],
            "top": [],
            "bottom": [],
        }
        self._panel_side: str | None = None
        self._panel_parent: Axes | None = None
        self._gridlines_major: _GridlinerProxy | None = None
        self._gridlines_minor: _GridlinerProxy | None = None
        self._gridliner_overrides: dict[str, bool] = {}
        self._xlabel_visible: bool = True
        self._ylabel_visible: bool = True
        self._axisbelow: bool | str = rc["axes.axisbelow"]
        self._axis_on: bool = True
        self._frame_on: bool = True
        self._deleted: bool = False
        self._bounds_in_figure: bool = False
        self._pre_axis_off_state: dict[str, Any] | None = None
        self._pre_frame_off_state: dict[str, Any] | None = None
        if _sync_rc and handle is not None:
            rc_ab = self._axisbelow
            if isinstance(rc_ab, bool):
                ab_mode = "below" if rc_ab else "above"
            elif isinstance(rc_ab, str) and rc_ab.strip().lower() == "line":
                ab_mode = "line"
                self._axisbelow = "line"
            else:
                ab_mode = "below"
            if ab_mode != "below":
                try:
                    handle.set_axes_axisbelow(self._id, ab_mode)
                except Exception:
                    pass
        if figure is not None and hasattr(figure, "_live_axes_wrappers"):
            figure._live_axes_wrappers.add(self)

    @property
    def figure(self) -> Any:
        """Parent :class:`Figure` owning this subplot axes."""
        return self._figure

    @property
    def number(self) -> int:
        """One-based subplot index within the parent :class:`Figure`."""
        if self._figure is not None and hasattr(self._figure, "_axes"):
            for idx, ax_item in enumerate(self._figure._axes):
                if ax_item is self or getattr(ax_item, "_id", None) == self._id:
                    return idx + 1
        return self._id + 1

    def __getitem__(self, key: Any) -> Axes:
        if key in (0, -1, (0, 0)):
            return self
        raise IndexError(f"Axes index out of range: {key!r}")

    def set(self, **kwargs: Any) -> Axes:
        """Matplotlib-compatible bulk property setter delegating to :meth:`format`.

        Parameters
        ----------
        **kwargs : Any
            Axes formatting properties such as ``xlabel``, ``ylabel``, ``zlabel``,
            ``title``, ``xlim``, ``ylim``, ``zlim``, ``xticks``, ``yticks``,
            ``xticklabels``, ``yticklabels``, ``xscale``, ``yscale``, ``aspect``,
            ``facecolor``/``fc``, ``grid``, ``spines``, ``axisbelow``, and ``frame_on``.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        fmt_keys = {
            "xlabel",
            "ylabel",
            "zlabel",
            "title",
            "xlim",
            "ylim",
            "zlim",
            "xticks",
            "yticks",
            "xticklabels",
            "yticklabels",
            "xscale",
            "yscale",
            "aspect",
            "facecolor",
            "fc",
            "grid",
            "spines",
        }
        fmt_kw = {k: v for k, v in kwargs.items() if k in fmt_keys}
        if "fc" in fmt_kw and "facecolor" not in fmt_kw:
            fmt_kw["facecolor"] = fmt_kw.pop("fc")
        if "axisbelow" in kwargs:
            self.set_axisbelow(kwargs["axisbelow"])
        if "frame_on" in kwargs:
            self.set_frame_on(bool(kwargs["frame_on"]))
        if fmt_kw:
            self.format(**fmt_kw)
        return self

    def add_artist(self, artist: Any) -> Any:
        """Render a Plotato or duck-typed Matplotlib artist onto this axes.

        Parameters
        ----------
        artist : Patch, Line2D, Text, or duck-typed Matplotlib artist
            Plotato or Matplotlib-compatible vector artist object to draw onto
            this subplot axes.

        Returns
        -------
        Any
            The added artist instance.
        """
        from .patches import draw_artist as _draw_artist

        _draw_artist(self, artist)
        return artist

    def add_collection(self, collection: Any, autolim: bool = True) -> Any:
        """Register a Matplotlib-compatible artist collection on this axes.

        Parameters
        ----------
        collection : Any
            Collection artist instance (such as a ``LineCollection`` or
            ``PatchCollection``) to attach to ``self.collections``.
        autolim : bool, default True
            Accepted for Matplotlib signature compatibility.

        Returns
        -------
        Any
            The registered collection instance.
        """
        self.collections.append(collection)
        return collection

    def add_patch(self, patch: Any) -> Any:
        """Render a Plotato :class:`Patch` (or duck-typed Matplotlib patch) onto this axes.

        Parameters
        ----------
        patch : Patch or duck-typed matplotlib.patches.Patch
            Geometric patch instance (such as ``Rectangle``, ``Circle``, ``Polygon``,
            ``Ellipse``, ``Wedge``, or ``FancyBboxPatch``) to render on this axes.

        Returns
        -------
        Any
            The added patch instance.
        """
        from .patches import draw_patch as _draw_patch

        self.patches.append(patch)
        _draw_patch(self, patch)
        return patch

    def add_line(self, line: Any) -> Any:
        """Render a :class:`Line2D` artist onto this axes.

        Parameters
        ----------
        line : Line2D or duck-typed matplotlib.lines.Line2D
            Line artist exposing ``get_xdata()``, ``get_ydata()``, and stroke styling
            to render onto this axes.

        Returns
        -------
        Any
            The added line artist instance.
        """
        from .patches import draw_artist as _draw_artist

        self.lines.append(line)
        _draw_artist(self, line)
        return line

    def get_legend_handles_labels(self) -> tuple[list[Any], list[str]]:
        """Return deduplicated labeled artist handles and their legend strings.

        Returns
        -------
        tuple of (list, list of str)
            Pair ``(handles, labels)`` omitting private labels starting with ``"_"``.
        """
        handles: list[Any] = []
        labels: list[str] = []
        seen: set[str] = set()
        for h in self._labeled_handles:
            lbl = h.get_label()
            if lbl and not lbl.startswith("_") and lbl not in seen:
                seen.add(lbl)
                handles.append(h)
                labels.append(lbl)
        return (handles, labels)

    def get_legend(self) -> Any:
        """Return a live Matplotlib-style legend proxy for this axes' legend, or ``None``.

        Returns
        -------
        LegendProxy or None
            Proxy exposing ``get_texts()`` and styling methods, or ``None`` if unset.
        """
        from . import legends as _legends_mod

        return _legends_mod._legend_proxy_for(self)

    def autoscale_view(self, *args: Any, **kwargs: Any) -> None:
        """No-op Matplotlib compatibility method (Plotato autoscales data bounds automatically).

        Parameters
        ----------
        *args : Any
            Ignored positional Matplotlib compatibility arguments.
        **kwargs : Any
            Ignored keyword Matplotlib compatibility arguments (``tight``, ``scalex``, ``scaley``).
        """
        return None

    def relim(self, *args: Any, **kwargs: Any) -> None:
        """No-op Matplotlib compatibility method (data limits are tracked natively in Rust).

        Parameters
        ----------
        *args : Any
            Ignored positional Matplotlib compatibility arguments.
        **kwargs : Any
            Ignored keyword Matplotlib compatibility arguments (``visible_only``).
        """
        return None

    def set_autoscale_on(self, b: bool) -> None:
        """No-op Matplotlib compatibility setter for autoscaling state.

        Parameters
        ----------
        b : bool
            Requested autoscaling flag (accepted for API compatibility).
        """
        return None

    def get_autoscale_on(self) -> bool:
        """Return whether autoscaling is active on this axes.

        Returns
        -------
        bool
            Always ``True`` for Matplotlib compatibility.
        """
        return True

    def findobj(self, match: Any = None, include_self: bool = True) -> list[Any]:
        """Return child text/artist proxies matching a Matplotlib-style ``findobj`` query.

        Parameters
        ----------
        match : callable, type, or None, optional
            Optional predicate or artist type accepted for Matplotlib compatibility.
        include_self : bool, default True
            Accepted for Matplotlib compatibility.

        Returns
        -------
        list of _TextProxy
            Text proxies attached to this axes (or a single placeholder proxy if empty).
        """
        texts = self.get_texts()
        if texts:
            return list(texts)
        return [_TextProxy("")]

    @property
    def legend_handles(self) -> list[Any]:
        """Shallow list copy of labeled artist handles registered on this axes."""
        return list(self._labeled_handles)

    def get_texts(self) -> list[_TextProxy]:
        """Return legend text proxies (compatible with ``leg = ax.legend(); leg.get_texts()``).

        When this axes has a legend, the proxies are live: ``set_color(...)`` recolors the
        matching legend entry (display order, honoring ``alphabetize`` / ``reverse``).

        Returns
        -------
        list of _TextProxy
            Ordered text proxies for legend or series labels on this axes.
        """
        from . import legends as _legends_mod

        ref = _legends_mod._legend_ref_for(self)
        if ref is not None:
            live = ref.texts(_TextProxy)
            if live:
                return live
        # No live or queued legend: any cached `_last_legend_entries` list is stale (its
        # legend was removed natively or by JSON patch), so never resurrect its labels.
        if self._labeled_handles:
            out_h: list[_TextProxy] = []
            seen_h: set[str] = set()
            for h in self._labeled_handles:
                lbl = h.get_label()
                if lbl and not lbl.startswith("_") and lbl not in seen_h:
                    seen_h.add(lbl)
                    out_h.append(_TextProxy(lbl))
            if out_h:
                return out_h
        # Fall back to series labels recorded in the Rust figure spec for this axes
        labels_out: list[_TextProxy] = []
        seen: set[str] = set()
        try:
            spec = json.loads(self._handle.spec_meta_json())
            for ax_item in spec.get("axes", ()):
                if int(ax_item.get("id", -1)) == self._id:
                    for ser in ax_item.get("series", ()):
                        if isinstance(ser, dict):
                            # Rust serializes enum variants as {VariantName: {..., label: ...}}
                            for v in ser.values():
                                if isinstance(v, dict):
                                    lbl = v.get("label")
                                    if (
                                        isinstance(lbl, str)
                                        and lbl
                                        and not lbl.startswith("_")
                                        and lbl not in seen
                                    ):
                                        seen.add(lbl)
                                        labels_out.append(_TextProxy(lbl))
                    break
        except Exception:
            pass
        return labels_out

    @property
    def spines(self) -> dict[str, _SpineProxy]:
        """Mapping of spine side names (``"top"``, ``"bottom"``, ``"left"``, ``"right"``) to proxies."""
        if self._spines_proxy is None:
            self._spines_proxy = {
                side: _SpineProxy(
                    self,
                    side,
                    visible=bool(rc.get(f"axes.spines.{side}", True)),
                )
                for side in ("top", "bottom", "left", "right")
            }
        return self._spines_proxy

    def _sync_spines_from_proxies(self) -> None:
        if self._spines_proxy is None:
            return
        vis = {k: bool(v.get_visible()) for k, v in self._spines_proxy.items()}
        try:
            self._handle.format_axes(self._id, spines=vis)
        except Exception:
            pass

    @property
    def xaxis(self) -> _AxisProxy:
        """Matplotlib-compatible proxy for the horizontal axis ticks, locator, and formatter."""
        if self._xaxis_proxy is None:
            self._xaxis_proxy = _AxisProxy(self, "x")
        return self._xaxis_proxy

    @property
    def yaxis(self) -> _AxisProxy:
        """Matplotlib-compatible proxy for the vertical axis ticks, locator, and formatter."""
        if self._yaxis_proxy is None:
            self._yaxis_proxy = _AxisProxy(self, "y")
        return self._yaxis_proxy

    @property
    def sticky_edges(self) -> Any:
        """Matplotlib-compatible ``SimpleNamespace(x=[], y=[])`` sticky-edge container."""
        if not hasattr(self, "_sticky_edges"):
            import types as _types

            self._sticky_edges = _types.SimpleNamespace(x=[], y=[])
        return self._sticky_edges

    @property
    def transData(self) -> _AxesTransformProxy:
        """Cached affine data-to-pixel transform proxy (``ax.transData``).

        Maps axes data coordinates ``(x, y)`` to display pixels using the live
        plot box from ``layout_json()``, and supports ``.transform(pts)``,
        ``.inverted()``, and ``+`` transform composition.

        Returns
        -------
        _AxesTransformProxy
            Cached transform proxy bound to this axes with
            ``_plotato_coord_system == "data"``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 40)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, x ** 2)
        >>> px = ax.transData.transform((5.0, 25.0))
        >>> assert len(px) == 2
        """
        if self._trans_data_proxy is None:
            self._trans_data_proxy = _AxesTransformProxy(self, coord_system="data")
        return self._trans_data_proxy

    @property
    def transAxes(self) -> _AxesTransformProxy:
        """Cached normalized axes-fraction-to-pixel transform proxy (``ax.transAxes``).

        Maps normalized axes coordinates ``(u, v) in [0, 1]^2`` (where ``(0, 0)``
        is the bottom-left corner and ``(1, 1)`` is the top-right corner of the
        axes plot box) to display pixels. Accepted by ``ax.text(..., transform=ax.transAxes)``,
        ``ax.annotate(..., xycoords=ax.transAxes)``, ``ax.add_patch(...)``, and
        ``ax.inset_axes(..., transform=ax.transAxes)``.

        Returns
        -------
        _AxesTransformProxy
            Cached transform proxy bound to this axes with
            ``_plotato_coord_system == "axes"``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 40)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x))
        >>> ax.text(0.05, 0.92, "(a)", transform=ax.transAxes)
        >>> assert len(fig.to_svg()) > 0
        """
        if self._trans_axes_proxy is None:
            self._trans_axes_proxy = _AxesTransformProxy(self, coord_system="axes")
        return self._trans_axes_proxy

    def get_xaxis_transform(self, which: str = "grid") -> _AxesTransformProxy:
        """Return the blended X-axis transform (X in data coords, Y in axes fraction ``[0, 1]``).

        Parameters
        ----------
        which : {"grid", "tick1", "tick2"}, default "grid"
            Matplotlib-compatible axis transform selector.

        Returns
        -------
        _AxesTransformProxy
            Blended transform proxy with ``_plotato_coord_system == "xaxis"``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 40)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, x ** 2)
        >>> ax.text(5.0, 0.95, "Threshold", transform=ax.get_xaxis_transform(), ha="center")
        >>> assert len(fig.to_svg()) > 0
        """
        if str(which).strip().lower() not in ("grid", "tick1", "tick2"):
            raise ValueError(
                f"which must be 'grid', 'tick1', or 'tick2', got {which!r}"
            )
        if self._xaxis_transform_proxy is None:
            self._xaxis_transform_proxy = _AxesTransformProxy(
                self, coord_system="xaxis"
            )
        return self._xaxis_transform_proxy

    def get_yaxis_transform(self, which: str = "grid") -> _AxesTransformProxy:
        """Return the blended Y-axis transform (X in axes fraction ``[0, 1]``, Y in data coords).

        Parameters
        ----------
        which : {"grid", "tick1", "tick2"}, default "grid"
            Matplotlib-compatible axis transform selector.

        Returns
        -------
        _AxesTransformProxy
            Blended transform proxy with ``_plotato_coord_system == "yaxis"``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 40)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, x ** 2)
        >>> ax.text(0.02, 50.0, "Midpoint", transform=ax.get_yaxis_transform(), va="center")
        >>> assert len(fig.to_svg()) > 0
        """
        if str(which).strip().lower() not in ("grid", "tick1", "tick2"):
            raise ValueError(
                f"which must be 'grid', 'tick1', or 'tick2', got {which!r}"
            )
        if self._yaxis_transform_proxy is None:
            self._yaxis_transform_proxy = _AxesTransformProxy(
                self, coord_system="yaxis"
            )
        return self._yaxis_transform_proxy

    def get_window_extent(self, renderer: Any = None) -> _Bbox:
        """Return this axes' plot box in bottom-origin display pixels as a ``_Bbox``.

        Parameters
        ----------
        renderer : Any, optional
            Optional Matplotlib renderer placeholder (ignored; Plotato queries the
            native layout solver directly).

        Returns
        -------
        _Bbox
            Plot box bounding rectangle in bottom-origin pixel coordinates.
        """
        dpi = float(getattr(self._figure, "dpi", 150.0))
        try:
            layout = json.loads(self._handle.layout_json())
            raw_dpi = layout.get("dpi")
            if raw_dpi is not None and float(raw_dpi) > 0.0:
                dpi = float(raw_dpi)
            scale = dpi / 72.0
            fig_h_pt = float(layout.get("figure_height_pt") or 0.0)
            found = _find_axes_layout_and_bounds(layout, int(self._id))
            if found is not None:
                pb, _, _ = found
                pb_x = float(pb.get("x", 0.0))
                pb_y = float(pb.get("y", 0.0))
                pb_w = float(pb.get("width", 200.0))
                pb_h = float(pb.get("height", 150.0))
                by_pt = (
                    fig_h_pt - (pb_y + pb_h)
                    if math.isfinite(fig_h_pt) and fig_h_pt > 0.0
                    else pb_y
                )
                return _Bbox.from_bounds(
                    pb_x * scale,
                    by_pt * scale,
                    max(1.0, pb_w * scale),
                    max(1.0, pb_h * scale),
                )
        except Exception:
            pass
        return _Bbox.from_bounds(0.0, 0.0, 300.0, 200.0)

    @property
    def projection(self) -> str:
        """Canonical projection identifier for this axes (e.g. ``"2d"``, ``"3d"``, ``"polar"``, or geo name)."""
        try:
            proj = self._handle.axes_projection(self._id)
            if isinstance(proj, str):
                return proj
        except Exception:
            pass
        return "3d" if self._is_3d else "2d"

    @property
    def minorlocator(self) -> Any:
        """Configured minor tick locator proxy for this axes, or ``None`` if unset."""
        return self._minorlocator

    @minorlocator.setter
    def minorlocator(self, value: Any) -> None:
        self._minorlocator = value

    @property
    def gridlines_major(self) -> _GridlinerProxy:
        """Proxy controlling major geographic graticule gridline styling and labels."""
        if self._gridlines_major is None:
            self._gridlines_major = _GridlinerProxy(self, minor=False)
        return self._gridlines_major

    @property
    def gridlines_minor(self) -> _GridlinerProxy:
        """Proxy controlling minor geographic graticule gridline styling."""
        if self._gridlines_minor is None:
            self._gridlines_minor = _GridlinerProxy(self, minor=True)
        return self._gridlines_minor

    def external(self, *args: Any, **kwargs: Any) -> _ExternalContext:
        """Context manager enabling UltraPlot-compatible external plotting mode on this axes.

        Parameters
        ----------
        *args : Any
            Optional positional compatibility arguments accepted and ignored.
        **kwargs : Any
            Optional keyword compatibility arguments accepted and ignored.

        Returns
        -------
        _ExternalContext
            Context manager setting external plotting state for the duration of the block.
        """
        return _ExternalContext(self)

    def get_external(self) -> bool:
        """Return whether external plotting mode is currently enabled on this axes.

        Returns
        -------
        bool
            ``True`` when inside an :meth:`external` block or after ``set_external(True)``.
        """
        return self._external

    def set_external(self, value: bool = True) -> Axes:
        """Toggle UltraPlot-compatible external plotting mode on this axes.

        Parameters
        ----------
        value : bool, default True
            Whether external plotting mode is enabled.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        self._external = bool(value)
        return self

    def _border_flags(self) -> dict[str, bool]:
        """Compute whether this axes sits on the top/bottom/left/right outer border of its figure."""
        flags = {"top": True, "bottom": True, "left": True, "right": True}
        try:
            full_layout = json.loads(self._handle.layout_json())
        except Exception:
            return flags
        all_boxes: list[tuple[int, dict[str, float]]] = []
        for ax_lay in full_layout.get("axes", ()):
            pb = ax_lay.get("plot_box")
            if isinstance(pb, dict):
                all_boxes.append((int(ax_lay.get("axes_id", -1)), pb))
        my_box = None
        for aid, pb in all_boxes:
            if aid == self._id:
                my_box = pb
                break
        if my_box is None or len(all_boxes) <= 1:
            return flags
        mx0 = float(my_box["x"])
        my0 = float(my_box["y"])
        mx1 = mx0 + float(my_box["width"])
        my1 = my0 + float(my_box["height"])
        eps = 1.0
        for aid, pb in all_boxes:
            if aid == self._id:
                continue
            ox0 = float(pb["x"])
            oy0 = float(pb["y"])
            ox1 = ox0 + float(pb["width"])
            oy1 = oy0 + float(pb["height"])
            x_overlap = min(mx1, ox1) - max(mx0, ox0) > eps
            y_overlap = min(my1, oy1) - max(my0, oy0) > eps
            if x_overlap:
                if oy1 <= my0 + eps:
                    flags["top"] = False
                if oy0 >= my1 - eps:
                    flags["bottom"] = False
            if y_overlap:
                if ox1 <= mx0 + eps:
                    flags["left"] = False
                if ox0 >= mx1 - eps:
                    flags["right"] = False
        return flags

    def _get_size_inches(self) -> tuple[float, float]:
        """Return `(width_in, height_in)` of this axes' solved `plot_box` in inches."""
        try:
            full_layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(full_layout, self._id)
            if ax_lay is not None and "plot_box" in ax_lay:
                pb = ax_lay["plot_box"]
                return (float(pb["width"]) / 72.0, float(pb["height"]) / 72.0)
        except Exception:
            pass
        return (4.0, 3.0)

    def _is_ticklabel_on(self, side: str) -> bool:
        """Return whether tick labels on `side` (`'labelleft'`/`'left'`, etc.) are visible."""
        key = str(side).strip().lower()
        norm_map = {
            "labelleft": "left",
            "left": "left",
            "l": "left",
            "labelright": "right",
            "right": "right",
            "r": "right",
            "labeltop": "top",
            "top": "top",
            "t": "top",
            "labelbottom": "bottom",
            "bottom": "bottom",
            "b": "bottom",
        }
        norm_side = norm_map.get(key, key)
        if norm_side in self._gridliner_overrides:
            return bool(self._gridliner_overrides[norm_side])
        if self._is_geo_projection() and self._gridlines_major is not None:
            attr = f"{norm_side}_labels"
            if hasattr(self._gridlines_major, attr):
                return bool(getattr(self._gridlines_major, attr))

        ax_lay: dict[str, Any] | None = None
        try:
            full_layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(full_layout, self._id)
        except Exception:
            ax_lay = None

        def _parse_loc_sides(raw: Any, default_side: str) -> set[str]:
            if raw is None:
                return {default_side}
            if raw is False:
                return set()
            if raw is True:
                return {default_side}
            s = str(raw).strip().lower()
            if s in ("none", "neither", "off", "false", ""):
                return set()
            if s in ("both", "all"):
                return (
                    {"top", "bottom"}
                    if default_side in ("top", "bottom")
                    else {"left", "right"}
                )
            if s in ("t", "top"):
                return {"top"}
            if s in ("b", "bottom"):
                return {"bottom"}
            if s in ("l", "left"):
                return {"left"}
            if s in ("r", "right"):
                return {"right"}
            return {default_side}

        raw_xloc = self._format_meta.get(
            "xticklabelloc",
            self._format_meta.get(
                "xtickloc",
                ax_lay.get("x_tick_loc") if ax_lay is not None else None,
            ),
        )
        raw_yloc = self._format_meta.get(
            "yticklabelloc",
            self._format_meta.get(
                "ytickloc",
                ax_lay.get("y_tick_loc") if ax_lay is not None else None,
            ),
        )
        x_sides = _parse_loc_sides(raw_xloc, "bottom")
        y_sides = _parse_loc_sides(raw_yloc, "left")

        if norm_side in ("top", "bottom"):
            if norm_side not in x_sides:
                return False
            if norm_side == "bottom":
                return (
                    bool(ax_lay.get("show_x_ticklabels", True))
                    if ax_lay is not None
                    else True
                )
            # top
            if self._panel_dict.get("top"):
                return False
            if self._figure is not None and hasattr(self._figure, "_get_border_axes"):
                try:
                    top_border = self._figure._get_border_axes().get("top", ())
                    return any(
                        a is self or getattr(a, "_id", -1) == self._id
                        for a in top_border
                    )
                except Exception:
                    pass
            return self._border_flags().get("top", True)
        if norm_side in ("left", "right"):
            if norm_side not in y_sides:
                return False
            if norm_side == "left":
                return (
                    bool(ax_lay.get("show_y_ticklabels", True))
                    if ax_lay is not None
                    else True
                )
            # right
            if self._panel_dict.get("right"):
                return False
            if self._figure is not None and hasattr(self._figure, "_get_border_axes"):
                try:
                    right_border = self._figure._get_border_axes().get("right", ())
                    return any(
                        a is self or getattr(a, "_id", -1) == self._id
                        for a in right_border
                    )
                except Exception:
                    pass
            return self._border_flags().get("right", True)
        return False

    def _toggle_gridliner_labels(self, *args: Any, **kwargs: Any) -> None:
        """Update Geo gridliner label visibility flags (compatible with UltraPlot's CartopyAxes)."""
        gl = self.gridlines_major
        norm_map = {
            "labelleft": "left",
            "left": "left",
            "left_labels": "left",
            "labelright": "right",
            "right": "right",
            "right_labels": "right",
            "labeltop": "top",
            "top": "top",
            "top_labels": "top",
            "labelbottom": "bottom",
            "bottom": "bottom",
            "bottom_labels": "bottom",
        }
        for k, v in kwargs.items():
            side = norm_map.get(str(k).strip().lower())
            if side is not None and v is not None:
                bval = bool(v)
                self._gridliner_overrides[side] = bval
                setattr(gl, f"{side}_labels", bval)

    def draw(self, renderer: Any = None) -> None:
        """Apply axis label sharing and geographic gridliner synchronization on draw.

        Parameters
        ----------
        renderer : Any, optional
            Optional Matplotlib renderer placeholder accepted for compatibility.
        """
        fig = self._figure
        if fig is None:
            return
        try:
            full_layout = json.loads(self._handle.layout_json())
            spec_doc = json.loads(self._handle.spec_meta_json())
        except Exception:
            return
        grid_cfg = spec_doc.get("grid", {}) if isinstance(spec_doc, dict) else {}
        share_x_lvl = int(grid_cfg.get("share_x_level", 0) or 0)
        share_y_lvl = int(grid_cfg.get("share_y_level", 0) or 0)
        ax_lay = _find_axes_layout_entry(full_layout, self._id)
        if ax_lay is not None:
            bflags = self._border_flags()
            show_x = bool(ax_lay.get("show_x_ticklabels", True))
            show_y = bool(ax_lay.get("show_y_ticklabels", True))
            hide_x_label = (not show_x) or (
                share_x_lvl >= 1 and not bflags.get("bottom", True)
            )
            hide_y_label = (not show_y) or (
                share_y_lvl >= 1 and not bflags.get("left", True)
            )
            self._xlabel_visible = not hide_x_label
            self._ylabel_visible = not hide_y_label
            # Propagate shared x/y labels across sibling axes in the same column/row
            # matching UltraPlot's share="labels" semantics.
            all_axes = list(getattr(fig, "_axes", ()))
            if len(all_axes) > 1:
                my_pb = ax_lay.get("plot_box", {})
                mx = float(my_pb.get("x", 0.0))
                my = float(my_pb.get("y", 0.0))
                if hide_x_label:
                    my_xl = self.get_xlabel()
                    if my_xl:
                        # Find bottom-most axes in same column
                        best_ax = None
                        best_y = -1e9
                        for other in all_axes:
                            o_lay = _find_axes_layout_entry(full_layout, other._id)
                            if o_lay is None:
                                continue
                            o_pb = o_lay.get("plot_box", {})
                            if abs(float(o_pb.get("x", -999.0)) - mx) < 5.0:
                                oy = float(o_pb.get("y", 0.0))
                                if oy > best_y:
                                    best_y = oy
                                    best_ax = other
                        if best_ax is not None and best_ax is not self:
                            best_ax.set_xlabel(my_xl)
                            best_ax._xlabel_visible = True
                if hide_y_label:
                    my_yl = self.get_ylabel()
                    if my_yl:
                        # Find left-most axes in same row
                        best_ax = None
                        best_x = 1e9
                        for other in all_axes:
                            o_lay = _find_axes_layout_entry(full_layout, other._id)
                            if o_lay is None:
                                continue
                            o_pb = o_lay.get("plot_box", {})
                            if abs(float(o_pb.get("y", -999.0)) - my) < 5.0:
                                ox = float(o_pb.get("x", 0.0))
                                if ox < best_x:
                                    best_x = ox
                                    best_ax = other
                        if best_ax is not None and best_ax is not self:
                            best_ax.set_ylabel(my_yl)
                            best_ax._ylabel_visible = True

    def __repr__(self) -> str:
        kind = "3D" if self._is_3d else "2D"
        return f"Axes(id={self._id}, projection={kind!r})"

    def _default_cmap(self) -> str:
        return resolve_cmap_name(rc["cmap"]) or "Fire"

    def _register_cmap(
        self,
        cmap: Any,
        cmap_kw: dict[str, Any] | None = None,
    ) -> str:
        """Resolve `cmap` (with optional `cmap_kw`) to a Rust colormap name, registering custom/sliced LUTs."""
        kw = dict(cmap_kw) if cmap_kw else None
        cm: Colormap | None = None
        if kw:
            base = cmap if cmap is not None else self._default_cmap()
            cm = Colormap(base, **kw)
        elif cmap is None:
            return self._default_cmap()
        elif isinstance(cmap, Colormap):
            cm = cmap
        elif isinstance(cmap, (list, tuple)):
            cm = Colormap(cmap)
        elif isinstance(cmap, str):
            s_cmap = cmap.strip()
            custom = _lookup_custom_cmap(s_cmap)
            if custom is not None:
                cm = custom
            else:
                resolved = resolve_cmap_name(s_cmap)
                # If s_cmap is a single color name (e.g. "indigo9", "red9") rather than
                # a registered colormap, build a monochromatic white->color colormap.
                if resolved is not None and resolved.lower() == s_cmap.lower():
                    try:
                        from .colors import _RUST_NAMED_CMAPS as _NAMED
                        from .colors import _split_cmap_suffixes

                        base_s, _, _ = _split_cmap_suffixes(s_cmap)
                        is_known = s_cmap.lower() in _NAMED or base_s.lower() in _NAMED
                    except Exception:
                        is_known = False
                    if not is_known:
                        try:
                            rgba = parse_color_rgba(s_cmap)
                            cm = Colormap(
                                ["#ffffff", rgba_to_hex(rgba, include_alpha=False)]
                            )
                        except Exception:
                            return resolved or self._default_cmap()
                    else:
                        return resolved
                else:
                    return resolved or self._default_cmap()
        elif callable(cmap) and (hasattr(cmap, "N") or hasattr(cmap, "_lut")):
            # Matplotlib Colormap (e.g. ListedColormap / LinearSegmentedColormap from Seaborn)
            xs = np.linspace(0.0, 1.0, 256)
            rgba_arr = np.asarray(cmap(xs), dtype=np.float64)
            if rgba_arr.ndim == 2 and rgba_arr.shape[1] in (3, 4):
                lut = np.empty((256, 4), dtype=np.uint8)
                lut[:, :3] = np.clip(np.round(rgba_arr[:, :3] * 255.0), 0, 255).astype(
                    np.uint8
                )
                if rgba_arr.shape[1] == 4:
                    lut[:, 3] = np.clip(
                        np.round(rgba_arr[:, 3] * 255.0), 0, 255
                    ).astype(np.uint8)
                else:
                    lut[:, 3] = 255
                self._cmap_counter += 1
                unique_name = f"__mp_cmap_{self._id}_{self._cmap_counter}"
                self._handle.register_colormap(unique_name, lut)
                self._registered_cmaps[unique_name] = Colormap(
                    [
                        (r / 255.0, g / 255.0, b / 255.0, a / 255.0)
                        for r, g, b, a in lut.tolist()
                    ]
                )
                return unique_name
            return (
                resolve_cmap_name(getattr(cmap, "name", None)) or self._default_cmap()
            )
        else:
            return resolve_cmap_name(cmap) or self._default_cmap()

        if cm.is_custom_or_sliced() or bool(kw):
            self._cmap_counter += 1
            unique_name = f"__mp_cmap_{self._id}_{self._cmap_counter}"
            self._handle.register_colormap(unique_name, cm.to_lut(256))
            self._registered_cmaps[unique_name] = cm
            return unique_name
        return resolve_cmap_name(cm) or self._default_cmap()

    @staticmethod
    def _find_ax_spec_in_doc(
        spec_doc: dict[str, Any], ax_id: int
    ) -> dict[str, Any] | None:
        from ._spec_tree import find_axes_spec

        return find_axes_spec(spec_doc, ax_id)

    def _current_series_count(self) -> int:
        try:
            return int(self._handle.axes_series_count(self._id))
        except Exception:
            return 0

    @staticmethod
    def _color_to_spec_rgba(
        c: Any, default_alpha: float = 1.0
    ) -> dict[str, float] | None:
        if c is None:
            return None
        if isinstance(c, dict) and all(k in c for k in ("r", "g", "b")):
            return {
                "r": float(c["r"]),
                "g": float(c["g"]),
                "b": float(c["b"]),
                "a": float(c.get("a", default_alpha)),
            }
        if isinstance(c, (tuple, list, np.ndarray)):
            arr = np.asarray(c, dtype=np.float64).ravel()
            if arr.size in (3, 4):
                r, g, b = float(arr[0]), float(arr[1]), float(arr[2])
                a = float(arr[3]) if arr.size == 4 else float(default_alpha)
                return {
                    "r": max(0.0, min(1.0, r)),
                    "g": max(0.0, min(1.0, g)),
                    "b": max(0.0, min(1.0, b)),
                    "a": max(0.0, min(1.0, a)),
                }
        if isinstance(c, str):
            try:
                r, g, b, a = parse_color_rgba(c)
                return {"r": float(r), "g": float(g), "b": float(b), "a": float(a)}
            except Exception:
                return None
        return None

    def _sync_artist_color(self, artist: _ArtistHandle, c: Any) -> None:
        rgba = self._color_to_spec_rgba(
            c, default_alpha=float(artist.alpha) if artist.alpha is not None else 1.0
        )
        if rgba is None:
            return
        try:
            idxs = getattr(artist, "_series_indices", None) or (
                [artist._series_idx] if artist._series_idx is not None else []
            )
            if not idxs:
                return
            self._handle.set_series_color(
                self._id,
                [int(i) for i in idxs],
                float(rgba["r"]),
                float(rgba["g"]),
                float(rgba["b"]),
                float(rgba["a"]),
            )
        except Exception:
            pass

    def _sync_artist_facecolors(self, artist: _ArtistHandle, c: Any) -> None:
        if c is None:
            return
        try:
            s_idx = artist._series_idx
            if s_idx is None:
                return
            rgba_list: list[tuple[float, float, float, float]] = []
            if isinstance(c, str):
                col_d = self._color_to_spec_rgba(c)
                if col_d is not None:
                    rgba_list = [
                        (
                            float(col_d["r"]),
                            float(col_d["g"]),
                            float(col_d["b"]),
                            float(col_d["a"]),
                        )
                    ]
            else:
                try:
                    c_arr = np.asarray(c, dtype=np.float64)
                    if c_arr.ndim == 1 and c_arr.size in (3, 4):
                        col_d = self._color_to_spec_rgba(c_arr)
                        if col_d is not None:
                            rgba_list = [
                                (
                                    float(col_d["r"]),
                                    float(col_d["g"]),
                                    float(col_d["b"]),
                                    float(col_d["a"]),
                                )
                            ]
                    elif c_arr.ndim == 2 and c_arr.shape[1] in (3, 4):
                        for row in c_arr:
                            col_d = self._color_to_spec_rgba(row)
                            if col_d is not None:
                                rgba_list.append(
                                    (
                                        float(col_d["r"]),
                                        float(col_d["g"]),
                                        float(col_d["b"]),
                                        float(col_d["a"]),
                                    )
                                )
                except Exception:
                    if isinstance(c, (list, tuple)):
                        for item in c:
                            col_d = self._color_to_spec_rgba(item)
                            if col_d is not None:
                                rgba_list.append(
                                    (
                                        float(col_d["r"]),
                                        float(col_d["g"]),
                                        float(col_d["b"]),
                                        float(col_d["a"]),
                                    )
                                )
            if not rgba_list:
                return

            cur_idxs = getattr(artist, "_series_indices", None)
            if len(rgba_list) == 1 and cur_idxs and len(cur_idxs) > 1:
                r, g, b, a = rgba_list[0]
                self._handle.set_series_color(
                    self._id, [int(i) for i in cur_idxs], r, g, b, a
                )
                return

            res = self._handle.set_scatter_facecolors(self._id, int(s_idx), rgba_list)
            if res is None:
                self._sync_artist_color(artist, c)
                return
            new_indices, split_masks = res
            artist._series_indices = list(new_indices)
            artist._split_masks = split_masks
        except Exception:
            pass

    def _sync_artist_sizes(self, artist: _ArtistHandle, s: Any) -> None:
        if s is None:
            return
        try:
            sz_arr = np.asarray(s, dtype=np.float64).ravel()
            if sz_arr.size == 0:
                return
            idxs = getattr(artist, "_series_indices", None) or (
                [artist._series_idx] if artist._series_idx is not None else []
            )
            if not idxs:
                return
            masks = getattr(artist, "_split_masks", None)
            self._handle.set_scatter_sizes(
                self._id,
                [int(i) for i in idxs],
                sz_arr,
                masks,
            )
        except Exception:
            pass

    def _sync_artist_offsets(self, artist: _ArtistHandle, offsets: np.ndarray) -> None:
        try:
            idxs = getattr(artist, "_series_indices", None) or (
                [artist._series_idx] if artist._series_idx is not None else []
            )
            if not idxs:
                return
            masks = getattr(artist, "_split_masks", None)
            self._handle.set_scatter_offsets(
                self._id,
                [int(i) for i in idxs],
                np.ascontiguousarray(offsets, dtype=np.float64),
                masks,
            )
        except Exception:
            pass

    def _resolve_call_cycle(
        self,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
    ) -> list[str] | None:
        if cycle is None and not cycle_kw:
            return None
        kw = dict(cycle_kw) if cycle_kw else {}
        if cycle is not None:
            c_obj = (
                Cycle(cycle, **kw) if (kw or not isinstance(cycle, Cycle)) else cycle
            )
        else:
            c_obj = Cycle(**kw)
        colors = c_obj.to_list()
        return colors if colors else None

    def _resolve_call_cycle_entries(
        self,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        *,
        n_items: int = 1,
    ) -> tuple[list[dict[str, Any]], int] | None:
        """Resolve full property-cycle dicts (color, linestyle, marker, sizes, edgecolors, etc.)
        and maintain per-axes cursor across repeated 1D calls using the same (cycle, cycle_kw)."""
        if cycle is None and not cycle_kw:
            return None
        kw = dict(cycle_kw) if cycle_kw else {}
        # Build a stable cache key so sequential calls with the same cycle advance the cursor
        try:
            kw_key = tuple(sorted((k, repr(v)) for k, v in kw.items()))
        except Exception:
            kw_key = ()
        if isinstance(cycle, Cycle):
            cyc_key: Any = ("Cycle", id(cycle), tuple(cycle.to_list()))
        else:
            cyc_key = ("Spec", repr(cycle))
        sig = (cyc_key, kw_key)

        # When cycling a monochromatic / colormap string over N > 1 columns without explicit N, sample N colors
        build_kw = dict(kw)
        if (
            isinstance(cycle, str)
            and n_items > 1
            and "N" not in build_kw
            and "samples" not in build_kw
        ):
            try:
                base_c = Cycle(cycle)
                # Discrete palette cycles (e.g. '538', 'colorblind') keep their fixed colors;
                # continuous/monochromatic colormaps (e.g. 'black', 'Blues', 'viridis') sample N evenly.
                from .colors import _PALETTES as _MP_PALETTES

                if cycle.strip().lower() not in _MP_PALETTES:
                    build_kw["N"] = int(n_items)
            except Exception:
                pass

        # When passing an existing Cycle with left/right/N in cycle_kw (e.g. Cycle('Blues','Reds') + {'N':10,'left':0.3}),
        # resample the underlying colors with left/right slicing so index 0 isn't near-white.
        if isinstance(cycle, Cycle) and build_kw:
            left_v = build_kw.pop("left", None)
            right_v = build_kw.pop("right", None)
            n_req = build_kw.pop("N", build_kw.pop("samples", None))
            base_cols = cycle.to_list()
            if (left_v is not None or right_v is not None) and len(base_cols) >= 2:
                # Re-sample colors from [left, right] along each sub-ramp or across the palette
                l_f = float(left_v) if left_v is not None else 0.0
                r_f = float(right_v) if right_v is not None else 1.0
                n_out = int(n_req) if n_req is not None else len(base_cols)
                # Detect concatenated ramps (e.g. 6 Blues + 6 Reds) vs single ramp
                n_base = len(base_cols)
                if n_base >= 6 and n_base % 2 == 0:
                    half = n_base // 2
                    cm1 = Colormap(base_cols[:half])
                    cm2 = Colormap(base_cols[half:])
                    n1 = (n_out + 1) // 2
                    n2 = n_out - n1
                    cols1 = [
                        cm1.sample(float(t)) for t in np.linspace(l_f, r_f, max(1, n1))
                    ]
                    cols2 = (
                        [
                            cm2.sample(float(t))
                            for t in np.linspace(l_f, r_f, max(1, n2))
                        ]
                        if n2 > 0
                        else []
                    )
                    sampled = cols1 + cols2
                else:
                    cm = Colormap(base_cols)
                    sampled = [
                        cm.sample(float(t))
                        for t in np.linspace(l_f, r_f, max(1, n_out))
                    ]
                c_obj = Cycle(sampled, **build_kw)
            else:
                if n_req is not None:
                    build_kw["N"] = n_req
                c_obj = Cycle(cycle, **build_kw)
        elif cycle is not None:
            c_obj = (
                Cycle(cycle, **build_kw)
                if (build_kw or not isinstance(cycle, Cycle))
                else cycle
            )
        else:
            c_obj = Cycle(**build_kw)

        by_key = c_obj.by_key()
        if not by_key:
            return None
        lengths = [len(v) for v in by_key.values() if isinstance(v, (list, tuple))]
        n_cyc = max(lengths) if lengths else 0
        if n_cyc == 0:
            return None
        entries: list[dict[str, Any]] = []
        for i in range(n_cyc):
            ent: dict[str, Any] = {}
            for k, vals in by_key.items():
                if isinstance(vals, (list, tuple)) and len(vals) > 0:
                    ent[k] = vals[i % len(vals)]
            entries.append(ent)

        if self._call_cycle_state is not None and self._call_cycle_state[0] == sig:
            start_idx = self._call_cycle_state[1]
        else:
            start_idx = 0
        self._call_cycle_state = (sig, start_idx + max(1, int(n_items)))
        return (entries, start_idx)

    def _maybe_auto_reverse(
        self,
        x_arr: Any = None,
        y_arr: Any = None,
    ) -> None:
        """Auto-invert x and/or y axis only when all plotted series are strictly decreasing and not overridden."""
        if x_arr is not None:
            try:
                xv = _to_float_array(x_arr).ravel()
                xv = xv[np.isfinite(xv)]
                if xv.size >= 2:
                    is_strict_dec = bool(np.all(np.diff(xv) < 0.0))
                    if is_strict_dec:
                        if (
                            not self._seen_non_decreasing_x
                            and not self._user_xlim
                            and not self._user_invert_x
                            and not self._invert_x
                        ):
                            self._invert_x = True
                            self._auto_inverted_x = True
                            self._handle.format_axes(self._id, invert_x=True)
                    else:
                        self._seen_non_decreasing_x = True
                        if self._auto_inverted_x and not self._user_invert_x:
                            self._invert_x = False
                            self._auto_inverted_x = False
                            self._handle.format_axes(self._id, invert_x=False)
            except Exception:
                pass
        if y_arr is not None:
            try:
                yv = _to_float_array(y_arr).ravel()
                yv = yv[np.isfinite(yv)]
                if yv.size >= 2:
                    is_strict_dec = bool(np.all(np.diff(yv) < 0.0))
                    if is_strict_dec:
                        if (
                            not self._seen_non_decreasing_y
                            and not self._user_ylim
                            and not self._user_invert_y
                            and not self._invert_y
                        ):
                            self._invert_y = True
                            self._auto_inverted_y = True
                            self._handle.format_axes(self._id, invert_y=True)
                    else:
                        self._seen_non_decreasing_y = True
                        if self._auto_inverted_y and not self._user_invert_y:
                            self._invert_y = False
                            self._auto_inverted_y = False
                            self._handle.format_axes(self._id, invert_y=False)
            except Exception:
                pass

    def _convert_pint_axis(
        self, val: Any, axis: str, autoformat: bool
    ) -> tuple[Any, str | None]:
        """Convert a Pint Quantity to this axes' active unit (or record its unit on first use)."""
        if not _is_duck_pint_quantity(val):
            return val, None
        attr = "_x_unit" if axis == "x" else "_y_unit"
        active_unit = getattr(self, attr, None)
        if active_unit is None:
            setattr(self, attr, getattr(val, "units", None))
            lbl = _format_pint_label(val) if autoformat else None
            return val.magnitude, lbl
        # Convert subsequent series to the active axis unit
        converted = val
        if hasattr(val, "to"):
            try:
                converted = val.to(active_unit)
            except Exception:
                converted = val
        return converted.magnitude, None

    def _update_data_insets(self) -> None:
        """Recompute bounds_frac for any transform='data' insets when host xlim/ylim changes."""
        if not self._data_insets:
            return
        try:
            xlo, xhi = self.get_xlim()
            ylo, yhi = self.get_ylim()
            xspan = xhi - xlo if abs(xhi - xlo) > 1e-12 else 1.0
            yspan = yhi - ylo if abs(yhi - ylo) > 1e-12 else 1.0
            for ins_ax, (dbx, dby, dbw, dbh) in self._data_insets:
                bx = (dbx - xlo) / xspan
                by = (dby - ylo) / yspan
                bw = dbw / abs(xspan)
                bh = dbh / abs(yspan)
                bx = max(0.0, min(0.98, bx))
                by = max(0.0, min(0.98, by))
                bw = max(0.005, min(1.0 - bx, bw))
                bh = max(0.005, min(1.0 - by, bh))
                self._handle.set_inset_bounds(
                    self._id,
                    ins_ax._id,
                    [float(bx), float(by), float(bw), float(bh)],
                )
        except Exception:
            pass

    def _maybe_add_guides(
        self,
        mappable: Mappable | None = None,
        *,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> None:
        if colorbar is not None and colorbar is not False:
            cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
            if isinstance(colorbar, str):
                cb_kw.setdefault("loc", colorbar)
            if mappable is not None and getattr(mappable, "extend", None) is not None:
                cb_kw.setdefault("extend", mappable.extend)
            if (
                mappable is not None
                and getattr(mappable, "cbar_label", None) is not None
            ):
                cb_kw.setdefault("label", mappable.cbar_label)
            self.colorbar(mappable, **cb_kw)
        if legend is not None and legend is not False:
            leg_kw = dict(legend_kw) if legend_kw is not None else {}
            if isinstance(legend, str):
                leg_kw.setdefault("loc", legend)
            self.legend(**leg_kw)

    def _record_mappable(
        self,
        values: Any,
        cmap: Any,
        vmin: float | None,
        vmax: float | None,
        *,
        cmap_kw: dict[str, Any] | None = None,
        levels: list[float] | None = None,
        norm: Any = None,
    ) -> Mappable:
        resolved_cmap = self._register_cmap(cmap, cmap_kw=cmap_kw)
        dmin, dmax = _finite_minmax(values)
        rmin = float(vmin) if vmin is not None else dmin
        rmax = float(vmax) if vmax is not None else dmax
        mappable = Mappable(
            resolved_cmap, rmin, rmax, self._id, levels=levels, norm=norm
        )
        self._last_mappable = mappable
        return mappable

    def _record_color_norm_kind(self, norm_spec: Any) -> None:
        if isinstance(norm_spec, Mapping):
            raw_kind = norm_spec.get("kind")
            if isinstance(raw_kind, str) and raw_kind:
                self._color_norm_kind = raw_kind.strip().lower()
                return
        raw_attr = getattr(norm_spec, "kind", None)
        if isinstance(raw_attr, str) and raw_attr:
            self._color_norm_kind = raw_attr.strip().lower()
        elif isinstance(norm_spec, str) and norm_spec.strip():
            self._color_norm_kind = norm_spec.strip().lower()

    def _apply_norm_and_bounds(
        self,
        norm: Any,
        vmin: float | None,
        vmax: float | None,
    ) -> tuple[float | None, float | None]:
        if norm is not None:
            resolved_norm = _unwrap_plotato_spec(norm)
            self._handle.format_axes(self._id, color_norm=resolved_norm)
            self._record_color_norm_kind(resolved_norm)
            if vmin is None:
                norm_vmin = getattr(norm, "vmin", None)
                if norm_vmin is not None:
                    vmin = float(norm_vmin)
            if vmax is None:
                norm_vmax = getattr(norm, "vmax", None)
                if norm_vmax is not None:
                    vmax = float(norm_vmax)
        return vmin, vmax

    def _apply_auto_axis_types(
        self,
        x_labels: list[str] | None,
        y_labels: list[str] | None,
        x_dt: bool,
        y_dt: bool,
    ) -> None:
        kwargs: dict[str, Any] = {}
        if x_labels:
            kwargs["xticks"] = list(range(len(x_labels)))
            kwargs["xticklabels"] = x_labels
        if y_labels:
            kwargs["yticks"] = list(range(len(y_labels)))
            kwargs["yticklabels"] = y_labels
        if x_dt:
            self._is_datetime_x = True
            kwargs["xscale"] = "datetime"
        if y_dt:
            self._is_datetime_y = True
            kwargs["yscale"] = "datetime"
        if kwargs:
            self._handle.format_axes(self._id, **kwargs)

    def _apply_temporal_x_ticks(
        self, raw_x: Any, x_num: np.ndarray, is_std_dt: bool
    ) -> None:
        """Compute clean calendar tick labels & auto-rotation for `cftime` and `datetime` X arrays."""
        if raw_x is None or isinstance(raw_x, str):
            return
        from . import tickers as _mp_tickers

        is_cf = bool(getattr(_mp_data, "is_cftime_array", lambda _: False)(raw_x))
        is_dt = bool(is_std_dt) or bool(
            getattr(_mp_data, "is_datetime_array", lambda _: False)(raw_x)
        )
        if not (is_cf or is_dt):
            return
        no_margin = (
            not self._user_xlim
            and "xmargin" not in self._format_meta
            and "margin_x" not in self._format_meta
        )
        if is_dt:
            self._is_datetime_x = True
            if not is_cf:
                self._handle.format_axes(
                    self._id,
                    xscale="datetime",
                    **({"margin_x": 0.0} if no_margin else {}),
                )
                return

        explicit_fmt: str | None = None
        if self._xaxis_proxy is not None:
            cand = getattr(
                getattr(self._xaxis_proxy, "_major_formatter", None), "fmt", None
            )
            if isinstance(cand, str) and cand:
                explicit_fmt = cand

        tick_pos, tick_lbls, rec_rot = [], [], 0.0
        compute_fn = getattr(_mp_tickers, "compute_datetime_axis_ticks", None)
        if callable(compute_fn):
            try:
                tick_pos, tick_lbls, rec_rot = compute_fn(
                    raw_x, x_num, fmt=explicit_fmt
                )
            except Exception:
                tick_pos, tick_lbls, rec_rot = [], [], 0.0

        if not tick_pos or not tick_lbls:
            x_arr, raw_arr = (
                np.asarray(x_num, dtype=np.float64).ravel(),
                np.asarray(raw_x).ravel(),
            )
            if x_arr.size > 0 and raw_arr.size == x_arr.size:
                for i in np.unique(
                    np.linspace(0, x_arr.size - 1, min(6, x_arr.size), dtype=int)
                ):
                    val_i = float(x_arr[i])
                    if not math.isfinite(val_i):
                        continue
                    obj = raw_arr[i]
                    tick_pos.append(val_i)
                    tick_lbls.append(
                        obj.strftime(explicit_fmt or "%Y-%m-%d")
                        if hasattr(obj, "strftime")
                        else str(obj)[:10]
                    )
                if len(tick_lbls) * max((len(s) for s in tick_lbls), default=0) >= 28:
                    rec_rot = 45.0

        if not tick_pos or not tick_lbls:
            return

        dt_fmt_kw: dict[str, Any] = {"xticks": tick_pos, "xticklabels": tick_lbls}
        if is_dt:
            dt_fmt_kw["xscale"] = "datetime"
        if (
            "xrotation" not in self._format_meta
            and "tick_rotation_x" not in self._format_meta
        ):
            max_len = max((len(s) for s in tick_lbls), default=0)
            if rec_rot > 0.0:
                dt_fmt_kw["tick_rotation_x"] = float(rec_rot)
            elif len(tick_lbls) >= 2 and len(tick_lbls) * max_len >= 28:
                dt_fmt_kw["tick_rotation_x"] = 45.0
        if no_margin:
            dt_fmt_kw["margin_x"] = 0.0

        self._format_meta["xticklabels"] = list(tick_lbls)
        self._handle.format_axes(self._id, **dt_fmt_kw)

    def matplotlib_axes(
        self,
        *,
        projection: Any = None,
        dpi: float | None = None,
        apply_theme: bool = True,
        rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        box: str = "plot",
        transparent: bool = True,
        keep_frame: bool = False,
        alpha: float = 1.0,
        **mpl_axes_kwargs: Any,
    ) -> Any:
        """Context manager yielding a Matplotlib, Cartopy, or WCS ``Axes`` embedded into this slot.

        Parameters
        ----------
        projection, dpi, apply_theme, rect, box, transparent, keep_frame, alpha, **mpl_axes_kwargs : Any
            Matplotlib ``add_axes`` projection, rasterization DPI, theme sync, normalized
            canvas rect, target slot box (``"plot"``/``"outer"``), transparency, frame
            preservation, compositing opacity, and extra ``add_axes`` kwargs.

        Returns
        -------
        ContextManager[matplotlib.axes.Axes]
            Context manager yielding a live Matplotlib ``Axes`` composited on exit.
        """
        from .external import matplotlib_axes_context

        return matplotlib_axes_context(
            self,
            projection=projection,
            dpi=dpi,
            apply_theme=apply_theme,
            rect=rect,
            box=box,
            transparent=transparent,
            keep_frame=keep_frame,
            alpha=alpha,
            **mpl_axes_kwargs,
        )

    def add_display_list(
        self,
        display_list: DisplayList,
        *,
        label: str | None = None,
        legend_color: ColorLike | None = None,
        zorder: int | None = None,
    ) -> _ArtistHandle:
        """Attach a backend-agnostic :class:`DisplayList` to this axes.

        Parameters
        ----------
        display_list : DisplayList
            Validated 2D paint display list.
        label, legend_color, zorder : Any, optional
            Optional legend label, swatch color, and drawing z-order.

        Returns
        -------
        _ArtistHandle
            Artist handle referencing the attached display list series.

        Examples
        --------
        >>> import plotato as plt
        >>> dl = plt.DisplayList().circle(2.5, 2.5, 1.2, facecolor="#2563eb", edgecolor="#111827")
        >>> fig, ax = plt.subplots()
        >>> assert ax.add_display_list(dl, label="Disc", legend_color="#2563eb").label == "Disc"
        """
        from .recipes import _axes_add_display_list

        return _axes_add_display_list(
            self, display_list, label=label, legend_color=legend_color, zorder=zorder
        )

    def add_recipe(
        self,
        recipe: PlotRecipe | Callable[[RecipeContext], DisplayList],
        *,
        label: str | None = None,
        legend_color: ColorLike | None = None,
        zorder: int | None = None,
    ) -> _ArtistHandle:
        """Emit a :class:`PlotRecipe` (or callable ``ctx -> DisplayList``) onto this axes.

        Parameters
        ----------
        recipe : PlotRecipe or callable
            Object implementing ``emit(ctx) -> DisplayList`` or callable ``ctx -> DisplayList``.
        label, legend_color, zorder : Any, optional
            Optional overrides for legend label, swatch color, and z-order.

        Returns
        -------
        _ArtistHandle
            Artist handle referencing the emitted display list series.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots()
        >>> _ = ax.add_recipe(lambda ctx: plt.DisplayList().rect(0.5, 0.5, 4.0, 2.5, facecolor=ctx.cycle_color()), label="Box")
        >>> assert "<svg" in fig.to_svg()
        """
        from .recipes import _axes_add_recipe

        return _axes_add_recipe(
            self, recipe, label=label, legend_color=legend_color, zorder=zorder
        )

    def plot_recipe(self, name: str, *args: object, **kwargs: object) -> _ArtistHandle:
        """Invoke a registered named plot recipe by name (with lazy plugin discovery).

        Parameters
        ----------
        name : str
            Registered recipe name from :func:`plotato.register_recipe` or ``plotato.plugins``.
        *args, **kwargs : object
            Arguments forwarded to the registered recipe class or factory.

        Returns
        -------
        _ArtistHandle
            Artist handle referencing the rendered display list series.

        Examples
        --------
        >>> import plotato as plt
        >>> plt.register_recipe("demo_marker_box", lambda w=2.0: plt.DisplayList().rect(1.0, 1.0, w, 1.5, facecolor="#2563eb"), overwrite=True)
        >>> fig, ax = plt.subplots()
        >>> _ = ax.plot_recipe("demo_marker_box", w=3.0)
        >>> _ = plt.unregister_recipe("demo_marker_box")
        """
        from .recipes import _axes_plot_recipe

        return _axes_plot_recipe(self, name, *args, **kwargs)

    @staticmethod
    def _resolve_scale_arg(sc: Any) -> Any:
        if isinstance(sc, str):
            from .plugins import _resolve_custom_scale_spec

            if (custom_spec := _resolve_custom_scale_spec(sc)) is not None:
                return custom_spec
        return _AxesFormatMixin._resolve_scale_arg(sc)

    def embed_matplotlib(
        self,
        source: Any,
        *,
        dpi: float | None = None,
        box: str = "plot",
        transparent: bool = True,
        keep_frame: bool = False,
        alpha: float = 1.0,
    ) -> Axes:
        """Embed an existing Matplotlib ``Figure``, ``Axes``, or lazy builder ``fn(mpl_fig)`` into this slot.

        Parameters
        ----------
        source : matplotlib.figure.Figure, matplotlib.axes.Axes, or callable
            Pre-built Matplotlib figure/axes or callable ``fn(mpl_fig)``.
        dpi, box, transparent, keep_frame, alpha : Any
            Rasterization DPI, target slot box (``"plot"``/``"outer"``), transparent
            background flag, native frame preservation flag, and compositing opacity.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        from .external import embed_matplotlib

        return embed_matplotlib(
            self,
            source,
            dpi=dpi,
            box=box,
            transparent=transparent,
            keep_frame=keep_frame,
            alpha=alpha,
        )
