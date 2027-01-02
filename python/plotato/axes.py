"""Axes and Mappable classes for Plotato."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any


from ._axes_1d import _Axes1DMixin
from ._axes_2d import _Axes2DMixin
from ._axes_bars import _AxesBarsMixin
from ._axes_core_guides import (
    _axes_add_display_list,
    _axes_add_recipe,
    _axes_apply_auto_axis_types,
    _axes_apply_norm_and_bounds,
    _axes_apply_temporal_x_ticks,
    _axes_embed_matplotlib,
    _axes_matplotlib_axes,
    _axes_maybe_add_guides,
    _axes_plot_recipe,
    _axes_record_color_norm_kind,
    _axes_record_mappable,
    _axes_update_data_insets,
)
from ._axes_core_layout import (
    _axes_border_flags,
    _axes_draw,
    _axes_get_size_inches,
    _axes_is_ticklabel_on,
    _axes_toggle_gridliner_labels,
)
from ._axes_core_props import (
    _axes_add_artist,
    _axes_add_collection,
    _axes_add_line,
    _axes_add_patch,
    _axes_autoscale_view,
    _axes_external,
    _axes_findobj,
    _axes_get_autoscale_on,
    _axes_get_external,
    _axes_get_legend,
    _axes_get_legend_handles_labels,
    _axes_get_texts,
    _axes_get_window_extent,
    _axes_init,
    _axes_relim,
    _axes_set,
    _axes_set_autoscale_on,
    _axes_set_external,
    _axes_update_datalim,
)
from ._axes_core_sync import (
    _axes_color_to_spec_rgba,
    _axes_convert_pint_axis,
    _axes_current_series_count,
    _axes_default_cmap,
    _axes_find_ax_spec_in_doc,
    _axes_maybe_auto_reverse,
    _axes_register_cmap,
    _axes_resolve_call_cycle,
    _axes_resolve_call_cycle_entries,
    _axes_sync_artist_color,
    _axes_sync_artist_facecolors,
    _axes_sync_artist_offsets,
    _axes_sync_artist_sizes,
)
from ._axes_format import _AxesFormatMixin
from ._axes_geo_bio import _AxesGeoBioMixin
from ._axes_guides import _AxesGuidesMixin
from ._axes_helpers import (
    Mappable,
    _Affine2D,
    _ArtistHandle,
    _AxesPatchProxy,
    _AxesTransformProxy,
    _AxisProxy,
    _Bbox,
    _build_legend_entries,
    _classify_transform,
    _coerce_fontsize_pt,
    _coerce_single_color,
    _CompositeTransform,
    _format_xarray_label,
    _GeoModuleProxy,
    _GridlinerProxy,
    _handle_to_entry_dict,
    _is_duck_xarray_dataarray,
    _normalize_guide_loc,
    _resolve_text_style,
    _SpineProxy,
    _TextProxy,
    _validate_transform_object,
    _validate_transform_owner,
)
from ._axes_stats import _AxesStatsMixin
from .rc import rc

if TYPE_CHECKING:
    from ._plotato import FigureHandle
    from .colors import Colormap
    from .figure import Figure
    from .wcs import WcsCoordsProxy

_LOGGER = logging.getLogger("plotato")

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

    if TYPE_CHECKING:
        _figure: Figure | None
        _handle: FigureHandle
        _id: int
        _is_3d: bool
        _is_ternary: bool
        _ternary_cfg: dict[str, object]
        _skewt_cfg: dict[str, object]
        _last_mappable: Mappable | None
        _invert_x: bool
        _invert_y: bool
        _auto_inverted_x: bool
        _auto_inverted_y: bool
        _seen_non_decreasing_x: bool
        _seen_non_decreasing_y: bool
        _user_xlim: bool
        _user_ylim: bool
        _user_invert_x: bool
        _user_invert_y: bool
        _user_aspect: bool
        _is_datetime_x: bool
        _is_datetime_y: bool
        _x_unit: object
        _y_unit: object
        _data_insets: list[tuple[Axes, tuple[float, float, float, float]]]
        _datashade_layers: list[dict[str, object]]
        _custom_arrows: list[dict[str, Any]]
        _fancy_arrows: list[dict[str, Any]]
        _blended_annotations: list[dict[str, Any]]
        _transformed_patches: list[dict[str, Any]]
        _trans_data_proxy: _AxesTransformProxy | None
        _trans_axes_proxy: _AxesTransformProxy | None
        _xaxis_transform_proxy: _AxesTransformProxy | None
        _yaxis_transform_proxy: _AxesTransformProxy | None
        _insets: list[Axes]
        _twins: list[Axes]
        _color_norm_kind: str | None
        _is_inset: bool
        _call_cycle_state: tuple[object, int] | None
        _wcs_frame: str | None
        _coords_proxy: WcsCoordsProxy | None
        _yrotation: float | None
        _format_meta: dict[str, Any]
        _tick_params_meta: dict[str, object]
        _spine_offsets: dict[str, object]
        _is_twin_x: bool
        _is_twin_y: bool
        _last_contour_data: tuple[object, object, object, object] | None
        _last_tricontour_data: tuple[object, ...] | None
        _last_pie_data: dict[str, object] | None
        _last_legend_entries: list[dict[str, Any]] | None
        _last_legend_ref: Any
        _cmap_counter: int
        _registered_cmaps: dict[str, Colormap]
        _facecolor: str | None
        _patch_proxy: _AxesPatchProxy | None
        _datalim_x: tuple[float, float] | None
        _datalim_y: tuple[float, float] | None
        _spines_proxy: dict[str, _SpineProxy] | None
        _xaxis_proxy: _AxisProxy | None
        _yaxis_proxy: _AxisProxy | None
        _external: bool
        _minorlocator: object
        _xticklen_pt: float
        _yticklen_pt: float
        _xtickwidth_pt: float
        _ytickwidth_pt: float
        texts: list[_TextProxy]
        containers: list[object]
        collections: list[object]
        patches: list[object]
        lines: list[object]
        _labeled_handles: list[_ArtistHandle]
        _panel_dict: dict[str, list[Axes]]
        _panel_side: str | None
        _panel_parent: Axes | None
        _gridlines_major: _GridlinerProxy | None
        _gridlines_minor: _GridlinerProxy | None
        _gridliner_overrides: dict[str, bool]
        _xlabel_visible: bool
        _ylabel_visible: bool
        _axisbelow: bool | str
        _axis_on: bool
        _frame_on: bool
        _deleted: bool
        _bounds_in_figure: bool
        _pre_axis_off_state: dict[str, object] | None
        _pre_frame_off_state: dict[str, object] | None
        _subplotspec: object
        _is_internal_backing_canvas: bool
        _is_figure_overlay: bool
        _lollipop_cycle_idx: int
        _sharex: object
        _sharey: object
        _sharex_group: list[Axes] | None
        _sharey_group: list[Axes] | None
        _syncing_shared_x: bool
        _syncing_shared_y: bool

    def __init__(
        self,
        figure: Figure | None,
        handle: FigureHandle,
        axes_id: int,
        is_3d: bool = False,
        *,
        _sync_rc: bool = True,
    ) -> None:
        _axes_init(self, figure, handle, axes_id, is_3d, _sync_rc=_sync_rc)

    set = _axes_set
    add_artist = _axes_add_artist
    add_collection = _axes_add_collection
    add_patch = _axes_add_patch
    add_line = _axes_add_line
    get_legend_handles_labels = _axes_get_legend_handles_labels
    get_legend = _axes_get_legend
    autoscale_view = _axes_autoscale_view
    update_datalim = _axes_update_datalim
    relim = _axes_relim
    set_autoscale_on = _axes_set_autoscale_on
    get_autoscale_on = _axes_get_autoscale_on
    findobj = _axes_findobj
    get_texts = _axes_get_texts
    get_window_extent = _axes_get_window_extent
    external = _axes_external
    get_external = _axes_get_external
    set_external = _axes_set_external
    _border_flags = _axes_border_flags
    _get_size_inches = _axes_get_size_inches
    _is_ticklabel_on = _axes_is_ticklabel_on
    _toggle_gridliner_labels = _axes_toggle_gridliner_labels
    draw = _axes_draw
    _default_cmap = _axes_default_cmap
    _register_cmap = _axes_register_cmap
    _find_ax_spec_in_doc = staticmethod(_axes_find_ax_spec_in_doc)
    _current_series_count = _axes_current_series_count
    _color_to_spec_rgba = staticmethod(_axes_color_to_spec_rgba)
    _sync_artist_color = _axes_sync_artist_color
    _sync_artist_facecolors = _axes_sync_artist_facecolors
    _sync_artist_sizes = _axes_sync_artist_sizes
    _sync_artist_offsets = _axes_sync_artist_offsets
    _resolve_call_cycle = _axes_resolve_call_cycle
    _resolve_call_cycle_entries = _axes_resolve_call_cycle_entries
    _maybe_auto_reverse = _axes_maybe_auto_reverse
    _convert_pint_axis = _axes_convert_pint_axis
    _update_data_insets = _axes_update_data_insets
    _maybe_add_guides = _axes_maybe_add_guides
    _record_mappable = _axes_record_mappable
    _record_color_norm_kind = _axes_record_color_norm_kind
    _apply_norm_and_bounds = _axes_apply_norm_and_bounds
    _apply_auto_axis_types = _axes_apply_auto_axis_types
    _apply_temporal_x_ticks = _axes_apply_temporal_x_ticks
    matplotlib_axes = _axes_matplotlib_axes
    add_display_list = _axes_add_display_list
    add_recipe = _axes_add_recipe
    plot_recipe = _axes_plot_recipe
    embed_matplotlib = _axes_embed_matplotlib

    @property
    def patch(self) -> _AxesPatchProxy:
        """Matplotlib-compatible background rectangle patch proxy for this axes."""
        if self._patch_proxy is None:
            self._patch_proxy = _AxesPatchProxy(self)
        return self._patch_proxy

    @property
    def figure(self) -> Figure | None:
        """Parent :class:`Figure` owning this subplot axes."""
        return self._figure

    def get_figure(self, root: bool = False) -> Figure | None:
        """Return the owning :class:`Figure` instance for Matplotlib compatibility.

        Parameters
        ----------
        root : bool, default False
            Matplotlib compatibility flag; Plotato figures are flat, so this
            always returns the owning :class:`Figure`.

        Returns
        -------
        Figure or None
            Parent :class:`Figure` owning this subplot axes, or ``None`` if
            detached.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots()
        >>> assert ax.get_figure() is fig
        """
        _ = root
        return self._figure

    @property
    def number(self) -> int:
        """One-based subplot index within the parent :class:`Figure`."""
        if self._figure is not None and hasattr(self._figure, "_axes"):
            for idx, ax_item in enumerate(self._figure._axes):
                if ax_item is self or getattr(ax_item, "_id", None) == self._id:
                    return idx + 1
        return self._id + 1

    def __getitem__(self, key: object) -> Axes:
        if key in (0, -1, (0, 0)):
            return self
        raise IndexError(f"Axes index out of range: {key!r}")

    @property
    def legend_handles(self) -> list[object]:
        """Shallow list copy of labeled artist handles registered on this axes."""
        return list(self._labeled_handles)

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
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to sync spine visibility to native handle: %s", exc)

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

    @property
    def projection(self) -> str:
        """Canonical projection identifier for this axes (e.g. ``"2d"``, ``"3d"``, ``"polar"``, or geo name)."""
        try:
            proj = self._handle.axes_projection(self._id)
            if isinstance(proj, str):
                return proj
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to query axes_projection from native handle: %s", exc)
        return "3d" if self._is_3d else "2d"

    @property
    def minorlocator(self) -> Any:
        """Configured minor tick locator proxy for this axes, or ``None`` if unset."""
        return self._minorlocator

    @minorlocator.setter
    def minorlocator(self, value: object) -> None:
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

    def __repr__(self) -> str:
        kind = "3D" if self._is_3d else "2D"
        return f"Axes(id={self._id}, projection={kind!r})"

    @staticmethod
    def _resolve_scale_arg(sc: object) -> object:
        if isinstance(sc, str):
            from .plugins import _resolve_custom_scale_spec

            if (custom_spec := _resolve_custom_scale_spec(sc)) is not None:
                return custom_spec
        return _AxesFormatMixin._resolve_scale_arg(sc)


_REEXPORTED_HELPERS = (
    _Affine2D,
    _Bbox,
    _build_legend_entries,
    _classify_transform,
    _coerce_fontsize_pt,
    _coerce_single_color,
    _CompositeTransform,
    _format_xarray_label,
    _handle_to_entry_dict,
    _is_duck_xarray_dataarray,
    _normalize_guide_loc,
    _resolve_text_style,
    _validate_transform_object,
    _validate_transform_owner,
)
