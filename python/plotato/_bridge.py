"""Encapsulated bridge between Python domain modules and native ``FigureHandle``.

All domain modules outside the core figure/axes class bodies MUST route native
handle access through :class:`FigureBridge` (via :func:`figure_bridge`) or
:class:`AxesBridge` (via :func:`axes_bridge`).

Live-window invariant
---------------------
Live viewer windows hot-swap ``fig._handle`` to a ``_LiveSyncHandle`` proxy
after axes and helper objects have already been constructed. Both bridge
classes therefore resolve ``self._figure._handle`` dynamically on every call
and never cache a handle reference in ``__init__``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._typing import ArrayLike

from ._plotato import FigureHandle


def _resolve_owner_handle(owner: object) -> Any:
    """Resolve the live native handle for a ``Figure`` or ``Axes`` owner."""
    fig = getattr(owner, "_figure", None)
    if fig is not None and fig is not owner:
        return _resolve_axes_handle(owner, fig)
    return getattr(owner, "_handle")


def _resolve_axes_handle(ax: object, fallback_fig: object = None) -> Any:
    """Resolve the live native handle for ``ax`` dynamically on every call."""
    fig = getattr(ax, "_figure", None)
    if fig is None:
        fig = fallback_fig
    ax_handle = getattr(ax, "_handle", None)
    if fig is not None:
        fig_handle = getattr(fig, "_handle")
        if ax_handle is fig_handle or ax_handle is None:
            return fig_handle
        if isinstance(fig_handle, FigureHandle) and not isinstance(
            ax_handle, FigureHandle
        ):
            return ax_handle
        return fig_handle
    return ax_handle


def has_figure_handle(obj: object) -> bool:
    """Return whether ``obj`` exposes a non-``None`` native handle attribute."""
    return getattr(obj, "_handle", None) is not None


class FigureBridge:
    """Only supported route from domain modules to a figure's native handle."""

    __slots__ = ("_figure",)

    def __init__(self, figure: object) -> None:
        self._figure: Any = figure

    def _resolve_handle(self) -> Any:
        return _resolve_owner_handle(self._figure)

    def current_handle(self) -> Any:
        """Return the current handle object dynamically (for identity checks)."""
        return self._resolve_handle()

    def raw_handle(self) -> Any:
        """Return the underlying raw handle, unwrapping ``_LiveSyncHandle`` if active."""
        handle = self._resolve_handle()
        return getattr(handle, "_raw", handle)

    def has_method(self, method_name: str) -> bool:
        """Return whether the active native handle exposes ``method_name``."""
        return getattr(self._resolve_handle(), method_name, None) is not None

    def call(self, method_name: str, *args: object, **kwargs: object) -> Any:
        """Invoke an arbitrary figure-level method on the active native handle."""
        method = getattr(self._resolve_handle(), method_name)
        return method(*args, **kwargs)

    def spec_meta(self) -> dict[str, Any]:
        """Parse and return the native figure's lightweight metadata spec dict."""
        handle = self._resolve_handle()
        raw_json = (
            handle.spec_meta_json()
            if hasattr(handle, "spec_meta_json")
            else handle.to_json()
        )
        return dict(json.loads(raw_json))

    def spec_dict(self) -> dict[str, Any]:
        """Parse and return the full serialized ``FigureSpec`` dictionary."""
        return dict(json.loads(self._resolve_handle().to_json()))

    def spec_json(self) -> str:
        """Return the full serialized ``FigureSpec`` JSON string."""
        return str(self._resolve_handle().to_json())

    def restore_spec_json(self, spec_json: str) -> None:
        """Restore the active native handle state from a JSON spec string."""
        self._resolve_handle().restore_from_json(spec_json)

    def restore_spec_dict(self, spec_doc: Mapping[str, object]) -> None:
        """Serialize ``spec_doc`` and restore it into the active native handle."""
        self._resolve_handle().restore_from_json(json.dumps(spec_doc))

    def layout(self) -> dict[str, Any]:
        """Parse and return the native figure's solved layout dictionary."""
        return dict(json.loads(self._resolve_handle().layout_json()))

    def clone_handle(self) -> FigureHandle:
        """Clone the active native handle via ``clone_handle()``."""
        return self._resolve_handle().clone_handle()

    @contextmanager
    def temporary_cloned_handle(
        self, axes_list: Sequence[object] = ()
    ) -> Iterator[FigureHandle]:
        """Temporarily bind ``figure`` and ``axes_list`` to a cloned handle.

        Restores the original handles on exit so callers can flush deferred
        queues into an isolated snapshot without mutating the live figure.
        """
        fig = self._figure
        orig_handle = fig._handle
        tmp_handle = orig_handle.clone_handle()
        orig_axes_handles = [(ax, getattr(ax, "_handle")) for ax in axes_list]
        try:
            fig._handle = tmp_handle
            for ax in axes_list:
                setattr(ax, "_handle", tmp_handle)
            yield tmp_handle
        finally:
            fig._handle = orig_handle
            for ax, prev_handle in orig_axes_handles:
                setattr(ax, "_handle", prev_handle)

    def all_axes_ids(self) -> list[int]:
        """Return all axes IDs currently registered in the active native handle."""
        return [int(aid) for aid in self._resolve_handle().all_axes_ids()]

    def get_text_mode(self) -> str:
        """Return the active figure text mode string."""
        return str(self._resolve_handle().get_text_mode())

    def set_share_levels(self, sharex: int | None, sharey: int | None) -> None:
        """Configure figure-level axes sharing levels."""
        return self._resolve_handle().set_share_levels(sharex, sharey)

    def set_abc(self, style: str | None, loc: str | None) -> None:
        """Configure figure-level subplot ``abc`` labeling."""
        return self._resolve_handle().set_abc(style, loc)

    def set_grid_spacing(self, **kwargs: object) -> None:
        """Update figure grid spacing and outer padding parameters."""
        return self._resolve_handle().set_grid_spacing(**kwargs)

    def patch_series_data(
        self, axes_id: int, series_index: int, *args: object, **kwargs: object
    ) -> None:
        """Patch series coordinates in place on ``axes_id``."""
        return self._resolve_handle().patch_series_data(
            int(axes_id), int(series_index), *args, **kwargs
        )

    def patch_patch_geometry(
        self, axes_id: int, patch_index: int, *args: object, **kwargs: object
    ) -> None:
        """Patch geometric vertices in place on ``axes_id``."""
        return self._resolve_handle().patch_patch_geometry(
            int(axes_id), int(patch_index), *args, **kwargs
        )

    def remove_axes_annotations_at(self, axes_id: int, indices: Sequence[int]) -> int:
        """Remove specific annotation indices from ``axes_id``."""
        for ax in getattr(self._figure, "_axes", ()) or ():
            if int(getattr(ax, "_id", -1)) == int(axes_id):
                setattr(ax, "_ann_count_next", None)
        return self._resolve_handle().remove_axes_annotations_at(
            int(axes_id), list(indices)
        )

    def last_legend_id(self) -> int | None:
        """Return the most recently emitted native legend ID, if any."""
        val = self._resolve_handle().last_legend_id()
        return None if val is None else int(val)

    def legend_text_info(self, **kwargs: object) -> dict[str, Any] | None:
        """Query native legend text metadata by ``legend_id`` or ``guide_index``."""
        info = self._resolve_handle().legend_text_info(**kwargs)
        return None if info is None else dict(info)

    def set_legend_text_color(self, color: str, **kwargs: object) -> bool:
        """Update native legend title or entry text color."""
        return bool(self._resolve_handle().set_legend_text_color(color, **kwargs))

    def remove_legend(self, legend_id: int) -> bool:
        """Remove an emitted native legend by ``legend_id``."""
        return bool(self._resolve_handle().remove_legend(int(legend_id)))

    def to_svg(self, backend: str | None = None) -> str:
        """Render the active figure to SVG markup."""
        return str(self._resolve_handle().to_svg_with_backend(backend))

    def to_png(self, dpi: float | None = None, backend: str | None = None) -> bytes:
        """Render the active figure to PNG bytes."""
        return bytes(
            self._resolve_handle().to_png_with_backend(dpi=dpi, backend=backend)
        )

    def to_pdf(self, backend: str | None = None) -> bytes:
        """Render the active figure to PDF bytes."""
        return bytes(self._resolve_handle().to_pdf_with_backend(backend))

    def to_html(self) -> str:
        """Render the active figure to standalone HTML markup."""
        return str(self._resolve_handle().to_html())

    def to_typst(self) -> str:
        """Render the active figure to native Typst source."""
        return str(self._resolve_handle().to_typst())


class AxesBridge:
    """Only supported route from domain modules to an axes' native handle."""

    __slots__ = ("_axes", "_figure", "_index")

    def __init__(self, ax: object) -> None:
        self._axes: Any = ax
        self._figure: Any = getattr(ax, "_figure", None)
        self._index: int = int(getattr(ax, "_id"))

    @property
    def index(self) -> int:
        """Native Rust axes identifier for the wrapped axes."""
        return self._index

    @property
    def figure(self) -> Any:
        """Parent figure object associated with the wrapped axes, if any."""
        fig = getattr(self._axes, "_figure", None)
        return fig if fig is not None else self._figure

    def _resolve_handle(self) -> Any:
        return _resolve_axes_handle(self._axes, self._figure)

    def current_handle(self) -> Any:
        """Return the current handle object dynamically (for identity checks)."""
        return self._resolve_handle()

    def raw_handle(self) -> Any:
        """Return the underlying raw handle, unwrapping ``_LiveSyncHandle`` if active."""
        handle = self._resolve_handle()
        return getattr(handle, "_raw", handle)

    def has_method(self, method_name: str) -> bool:
        """Return whether the active native handle exposes ``method_name``."""
        return getattr(self._resolve_handle(), method_name, None) is not None

    def call(self, method_name: str, *args: object, **kwargs: object) -> Any:
        """Invoke a figure-level method on the active native handle."""
        method = getattr(self._resolve_handle(), method_name)
        return method(*args, **kwargs)

    def call_axes(self, method_name: str, *args: object, **kwargs: object) -> Any:
        """Invoke an axes-scoped method, prepending ``self._index`` automatically."""
        method = getattr(self._resolve_handle(), method_name)
        return method(self._index, *args, **kwargs)

    def format(self, **kwargs: object) -> None:
        """Call ``format_axes(axes_id, **kwargs)`` on the active native handle."""
        return self._resolve_handle().format_axes(self._index, **kwargs)

    def spec_meta(self) -> dict[str, Any]:
        """Parse and return the figure's lightweight metadata spec dict."""
        handle = self._resolve_handle()
        raw_json = (
            handle.spec_meta_json()
            if hasattr(handle, "spec_meta_json")
            else handle.to_json()
        )
        return dict(json.loads(raw_json))

    def spec_dict(self) -> dict[str, Any]:
        """Parse and return the full serialized ``FigureSpec`` dictionary."""
        return dict(json.loads(self._resolve_handle().to_json()))

    def spec_json(self) -> str:
        """Return the full serialized ``FigureSpec`` JSON string."""
        return str(self._resolve_handle().to_json())

    def layout(self) -> dict[str, Any]:
        """Parse and return the figure's solved layout dictionary."""
        return dict(json.loads(self._resolve_handle().layout_json()))

    def get_text_mode(self) -> str:
        """Return the active figure text mode string."""
        return str(self._resolve_handle().get_text_mode())

    def add_line(self, x: ArrayLike, y: ArrayLike, **kwargs: object) -> int:
        """Emit a native line series on this axes."""
        return self._resolve_handle().add_line(self._index, x, y, **kwargs)

    def add_scatter(self, x: ArrayLike, y: ArrayLike, **kwargs: object) -> None:
        """Emit a native scatter series on this axes."""
        return self._resolve_handle().add_scatter(self._index, x, y, **kwargs)

    def add_polygon(self, xy: ArrayLike, **kwargs: object) -> None:
        """Emit a native polygon patch on this axes."""
        return self._resolve_handle().add_polygon(self._index, xy, **kwargs)

    def add_bar(self, x: ArrayLike, height: ArrayLike, **kwargs: object) -> None:
        """Emit a native bar series on this axes."""
        return self._resolve_handle().add_bar(self._index, x, height, **kwargs)

    def add_fill_between(self, x: ArrayLike, y1: ArrayLike, **kwargs: object) -> None:
        """Emit a native fill-between band on this axes."""
        return self._resolve_handle().add_fill_between(self._index, x, y1, **kwargs)

    def add_text(self, text: str, x: float, y: float, **kwargs: object) -> None:
        """Emit a native text annotation on this axes."""
        setattr(self._axes, "_ann_count_next", None)
        return self._resolve_handle().add_annotation(self._index, text, x, y, **kwargs)

    def add_annotation(self, text: str, x: float, y: float, **kwargs: object) -> None:
        """Emit a native annotation on this axes."""
        cached_ann = getattr(self._axes, "_ann_count_next", None)
        res = self._resolve_handle().add_annotation(self._index, text, x, y, **kwargs)
        if isinstance(cached_ann, int):
            setattr(self._axes, "_ann_count_next", cached_ann + 1)
        else:
            setattr(self._axes, "_ann_count_next", None)
        return res

    def add_arrow(
        self, x: float, y: float, xytext: Sequence[float], **kwargs: object
    ) -> None:
        """Emit a native arrow annotation on this axes."""
        res = self._resolve_handle().add_arrow(self._index, x, y, xytext, **kwargs)
        seq = int(getattr(self._axes, "_editor_arrow_seq_next", 0))
        setattr(self._axes, "_editor_arrow_seq_next", seq + 1)
        return res

    def add_rect(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        **kwargs: object,
    ) -> None:
        """Emit a native rectangle patch on this axes."""
        return self._resolve_handle().add_rect(
            self._index, x, y, width, height, **kwargs
        )

    def add_circle(self, cx: float, cy: float, radius: float, **kwargs: object) -> None:
        """Emit a native circle patch on this axes."""
        return self._resolve_handle().add_circle(self._index, cx, cy, radius, **kwargs)

    def add_patch(self, kind: str, *args: object, **kwargs: object) -> Any:
        """Emit a native patch of ``kind`` (e.g. ``'rect'``, ``'circle'``, ``'polygon'``)."""
        method_name = kind if kind.startswith("add_") else f"add_{kind}"
        return self.call_axes(method_name, *args, **kwargs)

    def set_projection_geo(self, *args: object, **kwargs: object) -> None:
        """Configure a geographic map projection on this axes."""
        return self._resolve_handle().set_axes_projection_geo(
            self._index, *args, **kwargs
        )

    def configure_wcs(self, **kwargs: object) -> None:
        """Configure primary WCS coordinate settings on this axes."""
        return self._resolve_handle().configure_wcs(self._index, **kwargs)

    def configure_wcs_overlay(self, overlay_idx: int, **kwargs: object) -> None:
        """Configure a WCS coordinate overlay on this axes."""
        return self._resolve_handle().configure_wcs_overlay(
            self._index, int(overlay_idx), **kwargs
        )

    def wcs_world_to_pixel_batch(
        self, lon: ArrayLike, lat: ArrayLike, **kwargs: object
    ) -> tuple[list[float], list[float]]:
        """Transform world coordinates to pixel coordinates via native WCS."""
        return self._resolve_handle().wcs_world_to_pixel_batch(
            self._index, lon, lat, **kwargs
        )

    def wcs_pixel_to_world_batch(
        self, px: ArrayLike, py: ArrayLike, **kwargs: object
    ) -> tuple[list[float], list[float]]:
        """Transform pixel coordinates to world coordinates via native WCS."""
        return self._resolve_handle().wcs_pixel_to_world_batch(
            self._index, px, py, **kwargs
        )

    def add_dendrogram(self, linkage: ArrayLike, **kwargs: object) -> list[int]:
        """Emit a native dendrogram on this axes."""
        return self._resolve_handle().add_dendrogram(self._index, linkage, **kwargs)


def axes_bridge(ax: object) -> AxesBridge:
    """Return an :class:`AxesBridge` bound to ``ax`` without caching its handle."""
    if isinstance(ax, AxesBridge):
        return ax
    ax_dict = getattr(ax, "__dict__", None)
    if ax_dict is not None:
        cached = ax_dict.get("_cached_axes_bridge")
        if cached is not None:
            return cached
        bridge = AxesBridge(ax)
        ax_dict["_cached_axes_bridge"] = bridge
        return bridge
    return AxesBridge(ax)


def figure_bridge(fig: object) -> FigureBridge:
    """Return a :class:`FigureBridge` bound to ``fig`` without caching its handle."""
    if isinstance(fig, FigureBridge):
        return fig
    fig_dict = getattr(fig, "__dict__", None)
    if fig_dict is not None:
        cached = fig_dict.get("_cached_figure_bridge")
        if cached is not None:
            return cached
        bridge = FigureBridge(fig)
        fig_dict["_cached_figure_bridge"] = bridge
        return bridge
    return FigureBridge(fig)


__all__ = [
    "AxesBridge",
    "FigureBridge",
    "axes_bridge",
    "figure_bridge",
    "has_figure_handle",
]
