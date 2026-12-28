"""Optional bidirectional Jupyter `anywidget` integration for Plotato.

Requires `anywidget` and `traitlets` only when instantiating `PlotatoWidget` in
a live Jupyter kernel (`pip install anywidget`). Importing this module has zero
external dependencies.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .figure import Figure

from ._widget_esm import _CSS as _CSS
from ._widget_esm import _ESM as _ESM
from ._widget_esm import _NON_JSON_SCRIPT_RE as _NON_JSON_SCRIPT_RE
from ._widget_esm import _SAFE_CSS_DIM_RE as _SAFE_CSS_DIM_RE
from ._widget_esm import _UNSET as _UNSET
from ._widget_esm import HAS_ANYWIDGET as HAS_ANYWIDGET
from ._widget_esm import _anywidget as _anywidget
from ._widget_esm import _build_esm as _build_esm
from ._widget_esm import (
    _extract_initial_control_values as _extract_initial_control_values,
)
from ._widget_esm import _format_css_dim as _format_css_dim
from ._widget_esm import _logger as _logger
from ._widget_esm import _traitlets as _traitlets
from ._widget_esm import render_widget_html as render_widget_html
from ._widget_events import _PlotatoWidgetMixinEvents as _PlotatoWidgetMixinEvents
from ._widget_updates import _PlotatoWidgetMixin as _PlotatoWidgetMixin
from ._widget_updates import _PlotatoWidgetMixinUpdates as _PlotatoWidgetMixinUpdates


class HeadlessPlotatoWidget(_PlotatoWidgetMixin):
    """Lightweight dependency-free widget model implementing the exact `PlotatoWidget`
    Python callback & event-dispatch protocol when `anywidget` is not installed."""

    HAS_ANYWIDGET: bool = HAS_ANYWIDGET

    def __init__(
        self,
        fig: Figure | None = None,
        *,
        width: int | float | str | None = None,
        height: int | float | str | None = None,
        dpi: float = 144,
        interactive: bool = True,
        linked_brush: bool = False,
        facecolor: str | None = None,
    ) -> None:
        self._init_widget_state(
            fig=fig,
            width=width,
            height=height,
            dpi=dpi,
            interactive=interactive,
            linked_brush=linked_brush,
            facecolor=facecolor,
        )
        self.html: str = ""
        self.selected_points: list[dict[str, object]] = []
        self.selection_event: dict[str, object] = {}
        self.last_patch: dict[str, object] = {}
        self.patch_seq: int = 0
        self.xlim: dict[str, list[float]] = {}
        self.ylim: dict[str, list[float]] = {}
        self.camera_3d: dict[str, dict[str, object]] = {}
        self.click_event: dict[str, object] = {}
        self.control_values: dict[str, object] = _extract_initial_control_values(fig)
        self.control_event: dict[str, object] = {}
        self._control_cmd: dict[str, object] = {}
        self._event: dict[str, object] = {}
        if fig is not None:
            self.update(fig)

    def _repr_html_(self) -> str:
        return self.html


def _build_anywidget_class(anywidget_mod: Any, traitlets_mod: Any) -> type:
    class _LivePlotatoWidget(_PlotatoWidgetMixin, anywidget_mod.AnyWidget):
        """Bidirectional Jupyter `anywidget` wrapping an interactive Plotato figure.

        Parameters
        ----------
        fig : Figure or None, optional
            Initial Plotato ``Figure`` instance to render into the widget. Pass
            ``None`` to create an empty widget and populate it later via
            ``update(fig)``.
        width : int, float, str, or None, optional
            Optional CSS width for the widget container (pixel number or safe
            CSS length such as ``"640px"`` or ``"100%"``).
        height : int, float, str, or None, optional
            Optional CSS height for the widget container (pixel number or safe
            CSS length such as ``"420px"``).
        dpi : float, default 144
            Rasterization DPI used when ``interactive=False`` for static PNG
            rendering.
        interactive : bool, default True
            When ``True``, render the interactive SVG/JSON embed with pan,
            zoom, brush, and control events; when ``False``, render a static PNG.
        linked_brush : bool, default False
            When ``True``, synchronize brush selections across linked subplots
            in multi-axes figures.
        facecolor : str or color, optional
            Embed stage background override. ``None`` (default) uses the adaptive
            host theme (transparent outer background, light/dark-aware chrome and
            toolbar); e.g. ``"white"`` forces an opaque stage.
        **kwargs : Any
            Additional ``anywidget.AnyWidget`` trait keyword arguments.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.widget import HeadlessPlotatoWidget
        >>> x = np.linspace(0.0, 2.0 * np.pi, 60)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), label="Signal")
        >>> ax.format(xlabel=r"Phase ($\\theta$)", ylabel="Response ($y$)")
        >>> widget = HeadlessPlotatoWidget(fig, width="600px", interactive=True)
        >>> assert "plotato-embed" in widget.html
        """

        HAS_ANYWIDGET: bool = True
        _esm = _ESM
        _css = _CSS

        html = traitlets_mod.Unicode("").tag(sync=True)
        selected_points = traitlets_mod.List(default_value=[]).tag(sync=True)
        selection_event = traitlets_mod.Dict(default_value={}).tag(sync=True)
        last_patch = traitlets_mod.Dict(default_value={}).tag(sync=True)
        patch_seq = traitlets_mod.Int(0).tag(sync=True)
        xlim = traitlets_mod.Dict(default_value={}).tag(sync=True)
        ylim = traitlets_mod.Dict(default_value={}).tag(sync=True)
        camera_3d = traitlets_mod.Dict(default_value={}).tag(sync=True)
        click_event = traitlets_mod.Dict(default_value={}).tag(sync=True)
        control_values = traitlets_mod.Dict(default_value={}).tag(sync=True)
        control_event = traitlets_mod.Dict(default_value={}).tag(sync=True)
        _control_cmd = traitlets_mod.Dict(default_value={}).tag(sync=True)
        _event = traitlets_mod.Dict(default_value={}).tag(sync=True)

        def __init__(
            self,
            fig: Figure | None = None,
            *,
            width: int | float | str | None = None,
            height: int | float | str | None = None,
            dpi: float = 144,
            interactive: bool = True,
            linked_brush: bool = False,
            facecolor: str | None = None,
            **kwargs: object,
        ) -> None:
            self._init_widget_state(
                fig=fig,
                width=width,
                height=height,
                dpi=dpi,
                interactive=interactive,
                linked_brush=linked_brush,
                facecolor=facecolor,
            )
            if fig is not None and "html" not in kwargs:
                kwargs["html"] = render_widget_html(
                    fig,
                    width=self._width,
                    height=self._height,
                    dpi=self._dpi,
                    interactive=self._interactive,
                    linked_brush=self._linked_brush,
                    facecolor=self._facecolor,
                )
            if fig is not None and "control_values" not in kwargs:
                kwargs["control_values"] = _extract_initial_control_values(fig)
            super().__init__(**kwargs)
            self._wire_figure_callbacks(fig)
            self.observe(self._on_event_change, names=["_event"])
            self.observe(self._on_selected_points_change, names=["selected_points"])
            self.observe(self._on_selection_event_change, names=["selection_event"])
            self.observe(self._on_lim_change, names=["xlim", "ylim"])
            self.observe(self._on_click_event_change, names=["click_event"])
            self.observe(self._on_camera_3d_change, names=["camera_3d"])
            self.observe(self._on_control_event_change, names=["control_event"])

        def set_state(self, sync_data: dict[str, Any]) -> None:
            """Coalesce a frontend state sync batch so each gesture fires exactly once
            and repeated identical clicks (carried via `_event.seq`) are never dropped."""
            self._in_sync_batch = True
            try:
                if hasattr(super(), "set_state"):
                    super().set_state(sync_data)
                else:
                    for key, val in sync_data.items():
                        if hasattr(self, key):
                            setattr(self, key, val)
            finally:
                self._in_sync_batch = False

            if self._resetting_state:
                return

            if sync_data.get("_event"):
                self._dispatch_sequenced_event(sync_data["_event"])
                return

            if "selected_points" in sync_data:
                self._fire_select(list(self.selected_points))
            if sync_data.get("selection_event"):
                self._fire_selection(self.selection_event)
            if "xlim" in sync_data or "ylim" in sync_data:
                self._fire_zoom(self.xlim, self.ylim)
            if sync_data.get("click_event"):
                self._fire_click(self.click_event)
            if sync_data.get("camera_3d"):
                self._fire_camera(self.camera_3d)
            if sync_data.get("control_event"):
                self._fire_control(self.control_event)

        def _on_event_change(self, change: Any) -> None:
            if self._resetting_state or self._in_sync_batch:
                return
            self._dispatch_sequenced_event(change.get("new") or {})

        def _on_selected_points_change(self, change: Any) -> None:
            if self._resetting_state or self._in_sync_batch:
                return
            self._fire_select(list(change.get("new", [])))

        def _on_selection_event_change(self, change: Any) -> None:
            if self._resetting_state or self._in_sync_batch:
                return
            new_val = change.get("new") or {}
            if new_val:
                self._fire_selection(new_val)

        def _on_lim_change(self, _change: object) -> None:
            if self._resetting_state or self._in_sync_batch:
                return
            self._fire_zoom(self.xlim, self.ylim)

        def _on_click_event_change(self, change: Any) -> None:
            if self._resetting_state or self._in_sync_batch:
                return
            new_val = change.get("new") or {}
            if new_val:
                self._fire_click(new_val)

        def _on_camera_3d_change(self, change: Any) -> None:
            if self._resetting_state or self._in_sync_batch:
                return
            new_val = change.get("new") or {}
            if new_val:
                self._fire_camera(new_val)

        def _on_control_event_change(self, change: Any) -> None:
            if self._resetting_state or self._in_sync_batch:
                return
            new_val = change.get("new") or {}
            if new_val:
                self._fire_control(new_val)

    _LivePlotatoWidget.__name__ = "PlotatoWidget"
    _LivePlotatoWidget.__qualname__ = "PlotatoWidget"
    return _LivePlotatoWidget


if HAS_ANYWIDGET:  # pragma: no cover
    PlotatoWidget: type = _build_anywidget_class(_anywidget, _traitlets)
else:

    class PlotatoWidget(_PlotatoWidgetMixin):  # type: ignore[no-redef]
        """Bidirectional Jupyter `anywidget` for Plotato (requires `anywidget` and `traitlets`).

        Parameters
        ----------
        fig : Figure or None, optional
            Initial Plotato ``Figure`` instance to render into the widget. Pass
            ``None`` to create an empty widget and populate it later via
            ``update(fig)``.
        width : int, float, str, or None, optional
            Optional CSS width for the widget container (pixel number or safe
            CSS length such as ``"640px"`` or ``"100%"``).
        height : int, float, str, or None, optional
            Optional CSS height for the widget container (pixel number or safe
            CSS length such as ``"420px"``).
        dpi : float, default 144
            Rasterization DPI used when ``interactive=False`` for static PNG
            rendering.
        interactive : bool, default True
            When ``True``, render the interactive SVG/JSON embed with pan,
            zoom, brush, and control events; when ``False``, render a static PNG.
        linked_brush : bool, default False
            When ``True``, synchronize brush selections across linked subplots
            in multi-axes figures.
        facecolor : str or color, optional
            Embed stage background override. ``None`` (default) uses the adaptive
            host theme (transparent outer background, light/dark-aware chrome and
            toolbar); e.g. ``"white"`` forces an opaque stage.
        **kwargs : Any
            Additional ``anywidget.AnyWidget`` trait keyword arguments.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.widget import HeadlessPlotatoWidget
        >>> x = np.linspace(0.0, 2.0 * np.pi, 60)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), label="Signal")
        >>> ax.format(xlabel=r"Phase ($\\theta$)", ylabel="Response ($y$)")
        >>> widget = HeadlessPlotatoWidget(fig, width="600px", interactive=True)
        >>> assert "plotato-embed" in widget.html
        """

        HAS_ANYWIDGET: bool = False
        _esm: str = _ESM
        _css: str = _CSS

        def __init__(
            self,
            fig: Figure | None = None,
            *,
            width: int | float | str | None = None,
            height: int | float | str | None = None,
            dpi: float = 144,
            interactive: bool = True,
            linked_brush: bool = False,
            facecolor: str | None = None,
            **kwargs: object,
        ) -> None:
            raise ImportError(
                "PlotatoWidget requires 'anywidget' and 'traitlets' (pip install anywidget)"
            )


__all__ = [
    "HAS_ANYWIDGET",
    "HeadlessPlotatoWidget",
    "PlotatoWidget",
    "render_widget_html",
]
