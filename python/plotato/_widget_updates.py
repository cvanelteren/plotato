"""Live figure update and spec patching mixin for Plotato widgets."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import ArrayLike

if TYPE_CHECKING:
    from .figure import Figure

from ._widget_esm import _UNSET, _format_css_dim, render_widget_html
from ._widget_events import _PlotatoWidgetMixinEvents


if TYPE_CHECKING:
    from ._typing_hosts import _PlotatoWidgetMixinHost as _MixinBase
else:
    _MixinBase = object


class _PlotatoWidgetMixinUpdates(_MixinBase):
    """Mixin providing methods for ``_PlotatoWidgetMixin``."""

    def update(
        self,
        fig: Figure,
        *,
        width: int | float | str | None = None,
        height: int | float | str | None = None,
        dpi: float | None = None,
        interactive: bool | None = None,
        linked_brush: bool | None = None,
        facecolor: str | None | object = _UNSET,
    ) -> None:
        """Re-render `fig`, reset stale interaction state, and push updated HTML in place.

        ``facecolor`` replaces the stage background override when given (``None``
        restores the adaptive host-theme default); omit it to keep the current one.

        Parameters
        ----------
        fig : Figure
            Plotato ``Figure`` instance (or compatible figure handle) whose
            rendered output replaces the widget's current display in place.
        width : int, float, str, or None, optional
            Optional updated CSS width override; ``None`` keeps the existing
            width setting.
        height : int, float, str, or None, optional
            Optional updated CSS height override; ``None`` keeps the existing
            height setting.
        dpi : float or None, optional
            Optional updated rasterization DPI used in static PNG mode.
        interactive : bool or None, optional
            Optional override switching between interactive SVG embed and static
            PNG rendering.
        linked_brush : bool or None, optional
            Optional override enabling or disabling cross-axes linked brushing.
        facecolor : str, None, or unset sentinel, optional
            Stage background color override; pass ``None`` to restore the
            adaptive transparent host theme, or omit to retain the prior value.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.widget import HeadlessPlotatoWidget
        >>> x = np.linspace(0.0, 2.0 * np.pi, 40)
        >>> fig1, ax1 = plt.subplots()
        >>> ax1.plot(x, np.sin(x))
        >>> widget = HeadlessPlotatoWidget(fig1)
        >>> fig2, ax2 = plt.subplots()
        >>> ax2.plot(x, np.cos(x))
        >>> widget.update(fig2, width="520px")
        >>> assert "plotato-widget-frame" in widget.html
        """
        self._fig = fig
        if width is not None:
            self._width = _format_css_dim(width, name="width")
        if height is not None:
            self._height = _format_css_dim(height, name="height")
        if dpi is not None:
            self._dpi = float(dpi)
        if interactive is not None:
            self._interactive = bool(interactive)
        if linked_brush is not None:
            self._linked_brush = bool(linked_brush)
        if facecolor is not _UNSET:
            self._facecolor = facecolor  # type: ignore[assignment]
        new_html = render_widget_html(
            fig,
            width=self._width,
            height=self._height,
            dpi=self._dpi,
            interactive=self._interactive,
            linked_brush=self._linked_brush,
            facecolor=self._facecolor if isinstance(self._facecolor, str) else None,
        )
        self._resetting_state = True
        try:
            self._reset_interaction_state()
            self._wire_figure_callbacks(fig)
            self.html = new_html
        finally:
            self._resetting_state = False

    def patch_spec(
        self,
        patch: str | Sequence[Mapping[str, object]],
    ) -> object:
        """Atomically apply an RFC 6902 JSON Patch to the widget's figure and refresh
        the rendered output incrementally without tearing down the DOM container or
        losing zoom/selection listeners.

        Parameters
        ----------
        patch : str or Sequence[Mapping[str, object]]
            RFC 6902 JSON Patch array provided either as a JSON-encoded string
            or as a sequence of patch operation dictionaries (``op``, ``path``,
            and optional ``value``).

        Returns
        -------
        PlotatoWidget or HeadlessPlotatoWidget
            This widget instance for fluent method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.widget import HeadlessPlotatoWidget
        >>> x = np.linspace(0.0, 5.0, 30)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x))
        >>> widget = HeadlessPlotatoWidget(fig)
        >>> _ = widget.patch_spec([{"op": "replace", "path": "/suptitle", "value": "Updated"}])
        >>> assert widget.patch_seq == 1
        """
        if self._fig is None:
            raise RuntimeError(
                "PlotatoWidget has no attached Figure; call update(fig) first"
            )
        if isinstance(patch, str):
            ops_meta = json.loads(patch)
        elif isinstance(patch, Sequence) and not isinstance(patch, (bytes, bytearray)):
            ops_meta = list(patch)
        else:
            raise TypeError(
                f"patch must be a JSON string or sequence of op dicts, got {type(patch).__name__}"
            )
        self._fig.apply_patch(patch)
        new_html = render_widget_html(
            self._fig,
            width=self._width,
            height=self._height,
            dpi=self._dpi,
            interactive=self._interactive,
            linked_brush=self._linked_brush,
            facecolor=self._facecolor if isinstance(self._facecolor, str) else None,
        )
        self._patch_counter += 1
        seq = self._patch_counter
        self.patch_seq = seq
        self.last_patch = {
            "seq": seq,
            "kind": "patch",
            "ops": ops_meta,
        }
        self.html = new_html
        return self

    def update_series(
        self,
        axes_idx: int | Any,
        series_idx: int,
        *,
        x: ArrayLike | None = None,
        y: ArrayLike | None = None,
        z: ArrayLike | None = None,
    ) -> object:
        """Fast in-place series update for 60 FPS Jupyter slider callbacks without
        full JSON round-trips or tearing down the widget container.

        Parameters
        ----------
        axes_idx : int or Axes
            Zero-based axes index or ``Axes`` handle identifying which subplot
            contains the target series.
        series_idx : int
            Zero-based index of the plotted series within that axes to update.
        x : array-like of float or None, optional
            Replacement x-coordinate array; ``None`` leaves existing x values
            unchanged.
        y : array-like of float or None, optional
            Replacement y-coordinate array; ``None`` leaves existing y values
            unchanged.
        z : array-like of float or None, optional
            Optional replacement z-coordinate or scalar field array for 3D or
            color-mapped series.

        Returns
        -------
        PlotatoWidget or HeadlessPlotatoWidget
            This widget instance for fluent method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.widget import HeadlessPlotatoWidget
        >>> x = np.linspace(0.0, 4.0 * np.pi, 50)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x))
        >>> widget = HeadlessPlotatoWidget(fig)
        >>> _ = widget.update_series(ax, 0, y=np.cos(x))
        >>> assert widget.last_patch["kind"] == "series"
        """
        if self._fig is None:
            raise RuntimeError(
                "PlotatoWidget has no attached Figure; call update(fig) first"
            )
        self._fig.update_series(axes_idx, series_idx, x=x, y=y, z=z)
        new_html = render_widget_html(
            self._fig,
            width=self._width,
            height=self._height,
            dpi=self._dpi,
            interactive=self._interactive,
            linked_brush=self._linked_brush,
            facecolor=self._facecolor if isinstance(self._facecolor, str) else None,
        )
        self._patch_counter += 1
        seq = self._patch_counter
        self.patch_seq = seq
        self.last_patch = {
            "seq": seq,
            "kind": "series",
            "axes_idx": int(getattr(axes_idx, "_id", axes_idx)),
            "series_idx": int(series_idx),
        }
        self.html = new_html
        return self

    def dispatch_event(self, event_name: str, detail: dict[str, Any]) -> None:
        """Apply a Plotato frontend CustomEvent payload (`plotato:selection`, `plotato:select`,
        `plotato:zoom`, `plotato:click`, `plotato:camera3d`) to synced state and invoke
        registered callbacks once.

        Parameters
        ----------
        event_name : str
            Frontend event name (one of ``"plotato:selection"``,
            ``"plotato:select"``, ``"plotato:zoom"``, ``"plotato:click"``,
            ``"plotato:camera3d"``, ``"plotato:control"``, or their short
            aliases without the ``"plotato:"`` prefix).
        detail : dict of str to Any
            Event payload dictionary matching the corresponding DOM
            ``CustomEvent.detail`` structure.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.widget import HeadlessPlotatoWidget
        >>> x = np.linspace(0.0, 8.0, 30)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x))
        >>> widget = HeadlessPlotatoWidget(fig)
        >>> widget.dispatch_event("plotato:click", {"axes_id": 0, "x": 3.5, "y": -0.35})
        >>> assert widget.click_event["x"] == 3.5
        """
        ev = str(event_name).strip().lower()
        prev_batch = self._in_sync_batch
        self._in_sync_batch = True
        try:
            if ev in ("plotato:selection", "selection"):
                ev_dict = dict(detail)
                pts = list(ev_dict.get("points", []))
                self.selected_points = pts
                self.selection_event = ev_dict
                self._fire_select(pts)
                self._fire_selection(ev_dict)
            elif ev in ("plotato:select", "select"):
                pts = list(detail.get("points", []))
                self.selected_points = pts
                self._fire_select(pts)
            elif ev in ("plotato:zoom", "zoom"):
                ax_key = str(detail.get("axes_id", 0))
                next_x = dict(self.xlim)
                next_y = dict(self.ylim)
                if "xlim" in detail and detail["xlim"] is not None:
                    next_x[ax_key] = list(detail["xlim"])
                if "ylim" in detail and detail["ylim"] is not None:
                    next_y[ax_key] = list(detail["ylim"])
                self.xlim = next_x
                self.ylim = next_y
                self._fire_zoom(self.xlim, self.ylim)
            elif ev in ("plotato:click", "click"):
                ev_dict = dict(detail)
                self.click_event = ev_dict
                self._fire_click(ev_dict)
            elif ev in ("plotato:camera3d", "camera3d", "camera"):
                ax_key = str(detail.get("axes_id", 0))
                next_cam = dict(self.camera_3d)
                next_cam[ax_key] = {
                    "elev": detail.get("elev"),
                    "azim": detail.get("azim"),
                    "dist": detail.get("dist"),
                    "zoom": detail.get("zoom"),
                }
                self.camera_3d = next_cam
                self._fire_camera(next_cam)
            elif ev in ("plotato:control", "control"):
                ev_dict = dict(detail)
                next_vals = dict(getattr(self, "control_values", {}))
                if isinstance(ev_dict.get("state"), Mapping):
                    next_vals.update(ev_dict["state"])
                if ev_dict.get("control_id") is not None:
                    next_vals[str(ev_dict["control_id"])] = ev_dict.get("value")
                self.control_values = next_vals
                self.control_event = ev_dict
                self._fire_control(ev_dict)
            else:
                raise ValueError(
                    f"Unknown widget event {event_name!r}; expected 'plotato:selection', "
                    "'plotato:select', 'plotato:zoom', 'plotato:click', 'plotato:camera3d', "
                    "or 'plotato:control'"
                )
        finally:
            self._in_sync_batch = prev_batch


class _PlotatoWidgetMixin(_PlotatoWidgetMixinEvents, _PlotatoWidgetMixinUpdates):
    """Shared Python callback, state-dispatch, and in-place update protocol for Plotato widgets."""
