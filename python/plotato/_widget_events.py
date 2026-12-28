"""Event callback registration and dispatch mixin for Plotato widgets."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost
    from .figure import Figure

from ._widget_esm import (
    _CSS,
    _ESM,
    _extract_initial_control_values,
    _format_css_dim,
    _logger,
)


if TYPE_CHECKING:
    from ._typing_hosts import _PlotatoWidgetMixinHost as _MixinBase
else:
    _MixinBase = object


class _PlotatoWidgetMixinEvents(_MixinBase):
    """Mixin providing methods for ``_PlotatoWidgetMixin``."""

    _esm: str = _ESM

    _css: str = _CSS

    def _init_widget_state(
        self,
        *,
        fig: Figure | _FigureMixinHost | None = None,
        width: int | float | str | None = None,
        height: int | float | str | None = None,
        dpi: float = 144,
        interactive: bool = True,
        linked_brush: bool = False,
        facecolor: str | None = None,
    ) -> None:
        self._fig = fig
        self._facecolor = facecolor
        self._width = _format_css_dim(width, name="width")
        self._height = _format_css_dim(height, name="height")
        self._dpi = float(dpi)
        self._interactive = bool(interactive)
        self._linked_brush = bool(linked_brush)
        self._select_callbacks: list[Callable[..., object]] = []
        self._selection_callbacks: list[Callable[..., object]] = []
        self._zoom_callbacks: list[Callable[..., object]] = []
        self._click_callbacks: list[Callable[..., object]] = []
        self._camera_callbacks: list[Callable[..., object]] = []
        self._control_callbacks: dict[str, list[Callable[..., object]]] = {}
        self._control_cmd_seq: int = 0
        self._resetting_state: bool = False
        self._in_sync_batch: bool = False
        self._last_seen_seq_by_view: dict[str, int] = {}
        self._patch_counter: int = 0

    def _wire_figure_callbacks(self, fig: Figure | _FigureMixinHost | None) -> None:
        """Auto-wire control and brush callbacks registered on a Plotato `Figure`."""
        if fig is None:
            return
        ctrl_cbs = getattr(fig, "_control_callbacks", None)
        if isinstance(ctrl_cbs, Mapping):
            for cid, cbs in ctrl_cbs.items():
                for cb in cbs:
                    if callable(cb):
                        self.on_control_change(str(cid), cb)
        sel_cbs = getattr(fig, "_selection_callbacks", None)
        if isinstance(sel_cbs, Mapping):
            for cbs in sel_cbs.values():
                for cb in cbs:
                    if callable(cb):
                        self.on_selection(cb)

    @property
    def html_content(self) -> str:
        """Alias for the current rendered widget HTML (`self.html`)."""
        return str(getattr(self, "html", ""))

    def _register_callback(
        self,
        bucket: list[Callable[..., object]],
        callback: Callable[..., object],
        remove: bool = False,
    ) -> Callable[..., object]:
        if not callable(callback):
            raise TypeError(f"callback must be callable, got {type(callback).__name__}")
        if remove:
            if callback in bucket:
                bucket.remove(callback)
        elif callback not in bucket:
            bucket.append(callback)
        return callback

    def on_select(
        self, callback: Callable[..., object], *, remove: bool = False
    ) -> Callable[..., object]:
        """Register a callback invoked with `selected_points` whenever brush/box selection updates.

        Exceptions raised by an individual callback are logged and warned without
        preventing subsequent registered callbacks from running.

        Parameters
        ----------
        callback : callable
            Handler invoked with the list of selected point dictionaries
            whenever a ``plotato:select`` or ``plotato:selection`` event arrives.
        remove : bool, default False
            When ``True``, unregister ``callback`` instead of adding it.

        Returns
        -------
        callable
            The registered (or unregistered) ``callback`` function.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.widget import HeadlessPlotatoWidget
        >>> rng = np.random.default_rng(7)
        >>> fig, ax = plt.subplots()
        >>> ax.scatter(rng.normal(size=20), rng.normal(size=20))
        >>> widget = HeadlessPlotatoWidget(fig)
        >>> hits = []
        >>> _ = widget.on_select(lambda pts: hits.append(len(pts)))
        >>> widget.dispatch_event("plotato:select", {"points": [{"index": 2}, {"index": 5}]})
        >>> assert hits == [2]
        """
        return self._register_callback(self._select_callbacks, callback, remove=remove)

    def on_selection(
        self, callback: Callable[..., object], *, remove: bool = False
    ) -> Callable[..., object]:
        """Register a callback invoked with the full `plotato:selection` event dict
        (`{mode, axes_index, indices, linked_axes, x_range, y_range, polygon, points}`).

        Exceptions raised by an individual callback are logged and warned without
        preventing subsequent registered callbacks from running.

        Parameters
        ----------
        callback : callable
            Handler invoked with the full decoded ``plotato:selection`` event
            dictionary including brush mode, axis indices, bounds, and points.
        remove : bool, default False
            When ``True``, unregister ``callback`` instead of adding it.

        Returns
        -------
        callable
            The registered (or unregistered) ``callback`` function.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.widget import HeadlessPlotatoWidget
        >>> rng = np.random.default_rng(11)
        >>> fig, ax = plt.subplots()
        >>> ax.scatter(rng.normal(size=16), rng.normal(size=16))
        >>> widget = HeadlessPlotatoWidget(fig)
        >>> events = []
        >>> _ = widget.on_selection(lambda ev: events.append(ev["mode"]))
        >>> widget.dispatch_event("plotato:selection", {"mode": "box", "points": []})
        >>> assert events == ["box"]
        """
        return self._register_callback(
            self._selection_callbacks, callback, remove=remove
        )

    def on_zoom(
        self, callback: Callable[..., object], *, remove: bool = False
    ) -> Callable[..., object]:
        """Register a callback invoked with `{'xlim': ..., 'ylim': ...}` once per 2D zoom/pan gesture.

        Exceptions raised by an individual callback are logged and warned without
        preventing subsequent registered callbacks from running.

        Parameters
        ----------
        callback : callable
            Handler invoked with ``{"xlim": dict, "ylim": dict}`` keyed by
            axes ID strings after each 2D zoom or pan update.
        remove : bool, default False
            When ``True``, unregister ``callback`` instead of adding it.

        Returns
        -------
        callable
            The registered (or unregistered) ``callback`` function.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.widget import HeadlessPlotatoWidget
        >>> x = np.linspace(0.0, 10.0, 30)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x))
        >>> widget = HeadlessPlotatoWidget(fig)
        >>> zooms = []
        >>> _ = widget.on_zoom(lambda z: zooms.append(z["xlim"]["0"]))
        >>> widget.dispatch_event("plotato:zoom", {"axes_id": 0, "xlim": [2.0, 6.0], "ylim": [-1.0, 1.0]})
        >>> assert zooms == [[2.0, 6.0]]
        """
        return self._register_callback(self._zoom_callbacks, callback, remove=remove)

    def on_click(
        self, callback: Callable[..., object], *, remove: bool = False
    ) -> Callable[..., object]:
        """Register a callback invoked with `click_event` on every click inside an axes (including repeated identical clicks).

        Exceptions raised by an individual callback are logged and warned without
        preventing subsequent registered callbacks from running.

        Parameters
        ----------
        callback : callable
            Handler invoked with the click event dictionary (containing data
            coordinates and axes metadata) on every click event.
        remove : bool, default False
            When ``True``, unregister ``callback`` instead of adding it.

        Returns
        -------
        callable
            The registered (or unregistered) ``callback`` function.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.widget import HeadlessPlotatoWidget
        >>> x = np.linspace(0.0, 5.0, 25)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, x ** 2)
        >>> widget = HeadlessPlotatoWidget(fig)
        >>> clicks = []
        >>> _ = widget.on_click(lambda ev: clicks.append((ev["x"], ev["y"])))
        >>> widget.dispatch_event("plotato:click", {"axes_id": 0, "x": 2.5, "y": 6.25})
        >>> assert clicks == [(2.5, 6.25)]
        """
        return self._register_callback(self._click_callbacks, callback, remove=remove)

    def on_camera_change(
        self, callback: Callable[..., object], *, remove: bool = False
    ) -> Callable[..., object]:
        """Register a callback invoked with `camera_3d` whenever 3D orbit/zoom camera state updates.

        Exceptions raised by an individual callback are logged and warned without
        preventing subsequent registered callbacks from running.

        Parameters
        ----------
        callback : callable
            Handler invoked with the ``camera_3d`` mapping keyed by axes ID,
            where each entry contains ``elev``, ``azim``, ``dist``, and ``zoom``.
        remove : bool, default False
            When ``True``, unregister ``callback`` instead of adding it.

        Returns
        -------
        callable
            The registered (or unregistered) ``callback`` function.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.widget import HeadlessPlotatoWidget
        >>> t = np.linspace(0.0, 6.0, 30)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, np.cos(t))
        >>> widget = HeadlessPlotatoWidget(fig)
        >>> cams = []
        >>> _ = widget.on_camera_change(lambda cam: cams.append(cam["0"]["azim"]))
        >>> widget.dispatch_event("plotato:camera3d", {"axes_id": 0, "elev": 30.0, "azim": 45.0})
        >>> assert cams == [45.0]
        """
        return self._register_callback(self._camera_callbacks, callback, remove=remove)

    def on_control_change(
        self,
        control_id: str,
        callback: Callable[..., object],
        *,
        remove: bool = False,
    ) -> Callable[..., object]:
        """Register or unregister a callback invoked when declarative control `control_id` changes.

        Pass ``control_id="*"`` to receive the full ``control_event`` dict for
        all controls; for a specific ``control_id``, the callback receives the
        updated control value. Exceptions raised by an individual callback are
        logged and warned without preventing subsequent registered callbacks
        from running.

        Parameters
        ----------
        control_id : str
            Identifier of the declarative control to observe (matching the
            control ``id`` declared on the figure), or ``"*"`` to receive the
            full ``control_event`` dictionary whenever any control changes.
        callback : callable
            Handler invoked when the control updates. Receives the new control
            value for a specific ``control_id``, or the full ``control_event``
            mapping when ``control_id="*"``.
        remove : bool, default False
            If ``True``, remove ``callback`` from the listener list for
            ``control_id`` instead of registering it.

        Returns
        -------
        callable
            The registered (or unregistered) ``callback`` object.

        Raises
        ------
        TypeError
            If ``callback`` is not callable.

        Examples
        --------
        >>> import plotato as plt
        >>> from plotato.widget import HeadlessPlotatoWidget
        >>> fig, ax = plt.subplots()
        >>> ax.plot([0.0, 2.5, 5.0, 7.5, 10.0], [1.2, 2.8, 2.1, 4.4, 3.9], label="Signal")
        >>> fig.add_slider("gain", 0.5, 5.0, step=0.5, value=1.5)
        >>> widget = HeadlessPlotatoWidget(fig)
        >>> updates = []
        >>> _ = widget.on_control_change("gain", lambda val: updates.append(val))
        >>> widget.dispatch_event("plotato:control", {"control_id": "gain", "value": 3.0})
        >>> assert updates == [3.0]
        """
        bucket = self._control_callbacks.setdefault(str(control_id), [])
        return self._register_callback(bucket, callback, remove=remove)

    def set_control(self, control_id: str, value: object) -> object:
        """Push a new value for `control_id` to the frontend widget without recreating the DOM.

        Parameters
        ----------
        control_id : str
            Identifier of the declarative control to update in
            ``control_values`` and synchronize to the frontend embed.
        value : float, int, bool, str, or sequence
            New JSON-serializable control value matching the target control's
            type (such as a numeric slider position, boolean toggle state, or
            dropdown option string).

        Returns
        -------
        PlotatoWidget or HeadlessPlotatoWidget
            This widget instance for fluent method chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> from plotato.widget import HeadlessPlotatoWidget
        >>> fig, ax = plt.subplots()
        >>> ax.plot([0.0, 2.5, 5.0, 7.5, 10.0], [1.2, 2.8, 2.1, 4.4, 3.9], label="Signal")
        >>> fig.add_toggle("show_signal", "Show Signal", value=True, bind_series=(ax, 0))
        >>> widget = HeadlessPlotatoWidget(fig)
        >>> _ = widget.set_control("show_signal", False)
        >>> assert widget.control_values["show_signal"] is False
        """
        cid = str(control_id)
        next_vals = dict(getattr(self, "control_values", {}))
        next_vals[cid] = value
        self.control_values = next_vals
        self._control_cmd_seq += 1
        self._control_cmd = {
            "seq": self._control_cmd_seq,
            "control_id": cid,
            "value": value,
        }
        return self

    def _invoke_callbacks(
        self,
        bucket: list[Callable[..., object]],
        payload: object,
        event_label: str,
    ) -> None:
        for cb in list(bucket):
            try:
                cb(payload)
            except Exception as exc:  # plotato-broad-except: user widget event callback
                _logger.exception("PlotatoWidget %s callback failed", event_label)
                warnings.warn(
                    f"PlotatoWidget {event_label} callback raised {type(exc).__name__}: {exc}",
                    RuntimeWarning,
                    stacklevel=3,
                )

    def _fire_select(self, points: list[dict[str, object]]) -> None:
        self._invoke_callbacks(self._select_callbacks, list(points), "on_select")

    def _fire_selection(self, event: dict[str, object]) -> None:
        self._invoke_callbacks(self._selection_callbacks, dict(event), "on_selection")

    def _fire_zoom(self, xlim: dict[str, object], ylim: dict[str, object]) -> None:
        payload = {"xlim": dict(xlim), "ylim": dict(ylim)}
        self._invoke_callbacks(self._zoom_callbacks, payload, "on_zoom")

    def _fire_click(self, event: dict[str, object]) -> None:
        self._invoke_callbacks(self._click_callbacks, dict(event), "on_click")

    def _fire_camera(self, camera_3d: dict[str, object]) -> None:
        self._invoke_callbacks(
            self._camera_callbacks, dict(camera_3d), "on_camera_change"
        )

    def _fire_control(self, event: dict[str, object]) -> None:
        cid = event.get("control_id")
        if cid is not None:
            bucket = self._control_callbacks.get(str(cid), [])
            if bucket:
                self._invoke_callbacks(bucket, event.get("value"), "on_control_change")
        wildcard = self._control_callbacks.get("*", [])
        if wildcard:
            self._invoke_callbacks(wildcard, dict(event), "on_control_change")

    def _dispatch_sequenced_event(self, ev: dict[str, object]) -> None:
        if not isinstance(ev, dict) or not ev:
            return
        seq = ev.get("seq")
        if isinstance(seq, int):
            view_id = str(ev.get("view", ""))
            prev_seq = self._last_seen_seq_by_view.get(view_id)
            if prev_seq is not None and seq <= prev_seq:
                return
            self._last_seen_seq_by_view[view_id] = seq
        ev_type = str(ev.get("type", "")).strip().lower()
        detail = ev.get("detail")
        if ev_type == "selection":
            payload = (
                dict(detail)
                if isinstance(detail, dict)
                else dict(getattr(self, "selection_event", {}))
            )
            pts = (
                list(payload.get("points", self.selected_points))
                if isinstance(payload.get("points"), list)
                else list(self.selected_points)
            )
            self._fire_select(pts)
            self._fire_selection(payload)
        elif ev_type == "select":
            pts = (
                detail.get("points", self.selected_points)
                if isinstance(detail, dict)
                else self.selected_points
            )
            self._fire_select(list(pts))
        elif ev_type == "zoom":
            self._fire_zoom(self.xlim, self.ylim)
        elif ev_type == "click":
            payload = (
                dict(detail) if isinstance(detail, dict) else dict(self.click_event)
            )
            self._fire_click(payload)
        elif ev_type in ("camera3d", "camera"):
            payload = dict(detail) if isinstance(detail, dict) else dict(self.camera_3d)
            self._fire_camera(payload)
        elif ev_type == "control":
            payload = (
                dict(detail)
                if isinstance(detail, dict)
                else dict(getattr(self, "control_event", {}))
            )
            self._fire_control(payload)

    def _reset_interaction_state(self) -> None:
        self.selected_points = []
        if hasattr(self, "selection_event"):
            self.selection_event = {}
        self.xlim = {}
        self.ylim = {}
        self.camera_3d = {}
        self.click_event = {}
        if hasattr(self, "control_values"):
            self.control_values = _extract_initial_control_values(self._fig)
        if hasattr(self, "control_event"):
            self.control_event = {}
        if hasattr(self, "_control_cmd"):
            self._control_cmd = {}
        if hasattr(self, "_event"):
            self._event = {}
        self._last_seen_seq_by_view.clear()
