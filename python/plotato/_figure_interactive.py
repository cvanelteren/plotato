"""Declarative interactive controls, links, brushes, and keyframes mixin for `Figure`."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any


def _resolve_axes_id(ax: Any) -> int:
    """Resolve an `Axes` wrapper or integer axis ID into an integer axes_id."""
    if isinstance(ax, bool):
        raise TypeError(
            "axes reference must be an Axes instance or integer ID, not bool"
        )
    if isinstance(ax, int):
        return int(ax)
    if hasattr(ax, "_id"):
        return int(ax._id)
    if hasattr(ax, "_axes_id"):
        return int(ax._axes_id)
    raise TypeError(
        f"Expected Axes instance or integer axes ID, got {type(ax).__name__}"
    )


def _normalize_scale_spec(scale: Any) -> dict[str, Any] | str:
    """Normalize a Python scale name into the serde representation of `ScaleKind`."""
    if isinstance(scale, dict):
        return dict(scale)
    if not isinstance(scale, str):
        raise TypeError(f"Scale must be a string or dict, got {type(scale).__name__}")
    import math

    mapping: dict[str, dict[str, Any] | str] = {
        "linear": "Linear",
        "log": {"Log": {"base": 10.0}},
        "log10": {"Log": {"base": 10.0}},
        "log2": {"Log": {"base": 2.0}},
        "ln": {"Log": {"base": math.e}},
        "loge": {"Log": {"base": math.e}},
        "symlog": {"SymLog": {"linthresh": 1.0, "base": 10.0, "linscale": 1.0}},
        "logit": {"Logit": {"nonpositive": "Mask"}},
    }
    key = scale.strip().lower()
    if key in mapping:
        return mapping[key]
    raise ValueError(
        f"Unsupported scale {scale!r}; expected 'linear', 'log', 'log2', 'ln', 'symlog', or 'logit'"
    )


def _normalize_camera_dict(cam: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a camera preset dictionary into a complete `Camera3D` payload."""
    return {
        "elev_deg": float(cam.get("elev_deg", cam.get("elev", 28.0))),
        "azim_deg": float(cam.get("azim_deg", cam.get("azim", -55.0))),
        "distance": float(cam.get("distance", cam.get("dist", 2.6))),
        "fov_deg": float(cam.get("fov_deg", cam.get("fov", 38.0))),
        "orthographic": bool(cam.get("orthographic", cam.get("ortho", False))),
    }


def _to_float_list(vals: Any) -> list[float] | None:
    if vals is None:
        return None
    return [float(v) for v in vals]


def _normalize_keyframe_stop(frame: Mapping[str, Any], idx: int) -> dict[str, Any]:
    out: dict[str, Any] = {"at": float(frame.get("at", idx))}
    for k in ("key", "label"):
        if frame.get(k) is not None:
            out[k] = str(frame[k])
    if frame.get("series_deltas"):
        s_list: list[dict[str, Any]] = []
        for sd in frame["series_deltas"]:
            e: dict[str, Any] = {
                "axes_id": _resolve_axes_id(sd.get("axes_id", sd.get("ax", 0))),
                "series_index": int(sd.get("series_index", 0)),
            }
            for vk in ("x", "y", "z", "sizes", "c_values", "heights"):
                if sd.get(vk) is not None:
                    e[vk] = _to_float_list(sd[vk])
            if sd.get("alpha") is not None:
                e["alpha"] = float(sd["alpha"])
            s_list.append(e)
        out["series_deltas"] = s_list
    if frame.get("axes_deltas"):
        a_list: list[dict[str, Any]] = []
        for ad in frame["axes_deltas"]:
            e = {"axes_id": _resolve_axes_id(ad.get("axes_id", ad.get("ax", 0)))}
            for lim_k in ("xlim", "ylim"):
                if ad.get(lim_k) is not None:
                    e[lim_k] = [float(ad[lim_k][0]), float(ad[lim_k][1])]
            if ad.get("title") is not None:
                e["title"] = str(ad["title"])
            if ad.get("camera") is not None:
                e["camera"] = _normalize_camera_dict(ad["camera"])
            a_list.append(e)
        out["axes_deltas"] = a_list
    if frame.get("patch"):
        out["patch"] = list(frame["patch"])
    return out


class _FigureInteractiveMixin:
    """Declarative interactive controls, links, selection brushes, and keyframes on `Figure`."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        from .plugins import _wrap_figure_html_exports

        _wrap_figure_html_exports(cls)

    def add_custom_control(
        self,
        id: str,
        plugin_kind: str,
        *,
        label: str | None = None,
        value: Any = None,
        config: Mapping[str, Any] | None = None,
        bindings: Sequence[Mapping[str, Any]] | None = None,
        on_change: Callable[..., Any] | None = None,
    ) -> Any:
        """Add a custom plugin control backed by ``ControlSpec::Custom`` and JS registry.

        Parameters
        ----------
        id, plugin_kind : str
            Unique control identifier and plugin kind registered via :func:`plotato.register_control`.
        label, value, config, bindings, on_change : Any, optional
            Optional display label, JSON initial value, widget config dict, declarative bindings, and host callback.

        Returns
        -------
        Figure
            ``self`` for method chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> plt.register_control("demo_dial", js_factory="function(el, c, api) { el.textContent = c.label; }", overwrite=True)
        >>> fig, ax = plt.subplots()
        >>> _ = ax.plot([0.0, 2.5, 5.0], [1.0, 3.2, 2.4])
        >>> _ = fig.add_custom_control("gain", "demo_dial", label="Gain", value=1.5)
        >>> assert "demo_dial" in fig.to_html()
        >>> _ = plt.unregister_control("demo_dial")
        """
        lbl = str(label) if label is not None else str(id)
        bindings_json = json.dumps([dict(b) for b in bindings]) if bindings else None
        handle: Any = getattr(self, "_handle")
        handle.add_custom_control(
            str(id),
            lbl,
            str(plugin_kind),
            value_json=json.dumps(value),
            config_json=json.dumps(dict(config) if config is not None else {}),
            bindings_json=bindings_json,
            host_callback=on_change is not None,
        )
        if on_change is not None:
            self.on_control_change(str(id), on_change)
        return self

    def add_slider(
        self,
        id: str,
        vmin: float,
        vmax: float,
        *,
        step: float | None = None,
        value: float | None = None,
        label: str | None = None,
        unit: str | None = None,
        format: str | None = None,
        play: bool = False,
        fps: float = 24.0,
        loop_mode: str = "loop",
        autoplay: bool = False,
        bindings: Sequence[Mapping[str, Any]] | None = None,
        bind_track: str | None = None,
        interpolate: bool = True,
        throttle_ms: int = 33,
        on_change: Callable[..., Any] | None = None,
    ) -> Any:
        """Add a declarative slider control with optional playback transport and callback.

        Parameters
        ----------
        id : str
            Unique identifier for this slider control within the figure's interactive spec.
        vmin : float
            Minimum slider value.
        vmax : float
            Maximum slider value.
        step : float, optional
            Slider increment step. Defaults to ``(vmax - vmin) / 100.0`` when
            ``vmax > vmin``, otherwise ``1.0``.
        value : float, optional
            Initial slider value (defaults to ``vmin``).
        label : str, optional
            Human-readable control label displayed in the UI dock (defaults to ``id``).
        unit : str, optional
            Unit suffix formatted next to the readout value (for example ``"ms"`` or ``"K"``).
        format : str, optional
            Numeric readout format specifier (for example ``".2f"``).
        play : bool, default False
            When ``True``, attach play/pause transport controls driven at ``fps``.
        fps : float, default 24.0
            Playback frame rate in frames per second when ``play=True``.
        loop_mode : {'loop', 'once', 'pingpong'}, default 'loop'
            Playback repeat mode when reaching ``vmax``.
        autoplay : bool, default False
            When ``True`` and ``play=True``, begin playback automatically on mount.
        bindings : sequence of mapping, optional
            Explicit declarative binding dictionaries evaluated client-side on change.
        bind_track : str, optional
            Keyframe track identifier (registered via :meth:`add_keyframes`) to scrub
            client-side with this slider.
        interpolate : bool, default True
            Whether to interpolate between adjacent stops on ``bind_track``.
        throttle_ms : int, default 33
            Minimum interval in milliseconds between host callback dispatches.
        on_change : callable, optional
            Python host callback invoked when the slider value changes in a live session.

        Returns
        -------
        Figure
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 2.0 * np.pi, 160)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, np.sin(t), color="#2563eb")
        >>> ax.format(xlabel=r"Phase ($\\phi$, rad)", ylabel="Amplitude ($A$)")
        >>> fig.add_slider("phase", 0.0, 6.28, step=0.1, value=0.0, label="Phase", unit="rad", play=True)
        >>> assert fig.interactive_spec() is not None
        """
        vmin_f = float(vmin)
        vmax_f = float(vmax)
        step_f = (
            float(step)
            if step is not None
            else ((vmax_f - vmin_f) / 100.0 if vmax_f > vmin_f else 1.0)
        )
        val_f = float(value) if value is not None else vmin_f
        lbl = str(label) if label is not None else str(id)

        all_bindings: list[dict[str, Any]] = [dict(b) for b in (bindings or ())]
        if bind_track is not None:
            all_bindings.append(
                {
                    "kind": "keyframe_track",
                    "track_id": str(bind_track),
                    "interpolate": bool(interpolate),
                }
            )
        bindings_json = json.dumps(all_bindings) if all_bindings else None
        play_fps = float(fps) if play else None
        host_cb = on_change is not None

        self._handle.add_slider(
            str(id),
            lbl,
            vmin_f,
            vmax_f,
            step_f,
            val_f,
            unit=unit,
            format=format,
            play_fps=play_fps,
            loop_mode=str(loop_mode),
            autoplay=bool(autoplay),
            bindings_json=bindings_json,
            throttle_ms=int(throttle_ms),
            host_callback=host_cb,
        )
        if on_change is not None:
            self.on_control_change(str(id), on_change)
        return self

    def add_toggle(
        self,
        id: str,
        label: str | None = None,
        *,
        value: bool = False,
        bindings: Sequence[Mapping[str, Any]] | None = None,
        bind_series: tuple[Any, int | Sequence[int]] | None = None,
        bind_scale: tuple[Any, str, Any] | tuple[Any, str, Any, Any] | None = None,
        bind_grid: Any = None,
        invert: bool = False,
        on_change: Callable[..., Any] | None = None,
    ) -> Any:
        """Add a declarative boolean toggle control with optional scale, visibility, or grid bindings.

        Parameters
        ----------
        id : str
            Unique identifier for this toggle control within the figure.
        label : str, optional
            Human-readable label shown beside the toggle (defaults to ``id``).
        value : bool, default False
            Initial boolean state of the toggle.
        bindings : sequence of mapping, optional
            Additional declarative client-side binding dictionaries.
        bind_series : tuple of (Axes or int, int or sequence of int), optional
            Shortcut binding toggling visibility of the given series index or indices
            on the specified axes.
        bind_scale : tuple, optional
            Shortcut binding switching an axis scale between two states: either
            ``(ax, axis_name, when_true)`` (defaulting ``when_false="linear"``) or
            ``(ax, axis_name, when_true, when_false)`` where scales are names such as
            ``"linear"``, ``"log"``, ``"log2"``, ``"symlog"``, or ``"logit"``.
        bind_grid : Axes, int, or sequence of (Axes or int), optional
            Shortcut binding toggling grid-line visibility on one or more target axes
            (accepts an ``Axes`` instance, integer axes ID, or sequence of either).
        invert : bool, default False
            When ``True``, invert the polarity of ``bind_series`` visibility.
        on_change : callable, optional
            Python host callback invoked when the toggle changes in a live session.

        Returns
        -------
        Figure
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> freq = np.geomspace(1.0, 1e4, 150)
        >>> gain = 1.0 / np.sqrt(1.0 + (freq / 200.0) ** 2)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(freq, gain, color="#0f766e")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Gain ($|H|$)")
        >>> fig.add_toggle("log_y", "Log Y", bind_scale=(ax, "y", "log", "linear"))
        >>> assert fig.interactive_spec() is not None
        """
        lbl = str(label) if label is not None else str(id)
        all_bindings: list[dict[str, Any]] = [dict(b) for b in (bindings or ())]

        if bind_series is not None:
            ax_ref, indices = bind_series
            if isinstance(indices, int):
                idx_list = [int(indices)]
            else:
                idx_list = [int(i) for i in indices]
            all_bindings.append(
                {
                    "kind": "series_visibility",
                    "axes_id": _resolve_axes_id(ax_ref),
                    "series_indices": idx_list,
                    "invert": bool(invert),
                }
            )

        if bind_scale is not None:
            if len(bind_scale) == 3:
                ax_ref, axis_ch, when_true = bind_scale
                when_false: Any = "linear"
            elif len(bind_scale) == 4:
                ax_ref, axis_ch, when_true, when_false = bind_scale
            else:
                raise ValueError(
                    "bind_scale must be (ax, axis, when_true) or (ax, axis, when_true, when_false)"
                )
            all_bindings.append(
                {
                    "kind": "axis_scale",
                    "axes_id": _resolve_axes_id(ax_ref),
                    "axis": str(axis_ch).strip().lower(),
                    "when_true": _normalize_scale_spec(when_true),
                    "when_false": _normalize_scale_spec(when_false),
                }
            )

        if bind_grid is not None:
            if isinstance(bind_grid, (list, tuple, set)):
                grid_ids = [_resolve_axes_id(a) for a in bind_grid]
            else:
                grid_ids = [_resolve_axes_id(bind_grid)]
            all_bindings.append({"kind": "grid_visibility", "axes_ids": grid_ids})

        bindings_json = json.dumps(all_bindings) if all_bindings else None
        self._handle.add_toggle(
            str(id),
            lbl,
            value=bool(value),
            bindings_json=bindings_json,
            host_callback=on_change is not None,
        )
        if on_change is not None:
            self.on_control_change(str(id), on_change)
        return self

    def add_dropdown(
        self,
        id: str,
        options: Sequence[Any],
        *,
        selected: str | None = None,
        label: str | None = None,
        bindings: Sequence[Mapping[str, Any]] | None = None,
        bind_camera: tuple[Any, Mapping[str, Mapping[str, Any]]] | None = None,
        bind_track: str | None = None,
        on_change: Callable[..., Any] | None = None,
    ) -> Any:
        """Add a declarative dropdown selector control with optional camera or keyframe bindings.

        Parameters
        ----------
        id : str
            Unique identifier for this dropdown control within the figure.
        options : sequence of str, tuple of (str, str), or mapping
            Selectable choices supplied as strings, ``(value, label)`` pairs, or
            mappings with ``"value"`` and optional ``"label"`` keys.
        selected : str, optional
            Initially selected option value (defaults to the first option).
        label : str, optional
            Human-readable label displayed next to the dropdown (defaults to ``id``).
        bindings : sequence of mapping, optional
            Additional declarative client-side binding dictionaries.
        bind_camera : tuple of (Axes or int, mapping), optional
            Shortcut ``(ax, presets)`` mapping each option value to a 3D camera dict
            with keys such as ``elev_deg``/``elev``, ``azim_deg``/``azim``,
            ``distance``/``dist``, ``fov_deg``/``fov``, and ``orthographic``/``ortho``.
        bind_track : str, optional
            Keyframe track identifier (registered via :meth:`add_keyframes`) whose
            named stops are selected discretely by this dropdown.
        on_change : callable, optional
            Python host callback invoked when the selection changes in a live session.

        Returns
        -------
        Figure
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.exp(-0.5 * x), color="#7c3aed")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Concentration ($C$)")
        >>> fig.add_dropdown("regime", [("fast", "Fast Decay"), ("slow", "Slow Decay")], selected="fast")
        >>> assert fig.interactive_spec() is not None
        """
        lbl = str(label) if label is not None else str(id)
        norm_opts: list[dict[str, str]] = []
        for opt in options:
            if isinstance(opt, str):
                norm_opts.append({"value": opt, "label": opt})
            elif isinstance(opt, tuple) and len(opt) == 2:
                norm_opts.append({"value": str(opt[0]), "label": str(opt[1])})
            elif isinstance(opt, Mapping):
                val = str(opt["value"])
                norm_opts.append({"value": val, "label": str(opt.get("label", val))})
            else:
                raise TypeError(
                    "Dropdown options must be strings, (value, label) tuples, or dicts"
                )

        all_bindings: list[dict[str, Any]] = [dict(b) for b in (bindings or ())]
        if bind_camera is not None:
            ax_ref, presets = bind_camera
            all_bindings.append(
                {
                    "kind": "camera_preset",
                    "axes_id": _resolve_axes_id(ax_ref),
                    "presets": {
                        str(k): _normalize_camera_dict(v) for k, v in presets.items()
                    },
                }
            )
        if bind_track is not None:
            all_bindings.append(
                {
                    "kind": "keyframe_track",
                    "track_id": str(bind_track),
                    "interpolate": False,
                }
            )

        bindings_json = json.dumps(all_bindings) if all_bindings else None
        self._handle.add_dropdown(
            str(id),
            lbl,
            json.dumps(norm_opts),
            selected=str(selected) if selected is not None else None,
            bindings_json=bindings_json,
            host_callback=on_change is not None,
        )
        if on_change is not None:
            self.on_control_change(str(id), on_change)
        return self

    def add_keyframes(
        self,
        track_id: str,
        frames: Sequence[Mapping[str, Any]],
        *,
        slider: str | None = None,
        dropdown: str | None = None,
        interpolate: bool = True,
        easing: str = "linear",
        lock_bounds: bool = False,
    ) -> Any:
        """Register a precomputed keyframe track and optionally bind it to a slider or dropdown.

        Parameters
        ----------
        track_id : str
            Unique identifier for this keyframe track.
        frames : sequence of mapping
            Ordered keyframe stop dicts. Each stop may include ``"at"`` (numeric
            coordinate), ``"key"``, ``"label"``, ``"series_deltas"`` (list of dicts
            with ``axes_id``/``ax``, ``series_index``, and replacement vectors ``x``,
            ``y``, ``z``, ``sizes``, ``c_values``, ``heights``, ``alpha``),
            ``"axes_deltas"`` (``xlim``, ``ylim``, ``title``, ``camera``), and
            ``"patch"`` (RFC 6902 JSON Patch ops).
        slider : str, optional
            Slider control ID to bind to this track (creates a new slider automatically
            if one does not exist and at least two stops are provided).
        dropdown : str, optional
            Existing dropdown control ID to bind discretely to this track.
        interpolate : bool, default True
            When binding to ``slider``, interpolate numeric series arrays between stops.
        easing : {'linear', 'ease_in', 'ease_out', 'ease_in_out'}, default 'linear'
            Easing curve applied during interpolation between adjacent keyframe stops.
        lock_bounds : bool, default False
            When ``True``, freeze initial axis limits across all keyframe stops to
            prevent viewport jitter during playback.

        Returns
        -------
        Figure
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#2563eb")
        >>> stops = [
        ...     {"at": float(k), "series_deltas": [{"ax": ax, "series_index": 0, "y": np.sin(x + 0.5 * k)}]}
        ...     for k in range(5)
        ... ]
        >>> fig.add_keyframes("wave", stops, slider="step", lock_bounds=True)
        >>> assert fig.interactive_spec() is not None
        """
        norm_frames = [_normalize_keyframe_stop(f, i) for i, f in enumerate(frames)]
        track = {
            "id": str(track_id),
            "frames": norm_frames,
            "easing": str(easing),
            "lock_bounds": bool(lock_bounds),
        }
        self._handle.add_keyframes(json.dumps(track))

        if slider is not None:
            spec = self.interactive_spec() or {}
            existing = next(
                (c for c in spec.get("controls", []) if c.get("id") == slider), None
            )
            if existing is not None:
                existing.setdefault("bindings", []).append(
                    {
                        "kind": "keyframe_track",
                        "track_id": str(track_id),
                        "interpolate": bool(interpolate),
                    }
                )
                self._handle.set_interactive_json(json.dumps(spec))
            elif len(norm_frames) >= 2:
                self.add_slider(
                    slider,
                    norm_frames[0]["at"],
                    norm_frames[-1]["at"],
                    bind_track=track_id,
                    interpolate=interpolate,
                )

        if dropdown is not None:
            spec = self.interactive_spec() or {}
            existing = next(
                (c for c in spec.get("controls", []) if c.get("id") == dropdown), None
            )
            if existing is not None:
                existing.setdefault("bindings", []).append(
                    {
                        "kind": "keyframe_track",
                        "track_id": str(track_id),
                        "interpolate": False,
                    }
                )
                self._handle.set_interactive_json(json.dumps(spec))
        return self

    def link_axes(
        self,
        axes: Iterable[Any],
        *,
        x: bool = True,
        y: bool = True,
        id: str | None = None,
    ) -> Any:
        """Link interactive 2D pan and zoom across subplots on the X and/or Y channels.

        Parameters
        ----------
        axes : iterable of (Axes or int)
            Subplots whose viewports stay synchronized during interactive pan and zoom.
        x, y : bool, default True
            Synchronize horizontal (x-axis) and vertical (y-axis) limits.
        id : str, optional
            Optional identifier for the link group in the interactive spec.

        Returns
        -------
        Figure
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 150)
        >>> fig, axs = plt.subplots(nrows=2, ncols=1)
        >>> axs[0].plot(t, np.sin(t), color="#2563eb")
        >>> axs[1].plot(t, np.cos(t), color="#dc2626")
        >>> fig.link_axes(axs, x=True, y=False)
        >>> assert fig.interactive_spec() is not None
        """
        ids = [_resolve_axes_id(ax) for ax in axes]
        self._handle.link_axes(ids, link_x=bool(x), link_y=bool(y), id=id)
        return self

    def link_cameras(
        self,
        axes: Iterable[Any],
        *,
        sync_distance: bool = True,
        sync_fov: bool = False,
        id: str | None = None,
    ) -> Any:
        """Link interactive 3D or Globe3D camera orbits across 3D subplots.

        Parameters
        ----------
        axes : iterable of (Axes or int)
            3D subplots whose elevation and azimuth angles rotate in lockstep.
        sync_distance, sync_fov : bool
            Synchronize camera zoom distance and field-of-view angle.
        id : str, optional
            Optional identifier for the camera link group.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        ids = [_resolve_axes_id(ax) for ax in axes]
        self._handle.link_cameras(
            ids,
            sync_distance=bool(sync_distance),
            sync_fov=bool(sync_fov),
            id=id,
        )
        return self

    def enable_brush(
        self,
        *,
        axes: Iterable[Any] | None = None,
        mode: str = "box",
        modes: Sequence[str] | None = None,
        linked: bool = True,
        unselected_alpha: float = 0.20,
        highlight_color: str | None = None,
        on_select: Callable[..., Any] | None = None,
        id: str | None = None,
    ) -> Any:
        """Enable a declarative box or lasso data-space selection brush on the figure.

        Parameters
        ----------
        axes : iterable of (Axes or int), optional
            Participating subplots (``None`` enables all 2D axes).
        mode, modes : str / sequence of str
            Default active tool (``'box'``, ``'lasso'``, ``'x'``, ``'y'``) and toolbar list.
        linked, unselected_alpha, highlight_color, on_select, id : Any
            Cross-panel linking, unselected point opacity, highlight color, callback, and brush ID.

        Returns
        -------
        Figure
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(11)
        >>> x = rng.normal(0.0, 1.0, 120)
        >>> y = 0.8 * x + rng.normal(0.0, 0.4, 120)
        >>> fig, axs = plt.subplots(ncols=2)
        >>> axs[0].scatter(x, y, s=16, color="#2563eb")
        >>> axs[1].scatter(y, x ** 2, s=16, color="#0f766e")
        >>> fig.enable_brush(axes=axs, mode="box", linked=True)
        >>> assert fig.interactive_spec() is not None
        """
        ids = [_resolve_axes_id(ax) for ax in axes] if axes is not None else None
        mode_list = [str(m) for m in modes] if modes is not None else None
        self._handle.enable_brush(
            axes_ids=ids,
            modes=mode_list,
            default_mode=str(mode),
            linked=bool(linked),
            unselected_alpha=float(unselected_alpha),
            highlight_color=highlight_color,
            host_callback=on_select is not None,
            id=id,
        )
        if on_select is not None:
            self.on_selection(on_select, brush_id=id or "brush_0")
        return self

    def set_control_dock(self, dock: str) -> Any:
        """Set the preferred UI dock placement for declarative interactive controls.

        Parameters
        ----------
        dock : {'auto', 'bottom', 'top', 'right', 'left'}
            Edge where the control panel docks relative to the figure viewport.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        self._handle.set_control_dock(str(dock))
        return self

    def interactive_spec(self) -> dict[str, Any] | None:
        """Return the figure's declarative ``InteractiveSpec`` dict, or ``None``.

        Returns
        -------
        dict of str to Any or None
            Parsed interactive controls, links, brushes, and keyframes specification.
        """
        return json.loads(self._handle.get_interactive_json())

    def on_control_change(self, control_id: str, callback: Callable[..., Any]) -> Any:
        """Register a host callback invoked when ``control_id`` changes.

        Parameters
        ----------
        control_id, callback : str / callable
            Control identifier and host callback function.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        if not callable(callback):
            raise TypeError("callback must be callable")
        self._control_callbacks.setdefault(str(control_id), []).append(callback)
        return self

    def on_selection(
        self, callback: Callable[..., Any], *, brush_id: str = "brush_0"
    ) -> Any:
        """Register a host callback invoked when a brush selection changes.

        Parameters
        ----------
        callback, brush_id : callable / str
            Host callback function and selection brush identifier (default ``'brush_0'``).

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        if not callable(callback):
            raise TypeError("callback must be callable")
        self._selection_callbacks.setdefault(str(brush_id), []).append(callback)
        return self
