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
    key = scale.strip().lower()
    if key == "linear":
        return "Linear"
    if key in ("log", "log10"):
        return {"Log": {"base": 10.0}}
    if key == "log2":
        return {"Log": {"base": 2.0}}
    if key in ("ln", "loge"):
        import math

        return {"Log": {"base": math.e}}
    if key == "symlog":
        return {"SymLog": {"linthresh": 1.0, "base": 10.0, "linscale": 1.0}}
    if key == "logit":
        return {"Logit": {"nonpositive": "Mask"}}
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
    if frame.get("key") is not None:
        out["key"] = str(frame["key"])
    if frame.get("label") is not None:
        out["label"] = str(frame["label"])
    if "series_deltas" in frame and frame["series_deltas"]:
        s_deltas = []
        for sd in frame["series_deltas"]:
            entry: dict[str, Any] = {
                "axes_id": _resolve_axes_id(sd.get("axes_id", sd.get("ax", 0))),
                "series_index": int(sd.get("series_index", 0)),
            }
            for vec_key in ("x", "y", "z", "sizes", "c_values", "heights"):
                if sd.get(vec_key) is not None:
                    entry[vec_key] = _to_float_list(sd[vec_key])
            if sd.get("alpha") is not None:
                entry["alpha"] = float(sd["alpha"])
            s_deltas.append(entry)
        out["series_deltas"] = s_deltas
    if "axes_deltas" in frame and frame["axes_deltas"]:
        a_deltas = []
        for ad in frame["axes_deltas"]:
            entry = {"axes_id": _resolve_axes_id(ad.get("axes_id", ad.get("ax", 0)))}
            if ad.get("xlim") is not None:
                lo, hi = ad["xlim"]
                entry["xlim"] = [float(lo), float(hi)]
            if ad.get("ylim") is not None:
                lo, hi = ad["ylim"]
                entry["ylim"] = [float(lo), float(hi)]
            if ad.get("title") is not None:
                entry["title"] = str(ad["title"])
            if ad.get("camera") is not None:
                entry["camera"] = _normalize_camera_dict(ad["camera"])
            a_deltas.append(entry)
        out["axes_deltas"] = a_deltas
    if "patch" in frame and frame["patch"]:
        out["patch"] = list(frame["patch"])
    return out


class _FigureInteractiveMixin:
    """Declarative interactive controls, links, selection brushes, and keyframes on `Figure`."""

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
        """Add a declarative slider control (with optional playback transport and callback)."""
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
        """Add a declarative boolean toggle control with optional scale/visibility/grid bindings."""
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
        """Add a declarative dropdown selector control with optional camera or keyframe bindings."""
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
        """Register a precomputed keyframe track and optionally bind it to a slider or dropdown."""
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
                vmin = norm_frames[0]["at"]
                vmax = norm_frames[-1]["at"]
                self.add_slider(
                    slider,
                    vmin,
                    vmax,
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
        """Link interactive 2D pan/zoom across subplots on the X and/or Y channels."""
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
        """Link interactive 3D / Globe3D camera orbits across 3D subplots."""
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
        """Enable a declarative box/lasso data-space selection brush on the figure."""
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
            brush_key = id or "brush_0"
            self.on_selection(on_select, brush_id=brush_key)
        return self

    def set_control_dock(self, dock: str) -> Any:
        """Set the preferred dock placement (`'auto'`, `'bottom'`, `'top'`, `'right'`, `'left'`)."""
        self._handle.set_control_dock(str(dock))
        return self

    def interactive_spec(self) -> dict[str, Any] | None:
        """Return the figure's declarative `InteractiveSpec` dictionary, or `None` if unset."""
        raw = self._handle.get_interactive_json()
        return json.loads(raw)

    def on_control_change(self, control_id: str, callback: Callable[..., Any]) -> Any:
        """Register a host callback invoked when `control_id` changes in live sessions."""
        if not callable(callback):
            raise TypeError("callback must be callable")
        self._control_callbacks.setdefault(str(control_id), []).append(callback)
        return self

    def on_selection(
        self, callback: Callable[..., Any], *, brush_id: str = "brush_0"
    ) -> Any:
        """Register a host callback invoked when a brush selection changes in live sessions."""
        if not callable(callback):
            raise TypeError("callback must be callable")
        self._selection_callbacks.setdefault(str(brush_id), []).append(callback)
        return self
