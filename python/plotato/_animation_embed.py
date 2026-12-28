"""Interactive HTML/JS embedding methods for animations."""

from __future__ import annotations

import base64
import html as _html
import json
import uuid
from typing import Any, TYPE_CHECKING

from ._animation_encode import _render_native_handle_to_rgba, _rgba_to_png_b64
from ._animation_runtime import (
    _ANIMATION_RUNTIME_JS,
    AnimationWidget,
    _escape_json_for_script,
    _format_anim_css_dim,
    _scope_svg_ids,
)


if TYPE_CHECKING:
    from ._typing_hosts import _BaseAnimationMixinHost as _MixinBase
else:
    _MixinBase = object


class _BaseAnimationEmbedMixin(_MixinBase):
    """Mixin providing methods for ``_BaseAnimation``."""

    def to_embed_html(
        self,
        *,
        include_js: bool = True,
        fps: float | None = None,
        loop: bool | str = True,
        autoplay: bool = False,
        show_speed: bool = True,
        show_frame_counter: bool = True,
        width: float | str | None = None,
        height: float | str | None = None,
        format: str | None = None,
        dpi: float | None = None,
        fast: bool = True,
    ) -> str:
        """Render a self-contained, collision-free interactive HTML5 frame scrubber fragment.

        Features a smooth range scrubber slider, Play/Pause, Step Back/Forward,
        Loop / Once / Reflect (palindrome) playback mode toggle, speed selector
        (0.25x to 4x), frame/timestamp counter, and focused keyboard shortcuts
        (`Space`, `ArrowLeft`, `ArrowRight`, `Home`, `End`) with zero external
        CDN dependencies.

        Parameters
        ----------
        include_js : bool, default True
            Inline the shared `window.__plotatoInitAnimation` runtime. Set ``False``
            when embedding multiple animations on one page and include
            `plotato.animation_script_tag()` once.
        fps : float, optional
            Playback frames per second (defaults to the animation's configured rate).
        loop : bool or {"loop", "once", "reflect"}, default True
            Initial playback loop mode (`True` -> `"loop"`, `False` -> `"once"`,
            or `"reflect"` for palindrome ping-pong playback).
        autoplay : bool, default False
            Start playing automatically when mounted.
        show_speed : bool, default True
            Display the playback speed selector (`0.25x`–`4x`).
        show_frame_counter : bool, default True
            Display the live frame and elapsed-time readout (for example ``Frame 12 / 60 - 0.40s``).
        width, height : int, float, or CSS length str, optional
            Optional container dimensions (e.g. ``640``, ``"100%"``, ``"480px"``).
        format : {"svg", "png"}, optional
            Frame encoding format. Defaults to crisp vector ``"svg"`` when all frames
            are native Plotato ``Figure`` instances, or ``"png"`` for raster/pixel arrays.
        dpi : float, optional
            Raster DPI used when ``format="png"`` (or fallback to raster).
        fast : bool, default True
            Use fast CPU rasterizer when encoding PNG frames.

        Returns
        -------
        str
            Embeddable HTML ``<div>`` fragment with scoped styles, frame payload, and scrubber controls.
        """
        eff_fps = self._resolve_fps(fps)
        eff_dpi = (
            float(dpi)
            if dpi is not None
            else float(getattr(self, "_default_html_dpi", self.dpi))
        )
        if isinstance(loop, bool):
            loop_mode = "loop" if loop else "once"
        else:
            lm = str(loop).strip().lower()
            if lm not in ("loop", "once", "reflect"):
                raise ValueError(
                    f"loop must be bool or one of 'loop', 'once', 'reflect'; got {loop!r}"
                )
            loop_mode = lm

        fmt_norm: str | None = None
        if format is not None:
            fmt_norm = str(format).strip().lower()
            if fmt_norm not in ("svg", "png"):
                raise ValueError(
                    f"format must be None, 'svg', or 'png'; got {format!r}"
                )

        w_css = _format_anim_css_dim(width, name="width")
        h_css = _format_anim_css_dim(height, name="height")

        uid = uuid.uuid4().hex[:12]
        root_id = f"plotato-anim-{uid}"

        kind, payload = self._collect_frames_once(dpi=eff_dpi, fast=bool(fast))
        use_svg = (fmt_norm == "svg") or (fmt_norm is None and kind == "handles")
        if use_svg and kind != "handles":
            raise ValueError(
                "format='svg' requires all animation frames to be native Plotato Figures"
            )

        frame_strings: list[str] = []
        img_w: int | None = None
        img_h: int | None = None
        if use_svg:
            eff_format = "svg"
            for f_idx, handle in enumerate(payload):
                raw_svg = handle.to_svg()
                frame_strings.append(_scope_svg_ids(raw_svg, f"pa-{uid}-f{f_idx}-"))
        else:
            eff_format = "png"
            if kind == "handles":
                rgba_list = [
                    _render_native_handle_to_rgba(
                        h, dpi=eff_dpi, fast=bool(fast), backend=None
                    )
                    for h in payload
                ]
            else:
                rgba_list = payload
            for arr in rgba_list:
                if img_h is None:
                    img_h, img_w = int(arr.shape[0]), int(arr.shape[1])
                frame_strings.append(f"data:image/png;base64,{_rgba_to_png_b64(arr)}")

        n_frames = len(frame_strings)
        if n_frames == 0:
            raise ValueError("Cannot generate embed HTML animation with 0 frames")

        container_styles: list[str] = []
        if w_css is not None:
            container_styles.append(f"width:{w_css}")
        if h_css is not None:
            container_styles.append(f"max-height:{h_css}")
        style_attr = (
            f' style="{_html.escape(";".join(container_styles), quote=True)}"'
            if container_styles
            else ""
        )

        config_json = _escape_json_for_script(
            json.dumps(
                {
                    "format": eff_format,
                    "frames": frame_strings,
                    "fps": eff_fps,
                    "loop_mode": loop_mode,
                    "autoplay": bool(autoplay),
                    "show_frame_counter": bool(show_frame_counter),
                    "width": img_w,
                    "height": img_h,
                }
            )
        )

        if eff_format == "svg":
            stage_inner = frame_strings[0]
        else:
            wh_attr = (
                f' width="{img_w}" height="{img_h}"'
                if (img_w is not None and img_h is not None)
                else ""
            )
            stage_inner = (
                f'<img data-mp-anim-img="1" src="{frame_strings[0]}"{wh_attr}'
                ' alt="Plotato animation frame" />'
            )

        loop_label = (
            "Loop"
            if loop_mode == "loop"
            else ("Once" if loop_mode == "once" else "Reflect")
        )
        speed_html = (
            '<select class="mp-anim-speed" data-mp-anim-speed="1" aria-label="Playback speed">'
            '<option value="0.25">0.25\u00d7</option>'
            '<option value="0.5">0.5\u00d7</option>'
            '<option value="1" selected>1\u00d7</option>'
            '<option value="2">2\u00d7</option>'
            '<option value="4">4\u00d7</option>'
            "</select>"
            if show_speed
            else ""
        )
        counter_html = (
            f'<span class="mp-anim-counter" data-mp-anim-counter="1">'
            f"Frame 1 / {n_frames} \u00b7 0.00s</span>"
            if show_frame_counter
            else ""
        )
        play_label = "Pause" if autoplay else "Play"
        play_pressed = "true" if autoplay else "false"
        root_id_json = _escape_json_for_script(json.dumps(root_id))

        if include_js:
            script_block = (
                "<script>\n"
                "(function(){if(!window.__plotatoInitAnimation){\n"
                f"{_ANIMATION_RUNTIME_JS.strip()}\n"
                f"}}window.__plotatoInitAnimation({root_id_json});}})();\n"
                "</script>"
            )
        else:
            script_block = (
                "<script>"
                f"(function(id){{if(window.__plotatoInitAnimation){{window.__plotatoInitAnimation(id);}}"
                f"else{{(window.__plotatoAnimQueue=window.__plotatoAnimQueue||[]).push(id);}}}})({root_id_json});"
                "</script>"
            )

        return (
            f'<div class="plotato-anim-embed" id="{root_id}" data-mp-anim-root="1" '
            f'data-mp-anim-format="{eff_format}" data-mp-current-frame="0" tabindex="0"{style_attr}>\n'
            f"<style>\n"
            f"#{root_id} {{\n"
            "  display: inline-flex;\n"
            "  flex-direction: column;\n"
            "  gap: 8px;\n"
            "  padding: 10px;\n"
            "  background: #ffffff;\n"
            "  border: 1px solid #d0d7de;\n"
            "  border-radius: 6px;\n"
            '  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;\n'
            "  color: #1f2328;\n"
            "  max-width: 100%;\n"
            "  box-sizing: border-box;\n"
            "  outline: none;\n"
            "}\n"
            f"#{root_id}:focus-visible {{\n"
            "  border-color: #2b5b84;\n"
            "  box-shadow: 0 0 0 2px rgba(43, 91, 132, 0.25);\n"
            "}\n"
            f"#{root_id} .mp-anim-stage {{\n"
            "  display: flex;\n"
            "  justify-content: center;\n"
            "  align-items: center;\n"
            "  overflow: hidden;\n"
            "  border-radius: 3px;\n"
            "}\n"
            f"#{root_id} .mp-anim-stage svg,\n"
            f"#{root_id} .mp-anim-stage img {{\n"
            "  display: block;\n"
            "  max-width: 100%;\n"
            "  height: auto;\n"
            "}\n"
            f"#{root_id} .mp-anim-controls {{\n"
            "  display: flex;\n"
            "  flex-wrap: wrap;\n"
            "  align-items: center;\n"
            "  gap: 6px;\n"
            "  font-size: 12px;\n"
            "}\n"
            f"#{root_id} .mp-anim-btn {{\n"
            "  appearance: none;\n"
            "  padding: 3px 9px;\n"
            "  border: 1px solid #d0d7de;\n"
            "  background: #f7f8fa;\n"
            "  color: #1f2328;\n"
            "  border-radius: 4px;\n"
            "  cursor: pointer;\n"
            "  font-size: 12px;\n"
            "  font-weight: 500;\n"
            "  line-height: 1.4;\n"
            "}\n"
            f"#{root_id} .mp-anim-btn:hover {{\n"
            "  background: #eef2f6;\n"
            "  border-color: #2b5b84;\n"
            "}\n"
            f"#{root_id} .mp-anim-btn-primary {{\n"
            "  background: #2b5b84;\n"
            "  color: #ffffff;\n"
            "  border-color: #2b5b84;\n"
            "  min-width: 58px;\n"
            "}\n"
            f"#{root_id} .mp-anim-btn-primary:hover {{\n"
            "  background: #224a6b;\n"
            "}\n"
            f"#{root_id} .mp-anim-slider {{\n"
            "  flex: 1 1 140px;\n"
            "  min-width: 90px;\n"
            "  cursor: pointer;\n"
            "  accent-color: #2b5b84;\n"
            "}\n"
            f"#{root_id} .mp-anim-speed {{\n"
            "  padding: 2px 6px;\n"
            "  border: 1px solid #d0d7de;\n"
            "  border-radius: 4px;\n"
            "  background: #ffffff;\n"
            "  color: #1f2328;\n"
            "  font-size: 12px;\n"
            "}\n"
            f"#{root_id} .mp-anim-counter {{\n"
            "  font-variant-numeric: tabular-nums;\n"
            "  font-size: 11px;\n"
            "  color: #4b5563;\n"
            "  white-space: nowrap;\n"
            "}\n"
            "</style>\n"
            f'<div class="mp-anim-stage" data-mp-anim-stage="1">{stage_inner}</div>\n'
            '<div class="mp-anim-controls">\n'
            f'  <button type="button" class="mp-anim-btn mp-anim-btn-primary" data-mp-anim-action="play" aria-pressed="{play_pressed}">{play_label}</button>\n'
            '  <button type="button" class="mp-anim-btn" data-mp-anim-action="prev" aria-label="Previous frame" title="Step back (\u2190)">\u25c0</button>\n'
            '  <button type="button" class="mp-anim-btn" data-mp-anim-action="next" aria-label="Next frame" title="Step forward (\u2192)">\u25b6</button>\n'
            f'  <input type="range" class="mp-anim-slider" data-mp-anim-slider="1" min="0" max="{n_frames - 1}" value="0" aria-label="Frame scrubber" />\n'
            f'  <button type="button" class="mp-anim-btn" data-mp-anim-action="loop-mode" data-mp-loop-mode="{loop_mode}" title="Cycle loop mode (Loop / Once / Reflect)">{loop_label}</button>\n'
            f"  {speed_html}\n"
            f"  {counter_html}\n"
            "</div>\n"
            f'<script type="application/json" id="{root_id}-data">{config_json}</script>\n'
            f"{script_block}\n"
            "</div>\n"
        )

    def to_jshtml(
        self,
        *,
        fps: float | None = None,
        loop: bool | str = True,
        autoplay: bool = False,
        show_speed: bool = True,
        show_frame_counter: bool = True,
        width: float | str | None = None,
        height: float | str | None = None,
        format: str | None = None,
        dpi: float | None = None,
        fast: bool = True,
        include_js: bool = True,
    ) -> str:
        """Matplotlib-compatible alias returning the interactive HTML5 frame scrubber player.

        Parameters
        ----------
        fps : float, optional
            Playback frames per second (defaults to the animation's configured rate).
        loop : bool or {'loop', 'once', 'reflect'}, default True
            Initial playback loop mode (``True`` -> ``"loop"``, ``False`` -> ``"once"``,
            or ``"reflect"`` for palindrome ping-pong playback).
        autoplay : bool, default False
            Start playing automatically when mounted in the browser.
        show_speed : bool, default True
            Show the playback speed selector dropdown (``0.25x`` to ``4x``).
        show_frame_counter : bool, default True
            Show the frame index and elapsed-time readout.
        width, height : int, float, or CSS length str, optional
            Optional player container width and maximum height.
        format : {'svg', 'png'}, optional
            Frame encoding format (defaults to ``"svg"`` for native figures, ``"png"`` for rasters).
        dpi : float, optional
            Raster resolution in dots per inch when encoding PNG frames.
        fast : bool, default True
            Use the fast CPU rasterizer when encoding PNG frames.
        include_js : bool, default True
            Inline Plotato's shared animation player JavaScript runtime.

        Returns
        -------
        str
            Embeddable HTML5 interactive animation player fragment.
        """
        return self.to_embed_html(
            include_js=include_js,
            fps=fps,
            loop=loop,
            autoplay=autoplay,
            show_speed=show_speed,
            show_frame_counter=show_frame_counter,
            width=width,
            height=height,
            format=format,
            dpi=dpi,
            fast=fast,
        )

    def to_widget(self, **kwargs: Any) -> AnimationWidget:
        """Return a displayable interactive frame scrubber widget for Jupyter/Marimo.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded directly to :meth:`to_embed_html` (such as
            ``fps``, ``loop``, ``autoplay``, ``format``, ``width``, and ``dpi``).

        Returns
        -------
        AnimationWidget
            Rich-display wrapper implementing ``_repr_html_()``.
        """
        return AnimationWidget(self.to_embed_html(**kwargs))

    def _repr_html_(self) -> str:
        """Return an inline base64 APNG preview `<img>` for Jupyter notebooks."""
        eff_dpi = float(getattr(self, "_default_html_dpi", self.dpi))
        apng_bytes = self.to_apng_bytes(dpi=eff_dpi)
        b64 = base64.b64encode(apng_bytes).decode("ascii")
        return (
            f'<img src="data:image/apng;base64,{b64}" '
            'alt="Plotato animation" '
            'style="max-width:100%;height:auto;display:block;" />'
        )
