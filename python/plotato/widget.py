"""Optional bidirectional Jupyter `anywidget` integration for Plotato.

Requires `anywidget` and `traitlets` only when instantiating `PlotatoWidget` in
a live Jupyter kernel (`pip install anywidget`). Importing this module has zero
external dependencies.
"""

from __future__ import annotations

import base64
import html as _html
import json
import logging
import math
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ._plotato import embed_html_runtime_js as _embed_html_runtime_js

_logger = logging.getLogger(__name__)

try:
    import anywidget as _anywidget
    import traitlets as _traitlets

    HAS_ANYWIDGET: bool = True
except ImportError:  # pragma: no cover - depends on optional environment packages
    _anywidget = None  # type: ignore[assignment]
    _traitlets = None  # type: ignore[assignment]
    HAS_ANYWIDGET = False


_UNSET: object = object()

_SAFE_CSS_DIM_RE = re.compile(
    r"^(?:auto|inherit|initial|fit-content|max-content|min-content|"
    r"\d+(?:\.\d+)?(?:px|%|em|rem|vw|vh|vmin|vmax|pt|pc|cm|mm|in|ch|ex))$",
    re.IGNORECASE,
)

_NON_JSON_SCRIPT_RE = re.compile(
    r"<script(?![^>]*\btype\s*=\s*[\"']application/json[\"'])[^>]*>.*?</script>",
    re.IGNORECASE | re.DOTALL,
)


def _build_esm() -> str:
    runtime_js = _embed_html_runtime_js().strip()
    return f"""\
// Trusted Plotato embed runtime bundled directly in ESM (zero arbitrary script replay).
if (typeof window !== "undefined" && !window.__plotatoInitEmbed) {{
{runtime_js}
}}

let __plotatoWidgetViewSeq = 0;
let __plotatoWidgetEventSeq = 0;

function scopeFragmentIds(container, viewPrefix) {{
  const idMap = new Map();
  const idEls = container.querySelectorAll("[id]");
  for (const node of idEls) {{
    const oldId = node.getAttribute("id");
    if (!oldId || oldId.startsWith(viewPrefix)) continue;
    const newId = viewPrefix + oldId;
    idMap.set(oldId, newId);
    node.setAttribute("id", newId);
  }}
  if (idMap.size === 0) return;

  const urlAttrs = ["clip-path", "fill", "stroke", "mask", "filter", "marker-start", "marker-mid", "marker-end"];
  const allEls = container.querySelectorAll("*");
  for (const node of allEls) {{
    for (const attr of urlAttrs) {{
      const val = node.getAttribute(attr);
      if (val && val.startsWith("url(#") && val.endsWith(")")) {{
        const inner = val.slice(5, -1);
        if (idMap.has(inner)) {{
          node.setAttribute(attr, "url(#" + idMap.get(inner) + ")");
        }}
      }}
    }}
    for (const hrefAttr of ["href", "xlink:href"]) {{
      const hv = node.getAttribute(hrefAttr);
      if (hv && hv.startsWith("#")) {{
        const inner = hv.slice(1);
        if (idMap.has(inner)) {{
          node.setAttribute(hrefAttr, "#" + idMap.get(inner));
        }}
      }}
    }}
  }}

  const styles = container.querySelectorAll("style");
  for (const st of styles) {{
    let css = st.textContent || "";
    for (const [oldId, newId] of idMap.entries()) {{
      if (css.indexOf("#" + oldId) !== -1) {{
        css = css.split("#" + oldId).join("#" + newId);
      }}
    }}
    st.textContent = css;
  }}
}}

export function render({{ model, el }}) {{
  const viewId = "pv-" + (++__plotatoWidgetViewSeq) + "-" + Math.random().toString(36).slice(2, 7);
  const viewPrefix = viewId + "-";
  const container = document.createElement("div");
  container.className = "plotato-anywidget-root";
  el.appendChild(container);

  let activeDisposers = [];
  let lastAppliedPatchSeq = 0;

  const disposeCurrent = () => {{
    for (let i = 0; i < activeDisposers.length; i++) {{
      try {{ activeDisposers[i](); }} catch (_) {{}}
    }}
    activeDisposers = [];
  }};

  const captureEmbedStates = () => {{
    const states = [];
    const roots = container.querySelectorAll(".plotato-embed");
    for (const rootEl of roots) {{
      if (typeof rootEl.__plotatoGetState === "function") {{
        try {{ states.push(rootEl.__plotatoGetState()); }} catch (_) {{ states.push(null); }}
      }} else {{
        states.push(null);
      }}
    }}
    return states;
  }};

  const applyHtml = (preserveViewState = false) => {{
    const prevStates = preserveViewState ? captureEmbedStates() : [];
    disposeCurrent();
    container.innerHTML = model.get("html") || "";
    // Defense-in-depth: strip any executable <script> tags (only application/json data blocks stay).
    const scripts = Array.from(container.querySelectorAll("script"));
    for (const sc of scripts) {{
      const t = (sc.getAttribute("type") || "").trim().toLowerCase();
      if (t !== "application/json" && sc.parentNode) {{
        sc.parentNode.removeChild(sc);
      }}
    }}
    scopeFragmentIds(container, viewPrefix);
    if (typeof window !== "undefined" && typeof window.__plotatoInitEmbed === "function") {{
      const roots = container.querySelectorAll(".plotato-embed");
      let idx = 0;
      for (const rootEl of roots) {{
        const disposeFn = window.__plotatoInitEmbed(rootEl);
        if (typeof disposeFn === "function") {{
          activeDisposers.push(disposeFn);
        }} else if (typeof rootEl.__plotatoDispose === "function") {{
          activeDisposers.push(rootEl.__plotatoDispose);
        }}
        if (preserveViewState && prevStates[idx] && typeof rootEl.__plotatoRestoreState === "function") {{
          try {{ rootEl.__plotatoRestoreState(prevStates[idx]); }} catch (_) {{}}
        }}
        idx++;
      }}
    }}
  }};

  const onHtmlChange = () => {{
    const patchInfo = model.get("last_patch") || {{}};
    const nextSeq = typeof patchInfo.seq === "number" ? patchInfo.seq : 0;
    const isIncremental = nextSeq > lastAppliedPatchSeq;
    if (isIncremental) lastAppliedPatchSeq = nextSeq;
    applyHtml(isIncremental);
  }};

  const onSelection = (ev) => {{
    const detail = (ev && ev.detail) || {{}};
    const pts = Array.isArray(detail.points) ? detail.points : [];
    model.set("selected_points", pts);
    model.set("selection_event", detail);
    model.set("_event", {{ view: viewId, seq: ++__plotatoWidgetEventSeq, type: "selection", detail }});
    model.save_changes();
  }};

  const onSelect = (ev) => {{
    const detail = (ev && ev.detail) || {{}};
    if (detail._from_selection) return;
    const pts = Array.isArray(detail.points) ? detail.points : [];
    model.set("selected_points", pts);
    model.set("_event", {{ view: viewId, seq: ++__plotatoWidgetEventSeq, type: "select", detail }});
    model.save_changes();
  }};

  const onZoom = (ev) => {{
    const detail = (ev && ev.detail) || {{}};
    const axKey = String(detail.axes_id != null ? detail.axes_id : 0);
    const nextXlim = Object.assign({{}}, model.get("xlim") || {{}});
    const nextYlim = Object.assign({{}}, model.get("ylim") || {{}});
    if (Array.isArray(detail.xlim)) nextXlim[axKey] = detail.xlim;
    if (Array.isArray(detail.ylim)) nextYlim[axKey] = detail.ylim;
    model.set("xlim", nextXlim);
    model.set("ylim", nextYlim);
    model.set("_event", {{
      view: viewId,
      seq: ++__plotatoWidgetEventSeq,
      type: "zoom",
      detail: Object.assign({{}}, detail, {{ xlim: nextXlim, ylim: nextYlim }}),
    }});
    model.save_changes();
  }};

  const onClick = (ev) => {{
    const detail = (ev && ev.detail) || {{}};
    model.set("click_event", detail);
    model.set("_event", {{ view: viewId, seq: ++__plotatoWidgetEventSeq, type: "click", detail }});
    model.save_changes();
  }};

  const onCamera3d = (ev) => {{
    const detail = (ev && ev.detail) || {{}};
    const axKey = String(detail.axes_id != null ? detail.axes_id : 0);
    const nextCam = Object.assign({{}}, model.get("camera_3d") || {{}});
    nextCam[axKey] = {{
      elev: detail.elev,
      azim: detail.azim,
      dist: detail.dist,
      zoom: detail.zoom,
    }};
    model.set("camera_3d", nextCam);
    model.set("_event", {{ view: viewId, seq: ++__plotatoWidgetEventSeq, type: "camera3d", detail: nextCam }});
    model.save_changes();
  }};

  const onControl = (ev) => {{
    const detail = (ev && ev.detail) || {{}};
    const nextValues = Object.assign({{}}, model.get("control_values") || {{}}, detail.state || {{}});
    if (detail.control_id != null) {{
      nextValues[String(detail.control_id)] = detail.value;
    }}
    model.set("control_values", nextValues);
    model.set("control_event", detail);
    model.set("_event", {{ view: viewId, seq: ++__plotatoWidgetEventSeq, type: "control", detail }});
    model.save_changes();
  }};

  const onControlCmd = () => {{
    const cmd = model.get("_control_cmd") || {{}};
    if (!cmd || cmd.control_id == null) return;
    const roots = container.querySelectorAll(".plotato-embed");
    for (const rootEl of roots) {{
      if (typeof rootEl.__plotatoSetControl === "function") {{
        try {{
          rootEl.__plotatoSetControl(String(cmd.control_id), cmd.value, {{ emit: false, syncUi: true }});
        }} catch (_) {{}}
      }}
    }}
  }};

  container.addEventListener("plotato:selection", onSelection);
  container.addEventListener("plotato:select", onSelect);
  container.addEventListener("plotato:zoom", onZoom);
  container.addEventListener("plotato:click", onClick);
  container.addEventListener("plotato:camera3d", onCamera3d);
  if (el && typeof el.addEventListener === "function") {{
    el.addEventListener("plotato:control", onControl);
  }}
  model.on("change:html", onHtmlChange);
  model.on("change:_control_cmd", onControlCmd);

  const initPatch = model.get("last_patch") || {{}};
  if (typeof initPatch.seq === "number") lastAppliedPatchSeq = initPatch.seq;
  applyHtml(false);

  return () => {{
    disposeCurrent();
    container.removeEventListener("plotato:selection", onSelection);
    container.removeEventListener("plotato:select", onSelect);
    container.removeEventListener("plotato:zoom", onZoom);
    container.removeEventListener("plotato:click", onClick);
    container.removeEventListener("plotato:camera3d", onCamera3d);
    if (el && typeof el.removeEventListener === "function") {{
      el.removeEventListener("plotato:control", onControl);
    }}
    if (typeof model.off === "function") {{
      model.off("change:html", onHtmlChange);
      model.off("change:_control_cmd", onControlCmd);
    }}
    container.innerHTML = "";
    if (container.parentNode) {{
      container.parentNode.removeChild(container);
    }}
  }};
}}

export default {{ render }};
"""


_ESM: str = _build_esm()

_CSS: str = """\
.plotato-anywidget-root {
  display: block;
  width: 100%;
  box-sizing: border-box;
  background: transparent;
  color: inherit;
}
.plotato-anywidget-root .plotato-widget-static img {
  display: block;
  max-width: 100%;
  height: auto;
}
"""


def _format_css_dim(
    value: int | float | str | None, *, name: str = "dimension"
) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Invalid CSS {name}: boolean values are not allowed")
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval) or fval <= 0:
            raise ValueError(
                f"Invalid CSS {name}: must be positive and finite, got {value!r}"
            )
        return f"{fval:g}px"
    s = str(value).strip()
    if not s:
        return None
    if not _SAFE_CSS_DIM_RE.match(s):
        raise ValueError(
            f"Invalid CSS {name} {value!r}; expected a positive number or safe CSS length "
            "(e.g. '600px', '100%', '40rem', 'auto')"
        )
    return s


def render_widget_html(
    fig: Any,
    *,
    width: int | float | str | None = None,
    height: int | float | str | None = None,
    dpi: float = 144,
    interactive: bool = True,
    linked_brush: bool = False,
    facecolor: str | None = None,
) -> str:
    """Render a Plotato `Figure` into trusted HTML suitable for `PlotatoWidget`.

    With ``facecolor=None`` (default) the interactive embed uses the adaptive host
    theme (transparent outer background, host-aware chrome and toolbar) unless the
    figure has an explicit facecolor or a dark/tinted theme. Pass a color (e.g.
    ``"white"``) to force an opaque stage background.

    Parameters
    ----------
    fig : Figure
        Plotato ``Figure`` instance (or compatible object exposing
        ``to_embed_html()`` and ``to_png()``) to serialize into widget HTML.
    width : int, float, str, or None, optional
        Optional CSS width for the widget container (positive pixel count or
        validated CSS length such as ``"640px"`` or ``"100%"``).
    height : int, float, str, or None, optional
        Optional CSS height for the widget container (positive pixel count or
        validated CSS length such as ``"420px"``).
    dpi : float, default 144
        Rasterization DPI used when ``interactive=False`` to produce the static
        embedded PNG fallback.
    interactive : bool, default True
        When ``True``, emit the interactive Plotato SVG/JSON embed fragment;
        when ``False``, emit a static base64-encoded PNG ``<img>`` block.
    linked_brush : bool, default False
        When ``True``, enable cross-axes linked brushing metadata in the
        interactive embed payload.
    facecolor : str or None, optional
        Optional stage background color override (e.g. ``"white"``); ``None``
        preserves the adaptive transparent host theme.

    Returns
    -------
    str
        Sanitized HTML fragment ready to inject into a ``PlotatoWidget``
        container (stripped of executable inline ``<script>`` tags).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.widget import render_widget_html
    >>> x = np.linspace(0.0, 2.0 * np.pi, 40)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, np.sin(x), label="Sine wave")
    >>> ax.format(xlabel=r"Angle ($\\theta$)", ylabel="Amplitude ($y$)")
    >>> html_frag = render_widget_html(fig, width="600px", interactive=True)
    >>> assert "plotato-embed" in html_frag
    """
    style_parts: list[str] = []
    w_css = _format_css_dim(width, name="width")
    h_css = _format_css_dim(height, name="height")
    if w_css is not None:
        style_parts.append(f"width:{w_css};max-width:100%")
    if h_css is not None:
        style_parts.append(f"height:{h_css};overflow:auto")

    if interactive:
        # Omit inline JS runtime and strip bootstrap <script>; the widget ESM runs the trusted runtime.
        raw_embed = fig.to_embed_html(
            include_js=False,
            facecolor=facecolor,
            linked_brush=bool(linked_brush),
        )
        inner = _NON_JSON_SCRIPT_RE.sub("", raw_embed)
    else:
        png_bytes = fig.to_png(dpi=float(dpi))
        b64 = base64.b64encode(png_bytes).decode("ascii")
        img_style = []
        if w_css is not None:
            img_style.append(f"width:{w_css}")
        if h_css is not None:
            img_style.append(f"height:{h_css}")
        style_attr = (
            f' style="{_html.escape(";".join(img_style), quote=True)}"'
            if img_style
            else ""
        )
        inner = (
            '<div class="plotato-widget-static">'
            f'<img src="data:image/png;base64,{b64}" alt="Plotato figure"{style_attr} />'
            "</div>"
        )

    if style_parts:
        escaped_style = _html.escape(";".join(style_parts), quote=True)
        return (
            f'<div class="plotato-widget-frame" style="{escaped_style}">{inner}</div>'
        )
    return inner


def _extract_initial_control_values(fig: Any | None) -> dict[str, Any]:
    if fig is None or not callable(getattr(fig, "interactive_spec", None)):
        return {}
    try:
        inter = fig.interactive_spec()
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return {}
    if not isinstance(inter, dict):
        return {}
    out: dict[str, Any] = {}
    for ctrl in inter.get("controls", ()):
        if not isinstance(ctrl, dict):
            continue
        cid = ctrl.get("id")
        if not cid:
            continue
        kind = ctrl.get("kind")
        if kind == "dropdown":
            out[str(cid)] = ctrl.get("selected")
        else:
            out[str(cid)] = ctrl.get("value")
    return out


class _PlotatoWidgetMixin:
    """Shared Python callback, state-dispatch, and in-place update protocol for Plotato widgets."""

    _esm: str = _ESM
    _css: str = _CSS

    def _init_widget_state(
        self,
        *,
        fig: Any | None = None,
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
        self._select_callbacks: list[Callable[..., Any]] = []
        self._selection_callbacks: list[Callable[..., Any]] = []
        self._zoom_callbacks: list[Callable[..., Any]] = []
        self._click_callbacks: list[Callable[..., Any]] = []
        self._camera_callbacks: list[Callable[..., Any]] = []
        self._control_callbacks: dict[str, list[Callable[..., Any]]] = {}
        self._control_cmd_seq: int = 0
        self._resetting_state: bool = False
        self._in_sync_batch: bool = False
        self._last_seen_seq_by_view: dict[str, int] = {}
        self._patch_counter: int = 0

    def _wire_figure_callbacks(self, fig: Any | None) -> None:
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
        bucket: list[Callable[..., Any]],
        callback: Callable[..., Any],
        remove: bool = False,
    ) -> Callable[..., Any]:
        if not callable(callback):
            raise TypeError(f"callback must be callable, got {type(callback).__name__}")
        if remove:
            if callback in bucket:
                bucket.remove(callback)
        elif callback not in bucket:
            bucket.append(callback)
        return callback

    def on_select(
        self, callback: Callable[..., Any], *, remove: bool = False
    ) -> Callable[..., Any]:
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
        self, callback: Callable[..., Any], *, remove: bool = False
    ) -> Callable[..., Any]:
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
        self, callback: Callable[..., Any], *, remove: bool = False
    ) -> Callable[..., Any]:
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
        self, callback: Callable[..., Any], *, remove: bool = False
    ) -> Callable[..., Any]:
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
        self, callback: Callable[..., Any], *, remove: bool = False
    ) -> Callable[..., Any]:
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
        callback: Callable[..., Any],
        *,
        remove: bool = False,
    ) -> Callable[..., Any]:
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

    def set_control(self, control_id: str, value: Any) -> Any:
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
        bucket: list[Callable[..., Any]],
        payload: Any,
        event_label: str,
    ) -> None:
        for cb in list(bucket):
            try:
                cb(payload)
            except Exception as exc:
                _logger.exception("PlotatoWidget %s callback failed", event_label)
                warnings.warn(
                    f"PlotatoWidget {event_label} callback raised {type(exc).__name__}: {exc}",
                    RuntimeWarning,
                    stacklevel=3,
                )

    def _fire_select(self, points: list[dict[str, Any]]) -> None:
        self._invoke_callbacks(self._select_callbacks, list(points), "on_select")

    def _fire_selection(self, event: dict[str, Any]) -> None:
        self._invoke_callbacks(self._selection_callbacks, dict(event), "on_selection")

    def _fire_zoom(self, xlim: dict[str, Any], ylim: dict[str, Any]) -> None:
        payload = {"xlim": dict(xlim), "ylim": dict(ylim)}
        self._invoke_callbacks(self._zoom_callbacks, payload, "on_zoom")

    def _fire_click(self, event: dict[str, Any]) -> None:
        self._invoke_callbacks(self._click_callbacks, dict(event), "on_click")

    def _fire_camera(self, camera_3d: dict[str, Any]) -> None:
        self._invoke_callbacks(
            self._camera_callbacks, dict(camera_3d), "on_camera_change"
        )

    def _fire_control(self, event: dict[str, Any]) -> None:
        cid = event.get("control_id")
        if cid is not None:
            bucket = self._control_callbacks.get(str(cid), [])
            if bucket:
                self._invoke_callbacks(bucket, event.get("value"), "on_control_change")
        wildcard = self._control_callbacks.get("*", [])
        if wildcard:
            self._invoke_callbacks(wildcard, dict(event), "on_control_change")

    def _dispatch_sequenced_event(self, ev: dict[str, Any]) -> None:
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

    def update(
        self,
        fig: Any,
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
            facecolor=self._facecolor,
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
        patch: str | Sequence[Mapping[str, Any]],
    ) -> Any:
        """Atomically apply an RFC 6902 JSON Patch to the widget's figure and refresh
        the rendered output incrementally without tearing down the DOM container or
        losing zoom/selection listeners.

        Parameters
        ----------
        patch : str or Sequence[Mapping[str, Any]]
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
            facecolor=self._facecolor,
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
        x: Any | None = None,
        y: Any | None = None,
        z: Any | None = None,
    ) -> Any:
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
            facecolor=self._facecolor,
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


class HeadlessPlotatoWidget(_PlotatoWidgetMixin):
    """Lightweight dependency-free widget model implementing the exact `PlotatoWidget`
    Python callback & event-dispatch protocol when `anywidget` is not installed."""

    HAS_ANYWIDGET: bool = HAS_ANYWIDGET

    def __init__(
        self,
        fig: Any | None = None,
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
        self.selected_points: list[dict[str, Any]] = []
        self.selection_event: dict[str, Any] = {}
        self.last_patch: dict[str, Any] = {}
        self.patch_seq: int = 0
        self.xlim: dict[str, list[float]] = {}
        self.ylim: dict[str, list[float]] = {}
        self.camera_3d: dict[str, dict[str, Any]] = {}
        self.click_event: dict[str, Any] = {}
        self.control_values: dict[str, Any] = _extract_initial_control_values(fig)
        self.control_event: dict[str, Any] = {}
        self._control_cmd: dict[str, Any] = {}
        self._event: dict[str, Any] = {}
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
            fig: Any | None = None,
            *,
            width: int | float | str | None = None,
            height: int | float | str | None = None,
            dpi: float = 144,
            interactive: bool = True,
            linked_brush: bool = False,
            facecolor: str | None = None,
            **kwargs: Any,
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

        def _on_lim_change(self, _change: Any) -> None:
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
            fig: Any | None = None,
            *,
            width: int | float | str | None = None,
            height: int | float | str | None = None,
            dpi: float = 144,
            interactive: bool = True,
            linked_brush: bool = False,
            facecolor: str | None = None,
            **kwargs: Any,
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
