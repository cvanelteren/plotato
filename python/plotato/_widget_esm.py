"""Anywidget ESM frontend bundle and widget HTML rendering helpers."""

from __future__ import annotations

import base64
import html as _html
import logging
import math
import re
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost
    from .figure import Figure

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
    fig: Figure,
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


def _extract_initial_control_values(
    fig: Figure | _FigureMixinHost | None,
) -> dict[str, Any]:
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
