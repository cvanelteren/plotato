"""SVG, HTML, RGBA, JSON, PNG, and PDF compositing helpers for external Matplotlib slots."""

from __future__ import annotations

import io
import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np
from PIL import Image

from ._external_capture import ExternalSlotPayload, _slot_box_pt


def composite_svg(
    base_svg: str,
    slots: dict[int, ExternalSlotPayload],
    layout_json_str: str,
) -> str:
    """Inject external slot nested ``<svg>`` elements into Plotato's SVG output.

    Parameters
    ----------
    base_svg : str
        Base vector SVG string rendered by Plotato.
    slots : dict of int to ExternalSlotPayload
        Mapping of native axes IDs to captured external Matplotlib payloads.
    layout_json_str : str
        Solved figure layout JSON string used to position each slot in points.

    Returns
    -------
    str
        Composited SVG document string containing all nested external slots.
    """
    if not slots:
        return base_svg
    layout = json.loads(layout_json_str)
    snippets: list[str] = []
    for axes_id, payload in slots.items():
        x_pt, y_pt, w_pt, h_pt = _slot_box_pt(layout, axes_id, payload.box_mode)
        snippets.append(payload.to_nested_svg(x_pt, y_pt, w_pt, h_pt))
    close_idx = base_svg.rfind("</svg>")
    if close_idx == -1:
        return base_svg
    return (
        base_svg[:close_idx] + "\n" + "\n".join(snippets) + "\n" + base_svg[close_idx:]
    )


_SVG_TOKEN_RE = re.compile(r"<(/?)svg\b([^>]*)>", re.IGNORECASE)
_FIGURE_SVG_OPEN_RE = re.compile(r"<svg\b[^>]*\bdata-mp-svg\s*=", re.IGNORECASE)
_MP_STAGE_RE = re.compile(
    r"<div\b[^>]*(?:\bdata-mp-stage\s*=|\bclass\s*=\s*['\"][^'\"]*\bmp-stage\b)",
    re.IGNORECASE,
)


def _find_matching_svg_close(html: str, start_idx: int) -> int:
    """Return the index of the matching `</svg>` for the `<svg>` starting at `start_idx`."""
    depth = 0
    for match in _SVG_TOKEN_RE.finditer(html, start_idx):
        is_close = bool(match.group(1))
        attrs = match.group(2)
        if is_close:
            depth -= 1
            if depth == 0:
                return match.start()
        else:
            if not attrs.rstrip().endswith("/"):
                depth += 1
    return -1


def _find_figure_svg_close_idx(html: str) -> int:
    """Locate the closing `</svg>` of Plotato's figure SVG rather than preceding icon/badge SVGs."""
    fig_match = _FIGURE_SVG_OPEN_RE.search(html)
    if fig_match is not None:
        idx = _find_matching_svg_close(html, fig_match.start())
        if idx != -1:
            return idx

    stage_match = _MP_STAGE_RE.search(html)
    if stage_match is not None:
        for tok in _SVG_TOKEN_RE.finditer(html, stage_match.end()):
            if not tok.group(1) and not tok.group(2).rstrip().endswith("/"):
                idx = _find_matching_svg_close(html, tok.start())
                if idx != -1:
                    return idx
                break

    # Generic HTML fallback: scan top-level `<svg>...</svg>` blocks and pick the
    # largest block (with `viewBox` preferred), skipping preceding small icons/badges.
    top_blocks: list[tuple[bool, int, int]] = []
    depth = 0
    cur_start = -1
    cur_has_viewbox = False
    for match in _SVG_TOKEN_RE.finditer(html):
        is_close = bool(match.group(1))
        attrs = match.group(2)
        if not is_close:
            if attrs.rstrip().endswith("/"):
                continue
            if depth == 0:
                cur_start = match.start()
                cur_has_viewbox = "viewbox" in attrs.lower()
            depth += 1
        elif depth > 0:
            depth -= 1
            if depth == 0 and cur_start != -1:
                top_blocks.append(
                    (cur_has_viewbox, match.start() - cur_start, match.start())
                )
                cur_start = -1
    if top_blocks:
        top_blocks.sort(key=lambda item: (item[0], item[1], item[2]))
        return top_blocks[-1][2]
    return html.rfind("</svg>")


def composite_html(
    base_html: str,
    slots: dict[int, ExternalSlotPayload],
    layout_json_str: str,
) -> str:
    """Inject external slot nested ``<svg>`` elements into Plotato's interactive HTML output.

    Parameters
    ----------
    base_html : str
        Interactive HTML document or embed fragment rendered by Plotato.
    slots : dict of int to ExternalSlotPayload
        Mapping of native axes IDs to captured external Matplotlib payloads.
    layout_json_str : str
        Solved figure layout JSON string used to position each slot in points.

    Returns
    -------
    str
        HTML string with nested external ``<svg>`` layers injected inside the figure SVG.
    """
    if not slots:
        return base_html
    layout = json.loads(layout_json_str)
    snippets: list[str] = []
    for axes_id, payload in slots.items():
        x_pt, y_pt, w_pt, h_pt = _slot_box_pt(layout, axes_id, payload.box_mode)
        snippets.append(payload.to_nested_svg(x_pt, y_pt, w_pt, h_pt))
    close_idx = _find_figure_svg_close_idx(base_html)
    if close_idx == -1:
        return base_html
    return (
        base_html[:close_idx]
        + "\n"
        + "\n".join(snippets)
        + "\n"
        + base_html[close_idx:]
    )


def composite_rgba(
    base_rgba: np.ndarray,
    slots: dict[int, ExternalSlotPayload],
    layout_json_str: str,
    dpi: float,
) -> np.ndarray:
    """Porter-Duff ``over`` composite of external slots onto Plotato's RGBA raster frame.

    Parameters
    ----------
    base_rgba : numpy.ndarray
        Base ``(H, W, 4)`` ``uint8`` RGBA frame rendered by Plotato.
    slots : dict of int to ExternalSlotPayload
        Mapping of native axes IDs to captured external Matplotlib payloads.
    layout_json_str : str
        Solved figure layout JSON string used to map slot coordinates to pixels.
    dpi : float
        Target output raster resolution in dots per inch.

    Returns
    -------
    numpy.ndarray
        Composited ``(H, W, 4)`` ``uint8`` RGBA pixel buffer.
    """
    if not slots:
        return base_rgba
    canvas = Image.fromarray(np.asarray(base_rgba, dtype=np.uint8), mode="RGBA")
    layout = json.loads(layout_json_str)

    for axes_id, payload in slots.items():
        x_pt, y_pt, w_pt, h_pt = _slot_box_pt(layout, axes_id, payload.box_mode)
        px = round(x_pt * dpi / 72.0)
        py = round(y_pt * dpi / 72.0)
        pw = max(1, round(w_pt * dpi / 72.0))
        ph = max(1, round(h_pt * dpi / 72.0))
        src_pil = payload.pil_for_size(w_pt, h_pt, dpi, pw, ph)
        if px < 0 or py < 0:
            sx0 = max(0, -px)
            sy0 = max(0, -py)
            if sx0 < src_pil.width and sy0 < src_pil.height:
                canvas.alpha_composite(
                    src_pil, dest=(max(0, px), max(0, py)), source=(sx0, sy0)
                )
        else:
            canvas.alpha_composite(src_pil, dest=(px, py))

    return np.asarray(canvas, dtype=np.uint8)


def inject_external_overlays_into_json(
    spec_json: str,
    slots: dict[int, ExternalSlotPayload],
) -> str:
    """Embed captured external RGBA slots as compact PNG overlays inside ``FigureSpec`` JSON.

    Enables the standalone native Rust ``plotato-view`` GPUI window to render embedded
    Matplotlib slots directly on GPU.

    Parameters
    ----------
    spec_json : str
        Serialized ``FigureSpec`` JSON string.
    slots : dict of int to ExternalSlotPayload
        Mapping of native axes IDs to captured external payloads.

    Returns
    -------
    str
        Updated ``FigureSpec`` JSON string with ``external_image`` fields injected.
    """
    if not slots:
        return spec_json
    spec = json.loads(spec_json)

    def _inject_ax(ax: Axes | _AxesMixinHost) -> None:
        if not isinstance(ax, dict):
            return
        aid = int(ax.get("id", -1))
        payload = slots.get(aid)
        if payload is not None:
            ax["external_image"] = {
                "png_base64": payload.to_png_base64(),
                "box_outer": payload.box_mode == "outer",
                "alpha": float(payload.alpha),
            }
        for twin_key in ("twin_x", "twin_y"):
            twin = ax.get(twin_key)
            if isinstance(twin, dict):
                _inject_ax(twin)
        for twin in ax.get("extra_twins") or ():
            _inject_ax(twin)
        for panel in ax.get("panels") or ():
            if isinstance(panel, dict):
                _inject_ax(panel.get("axes"))
        for inset in ax.get("insets") or ():
            if isinstance(inset, dict):
                _inject_ax(inset.get("axes"))

    for ax in spec.get("axes") or ():
        _inject_ax(ax)
    return json.dumps(spec)


def encode_rgba_to_png(rgba: np.ndarray) -> bytes:
    """Encode an ``(H, W, 4)`` ``uint8`` RGBA NumPy array into PNG bytes via Pillow.

    Parameters
    ----------
    rgba : numpy.ndarray
        RGBA pixel buffer of shape ``(height, width, 4)`` with dtype ``uint8``.

    Returns
    -------
    bytes
        PNG-encoded image bytes.
    """
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgba, dtype=np.uint8), mode="RGBA").save(
        buf, format="PNG", compress_level=1
    )
    return buf.getvalue()


def encode_rgba_to_pdf(rgba: np.ndarray, dpi: float) -> bytes:
    """Encode an ``(H, W, 4)`` ``uint8`` RGBA NumPy array into single-page raster PDF bytes.

    Parameters
    ----------
    rgba : numpy.ndarray
        RGBA pixel buffer of shape ``(height, width, 4)`` with dtype ``uint8``.
    dpi : float
        Resolution in dots per inch used to compute PDF page dimensions.

    Returns
    -------
    bytes
        PDF document bytes.
    """
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgba, dtype=np.uint8), mode="RGBA").convert("RGB").save(
        buf, format="PDF", resolution=float(dpi)
    )
    return buf.getvalue()
