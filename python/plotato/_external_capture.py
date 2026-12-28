"""External Matplotlib capture, slot payload management, and embedding entry points."""

from __future__ import annotations

import base64
import io
import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING
from ._typing import ColorLike, ColorSequence

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost, _FigureMixinHost
    from .axes import Axes
    from .figure import Figure

import numpy as np
from PIL import Image

from ._spec_tree import find_axes_layout as _find_axes_layout


def _import_matplotlib() -> tuple[Any, Any, Any]:
    try:
        import matplotlib as mpl
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure as MplFigure
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "External Matplotlib embedding requires `matplotlib` to be installed."
        ) from exc
    return mpl, MplFigure, FigureCanvasAgg


def _slot_box_pt(
    layout: dict[str, Any], axes_id: int, box_mode: str
) -> tuple[float, float, float, float]:
    ax_layout = _find_axes_layout(layout, axes_id)
    if ax_layout is None:
        raise ValueError(f"Axes id {axes_id} not found in solved layout")
    key = "outer_box" if box_mode == "outer" else "plot_box"
    box = ax_layout[key]
    return (
        float(box["x"]),
        float(box["y"]),
        max(1.0, float(box["width"])),
        max(1.0, float(box["height"])),
    )


def _namespace_svg_ids(svg_text: str, prefix: str) -> str:
    ids = set(re.findall(r'\bid="([^"]+)"', svg_text))
    if not ids:
        return svg_text
    # Sort longest first so prefix replacements cannot collide with substrings
    for old_id in sorted(ids, key=len, reverse=True):
        new_id = f"{prefix}{old_id}"
        svg_text = svg_text.replace(f'id="{old_id}"', f'id="{new_id}"')
        svg_text = svg_text.replace(f"url(#{old_id})", f"url(#{new_id})")
        svg_text = svg_text.replace(f'href="#{old_id}"', f'href="#{new_id}"')
    return svg_text


def _extract_svg_body_and_viewbox(svg_text: str) -> tuple[str, str | None, str]:
    # Strip XML declaration and DOCTYPE
    cleaned = re.sub(r"<\?xml[^>]*\?>", "", svg_text, count=1).strip()
    cleaned = re.sub(
        r"<!DOCTYPE[^>]*>", "", cleaned, count=1, flags=re.IGNORECASE
    ).strip()
    open_match = re.search(r"<svg\b([^>]*)>", cleaned, flags=re.DOTALL)
    close_idx = cleaned.rfind("</svg>")
    if open_match is None or close_idx == -1:
        return cleaned, None, ""
    attrs = open_match.group(1)
    vb_match = re.search(r'\bviewBox="([^"]+)"', attrs)
    viewbox = vb_match.group(1) if vb_match is not None else None
    # Preserve prefixed XML namespace declarations (e.g. xmlns:xlink="http://www.w3.org/1999/xlink")
    # so embedded Matplotlib SVGs remain strictly well-formed XML.
    ns_decls = re.findall(r'\bxmlns:[A-Za-z_][\w.-]*="[^"]*"', attrs)
    ns_str = (" " + " ".join(ns_decls)) if ns_decls else ""
    inner = cleaned[open_match.end() : close_idx]
    # Strip Matplotlib RDF <metadata> boilerplate when nesting inside Plotato's SVG
    inner = re.sub(
        r"<metadata\b[^>]*>.*?</metadata>", "", inner, flags=re.DOTALL | re.IGNORECASE
    )
    return inner, viewbox, ns_str


def _render_mpl_rgba(mpl_fig: Any) -> np.ndarray:
    _, _, FigureCanvasAgg = _import_matplotlib()
    canvas = mpl_fig.canvas
    if canvas is None or not hasattr(canvas, "buffer_rgba"):
        canvas = FigureCanvasAgg(mpl_fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba(), dtype=np.uint8).copy()


def _render_mpl_svg(mpl_fig: Any, *, transparent: bool = True) -> str:
    svg_buf = io.StringIO()
    mpl_fig.savefig(svg_buf, format="svg", transparent=transparent)
    return svg_buf.getvalue()


def _close_mpl_fig(mpl_fig: Any) -> None:
    try:
        import matplotlib.pyplot as plt

        plt.close(mpl_fig)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        with suppress(AttributeError, RuntimeError, TypeError, ValueError):
            mpl_fig.clear()


def _theme_rc_params(spec_or_json: str | dict[str, Any]) -> dict[str, Any]:
    try:
        spec = (
            spec_or_json if isinstance(spec_or_json, dict) else json.loads(spec_or_json)
        )
        theme = spec.get("theme", {})
        base_fs = float(theme.get("font_size", 8.8))
        title_fs = float(theme.get("title_size", 9.2))
        label_fs = float(theme.get("label_size", 9.2))
        tick_fs = float(theme.get("tick_label_size", 8.0))
        lw = float(theme.get("axes_linewidth", 0.7))
        line_lw = float(theme.get("line_width", 1.45))

        def _rgba_to_hex(c: ColorLike | ColorSequence, fallback: str) -> str:
            if isinstance(c, dict):
                r = max(0, min(255, round(float(c.get("r", 0.0)) * 255)))
                g = max(0, min(255, round(float(c.get("g", 0.0)) * 255)))
                b = max(0, min(255, round(float(c.get("b", 0.0)) * 255)))
                return f"#{r:02x}{g:02x}{b:02x}"
            return fallback

        edgecolor = _rgba_to_hex(theme.get("axes_edgecolor"), "#22252A")
        title_color = _rgba_to_hex(theme.get("title_color"), "#000000")
        font_family = theme.get("font_family") or [
            "Helvetica",
            "Arial",
            "DejaVu Sans",
            "sans-serif",
        ]
        return {
            "font.family": "sans-serif",
            "font.sans-serif": list(font_family),
            "font.size": base_fs,
            "axes.titlesize": title_fs,
            "axes.titlecolor": title_color,
            "axes.labelsize": label_fs,
            "axes.labelcolor": edgecolor,
            "axes.edgecolor": edgecolor,
            "axes.linewidth": lw,
            "xtick.color": edgecolor,
            "ytick.color": edgecolor,
            "xtick.labelsize": tick_fs,
            "ytick.labelsize": tick_fs,
            "xtick.major.width": lw,
            "ytick.major.width": lw,
            "lines.linewidth": line_lw,
            "text.color": edgecolor,
        }
    except (AttributeError, KeyError, TypeError, ValueError):
        return {}


@dataclass
class ExternalSlotPayload:
    """Captured external Matplotlib slot ready for SVG, RGBA, PNG, PDF, HTML, and GPUI compositing."""

    axes_id: int
    box_mode: str
    rgba: np.ndarray
    dpi: float
    svg_raw: str | None = None
    transparent: bool = True
    alpha: float = 1.0
    lazy_renderer: Callable[[float, float, float], np.ndarray] | None = None
    lazy_svg_renderer: Callable[[], str] | None = None
    _owned_mpl_fig: object = field(default=None, repr=False, compare=False)
    _cached_pil_size: tuple[int, int] | None = field(
        default=None, repr=False, compare=False
    )
    _cached_pil: Any = field(default=None, repr=False, compare=False)

    def __del__(self) -> None:
        fig = getattr(self, "_owned_mpl_fig", None)
        if fig is not None:
            self._owned_mpl_fig = None
            _close_mpl_fig(fig)

    def _ensure_svg_raw(self) -> str:
        if self.svg_raw is not None:
            return self.svg_raw
        if self._owned_mpl_fig is not None:
            try:
                self.svg_raw = _render_mpl_svg(
                    self._owned_mpl_fig, transparent=self.transparent
                )
            finally:
                _close_mpl_fig(self._owned_mpl_fig)
                self._owned_mpl_fig = None
            return self.svg_raw
        if self.lazy_svg_renderer is not None:
            self.svg_raw = self.lazy_svg_renderer()
            return self.svg_raw
        return ""

    def to_nested_svg(self, x_pt: float, y_pt: float, w_pt: float, h_pt: float) -> str:
        """Emit a namespaced nested ``<svg>`` element positioned at the target slot box.

        Parameters
        ----------
        x_pt : float
            Left edge of the target slot in points.
        y_pt : float
            Top edge of the target slot in points.
        w_pt : float
            Target slot width in points.
        h_pt : float
            Target slot height in points.

        Returns
        -------
        str
            Self-contained nested ``<svg>`` markup fragment with collision-free IDs.
        """
        raw = self._ensure_svg_raw()
        namespaced = _namespace_svg_ids(raw, f"ext_ax{self.axes_id}_")
        inner, viewbox, ns_str = _extract_svg_body_and_viewbox(namespaced)
        vb = viewbox if viewbox is not None else f"0 0 {w_pt:.4f} {h_pt:.4f}"
        opacity_attr = f' opacity="{self.alpha:.4f}"' if self.alpha < 0.9999 else ""
        return (
            f'<svg{ns_str} x="{x_pt:.4f}" y="{y_pt:.4f}" width="{w_pt:.4f}" height="{h_pt:.4f}" '
            f'viewBox="{vb}" overflow="hidden"{opacity_attr}>{inner}</svg>'
        )

    def pil_for_size(
        self,
        w_pt: float,
        h_pt: float,
        target_dpi: float,
        target_w: int,
        target_h: int,
    ) -> Image.Image:
        """Return a Pillow RGBA image of this external slot rendered or resized to target pixels.

        Parameters
        ----------
        w_pt : float
            Slot width in points.
        h_pt : float
            Slot height in points.
        target_dpi : float
            Desired output raster resolution in dots per inch.
        target_w : int
            Target pixel width of the composited slot.
        target_h : int
            Target pixel height of the composited slot.

        Returns
        -------
        PIL.Image.Image
            RGBA Pillow image ready for alpha compositing at ``(target_w, target_h)``.
        """
        if self._cached_pil is not None and self._cached_pil_size == (
            target_w,
            target_h,
        ):
            return self._cached_pil
        if (
            self.lazy_renderer is not None
            and abs(float(target_dpi) - float(self.dpi)) > 1e-3
        ):
            arr = self.lazy_renderer(w_pt / 72.0, h_pt / 72.0, float(target_dpi))
        else:
            arr = self.rgba
        pil = Image.fromarray(arr, mode="RGBA")
        if pil.size != (target_w, target_h):
            pil = pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
        if self.alpha < 0.9999:
            r, g, b, a = pil.split()
            a = a.point(lambda v: round(v * self.alpha))
            pil = Image.merge("RGBA", (r, g, b, a))
        self._cached_pil = pil
        self._cached_pil_size = (target_w, target_h)
        return pil

    def to_png_base64(self) -> str:
        """Encode the captured RGBA slot buffer as an ASCII base64 PNG string.

        Returns
        -------
        str
            Base64-encoded PNG payload for JSON overlay injection.
        """
        buf = io.BytesIO()
        Image.fromarray(self.rgba, mode="RGBA").save(
            buf, format="PNG", compress_level=1
        )
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _prepare_clean_slot(ax: Axes | _AxesMixinHost, keep_frame: bool) -> None:
    if not keep_frame:
        ax.format(spines=False, xticks=[], yticks=[], xmargin=0.0, ymargin=0.0)


def _resolve_fig_dpi(
    fig: Figure | _FigureMixinHost,
    dpi: float | None,
    spec: dict[str, Any] | None = None,
) -> float:
    if dpi is not None:
        return float(dpi)
    if spec is not None:
        return float(spec.get("dpi", 150.0))
    handle = getattr(fig, "_handle", None)
    if handle is not None and hasattr(handle, "dpi"):
        return float(handle.dpi())
    if handle is not None and hasattr(handle, "spec_meta_json"):
        return float(json.loads(handle.spec_meta_json()).get("dpi", 150.0))
    return float(json.loads(fig.to_json()).get("dpi", 150.0))


@contextmanager
def matplotlib_axes_context(
    ax: Axes,
    *,
    projection: Any = None,
    dpi: float | None = None,
    apply_theme: bool = True,
    rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    box: str = "plot",
    transparent: bool = True,
    keep_frame: bool = False,
    alpha: float = 1.0,
    **mpl_axes_kwargs: object,
) -> Iterator[Any]:
    """Context manager yielding an external Matplotlib ``Axes`` sized to Plotato's solved box.

    Parameters
    ----------
    ax : Axes
        Host Plotato :class:`Axes` slot receiving the composited Matplotlib output.
    projection : str, Cartopy CRS, Astropy WCS, or None, optional
        Optional Matplotlib ``add_axes`` projection argument.
    dpi : float, optional
        Rasterization DPI for the captured Agg buffer (defaults to parent figure DPI).
    apply_theme : bool, default True
        Synchronize Plotato theme fonts, stroke widths, and colors into Matplotlib ``rcParams``.
    rect : tuple of 4 float, default (0.0, 0.0, 1.0, 1.0)
        Normalized ``(left, bottom, width, height)`` placement inside the Matplotlib figure.
    box : {'plot', 'outer'}, default 'plot'
        Whether to align to the host axes' inner plot box or full outer cell box.
    transparent : bool, default True
        Render the Matplotlib canvas with a transparent background.
    keep_frame : bool, default False
        Keep Plotato's native frame/ticks visible underneath the Matplotlib composite.
    alpha : float, default 1.0
        Compositing opacity in ``[0, 1]`` for the embedded slot.
    **mpl_axes_kwargs : Any
        Additional keyword arguments forwarded to Matplotlib's ``fig.add_axes(...)``.

    Yields
    ------
    matplotlib.axes.Axes
        Live Matplotlib ``Axes`` whose drawing is captured and composited on context exit.
    """
    mpl, MplFigure, FigureCanvasAgg = _import_matplotlib()
    box_mode = "outer" if str(box).strip().lower() == "outer" else "plot"
    _prepare_clean_slot(ax, keep_frame=keep_frame)

    fig = ax._figure
    assert fig is not None
    layout = json.loads(fig.layout_json())
    _, _, w_pt, h_pt = _slot_box_pt(layout, ax._id, box_mode)
    handle = getattr(fig, "_handle", None)
    spec = (
        json.loads(
            handle.spec_meta_json()
            if handle is not None and hasattr(handle, "spec_meta_json")
            else fig.to_json()
        )
        if apply_theme
        else None
    )
    eff_dpi = _resolve_fig_dpi(fig, dpi, spec)

    rc_ctx = (
        mpl.rc_context(_theme_rc_params(spec))
        if apply_theme and spec is not None
        else mpl.rc_context({})
    )
    mpl_fig = MplFigure(
        figsize=(w_pt / 72.0, h_pt / 72.0),
        dpi=eff_dpi,
        facecolor="none" if transparent else "white",
    )
    FigureCanvasAgg(mpl_fig)
    if projection is not None:
        mpl_axes_kwargs = {"projection": projection, **mpl_axes_kwargs}
    mpl_ax = mpl_fig.add_axes(list(rect), **mpl_axes_kwargs)

    with rc_ctx:
        try:
            yield mpl_ax
        finally:
            # Capture Agg RGBA immediately (~50-100 ms); defer Matplotlib's slow SVG
            # serializer (~140-260 ms) until to_svg() / to_html() is actually requested.
            rgba = _render_mpl_rgba(mpl_fig)
            fig._external_slots[ax._id] = ExternalSlotPayload(
                axes_id=ax._id,
                box_mode=box_mode,
                rgba=rgba,
                dpi=eff_dpi,
                svg_raw=None,
                transparent=transparent,
                alpha=float(alpha),
                _owned_mpl_fig=mpl_fig,
            )


def embed_matplotlib(
    ax: Axes,
    source: Any,
    *,
    dpi: float | None = None,
    box: str = "plot",
    transparent: bool = True,
    keep_frame: bool = False,
    alpha: float = 1.0,
) -> Any:
    """Embed a Matplotlib ``Figure``, ``Axes``, or lazy builder ``fn(mpl_fig)`` into ``ax``.

    Parameters
    ----------
    ax : Axes
        Host Plotato :class:`Axes` slot receiving the embedded Matplotlib graphic.
    source : matplotlib.figure.Figure, matplotlib.axes.Axes, or callable
        Existing Matplotlib figure/axes or callable ``fn(mpl_fig)`` invoked to draw at
        export size and DPI.
    dpi : float, optional
        Rasterization resolution in dots per inch (defaults to parent figure DPI).
    box : {'plot', 'outer'}, default 'plot'
        Target slot region (inner ``"plot"`` box or ``"outer"`` cell bounds).
    transparent : bool, default True
        Make the Matplotlib figure patch transparent during rendering.
    keep_frame : bool, default False
        Preserve Plotato's native axes frame and ticks underneath the composite.
    alpha : float, default 1.0
        Compositing opacity in ``[0, 1]`` for the embedded graphic.

    Returns
    -------
    Axes
        The host Plotato ``ax`` for method chaining.
    """
    mpl, MplFigure, FigureCanvasAgg = _import_matplotlib()
    box_mode = "outer" if str(box).strip().lower() == "outer" else "plot"
    _prepare_clean_slot(ax, keep_frame=keep_frame)

    fig = ax._figure
    assert fig is not None
    layout = json.loads(fig.layout_json())
    _, _, w_pt, h_pt = _slot_box_pt(layout, ax._id, box_mode)
    eff_dpi = _resolve_fig_dpi(fig, dpi)

    if callable(source):

        def _build_rgba(w_in: float, h_in: float, render_dpi: float) -> np.ndarray:
            f = MplFigure(
                figsize=(w_in, h_in),
                dpi=render_dpi,
                facecolor="none" if transparent else "white",
            )
            FigureCanvasAgg(f)
            source(f)
            try:
                return _render_mpl_rgba(f)
            finally:
                f.clear()

        def _build_svg() -> str:
            f = MplFigure(
                figsize=(w_pt / 72.0, h_pt / 72.0),
                dpi=eff_dpi,
                facecolor="none" if transparent else "white",
            )
            FigureCanvasAgg(f)
            source(f)
            try:
                return _render_mpl_svg(f, transparent=transparent)
            finally:
                f.clear()

        rgba = _build_rgba(w_pt / 72.0, h_pt / 72.0, eff_dpi)
        fig._external_slots[ax._id] = ExternalSlotPayload(
            axes_id=ax._id,
            box_mode=box_mode,
            rgba=rgba,
            dpi=eff_dpi,
            svg_raw=None,
            transparent=transparent,
            alpha=float(alpha),
            lazy_renderer=_build_rgba,
            lazy_svg_renderer=_build_svg,
        )
        return ax

    if isinstance(source, mpl.axes.Axes):
        mpl_fig = source.figure
    elif isinstance(source, MplFigure):
        mpl_fig = source
    else:
        raise TypeError(
            "embed_matplotlib() expects a matplotlib Figure, Axes, or callable(mpl_fig)"
        )

    orig_size = tuple(mpl_fig.get_size_inches())
    orig_dpi = float(mpl_fig.get_dpi())
    orig_fc = mpl_fig.get_facecolor()
    orig_alpha = mpl_fig.patch.get_alpha()
    try:
        mpl_fig.set_size_inches(w_pt / 72.0, h_pt / 72.0, forward=True)
        mpl_fig.set_dpi(eff_dpi)
        if transparent:
            mpl_fig.patch.set_alpha(0.0)
        rgba = _render_mpl_rgba(mpl_fig)
    finally:
        mpl_fig.set_size_inches(orig_size[0], orig_size[1], forward=True)
        mpl_fig.set_dpi(orig_dpi)
        mpl_fig.set_facecolor(orig_fc)
        mpl_fig.patch.set_alpha(orig_alpha)

    def _lazy_svg_from_existing() -> str:
        cur_size = tuple(mpl_fig.get_size_inches())
        cur_dpi = float(mpl_fig.get_dpi())
        cur_fc = mpl_fig.get_facecolor()
        cur_alpha = mpl_fig.patch.get_alpha()
        try:
            mpl_fig.set_size_inches(w_pt / 72.0, h_pt / 72.0, forward=True)
            mpl_fig.set_dpi(eff_dpi)
            if transparent:
                mpl_fig.patch.set_alpha(0.0)
            return _render_mpl_svg(mpl_fig, transparent=transparent)
        finally:
            mpl_fig.set_size_inches(cur_size[0], cur_size[1], forward=True)
            mpl_fig.set_dpi(cur_dpi)
            mpl_fig.set_facecolor(cur_fc)
            mpl_fig.patch.set_alpha(cur_alpha)

    fig._external_slots[ax._id] = ExternalSlotPayload(
        axes_id=ax._id,
        box_mode=box_mode,
        rgba=rgba,
        dpi=eff_dpi,
        svg_raw=None,
        transparent=transparent,
        alpha=float(alpha),
        lazy_svg_renderer=_lazy_svg_from_existing,
    )
    return ax


def from_matplotlib(mpl_fig: Any, *, dpi: float | None = None) -> object:
    """Wrap an existing Matplotlib ``Figure`` inside a matching 1x1 Plotato :class:`Figure`.

    Parameters
    ----------
    mpl_fig : matplotlib.figure.Figure
        Existing Matplotlib figure whose dimensions and rendering are preserved.
    dpi : float, optional
        Override raster DPI (defaults to ``mpl_fig.get_dpi()``).

    Returns
    -------
    Figure
        New 1x1 Plotato :class:`Figure` embedding ``mpl_fig`` across its full canvas.
    """
    from .figure import subplots

    w_in, h_in = mpl_fig.get_size_inches()
    eff_dpi = float(dpi) if dpi is not None else float(mpl_fig.get_dpi())
    fig, ax = subplots(1, 1, size_in=(float(w_in), float(h_in)), dpi=eff_dpi)
    embed_matplotlib(
        ax, mpl_fig, dpi=eff_dpi, box="outer", transparent=True, keep_frame=False
    )
    return fig
