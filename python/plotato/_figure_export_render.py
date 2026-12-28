"""SVG, PDF, Typst, PNG, TIFF, RGBA, and HTML rendering methods for Plotato Figure."""

from __future__ import annotations

import contextlib
import io
import os
import shutil
from collections.abc import Iterator
from typing import TYPE_CHECKING
import numpy as np
from ._figure_helpers import _coerce_color_arg
from ._typing import BackendName
from .rc import rc

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object


class _FigureExportRenderMixin(_MixinBase):
    """SVG, PDF, Typst, PNG, TIFF, RGBA, and HTML rendering methods for Plotato Figure."""

    def _should_route_typst(self) -> bool:
        if self._handle.get_text_mode() == "typst":
            return True
        if not self._text_mode_explicit and bool(rc.get("text.usetypst", False)):
            return True
        return False

    @contextlib.contextmanager
    def _export_text_mode_context(self, backend: str | None = None) -> Iterator[str]:
        """Resolve the effective export backend and temporarily synchronize `text_mode` /
        `typst_preamble` for the duration of the export, restoring the original spec state
        even on error.

        - When routing to Typst (`eff_b == "typst"`), syncs late `rc["text.usetypst"]` and
          (if non-empty and the figure has no captured/explicit preamble) `rc["text.typst.preamble"]`.
        - When explicitly exporting a `text_mode="typst"` figure through a non-Typst native
          backend (`cpu`, `wgpu`, `svg`, `pdf`, `html`), temporarily aligns `text_mode` to
          `"plain"` so layout, boxes, curved arrows, and glyphs all match the literal string.
        """
        eff_b = self._effective_backend(backend)
        orig_mode: str | None = None
        orig_preamble: str | None = None
        changed_mode = False
        changed_preamble = False
        cur_mode = self._handle.get_text_mode()
        if eff_b == "typst":
            if not self._text_mode_explicit and bool(rc.get("text.usetypst", False)):
                if cur_mode != "typst":
                    orig_mode = cur_mode
                    self._handle.set_text_mode("typst")
                    changed_mode = True
                if not self._typst_preamble_explicit:
                    rc_pre = rc.get("text.typst.preamble", "")
                    rc_pre_clean = (
                        rc_pre if (isinstance(rc_pre, str) and rc_pre.strip()) else None
                    )
                    cur_pre = self._handle.get_typst_preamble()
                    if rc_pre_clean is not None and not cur_pre:
                        orig_preamble = cur_pre
                        self._handle.set_typst_preamble(rc_pre_clean)
                        changed_preamble = True
        elif cur_mode == "typst":
            orig_mode = cur_mode
            self._handle.set_text_mode("plain")
            changed_mode = True
        try:
            yield eff_b
        finally:
            if changed_mode and orig_mode is not None:
                self._handle.set_text_mode(orig_mode)
            if changed_preamble:
                self._handle.set_typst_preamble(orig_preamble)

    @staticmethod
    def _decode_png_bytes_to_rgba(png_bytes: bytes) -> np.ndarray:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(png_bytes)) as img:
                return np.asarray(img.convert("RGBA"), dtype=np.uint8)
        except ImportError:
            from matplotlib import image as _mpimg

            arr = _mpimg.imread(io.BytesIO(png_bytes), format="png")
            if arr.dtype != np.uint8:
                arr = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
            if arr.ndim == 2:
                rgb = np.repeat(arr[:, :, None], 3, axis=2)
                alpha = np.full(arr.shape + (1,), 255, dtype=np.uint8)
                return np.concatenate([rgb, alpha], axis=2)
            if arr.shape[2] == 3:
                alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
                return np.concatenate([arr, alpha], axis=2)
            return np.ascontiguousarray(arr[:, :, :4], dtype=np.uint8)

    @staticmethod
    def _ensure_typst_cli() -> None:
        explicit_bin = os.environ.get("PLOTATO_TYPST_BIN", "").strip()
        found = shutil.which(explicit_bin) if explicit_bin else shutil.which("typst")
        if found is None:
            raise RuntimeError(
                "Typst CLI (`typst`) not found on PATH. Install Typst from "
                "https://typst.app or via `cargo install typst-cli`. "
                "Note: `fig.to_typst()` works without the `typst` CLI."
            )

    def _effective_backend(self, backend: str | None) -> str:
        from .figure import _normalize_backend, get_backend

        if backend is not None:
            return _normalize_backend(backend)
        if self._backend is not None:
            return self._backend
        if self._should_route_typst():
            return "typst"
        return get_backend()

    def to_typst(
        self,
        standalone: bool = True,
        svg_passthrough: bool = False,
    ) -> str:
        """Render the figure to a Typst source string.

        Parameters
        ----------
        standalone : bool, default True
            When ``True``, emit a standalone Typst document with ``#set page(...)``.
            When ``False``, emit a self-contained ``#box(...)`` fragment suitable
            for ``#include`` inside a host Typst document.
        svg_passthrough : bool, default False
            When ``True``, embed Plotato's complete vector SVG (including native
            SVG text and mathtext) directly via ``#image(bytes(...), format: "svg")``
            without stripping ``<text>`` elements or re-measuring glyph metrics.

        Returns
        -------
        str
            UTF-8 Typst markup string ready to compile with ``typst compile`` or include.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 8.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, np.exp(-0.25 * t) * np.cos(2.0 * t), color="#2563eb")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Response ($y$)")
        >>> typ_src = fig.to_typst(standalone=False)
        >>> assert len(typ_src) > 0
        """
        eff_backend = "svg" if svg_passthrough else "typst"
        with self._export_text_mode_context(backend=eff_backend):
            self._flush_guide_queue()
            return self._handle.to_typst(
                standalone=bool(standalone),
                svg_passthrough=bool(svg_passthrough),
            )

    def to_typst_svg_passthrough(self, standalone: bool = False) -> str:
        """Render a Typst SVG passthrough fragment or standalone document.

        Shorthand for ``fig.to_typst(standalone=standalone, svg_passthrough=True)``.

        Parameters
        ----------
        standalone : bool, default False
            When ``True``, wrap the embedded vector SVG in a standalone Typst page
            document; when ``False``, return an embeddable fragment.

        Returns
        -------
        str
            Typst source embedding the full Plotato vector SVG directly.
        """
        return self.to_typst(standalone=standalone, svg_passthrough=True)

    def to_svg(self, backend: BackendName | str | None = None) -> str:
        """Render the figure to a vector SVG markup string.

        Parameters
        ----------
        backend : BackendName, optional
            Override the active rendering backend (e.g. ``"svg"`` or ``"typst"``).

        Returns
        -------
        str
            UTF-8 SVG document string.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x) * np.exp(-0.15 * x), color="#2563eb")
        >>> ax.format(xlabel="Distance ($x$, cm)", ylabel="Field ($E$)")
        >>> svg_text = fig.to_svg()
        >>> assert "<svg" in svg_text
        """
        with self._export_text_mode_context(backend=backend) as eff_b:
            if eff_b == "typst":
                self._ensure_typst_cli()
            self._flush_guide_queue()
            if eff_b == "typst":
                svg = self._handle.to_svg_with_backend(backend=eff_b)
            else:
                svg = self._handle.to_svg()
            if self._external_slots:
                from .external import composite_svg

                return composite_svg(
                    svg, self._external_slots, self._handle.layout_json()
                )
            return svg

    def to_pdf(
        self,
        backend: BackendName | str | None = None,
        compress: bool = True,
    ) -> bytes:
        """Render the figure to vector PDF bytes.

        Parameters
        ----------
        backend : BackendName, optional
            Override the active rendering backend (e.g. ``"pdf"`` or ``"typst"``).
        compress : bool, default True
            Whether to Flate-compress PDF content streams. Set ``False`` for faster
            PDF export at the cost of larger output file size.

        Returns
        -------
        bytes
            Raw PDF document bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.cos(x) * np.exp(-0.1 * x), color="#0f766e")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Amplitude ($A$)")
        >>> pdf_bytes = fig.to_pdf()
        >>> assert pdf_bytes.startswith(b"%PDF")
        """
        with self._export_text_mode_context(backend=backend) as eff_b:
            if eff_b == "typst":
                self._ensure_typst_cli()
            self._flush_guide_queue()
            if self._external_slots:
                from .external import encode_rgba_to_pdf

                pdf_dpi = 300.0
                return encode_rgba_to_pdf(
                    self.to_rgba(dpi=pdf_dpi, fast=False, backend=eff_b), dpi=pdf_dpi
                )
            if eff_b == "typst":
                self._ensure_typst_cli()
                return self._handle.to_pdf_with_backend(
                    backend=eff_b, compress=bool(compress)
                )
            return self._handle.to_pdf(compress=bool(compress))

    def to_rgba(
        self,
        dpi: float | None = None,
        fast: bool | None = None,
        backend: str | None = None,
    ) -> np.ndarray:
        """Render the figure directly to an ``(H, W, 4)`` ``uint8`` RGBA NumPy array.

        Bypasses PNG encoding for zero-copy streaming, video encoding, or image
        processing pipelines.

        Parameters
        ----------
        dpi : float, optional
            Output raster resolution in dots per inch (defaults to the figure DPI).
        fast : bool, optional
            Override GPU fast-path rasterization when using ``"wgpu"`` backends.
        backend : str, optional
            Raster backend override (``"cpu"``, ``"wgpu"``, ``"wgpu-fast"``,
            ``"wgpu-quality"``, ``"typst"``, or ``"auto"``).

        Returns
        -------
        numpy.ndarray
            Contiguous ``uint8`` RGBA pixel buffer of shape ``(height_px, width_px, 4)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 2.0 * np.pi, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#dc2626")
        >>> rgba = fig.to_rgba(dpi=72, backend="cpu")
        >>> assert rgba.ndim == 3 and rgba.shape[2] == 4
        """
        with self._export_text_mode_context(backend=backend) as eff_b:
            if eff_b == "typst":
                self._ensure_typst_cli()
            self._flush_guide_queue()
            eff_fast = fast
            if eff_fast is None:
                if eff_b == "wgpu-quality":
                    eff_fast = False
                elif eff_b == "wgpu-fast":
                    eff_fast = True
            if eff_b == "typst":
                self._ensure_typst_cli()
                png_bytes = self._handle.to_png_with_backend(dpi=dpi, backend="typst")
                rgba = self._decode_png_bytes_to_rgba(png_bytes)
            elif eff_b == "cpu":
                rgba = self._handle.to_rgba(dpi=dpi, fast=eff_fast, backend="cpu")
            elif eff_b in ("wgpu-fast", "wgpu-quality"):
                rgba = self._handle.to_rgba(dpi=dpi, fast=eff_fast, backend=eff_b)
            else:
                rgba = self._handle.to_rgba(dpi=dpi, fast=eff_fast, backend="auto")
            if self._external_slots:
                from .external import composite_rgba

                eff_dpi = float(dpi) if dpi is not None else float(self._handle.dpi())
                return composite_rgba(
                    rgba,
                    self._external_slots,
                    self._handle.layout_json(),
                    dpi=eff_dpi,
                )
            return rgba

    def to_png(
        self, dpi: float | None = None, backend: BackendName | str | None = None
    ) -> bytes:
        """Render the figure to PNG bytes using the active or specified backend.

        Parameters
        ----------
        dpi : float, optional
            Output raster resolution in dots per inch (defaults to figure DPI).
        backend : BackendName, optional
            Raster backend (``"wgpu"``, ``"cpu"``, ``"wgpu-quality"``, ``"wgpu-fast"``).

        Returns
        -------
        bytes
            PNG-encoded image bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.exp(-0.4 * x) * np.sin(3.0 * x), color="#2563eb")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Voltage ($V$, mV)")
        >>> png_bytes = fig.to_png(dpi=96, backend="cpu")
        >>> assert png_bytes[1:4] == b"PNG"
        """
        with self._export_text_mode_context(backend=backend) as eff_b:
            if eff_b == "typst":
                self._ensure_typst_cli()
            self._flush_guide_queue()
            if eff_b in ("svg", "pdf", "html"):
                eff_b = "auto"
            if eff_b == "typst":
                self._ensure_typst_cli()
            if self._external_slots:
                from .external import encode_rgba_to_png

                fast_flag = eff_b == "wgpu-fast"
                return encode_rgba_to_png(
                    self.to_rgba(dpi=dpi, fast=fast_flag, backend=eff_b)
                )
            return self._handle.to_png_with_backend(dpi=dpi, backend=eff_b)

    def to_tiff(
        self,
        dpi: float | None = None,
        *,
        compression: str = "lzw",
        backend: BackendName | str | None = None,
        alpha: bool | None = None,
    ) -> bytes:
        """Render the figure to publication lossless TIFF bytes with exact DPI tags.

        Writes classic little-endian TIFF with exact ``XResolution``/``YResolution``
        (``ResolutionUnit=2`` inches), ``Software="Plotato"``, horizontal differencing
        predictor for compressed strips, and RGB8 output by default for journal
        submission (Nature, Science, PNAS, PLOS, Elsevier) unless ``alpha=True`` or
        the figure facecolor is transparent (``"none"``/``"transparent"``).

        Parameters
        ----------
        dpi : float, optional
            Output raster resolution in dots per inch (defaults to figure DPI).
        compression : {"lzw", "deflate", "none"}, default "lzw"
            Lossless TIFF compression method (``"lzw"`` default for maximum journal
            compatibility, ``"deflate"``/``"zlib"``, or ``"none"``/``"uncompressed"``).
        backend : BackendName, optional
            Raster backend (``"wgpu"``, ``"cpu"``, ``"wgpu-quality"``, ``"wgpu-fast"``).
        alpha : bool, optional
            When ``True``, emit 4-channel RGBA8 with ``ExtraSamples=2``; when ``False``,
            emit 3-channel RGB8. When ``None`` (default), emit RGB8 unless the figure
            facecolor is transparent.

        Returns
        -------
        bytes
            Lossless TIFF-encoded image bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(2.0 * x), color="#0f766e")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel=r"Flux ($\\Phi$)")
        >>> tiff_bytes = fig.to_tiff(dpi=96, compression="lzw", backend="cpu")
        >>> assert tiff_bytes[:2] == b"II"
        """
        with self._export_text_mode_context(backend=backend) as eff_b:
            self._flush_guide_queue()
            if eff_b in ("svg", "pdf", "html", "typst"):
                eff_b = "auto"
            if self._external_slots:
                from . import _plotato

                eff_dpi = float(dpi) if dpi is not None else float(self.dpi)
                fast_flag = eff_b == "wgpu-fast"
                rgba = self.to_rgba(dpi=eff_dpi, fast=fast_flag, backend=eff_b)
                if alpha is None:
                    fc_ov = self._handle.get_figure_facecolor_override()
                    inc_alpha = fc_ov == "none" or (
                        isinstance(fc_ov, str) and len(fc_ov) == 9
                    )
                else:
                    inc_alpha = bool(alpha)
                return _plotato.encode_rgba_tiff_rust(
                    rgba,
                    dpi=eff_dpi,
                    compression=compression,
                    include_alpha=inc_alpha,
                )
            return self._handle.to_tiff(
                dpi=dpi,
                compression=compression,
                backend=eff_b,
                alpha=alpha,
            )

    def render(
        self, backend: BackendName | str | None = None, dpi: float | None = None
    ) -> bytes | str:
        """Render the figure using the specified or active global backend.

        Parameters
        ----------
        backend : BackendName or str, optional
            Explicit backend override (``"svg"``, ``"pdf"``, ``"html"``, ``"typst"``,
            ``"cpu"``, ``"wgpu"``, ``"wgpu-fast"``, ``"wgpu-quality"``). Defaults to
            the figure or global backend.
        dpi : float, optional
            Output resolution in dots per inch for raster backends.

        Returns
        -------
        bytes or str
            String output for ``"svg"``, ``"html"``, and ``"typst"``; raw ``bytes``
            for ``"pdf"`` and raster PNG backends.
        """
        eff_b = self._effective_backend(backend)
        if eff_b == "svg":
            return self.to_svg()
        if eff_b == "pdf":
            return self.to_pdf()
        if eff_b == "html":
            return self.to_html()
        if eff_b == "typst":
            return self.to_typst()
        return self.to_png(dpi=dpi, backend=eff_b)

    def to_html(self) -> str:
        """Render the figure to a standalone interactive HTML document.

        Returns
        -------
        str
            Complete UTF-8 HTML5 document string with embedded vector/interactive view.
        """
        with self._export_text_mode_context(backend="html"):
            self._flush_guide_queue()
            html = self._handle.to_html()
            if self._external_slots:
                from .external import composite_html

                return composite_html(
                    html, self._external_slots, self._handle.layout_json()
                )
            return html

    def to_embed_html(
        self,
        include_js: bool = True,
        facecolor: str | None = None,
        linked_brush: bool = False,
    ) -> str:
        """Render the figure to a self-contained, collision-free embeddable HTML fragment.

        Designed for direct embedding into Quarto, MkDocs, Hugo, Jupyter, and blog posts
        without CSS/JS ID collisions across multiple figures on the same page.

        Parameters
        ----------
        include_js : bool, default True
            When ``True``, inline the interactive JS runtime inside the fragment.
            Set ``False`` on multi-figure pages and emit ``plotato.embed_html_script_tag()``
            once to share the runtime across all figures.
        facecolor : str or color, optional
            Override the HTML embed stage background color (use ``"none"`` or
            ``"transparent"`` for a transparent container background). When omitted
            (default), the embed uses the **adaptive host theme**: the outer
            background is transparent and default-ink outer chrome (spines, ticks,
            tick/axis labels, outer titles, suptitle, outer colorbars and legends) plus
            the toolbar, HUD, and tooltips follow the host page's light/dark mode, while
            inner plot content keeps its exact colors. Adaptive mode is skipped when the
            figure has an explicit facecolor (``fig.set_facecolor``, ``facecolor=`` at
            creation, or a modified ``rc["figure.facecolor"]``), a dark or tinted theme,
            or a geo/Taylor/3D projection. Pass e.g. ``facecolor="white"`` to force the
            classic opaque stage. Static exports (``to_svg``/``to_png``/``to_pdf``) are
            never affected.
        linked_brush : bool, default False
            When ``True``, enable linked cross-panel brushing by default so box-select
            and freehand lasso selections in one subplot highlight matching point
            indices across all matching-length series in other subplots.

        Returns
        -------
        str
            Embeddable HTML ``<div>`` snippet with scoped CSS and interactive hover/zoom.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 8.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, np.exp(-0.2 * t) * np.sin(2.5 * t), color="#2563eb")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Displacement ($x$)")
        >>> html_fragment = fig.to_embed_html()
        >>> assert "<div" in html_fragment
        """
        with self._export_text_mode_context(backend="html"):
            self._flush_guide_queue()
            eff_fc = _coerce_color_arg(facecolor) if facecolor is not None else None
            html = self._handle.to_embed_html(
                include_js=bool(include_js),
                facecolor=eff_fc,
                linked_brush=bool(linked_brush),
            )
            if self._external_slots:
                from .external import composite_html

                return composite_html(
                    html, self._external_slots, self._handle.layout_json()
                )
            return html
