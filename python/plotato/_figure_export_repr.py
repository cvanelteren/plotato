"""Jupyter/IPython rich display `_repr_*_` methods for Plotato Figure."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from .rc import rc

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object


class _FigureExportReprMixin(_MixinBase):
    """Jupyter/IPython rich display `_repr_*_` methods for Plotato Figure."""

    # Zed REPL / Jupytext / Jupyter / Marimo rich display protocol
    def _effective_repr_dpi(self, dpi: float | None = None) -> float:
        if dpi is not None:
            return float(dpi)
        if rc.is_explicit("dpi"):
            return float(rc["dpi"])
        return float(self._handle.dpi())

    def _render_repr_html_direct(self) -> str:
        quarto_mod = sys.modules.get("plotato.quarto")
        if quarto_mod is not None and quarto_mod._should_use_quarto_html_once():
            return quarto_mod._render_figure_html_with_once_runtime(self)
        return self.to_embed_html()

    def _notebook_formats(self, *, request_html: bool = False) -> tuple[str, list[str]]:
        # IPython probes individual hooks for every format omitted by the bundle.
        # Apply the same selection there to avoid unwanted HTML and extra renders.
        raw_rc_fmt = rc.get("inlineformat", None)
        if raw_rc_fmt is not None:
            if not isinstance(raw_rc_fmt, str):
                raise TypeError(
                    f"rc['inlineformat'] must be a str, got {type(raw_rc_fmt).__name__}"
                )
            fmt = raw_rc_fmt.strip().lower()
            using_rc_fmt = True
        else:
            from .figure import get_notebook_format

            fmt = get_notebook_format()
            using_rc_fmt = False

        if fmt in ("retina", "png2x"):
            return fmt, ["image/png", "text/plain"]

        quarto_mod = sys.modules.get("plotato.quarto")
        quarto_active = bool(quarto_mod is not None and quarto_mod.is_quarto_enabled())

        if fmt == "auto":
            candidates = ["image/svg+xml", "image/png", "text/plain"]
            if (
                request_html
                or self._effective_backend(None) == "html"
                or any(ax._is_3d for ax in self._axes)
            ):
                candidates.append("text/html")
        elif fmt == "png":
            candidates = ["image/png"]
        elif fmt == "svg":
            candidates = ["image/svg+xml"]
            if not using_rc_fmt:
                candidates.append("image/png")
        elif fmt == "pdf":
            candidates = ["application/pdf"]
            if not quarto_active:
                candidates.append("image/png")
        elif fmt in ("html", "wasm", "interactive"):
            candidates = ["text/html"]
            if quarto_active:
                candidates.extend(["image/svg+xml", "image/png"])
            elif not using_rc_fmt:
                candidates.append("image/png")
        else:
            raise ValueError(
                f"Unknown rc['inlineformat'] {raw_rc_fmt!r}; expected one of "
                "'svg', 'png', 'pdf', 'retina', 'png2x', 'html', 'wasm', 'interactive', 'auto'"
            )

        if fmt != "auto" and (using_rc_fmt or quarto_active):
            candidates.append("text/plain")
        return fmt, candidates

    def _repr_png_(self) -> bytes | None:
        """Render a crisp GPU PNG for Zed REPL and PNG-first Jupyter frontends."""
        if "image/png" not in self._notebook_formats()[1]:
            return None
        quarto_mod = sys.modules.get("plotato.quarto")
        if quarto_mod is not None and not quarto_mod._quarto_allows_mime("image/png"):
            return None
        return self.to_png(dpi=self._effective_repr_dpi())

    def _repr_svg_(self) -> str | None:
        """Render a vector SVG string for notebook frontends."""
        if "image/svg+xml" not in self._notebook_formats()[1]:
            return None
        quarto_mod = sys.modules.get("plotato.quarto")
        if quarto_mod is not None and not quarto_mod._quarto_allows_mime(
            "image/svg+xml"
        ):
            return None
        return self.to_svg()

    def _repr_pdf_(self) -> bytes | None:
        """Render vector PDF bytes for Quarto / Jupyter LaTeX/PDF frontends."""
        if "application/pdf" not in self._notebook_formats()[1]:
            return None
        quarto_mod = sys.modules.get("plotato.quarto")
        if quarto_mod is not None and not quarto_mod._quarto_allows_mime(
            "application/pdf"
        ):
            return None
        return self.to_pdf()

    def _repr_html_(self) -> str | None:
        """Render a self-contained, collision-free interactive HTML fragment for notebook frontends."""
        if "text/html" not in self._notebook_formats()[1]:
            return None
        quarto_mod = sys.modules.get("plotato.quarto")
        if quarto_mod is not None and not quarto_mod._quarto_allows_mime(
            "text/html",
            is_3d_or_html_backend=(
                self._effective_backend(None) == "html"
                or any(ax._is_3d for ax in self._axes)
            ),
        ):
            return None
        return self._render_repr_html_direct()

    def _repr_mimebundle_(
        self,
        include: Sequence[str] | set[str] | str | None = None,
        exclude: Sequence[str] | set[str] | str | None = None,
        dpi: float | None = None,
    ) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
        """Return a MIME bundle (or `(bundle, metadata)` for retina) for Jupyter, Jupytext, Marimo, and Zed REPL."""
        include_set: set[str] | None = (
            {include}
            if isinstance(include, str)
            else (set(include) if include is not None else None)
        )
        exclude_set: set[str] = (
            {exclude}
            if isinstance(exclude, str)
            else (set(exclude) if exclude is not None else set())
        )

        def _allowed(mime: str) -> bool:
            if mime in exclude_set:
                return False
            if include_set is not None and mime not in include_set:
                return False
            return True

        fmt, candidates = self._notebook_formats(
            request_html=include_set is not None and "text/html" in include_set
        )
        if fmt in ("retina", "png2x"):
            import struct

            bundle: dict[str, object] = {}
            metadata: dict[str, object] = {}
            if _allowed("image/png"):
                eff_dpi = self._effective_repr_dpi(dpi)
                png_bytes = self.to_png(dpi=2.0 * eff_dpi)
                if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
                    img_w, img_h = struct.unpack(">II", png_bytes[16:24])
                    w_px = max(1, img_w // 2)
                    h_px = max(1, img_h // 2)
                else:
                    layout = json.loads(self._handle.layout_json())
                    w_px = max(
                        1, round(float(layout["figure_width_pt"]) / 72.0 * eff_dpi)
                    )
                    h_px = max(
                        1, round(float(layout["figure_height_pt"]) / 72.0 * eff_dpi)
                    )
                bundle["image/png"] = png_bytes
                metadata["image/png"] = {"width": w_px, "height": h_px}
            if _allowed("text/plain"):
                bundle["text/plain"] = repr(self)
            return bundle, metadata

        bundle = {}
        eff_dpi = (
            self._effective_repr_dpi(dpi)
            if (dpi is not None or rc.is_explicit("dpi"))
            else None
        )
        for mime in candidates:
            if not _allowed(mime):
                continue
            if mime == "image/png":
                bundle[mime] = (
                    self.to_png(dpi=eff_dpi)
                    if eff_dpi is not None
                    else self.to_png(dpi=self._effective_repr_dpi())
                )
            elif mime == "image/svg+xml":
                bundle[mime] = self.to_svg()
            elif mime == "application/pdf":
                bundle[mime] = self.to_pdf()
            elif mime == "text/html":
                bundle[mime] = self._render_repr_html_direct()
            elif mime == "text/plain":
                bundle[mime] = repr(self)
        return bundle
