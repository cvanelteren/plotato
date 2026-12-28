"""Spec serialization, rendering, and export methods for Plotato Grammar."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, TYPE_CHECKING, cast

from . import _plotato as _native
from ._grammar_data import _figure_from_handle, _prepare_native_data
from .figure import Figure


if TYPE_CHECKING:
    from ._grammar import Grammar
    from ._typing_hosts import _GrammarMixinHost as _MixinBase
else:
    _MixinBase = object


class _GrammarRenderMixin(_MixinBase):
    """Mixin providing methods for ``Grammar``."""

    def to_spec_dict(self) -> dict[str, Any]:
        """Return a deep copy of the declarative JSON-compatible grammar specification.

        Returns
        -------
        dict of str to Any
            Deep copy of the internal grammar spec dictionary.
        """
        return copy.deepcopy(self._spec)

    def to_spec_json(self) -> str:
        """Serialize the declarative grammar specification to JSON.

        Returns
        -------
        str
            JSON string representing this grammar specification.
        """
        return json.dumps(self._spec)

    def render(self) -> Figure:
        """Compile this grammar in Rust and return a Plotato :class:`Figure`.

        Returns
        -------
        Figure
            Rendered live Plotato figure ready for inspection or export.
        """
        if self._density_layers:
            from .grammar_plus import (
                _compile_density_only_grammar,
                _overlay_density_layers,
            )

            has_data_layers = any(
                layer.get("geom") not in ("h_line", "v_line")
                for layer in self._spec["layers"]
            )
            if not has_data_layers:
                compiled_spec, kde_table = _compile_density_only_grammar(
                    cast("Grammar", self)
                )
                prepared = _prepare_native_data(kde_table)
                handle = _native.compile_grammar_py(json.dumps(compiled_spec), prepared)
                return _figure_from_handle(handle)

            prepared = _prepare_native_data(self._data)
            handle = _native.compile_grammar_py(self.to_spec_json(), prepared)
            fig = _figure_from_handle(handle)
            _overlay_density_layers(cast("Grammar", self), fig)
            return fig

        prepared = _prepare_native_data(self._data)
        handle = _native.compile_grammar_py(self.to_spec_json(), prepared)
        return _figure_from_handle(handle)

    def build(self) -> Figure:
        """Compile this grammar to a :class:`Figure` (alias for :meth:`render`).

        Returns
        -------
        Figure
            Rendered live Plotato figure.
        """
        return self.render()

    def to_svg(self) -> str:
        """Compile and render directly to vector SVG text.

        Returns
        -------
        str
            UTF-8 SVG markup string.
        """
        return self.render().to_svg()

    def to_pdf(self) -> bytes:
        """Compile and render directly to vector PDF bytes.

        Returns
        -------
        bytes
            Raw PDF document bytes.
        """
        return self.render().to_pdf()

    def to_png(self, dpi: float | None = None) -> bytes:
        """Compile and render directly to PNG bytes.

        Parameters
        ----------
        dpi : float, optional
            Output raster resolution in dots per inch (defaults to figure DPI).

        Returns
        -------
        bytes
            PNG-encoded image bytes.
        """
        fig = self.render()
        return fig.to_png(dpi=dpi)

    def to_tiff(
        self,
        dpi: float | None = None,
        *,
        compression: str = "lzw",
        backend: str | None = None,
        alpha: bool | None = None,
    ) -> bytes:
        """Compile and render directly to publication lossless TIFF bytes.

        Parameters
        ----------
        dpi : float, optional
            Output raster resolution in dots per inch.
        compression : {'lzw', 'deflate', 'none'}, default 'lzw'
            Lossless TIFF compression codec.
        backend : str, optional
            Optional raster backend override (``"cpu"``, ``"wgpu"``).
        alpha : bool, optional
            Explicitly include or strip the alpha channel.

        Returns
        -------
        bytes
            Lossless TIFF-encoded image bytes.
        """
        fig = self.render()
        return fig.to_tiff(
            dpi=dpi, compression=compression, backend=backend, alpha=alpha
        )

    def to_html(self) -> str:
        """Compile and render directly to interactive HTML.

        Returns
        -------
        str
            Standalone interactive HTML5 document string.
        """
        return self.render().to_html()

    def save(self, path: str | Path, **kwargs: Any) -> Any:
        """Compile and save directly to ``.svg``, ``.pdf``, ``.png``, ``.tif``, ``.tiff``, ``.html``, or ``.typ``.

        Parameters
        ----------
        path : str or Path
            Output file path or writable file-like buffer forwarded to :meth:`Figure.save`.
        **kwargs : Any
            Additional export options (``dpi``, ``backend``, ``format``, ``transparent``)
            forwarded to :meth:`Figure.save`.

        Returns
        -------
        Path or None
            Output ``Path`` when writing to disk, or ``None`` for buffers.
        """
        return self.render().save(path, **kwargs)

    def _repr_svg_(self) -> str:
        return self.to_svg()

    def _repr_png_(self) -> bytes:
        return self.to_png()
