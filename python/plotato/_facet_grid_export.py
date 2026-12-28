"""Export, display, and rich representation methods for FacetGrid."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .figure import Figure

if TYPE_CHECKING:
    from pathlib import Path


if TYPE_CHECKING:
    from ._typing_hosts import _FacetGridMixinHost as _MixinBase
else:
    _MixinBase = object


class _FacetGridExportMixin(_MixinBase):
    """Mixin providing methods for ``FacetGrid``."""

    # ── Display & export delegation ─────────────────────────────────────────

    def save(self, path: str | Path | Any, **kwargs: Any) -> Path | None:
        """Save the facet figure to disk or a buffer (delegates to :meth:`Figure.save`).

        Parameters
        ----------
        path : str, Path, or file-like
            Destination file path or writable buffer.
        **kwargs : Any
            Export options (``dpi``, ``format``, ``backend``, ``transparent``) forwarded
            to :meth:`Figure.save`.

        Returns
        -------
        Path or None
            Resolved output ``Path`` when writing to disk, or ``None`` for buffers.

        Examples
        --------
        >>> import io
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> buf = io.BytesIO()
        >>> plt.facet(data, x="x", y="y", col="p", kind="line").save(buf, format="svg")
        >>> assert b"<svg" in buf.getvalue()
        """
        return self.fig.save(path, **kwargs)

    def to_svg(self, **kwargs: Any) -> str:
        """Render the facet figure to SVG (delegates to :meth:`Figure.to_svg`).

        Parameters
        ----------
        **kwargs : Any
            Optional backend overrides forwarded to :meth:`Figure.to_svg`.

        Returns
        -------
        str
            UTF-8 vector SVG document string.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> svg = plt.facet(data, x="x", y="y", col="p", kind="line").to_svg()
        >>> assert "<svg" in svg
        """
        return self.fig.to_svg(**kwargs)

    def to_png(self, **kwargs: Any) -> bytes:
        """Render the facet figure to PNG bytes (delegates to :meth:`Figure.to_png`).

        Parameters
        ----------
        **kwargs : Any
            Optional ``dpi`` and ``backend`` overrides forwarded to :meth:`Figure.to_png`.

        Returns
        -------
        bytes
            PNG-encoded image bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> png = plt.facet(data, x="x", y="y", col="p", kind="line").to_png(dpi=72, backend="cpu")
        >>> assert png[1:4] == b"PNG"
        """
        return self.fig.to_png(**kwargs)

    def to_tiff(self, **kwargs: Any) -> bytes:
        """Render the facet figure to publication lossless TIFF bytes (delegates to :meth:`Figure.to_tiff`).

        Parameters
        ----------
        **kwargs : Any
            Optional ``dpi``, ``compression``, ``backend``, and ``alpha`` overrides
            forwarded to :meth:`Figure.to_tiff`.

        Returns
        -------
        bytes
            Lossless TIFF-encoded image bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> tiff = plt.facet(data, x="x", y="y", col="p", kind="line").to_tiff(dpi=72, backend="cpu")
        >>> assert tiff[:2] == b"II"
        """
        return self.fig.to_tiff(**kwargs)

    def to_pdf(self, **kwargs: Any) -> bytes:
        """Render the facet figure to vector PDF bytes (delegates to :meth:`Figure.to_pdf`).

        Parameters
        ----------
        **kwargs : Any
            Optional ``backend`` and ``compress`` overrides forwarded to :meth:`Figure.to_pdf`.

        Returns
        -------
        bytes
            Raw PDF document bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> pdf = plt.facet(data, x="x", y="y", col="p", kind="line").to_pdf()
        >>> assert pdf.startswith(b"%PDF")
        """
        return self.fig.to_pdf(**kwargs)

    def to_embed_html(self, **kwargs: Any) -> str:
        """Render interactive embeddable HTML (delegates to :meth:`Figure.to_embed_html`).

        Parameters
        ----------
        **kwargs : Any
            Optional ``include_js``, ``facecolor``, and ``linked_brush`` options
            forwarded to :meth:`Figure.to_embed_html`.

        Returns
        -------
        str
            Self-contained interactive HTML fragment string.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> html = plt.facet(data, x="x", y="y", col="p", kind="line").to_embed_html()
        >>> assert "<div" in html
        """
        return self.fig.to_embed_html(**kwargs)

    def to_json(self) -> str:
        """Serialize the figure specification to JSON (delegates to :meth:`Figure.to_json`).

        Returns
        -------
        str
            Canonical JSON string for the underlying ``FigureSpec``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> spec_json = plt.facet(data, x="x", y="y", col="p", kind="line").to_json()
        >>> assert len(spec_json) > 0
        """
        return self.fig.to_json()

    def show(self, **kwargs: Any) -> Figure | None:
        """Display the facet figure (delegates to :meth:`Figure.show`).

        Parameters
        ----------
        **kwargs : Any
            Optional ``title``, ``window``, and ``block`` options forwarded to :meth:`Figure.show`.

        Returns
        -------
        Figure or None
            Parent :class:`Figure` (or ``None`` when rendered inline in a notebook).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "p": ["A"] * 25 + ["B"] * 25}
        >>> g = plt.facet(data, x="x", y="y", col="p", kind="line")
        >>> g.show(window=False)
        """
        return self.fig.show(**kwargs)

    def _repr_png_(self) -> bytes | None:
        return self.fig._repr_png_()

    def _repr_svg_(self) -> str | None:
        return self.fig._repr_svg_()

    def _repr_pdf_(self) -> bytes | None:
        return self.fig._repr_pdf_()

    def _repr_html_(self) -> str | None:
        return self.fig._repr_html_()

    def _repr_mimebundle_(
        self,
        include: Sequence[str] | set[str] | str | None = None,
        exclude: Sequence[str] | set[str] | str | None = None,
        dpi: float | None = None,
    ) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
        """Delegate rich notebook / Quarto MIME bundle rendering to ``self.fig``."""
        return self.fig._repr_mimebundle_(include=include, exclude=exclude, dpi=dpi)

    def __repr__(self) -> str:
        parts = [f"nrows={self.nrows}", f"ncols={self.ncols}"]
        if self.row_var is not None:
            parts.append(f"row={self.row_var!r}")
        if self.col_var is not None:
            parts.append(f"col={self.col_var!r}")
        if self.hue_var is not None:
            parts.append(f"hue={self.hue_var!r}")
        return f"FacetGrid({', '.join(parts)})"
