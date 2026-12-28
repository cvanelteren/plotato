"""Legend, colorbar, and export methods for :class:`BrokenAxes`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

from .._bridge import figure_bridge
from .._typing import LegendLoc
from ..axes import Axes, Mappable, _ArtistHandle
from ..figure import Figure
from ..legends import _flatten_legend_handles
from ._broken_axis_core import _BrokenAxesCore
from ._broken_axis_segments import _OUTER_LEGEND_LOCS
from ._common import first_not_none

if TYPE_CHECKING:
    from .broken_axis import BrokenAxes


class _BrokenAxesGuidesMixin(_BrokenAxesCore):
    """Mixin providing legend, colorbar, and export helpers on :class:`BrokenAxes`."""

    def legend(
        self,
        *args: Any,
        loc: LegendLoc | str | None = None,
        handles: Sequence[object] | None = None,
        labels: Sequence[object] | None = None,
        **kwargs: Any,
    ) -> Figure:
        """Add a unified legend collecting deduplicated entries across all broken panels.

        Parameters
        ----------
        *args : Any
            Optional Matplotlib-style positional arguments: ``(loc,)``,
            ``(handles,)``, ``(labels,)``, or ``(handles, labels)``.
        loc : LegendLoc, str, or None, optional
            Legend location (default ``'ur'``). Outer locations such as
            ``'t'``/``'top'``, ``'b'``/``'bottom'``, ``'l'``/``'left'``,
            ``'r'``/``'right'`` place a figure/slot-level legend; inner
            locations anchor to the matching corner sub-axes.
        handles : sequence of artist handles or None, optional
            Explicit handles to display instead of auto-collecting across all
            broken panels.
        labels : sequence of str or None, optional
            Explicit legend labels matching ``handles``.
        **kwargs : Any
            Additional legend styling keyword arguments forwarded to
            ``Figure.legend()`` (such as ``ncols``, ``frame``, ``title``).

        Returns
        -------
        Figure
            Parent :class:`Figure` instance with the unified legend attached.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 40), np.linspace(30.0, 35.0, 40)])
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (30.0, 35.0)], refwidth=4.6)
        >>> bax.plot(x, np.exp(-0.2 * x), color="#1d4ed8", label="Control")
        >>> bax.plot(x, 0.7 * np.exp(-0.12 * x), color="#dc2626", label="Treated")
        >>> bax.legend(loc="ur", frame=True)
        >>> bax.save("broken_axes_legend.svg")
        """
        if len(args) == 1:
            a0 = args[0]
            if isinstance(a0, str):
                loc = loc if loc is not None else a0
            elif isinstance(a0, (_ArtistHandle, Mappable, Axes)):
                handles = [a0]
            elif (
                isinstance(a0, (list, tuple))
                and a0
                and not all(isinstance(v, str) for v in a0)
            ):
                handles = a0
            else:
                labels = a0
        elif len(args) == 2:
            handles, labels = args
        elif len(args) > 2:
            raise TypeError(
                f"legend() expected at most 2 positional arguments, got {len(args)}"
            )

        if handles is not None:
            handles = _flatten_legend_handles(handles)[0]

        eff_loc = str(loc if loc is not None else "ur")
        norm_loc = eff_loc.strip().lower().replace("_", " ")
        all_ids = [ax._id for ax in self.axs.flat]

        if norm_loc in _OUTER_LEGEND_LOCS:
            if self._host_ax is not None and "ax" not in kwargs:
                return self.fig.legend(
                    loc=eff_loc,
                    ax=self._host_ax,
                    handles=handles,
                    labels=labels,
                    axes_ids=all_ids,
                    **kwargs,
                )
            return self.fig.legend(
                loc=eff_loc, handles=handles, labels=labels, axes_ids=all_ids, **kwargs
            )

        rm, cm = self._nrows // 2, self._ncols // 2
        anchors = {
            "best": (0, -1),
            "ur": (0, -1),
            "upper right": (0, -1),
            "ul": (0, 0),
            "upper left": (0, 0),
            "lr": (-1, -1),
            "lower right": (-1, -1),
            "ll": (-1, 0),
            "lower left": (-1, 0),
            "uc": (0, cm),
            "upper center": (0, cm),
            "lc": (-1, cm),
            "lower center": (-1, cm),
            "cl": (rm, 0),
            "center left": (rm, 0),
            "cr": (rm, -1),
            "center right": (rm, -1),
            "c": (rm, cm),
            "center": (rm, cm),
        }
        ar, ac = anchors.get(norm_loc, (0, -1))
        return self.fig.legend(
            loc=eff_loc,
            ax=self.axs[ar, ac],
            handles=handles,
            labels=labels,
            axes_ids=all_ids,
            **kwargs,
        )

    def colorbar(
        self, mappable: object = None, *, loc: LegendLoc | str = "r", **kwargs: Any
    ) -> Any:
        """Attach a shared colorbar to the broken-axis layout.

        Parameters
        ----------
        mappable : Mappable or None, optional
            Scalar :class:`Mappable` returned by :meth:`scatter`. Defaults to
            the most recent mappable created on this :class:`BrokenAxes`.
        loc : LegendLoc or str, default 'r'
            Outer side where the colorbar is placed (e.g. ``'r'``, ``'b'``,
            ``'t'``, ``'l'``).
        **kwargs : Any
            Additional keyword arguments forwarded to ``Figure.colorbar()``
            (such as ``label``, ``ticks``, ``width``).

        Returns
        -------
        Any
            Result returned by ``Figure.colorbar()``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> rng = np.random.default_rng(8)
        >>> x = np.concatenate([rng.uniform(0.0, 4.0, 25), rng.uniform(20.0, 24.0, 25)])
        >>> y = rng.normal(10.0, 2.0, 50)
        >>> bax = broken_axes(xlims=[(0.0, 4.0), (20.0, 24.0)], refwidth=4.6)
        >>> m = bax.scatter(x, y, c=y, cmap="viridis", s=38)
        >>> bax.colorbar(m, loc="r", label="Temperature ($T$, °C)")
        >>> bax.save("broken_axes_colorbar.svg")
        """
        if self._host_ax is not None and "ax" not in kwargs:
            kwargs = {**kwargs, "ax": self._host_ax}
        return self.fig.colorbar(
            first_not_none(mappable, self._last_mappable), loc=loc, **kwargs
        )

    def save(self, path: object, **kwargs: Any) -> BrokenAxes:
        """Save the parent broken-axis figure to disk (SVG, PNG, PDF, TIFF, HTML, or Typst).

        Parameters
        ----------
        path : str or pathlib.Path
            Destination file path whose extension selects the output format.
        **kwargs : Any
            Additional export options forwarded to ``Figure.save()`` (such as
            ``dpi`` or ``backend``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 4.0, 30), np.linspace(16.0, 20.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 4.0), (16.0, 20.0)], refwidth=4.4)
        >>> bax.plot(x, np.cos(0.5 * x) + 1.0, color="#0f766e")
        >>> bax.save("broken_axes_saved.svg")
        """
        self.fig.save(path, **kwargs)
        return cast("BrokenAxes", self)

    savefig = save

    def show(self, **kwargs: Any) -> BrokenAxes:
        """Display the parent broken-axis figure inline or in the native viewer.

        Parameters
        ----------
        **kwargs : Any
            Display options forwarded to ``Figure.show()`` (such as ``title``,
            ``window``, and ``block``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 4.0, 30), np.linspace(16.0, 20.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 4.0), (16.0, 20.0)], refwidth=4.4)
        >>> bax.plot(x, np.sin(x) + 2.0, color="#1d4ed8")
        >>> bax.show(window=False)
        """
        self.fig.show(**kwargs)
        return cast("BrokenAxes", self)

    def to_svg(self, backend: str | None = None) -> str:
        """Render the parent broken-axis figure to an SVG string.

        Parameters
        ----------
        backend : str or None, optional
            Optional Plotato rendering backend name (e.g. ``'cpu'`` or
            ``'auto'``).

        Returns
        -------
        str
            Complete UTF-8 SVG document text.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 30), np.linspace(20.0, 25.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (20.0, 25.0)], refwidth=4.4)
        >>> bax.plot(x, np.exp(-0.1 * x), color="#2563eb")
        >>> svg_str = bax.to_svg(backend="cpu")
        """
        return figure_bridge(self.fig).to_svg(backend)

    def to_png(self, dpi: float | None = None, backend: str | None = None) -> bytes:
        """Render the parent broken-axis figure to PNG bytes.

        Parameters
        ----------
        dpi : float or None, optional
            Output raster resolution in dots per inch. Defaults to the figure's
            configured DPI.
        backend : str or None, optional
            Optional Plotato rendering backend name (e.g. ``'cpu'``).

        Returns
        -------
        bytes
            Encoded PNG image bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 30), np.linspace(20.0, 25.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (20.0, 25.0)], refwidth=4.4)
        >>> bax.plot(x, np.exp(-0.1 * x), color="#0f766e")
        >>> png_bytes = bax.to_png(dpi=150.0, backend="cpu")
        """
        return figure_bridge(self.fig).to_png(dpi=dpi, backend=backend)

    def to_pdf(self, backend: str | None = None) -> bytes:
        """Render the parent broken-axis figure to vector PDF bytes.

        Parameters
        ----------
        backend : str or None, optional
            Optional Plotato rendering backend name (e.g. ``'cpu'``).

        Returns
        -------
        bytes
            Encoded vector PDF document bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 30), np.linspace(20.0, 25.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (20.0, 25.0)], refwidth=4.4)
        >>> bax.plot(x, np.exp(-0.1 * x), color="#7c3aed")
        >>> pdf_bytes = bax.to_pdf(backend="cpu")
        """
        return figure_bridge(self.fig).to_pdf(backend)

    def to_html(self) -> str:
        """Render the parent broken-axis figure as a standalone HTML snippet.

        Returns
        -------
        str
            Self-contained HTML markup embedding the rendered figure.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 30), np.linspace(20.0, 25.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (20.0, 25.0)], refwidth=4.4)
        >>> bax.plot(x, np.exp(-0.1 * x), color="#dc2626")
        >>> html_doc = bax.to_html()
        """
        return figure_bridge(self.fig).to_html()

    def to_typst(self) -> str:
        """Render the parent broken-axis figure to native Typst drawing markup.

        Returns
        -------
        str
            Typst source code representing the vector figure.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 30), np.linspace(20.0, 25.0, 30)])
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (20.0, 25.0)], refwidth=4.4)
        >>> bax.plot(x, np.exp(-0.1 * x), color="#b45309")
        >>> typst_src = bax.to_typst()
        """
        return figure_bridge(self.fig).to_typst()
