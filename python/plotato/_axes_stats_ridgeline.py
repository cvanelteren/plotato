"""Ridgeline, bxp, chord, graph, phylogeny, circos, BED, and ECDF methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING, cast
from ._typing import ArrayLike, ColorLike, ColorSequence, ColormapLike, DataContainer
import numpy as np
from .colors import Colormap, resolve_cmap_name

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesStatsRidgelineMixin(_MixinBase):
    """Ridgeline, bxp, chord, graph, phylogeny, circos, BED, and ECDF methods for Plotato Axes."""

    def ridgeline(
        self,
        data: ArrayLike | DataContainer,
        labels: Sequence[str] | None = None,
        overlap: float = 1.5,
        *,
        bandwidth: float | None = None,
        bw: float | None = None,
        show_medians: bool = False,
        cmap: ColormapLike | None = None,
        colors: ColorLike | ColorSequence | None = None,
        facecolor: ColorLike | ColorSequence | None = None,
        fc: ColorLike | ColorSequence | None = None,
        color: ColorLike | ColorSequence | None = None,
        alpha: float = 0.85,
        edgecolor: ColorLike | ColorSequence | None = None,
        ec: ColorLike | ColorSequence | None = None,
        linewidth: float = 1.1,
        lw: float | None = None,
        kde_points: int = 160,
        points: int | None = None,
        normalize_each: bool = True,
        baseline_step: float = 1.0,
        positions: Sequence[float] | None = None,
        **kwargs: Any,
    ) -> list[object]:
        r"""Draw a stacked overlapping KDE or histogram ridgeline ("joy") plot.

        Renders multiple 1D distributions offset vertically with controllable
        overlap, optional median tick markers, per-ridge or colormap coloring,
        and delegation to :func:`plotato.extra_plots.ridgeline` for histogram
        or advanced positioning options.

        Parameters
        ----------
        data : sequence of 1D arrays, 2D array, mapping, or DataFrame
            Group sample distributions to stack vertically (mapping keys supply
            default ridge labels when ``labels`` is ``None``).
        labels : sequence of str or None, optional
            Tick labels along the vertical ridge axis.
        overlap : float, default 1.5
            Peak amplitude scaling relative to ``baseline_step`` (values above
            ``1.0`` overlap adjacent ridges).
        bandwidth : float or None, optional
            Explicit Gaussian KDE bandwidth in data units (takes precedence
            over ``bw``).
        bw : float or None, optional
            Short alias for ``bandwidth``.
        show_medians : bool, default False
            If ``True``, draw vertical median tick lines inside each density
            ridge.
        cmap : str or Colormap or None, optional
            Colormap mapping ridge index/position to fill colors.
        colors : str, sequence of str, or Cycle, optional
            Explicit per-ridge fill colors when ``cmap`` is ``None``.
        facecolor : str, sequence of str, or None, optional
            Explicit ridge fill color(s) overriding ``colors``.
        fc : str, sequence of str, or None, optional
            Short alias for ``facecolor`` specifying ridge fill color(s).
        color : str, sequence of str, or None, optional
            Fallback fill color(s) when ``colors`` and ``facecolor`` are omitted.
        alpha : float, default 0.85
            Fill opacity of ridge polygons in ``[0, 1]``.
        edgecolor : str, sequence of str, or None, optional
            Outline stroke color along each ridge curve (overridden by ``ec``).
        ec : str, sequence of str, or None, optional
            Short alias for ``edgecolor`` specifying ridge outline color(s).
        linewidth : float, default 1.1
            Outline stroke width in points (overridden by ``lw``).
        lw : float or None, optional
            Short alias for ``linewidth``.
        kde_points : int, default 160
            Number of evaluation points per Gaussian KDE curve.
        points : int or None, optional
            Alias overriding ``kde_points`` when set.
        normalize_each : bool, default True
            If ``True``, normalize each ridge independently to peak height ``1``
            before scaling by ``overlap``; if ``False``, share a common density
            scale across ridges.
        baseline_step : float, default 1.0
            Vertical spacing in y-axis units between consecutive ridge
            baselines.
        positions : sequence of float or None, optional
            Optional explicit continuous vertical baseline coordinates for each
            ridge.
        **kwargs : Any
            Additional keyword arguments forwarded to
            :func:`plotato.extra_plots.ridgeline` (such as ``hist=True``,
            ``bins``, ``colorbar``, ``height``).

        Returns
        -------
        list of Any
            Handles/metadata entries for the rendered ridge curves.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(11)
        >>> cohorts = {f"20{y}": rng.normal(14.0 + 0.6 * idx, 2.2, size=150) for idx, y in enumerate([20, 22, 24, 26])}
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.2)
        >>> ax.ridgeline(cohorts, overlap=1.6, cmap="viridis", show_medians=True)
        >>> ax.format(xlabel="Annual anomaly ($\\Delta T$, K)", title="Decadal Shift")
        >>> fig.save("ax_ridgeline_shift.svg")
        """
        legacy_keys = (
            "hist",
            "bins",
            "histtype",
            "horizontal",
            "height",
            "fill",
            "linestyle",
            "ls",
            "bw_method",
            "kde_kw",
            "hist_kw",
            "norm",
            "vmin",
            "vmax",
            "colorbar",
            "colorbar_kw",
        )
        if any(kwargs.get(k) is not None for k in legacy_keys):
            from . import extra_plots as _extra_plots

            if TYPE_CHECKING:
                self = cast("Axes", self)
            return _extra_plots.ridgeline(
                self,
                data,
                labels=labels,
                overlap=overlap,
                colors=colors,
                alpha=alpha,
                edgecolor=edgecolor if edgecolor is not None else "#22252A",
                linewidth=linewidth,
                bw=bandwidth if bandwidth is not None else bw,
                cmap=cmap,
                facecolor=facecolor,
                fc=fc,
                ec=ec,
                lw=lw,
                color=color,
                positions=positions,
                points=points if points is not None else kde_points,
                **kwargs,
            )

        groups, auto_labels = self._normalize_distribution_groups(data)
        n_groups = len(groups)
        eff_labels = (
            [str(lbl) for lbl in labels]
            if labels is not None
            else (auto_labels if auto_labels is not None else None)
        )
        if eff_labels is not None and len(eff_labels) != n_groups:
            raise ValueError(
                f"Number of labels ({len(eff_labels)}) must match number of distributions ({n_groups})"
            )
        if n_groups == 0 or not any(np.any(np.isfinite(g)) for g in groups):
            raise ValueError("No valid distributions to plot")

        pos_arr: np.ndarray | None = None
        if positions is not None:
            pos_arr = np.asarray(positions, dtype=np.float64).ravel()
            if pos_arr.size != n_groups:
                raise ValueError(
                    f"Number of positions ({pos_arr.size}) must match number of distributions ({n_groups})"
                )

        eff_bw = bandwidth if bandwidth is not None else bw
        eff_ec = edgecolor if ec is None else ec
        eff_lw = float(lw) if lw is not None else float(linewidth)
        eff_pts = int(points) if points is not None else int(kde_points)

        eff_colors_raw = (
            facecolor
            if facecolor is not None
            else (fc if fc is not None else (colors if colors is not None else color))
        )
        color_list = self._normalize_color_list(eff_colors_raw)

        cmap_name: str | None = None
        if cmap is not None:
            if isinstance(cmap, Colormap):
                cmap_name = cmap.to_plotato_name()
            else:
                cmap_name = resolve_cmap_name(str(cmap))

        self._handle.add_ridgeline(
            self._id,
            groups,
            labels=eff_labels,
            overlap=float(overlap),
            bandwidth=float(eff_bw) if eff_bw is not None else None,
            show_medians=bool(show_medians),
            cmap=cmap_name,
            colors=color_list,
            alpha=float(alpha),
            edgecolor=str(eff_ec) if eff_ec is not None else None,
            linewidth=eff_lw,
            kde_points=eff_pts,
            normalize_each=bool(normalize_each),
            baseline_step=float(baseline_step),
            positions=pos_arr,
        )
        return [
            {
                "axes": self,
                "index": i,
                "label": eff_labels[i] if eff_labels is not None else "",
            }
            for i in range(n_groups)
        ]

    joyplot = ridgeline

    def ridgelineh(self, dataset: ArrayLike | DataContainer, **kwargs: Any) -> Axes:
        r"""Draw a horizontal overlapping KDE or histogram ridgeline plot.

        Convenience method delegating to :func:`plotato.extra_plots.ridgelineh`.

        Parameters
        ----------
        dataset : sequence of 1D arrays, 2D array, mapping, or DataFrame
            Group sample distributions to stack horizontally along x.
        **kwargs : Any
            Additional options forwarded to
            :func:`plotato.extra_plots.ridgelineh`, including ``labels``,
            ``overlap``, ``colors``, ``cmap``, ``alpha``, ``hist``, and ``bw``.

        Returns
        -------
        list of Any
            List of rendered horizontal ridge artist handles.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(24)
        >>> strata = {f"S{i}": rng.normal(10.0 + 1.8 * i, 1.3, size=120) for i in range(4)}
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.0)
        >>> ax.ridgelineh(strata, overlap=0.5, cmap="magma")
        >>> ax.format(ylabel="Porosity ($\\phi$, %)", title="Core Strata Profiles")
        >>> fig.save("ax_ridgelineh_porosity.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return cast("Axes", _extra_plots.ridgelineh(self, dataset, **kwargs))

    def bxp(self, bxpstats: Any, **kwargs: Any) -> Axes:
        r"""Draw box-and-whisker plots directly from precomputed summary statistics dicts.

        Convenience method delegating to :func:`plotato.extra_plots.bxp`.

        Parameters
        ----------
        bxpstats : sequence of mapping of str to Any
            Sequence of summary-statistic dicts containing ``'med'``, ``'q1'``,
            ``'q3'``, ``'whislo'``, and ``'whishi'`` (plus optional ``'fliers'``
            and ``'label'``).
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.bxp`,
            including ``positions``, ``vert``, ``widths``, ``color``, and
            ``showfliers``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> stats = [
        ...     {"label": "Run A", "whislo": 1.4, "q1": 2.1, "med": 2.8, "q3": 3.5, "whishi": 4.4, "fliers": [5.1]},
        ...     {"label": "Run B", "whislo": 1.9, "q1": 2.6, "med": 3.3, "q3": 4.0, "whishi": 4.9, "fliers": []},
        ... ]
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=2.8)
        >>> ax.bxp(stats, widths=0.5, showfliers=True)
        >>> ax.format(ylabel="Error norm ($\\|r\\|_2$)", title="Precomputed Summary Boxes")
        >>> fig.save("ax_bxp_summary.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.bxp(self, bxpstats, **kwargs)

    def chord(self, matrix: ArrayLike, **kwargs: Any) -> Axes:
        r"""Draw a circular chord diagram showing weighted flows between nodes.

        Convenience method delegating to :func:`plotato.extra_plots.chord`.

        Parameters
        ----------
        matrix : 2D square array-like or DataFrame
            Square ``(N, N)`` matrix of non-negative pairwise flow magnitudes
            from row ``i`` to column ``j``.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.chord`,
            including ``labels``, ``colors``, ``gap_deg``, ``alpha``,
            ``radius``, ``inner_radius``, ``fontsize``, and ``start_angle_deg``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> mat = np.array([
        ...     [0.0, 12.0, 7.0, 4.0],
        ...     [9.0, 0.0, 15.0, 6.0],
        ...     [5.0, 11.0, 0.0, 10.0],
        ...     [3.0, 8.0, 13.0, 0.0],
        ... ])
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.8)
        >>> ax.chord(mat, labels=["EU", "US", "APAC", "LATAM"], gap_deg=2.5, alpha=0.56)
        >>> ax.format(title="Trade Flow Matrix")
        >>> fig.save("ax_chord_trade.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.chord(self, matrix, **kwargs)

    chord_diagram = chord

    def graph(self, edges_or_adj: object, **kwargs: Any) -> Axes:
        r"""Draw a network graph with spring, circular, grid, or spectral layout.

        Convenience method delegating to :func:`plotato.extra_plots.graph`.

        Parameters
        ----------
        edges_or_adj : sequence of edges, 2D ndarray, or NetworkX-like graph
            Graph input as an edge list ``[(u, v[, w]), ...]``, a square
            ``(N, N)`` adjacency matrix, or a duck-typed NetworkX graph.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.graph`,
            including ``nodes``, ``pos``, ``layout``, ``node_color``,
            ``node_size``, ``edge_color``, ``directed``, ``labels``, ``seed``.

        Returns
        -------
        tuple of (_GraphOffsetProxy, _GraphOffsetProxy, dict or bool)
            Node offsets, edge midpoints, and label handle map returned by
            :func:`plotato.extra_plots.graph`.

        Examples
        --------
        >>> import plotato as plt
        >>> edges = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A"), ("A", "C"), ("B", "E")]
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.4)
        >>> ax.graph(edges, layout="spring", labels=True, node_color="#0f766e", seed=8)
        >>> ax.format(title="Interaction Network")
        >>> fig.save("ax_graph_network.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return cast("Axes", _extra_plots.graph(self, edges_or_adj, **kwargs))

    def phylogeny(self, tree: Any, **kwargs: Any) -> Axes:
        r"""Draw a rectangular or circular phylogenetic tree from Newick, dict, or linkage data.

        Convenience method delegating to :func:`plotato.extra_plots.phylogeny`.

        Parameters
        ----------
        tree : str, nested mapping, or 2D ndarray of shape ``(n - 1, 4)``
            Tree structure as a Newick string, nested dictionary of clade
            branch lengths, or SciPy-style hierarchical linkage matrix.
        **kwargs : Any
            Additional options forwarded to
            :func:`plotato.extra_plots.phylogeny`, including ``orientation``,
            ``branch_color``, ``linewidth``, ``show_labels``, ``circular``,
            ``ladderize``, and ``node_size``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> nwk = "((Alpha:0.15,Beta:0.22):0.18,(Gamma:0.31,(Delta:0.12,Epsilon:0.14):0.16):0.11);"
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=3.0)
        >>> ax.phylogeny(nwk, orientation="right", ladderize=True, node_size=16.0)
        >>> ax.format(title="Clade Phylogram")
        >>> fig.save("ax_phylogeny_clade.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.phylogeny(self, tree, **kwargs)

    def circos(self, chromosomes: object, **kwargs: Any) -> object:
        r"""Render a circular genomic Circos ideogram with concentric tracks and synteny ribbons.

        Dispatches automatically between :func:`plotato.bio.cytometry_circos.circos`
        (standard genomic chromosome/track/ribbon plots) and
        :func:`plotato.extra_plots.circos` (legacy ``links``/``bed``/``heatmap``
        track specs).

        Parameters
        ----------
        chromosomes : mapping of str to float or sequence of (str, float) or sector specs
            Ordered chromosome/sector definitions specifying each sector's name
            and length (for example ``{"chr1": 249.0, "chr2": 242.0}`` or a
            list of ``(name, size)`` tuples).
        **kwargs : Any
            Concentric track definitions (``tracks``), synteny links
            (``ribbons`` or ``links``), angular spacing (``gap_deg``), color
            palettes, and label styling options forwarded to the Circos builder.

        Returns
        -------
        Axes or CircosResult
            Rendered axes or Circos result container returned by the underlying
            Circos implementation.

        Examples
        --------
        >>> import plotato as plt
        >>> chroms = {"chr1": 249.0, "chr2": 242.0, "chr3": 198.0, "chr4": 190.0}
        >>> links = [("chr1", 30.0, 75.0, "chr3", 40.0, 90.0), ("chr2", 80.0, 130.0, "chr4", 25.0, 70.0)]
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=4.0)
        >>> ax.circos(chroms, links=links)
        >>> ax.format(title="Synteny Ideogram")
        >>> fig.save("ax_circos_synteny.svg")
        """
        use_legacy = any(k in kwargs for k in ("links", "colors", "fontsize"))
        if not use_legacy and "tracks" in kwargs and kwargs["tracks"] is not None:
            for trk in kwargs["tracks"]:
                if not isinstance(trk, Mapping):
                    continue
                tkind = str(trk.get("kind", trk.get("type", ""))).strip().lower()
                if tkind in ("bed", "heatmap", "chord"):
                    use_legacy = True
                    break
                raw_data = trk.get("data")
                if isinstance(raw_data, (list, tuple)) and raw_data:
                    first = raw_data[0]
                    if (
                        isinstance(first, (list, tuple))
                        and len(first) >= 4
                        and isinstance(first[3], (int, float, np.number))
                        and not isinstance(first[3], bool)
                    ):
                        use_legacy = True
                        break
        if use_legacy:
            from . import extra_plots as _extra_plots

            if TYPE_CHECKING:
                self = cast("Axes", self)
            return _extra_plots.circos(self, chromosomes, **kwargs)
        from .bio import cytometry_circos as _cytometry_circos

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _cytometry_circos.circos(self, chromosomes, **kwargs)

    def circos_bed(self, sectors: Any, bed_records: Any, **kwargs: Any) -> Axes:
        r"""Draw a circular Circos plot populated with genomic BED interval tracks.

        Convenience method delegating to :func:`plotato.extra_plots.circos_bed`.

        Parameters
        ----------
        sectors : mapping of str to float or sequence of (str, float)
            Chromosome/sector name-to-length definitions forming the outer
            ideogram ring.
        bed_records : sequence of BED tuples/dicts or str
            Genomic interval records ``(chrom, start, end[, name[, score]])``,
            dicts, or BED-formatted text lines to plot along the circular track.
        **kwargs : Any
            Additional styling and track options forwarded to
            :func:`plotato.extra_plots.circos_bed`.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> sectors = {"chr1": 100.0, "chr2": 85.0, "chr3": 70.0}
        >>> bed_rows = [("chr1", 10.0, 28.0, "Peak1", 0.9), ("chr2", 22.0, 46.0, "Peak2", 0.7), ("chr3", 15.0, 38.0, "Peak3", 0.8)]
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.8)
        >>> ax.circos_bed(sectors, bed_rows)
        >>> ax.format(title="Circular ChIP-seq Peaks")
        >>> fig.save("ax_circos_bed_peaks.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.circos_bed(self, sectors, bed_records, **kwargs)

    def bed(self, bed_records: Any, **kwargs: Any) -> Axes:
        r"""Draw a linear genomic BED interval track on this axes.

        Convenience method delegating to :func:`plotato.extra_plots.bed`.

        Parameters
        ----------
        bed_records : sequence of BED tuples/dicts or str
            Genomic interval annotations ``(chrom, start, end[, name[, score]])``,
            dicts, or BED-formatted text lines to render as linear interval
            blocks.
        **kwargs : Any
            Additional layout and styling options forwarded to
            :func:`plotato.extra_plots.bed`.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> exons = [
        ...     ("chr1", 100, 320, "Exon1", 0.9),
        ...     ("chr1", 520, 760, "Exon2", 0.8),
        ...     ("chr1", 980, 1280, "Exon3", 0.95),
        ... ]
        >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.2)
        >>> ax.bed(exons)
        >>> ax.format(xlabel="Genomic position ($x$, bp)", title="Linear BED Intervals")
        >>> fig.save("ax_bed_exons.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.bed(self, bed_records, **kwargs)

    def ecdf(self, data: ArrayLike | DataContainer, **kwargs: Any) -> Axes:
        r"""Draw an empirical cumulative distribution function (ECDF) or CCDF.

        Convenience method delegating to :func:`plotato.extra_plots.ecdf`.

        Parameters
        ----------
        data : array-like
            1D (or flattenable) numeric sample observations (non-finite values
            are excluded before sorting).
        **kwargs : Any
            Additional options forwarded to :func:`plotato.extra_plots.ecdf`,
            including ``complementary``, ``color``, ``linewidth``, and
            ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(37)
        >>> wait_times = rng.exponential(scale=4.5, size=220)
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.6)
        >>> ax.ecdf(wait_times, color="#0f766e", linewidth=1.8, label="Empirical")
        >>> ax.format(xlabel="Inter-arrival time ($\\Delta t$, s)", ylabel="Cumulative probability ($F$)")
        >>> ax.legend(loc="lr")
        >>> fig.save("ax_ecdf_arrivals.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.ecdf(self, data, **kwargs)
