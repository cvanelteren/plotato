"""Geographic zoom insets, dynamical systems, and choropleth methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast
from ._typing import ArrayLike, ColorLike, ColorSequence, GuidePlacement
from ._axes_helpers import Mappable, _coerce_single_color
from ._typing import StabilityKind

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGeoBioInsetMixin(_MixinBase):
    """Geographic zoom insets, dynamical systems, and choropleth methods for Plotato Axes."""

    def geo_inset_zoom(
        self,
        extent: Sequence[float],
        bounds: Sequence[float] = (0.04, 0.04, 0.30, 0.28),
        *,
        proj: str | None = None,
        edgecolor: ColorLike | ColorSequence = "#d62728",
        facecolor: ColorLike | ColorSequence | None = None,
        fill_alpha: float = 0.14,
        linewidth: float = 1.2,
        dashed: bool = False,
        connectors: bool = True,
        title: str | None = None,
        copy_parent_layers: bool = True,
        coast: bool | None = None,
        borders: bool | None = None,
        grid: bool | None = None,
        labels: bool = False,
    ) -> Axes:
        """Create a regional geographic inset zoom callout with highlighted ROI box and leader lines.

        Draws a projected ROI bounding polygon on the parent map, creates a zoomed regional
        Geo inset map at `bounds` (in parent axes-fraction coordinates `[x, y, w, h]`), and
        connects the ROI to the inset with geodesic/crisp leader lines.

        Parameters
        ----------
        extent : sequence of 4 floats
            Regional zoom extent ``(lon_min, lon_max, lat_min, lat_max)`` in degrees.
        bounds : sequence of 4 floats, default (0.04, 0.04, 0.30, 0.28)
            Inset placement ``[x, y, width, height]`` in axes-fraction coordinates.
        proj : str, optional
            Optional map projection for the inset (defaults to PlateCarree).
        edgecolor : str, tuple, or None, default "#d62728"
            Border color specification (hex/CSS color or RGB/RGBA tuple) for the
            ROI box, inset frame, and leader lines.
        facecolor : str, tuple, or None, optional
            Optional translucent fill color specification (hex/CSS name or RGBA
            tuple) shading the ROI polygon on the parent map.
        fill_alpha : float, default 0.14
            Fill opacity in ``[0.0, 1.0]`` for the shaded ROI box on the parent map.
        linewidth : float, default 1.2
            Stroke width in points for the ROI box, inset border, and leader lines.
        dashed : bool, default False
            When ``True``, draw dashed ROI border and connector lines.
        connectors : bool, default True
            When ``True``, draw leader lines linking the ROI corners to the inset box.
        title : str or None, optional
            Optional short title displayed above the regional inset axes.
        copy_parent_layers : bool, default True
            Clone parent choropleth polygons and data series into the regional inset.
        coast : bool or None, optional
            Override coastline visibility inside the regional inset map.
        borders : bool or None, optional
            Override country border visibility inside the regional inset map.
        grid : bool or None, optional
            Override lat/lon graticule visibility inside the regional inset map.
        labels : bool, default False
            When ``True``, draw lat/lon degree labels around the inset frame.

        Returns
        -------
        Axes
            The newly created regional inset Axes handle for further customization.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(proj="robin", refwidth=4.8)
        >>> ax.basemap("minimal")
        >>> inset = ax.geo_inset_zoom((-12.0, 32.0, 35.0, 62.0), bounds=(0.04, 0.05, 0.30, 0.28), title="Europe")
        >>> assert inset is not None and "<svg" in fig.to_svg()
        """
        ext_vals = [float(v) for v in extent]
        if len(ext_vals) != 4:
            raise ValueError(
                f"geo_inset_zoom extent must be (lon_min, lon_max, lat_min, lat_max), got {extent!r}"
            )
        bnd_vals = [float(v) for v in bounds]
        if len(bnd_vals) != 4:
            raise ValueError(
                f"geo_inset_zoom bounds must be (x, y, width, height), got {bounds!r}"
            )
        inset_id = self._handle.add_geo_inset_zoom(
            self._id,
            ext_vals,
            bnd_vals,
            inset_projection=str(proj) if proj is not None else None,
            edgecolor=_coerce_single_color(edgecolor),
            facecolor=_coerce_single_color(facecolor),
            fill_alpha=float(fill_alpha),
            linewidth=float(linewidth),
            dashed=bool(dashed),
            show_connectors=bool(connectors),
            title=str(title) if title is not None else None,
            copy_parent_layers=bool(copy_parent_layers),
            show_coastlines=bool(coast) if coast is not None else None,
            show_borders=bool(borders) if borders is not None else None,
            show_graticules=bool(grid) if grid is not None else None,
            show_labels=bool(labels),
        )
        from .axes import Axes as _Axes

        inset_ax = _Axes(self._figure, self._handle, inset_id)
        inset_ax._is_inset = True
        self._insets.append(inset_ax)
        return inset_ax

    def fixed_points(
        self,
        x: ArrayLike,
        y: ArrayLike,
        stability: StabilityKind | Sequence[StabilityKind] | Any,
        *,
        labels: Sequence[str | None] | None = None,
        color: ColorLike | ColorSequence | None = None,
        bifurcation_color: Any = None,
        s: float = 48.0,
        size: float | None = None,
        edgewidth: float = 1.6,
        fontsize: float = 8.5,
        show_legend: bool | None = None,
        stable_label: str = "Stable",
        unstable_label: str = "Unstable",
        saddle_label: str = "Saddle / half-stable",
        bifurcation_label: str = "Bifurcation",
        zorder: int | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
    ) -> Axes:
        """Plot Strogatz-style equilibrium and bifurcation markers on a phase portrait.

        Parameters
        ----------
        x : array-like of float
            Horizontal phase-space or parameter coordinates of the equilibrium
            or bifurcation points (1D NumPy array or Python sequence of floats).
        y : array-like of float
            Vertical phase-space state coordinates matching ``x`` in length
            (1D NumPy array or Python sequence of floats).
        stability : sequence of {"stable", "unstable", "saddle", "bifurcation"}
            Stability classification drawn as filled circle, open circle, half-filled
            circle, or diamond respectively.
        labels : sequence of str or None, optional
            Optional inline point labels positioned beside each marker.
        color : str, tuple, or None, optional
            Primary marker stroke and fill color specification (hex/CSS color or
            RGB/RGBA tuple) for stable, unstable, and saddle equilibria.
        bifurcation_color : str, tuple, or None, optional
            Accent color specification (hex/CSS color or RGB/RGBA tuple) used
            for diamond bifurcation markers.
        s : float, default 48.0
            Marker area in ``pt**2``.
        size : float or None, optional
            Alias for ``s`` overriding marker area in ``pt**2`` when provided.
        edgewidth : float, default 1.6
            Marker outline stroke width in points.
        fontsize : float, default 8.5
            Font size in points for inline point labels.
        show_legend : bool or None, optional
            Explicitly include stability entries in the legend; defaults to
            matching ``legend``.
        stable_label : str, default "Stable"
            Legend label for stable equilibrium markers.
        unstable_label : str, default "Unstable"
            Legend label for unstable equilibrium markers.
        saddle_label : str, default "Saddle / half-stable"
            Legend label for saddle or half-stable equilibrium markers.
        bifurcation_label : str, default "Bifurcation"
            Legend label for bifurcation point diamond markers.
        zorder : int or None, optional
            Drawing order layer for the equilibrium markers.
        legend : bool, str, or None, optional
            Legend placement specifier (for example ``True``, ``"ur"``, or
            ``"b"``) forwarded to ``ax.legend(...)`` when truthy.
        legend_kw : dict or None, optional
            Extra keyword arguments passed to ``ax.legend(...)``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-1.6, 1.6, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, x - x ** 3, color="#64748b", lw=1.4)
        >>> ax.fixed_points([-1.0, 0.0, 1.0], [0.0, 0.0, 0.0], ["stable", "unstable", "stable"], legend="ur")
        >>> ax.format(xlabel="State ($x$)", ylabel=r"Velocity ($\\dot{x}$)")
        >>> assert "<svg" in fig.to_svg()
        """
        eff_size = float(size) if size is not None else float(s)
        want_legend = legend is not None and legend is not False
        eff_show_legend = (
            bool(show_legend) if show_legend is not None else bool(want_legend)
        )
        lbl_list = (
            [None if item is None else str(item) for item in labels]
            if labels is not None
            else None
        )
        self._handle.add_fixed_points(
            self._id,
            x,
            y,
            stability,
            labels=lbl_list,
            color=_coerce_single_color(color),
            bifurcation_color=_coerce_single_color(bifurcation_color),
            marker_size=eff_size,
            edge_width=float(edgewidth),
            label_fontsize=float(fontsize),
            show_legend=eff_show_legend,
            stable_label=str(stable_label),
            unstable_label=str(unstable_label),
            saddle_label=str(saddle_label),
            bifurcation_label=str(bifurcation_label),
            zorder=int(zorder) if zorder is not None else None,
        )
        if want_legend:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return cast("Axes", self)

    equilibria = fixed_points

    def bifurcation(
        self,
        x: ArrayLike,
        y: ArrayLike,
        stable: Any,
        *,
        color: ColorLike | ColorSequence | None = None,
        unstable_color: Any = None,
        lw: float = 2.0,
        linewidth: float | None = None,
        unstable_ls: str = "--",
        unstable_linestyle: str | None = None,
        mark_bifurcations: bool = True,
        bifurcation_color: Any = None,
        bifurcation_size: float = 48.0,
        label: str | None = None,
        stable_label: str | None = "Stable",
        unstable_label: str | None = "Unstable",
        alpha: float = 1.0,
        zorder: int | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
    ) -> Axes:
        """Plot a bifurcation diagram branch split into solid (stable) and dashed (unstable) curves.

        Parameters
        ----------
        x : array-like of float
            1D sequence or NumPy array of control or bifurcation parameter
            values ordered along the branch.
        y : array-like of float
            1D sequence or NumPy array of equilibrium state values ``x*(r)``
            corresponding to each entry in ``x``.
        stable : array-like of bool
            1D boolean mask matching ``x`` indicating stable (solid curve)
            versus unstable (dashed curve) branch segments.
        color : str, tuple, or None, optional
            Stroke color specification (hex/CSS color or RGB/RGBA tuple) for
            stable branch segments.
        unstable_color : str, tuple, or None, optional
            Optional distinct stroke color specification (hex/CSS color or
            RGB/RGBA tuple) for unstable branch segments.
        lw : float, default 2.0
            Branch line width in points.
        linewidth : float or None, optional
            Alias for ``lw`` overriding branch line width in points when given.
        unstable_ls : str, default "--"
            Line style pattern for unstable branch segments.
        unstable_linestyle : str or None, optional
            Alias for ``unstable_ls`` overriding unstable segment line style.
        mark_bifurcations : bool, default True
            Automatically highlight stability-change transitions with diamond markers.
        bifurcation_color : str, tuple, or None, optional
            Fill/stroke color specification (hex/CSS color or RGB/RGBA tuple)
            for automatically detected bifurcation diamond markers.
        bifurcation_size : float, default 48.0
            Area in ``pt**2`` of automatically placed bifurcation markers.
        label : str or None, optional
            Shorthand legend label replacing ``stable_label`` when provided.
        stable_label : str or None, default "Stable"
            Legend label for solid stable branch segments.
        unstable_label : str or None, default "Unstable"
            Legend label for dashed unstable branch segments.
        alpha : float, default 1.0
            Line opacity in ``[0.0, 1.0]``.
        zorder : int or None, optional
            Drawing order layer for the bifurcation curves and markers.
        legend : bool, str, or None, optional
            Legend placement specifier (such as ``True``, ``"ul"``, or ``"b"``)
            triggering ``ax.legend(...)`` when truthy.
        legend_kw : dict or None, optional
            Extra keyword arguments passed to ``ax.legend(...)``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> r = np.linspace(-1.0, 1.5, 160)
        >>> fig, ax = plt.subplots()
        >>> ax.bifurcation(r, np.zeros_like(r), stable=(r < 0.0), legend="ul")
        >>> pos = r >= 0.0
        >>> ax.bifurcation(r[pos], np.sqrt(r[pos]), stable=np.ones(pos.sum(), dtype=bool))
        >>> ax.format(xlabel="Control parameter ($r$)", ylabel="Equilibrium ($x^*$)")
        >>> assert "<svg" in fig.to_svg()
        """
        eff_lw = float(linewidth) if linewidth is not None else float(lw)
        eff_uls = (
            str(unstable_linestyle)
            if unstable_linestyle is not None
            else str(unstable_ls)
        )
        eff_stable_label = (
            str(label)
            if (label is not None and stable_label == "Stable")
            else (str(stable_label) if stable_label is not None else None)
        )
        eff_unstable_label = str(unstable_label) if unstable_label is not None else None
        self._handle.add_bifurcation(
            self._id,
            x,
            y,
            stable,
            color=_coerce_single_color(color),
            unstable_color=_coerce_single_color(unstable_color),
            linewidth=eff_lw,
            unstable_linestyle=eff_uls,
            mark_bifurcations=bool(mark_bifurcations),
            bifurcation_color=_coerce_single_color(bifurcation_color),
            bifurcation_size=float(bifurcation_size),
            stable_label=eff_stable_label,
            unstable_label=eff_unstable_label,
            alpha=float(alpha),
            zorder=int(zorder) if zorder is not None else None,
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return cast("Axes", self)

    def trajectory(
        self,
        x: ArrayLike,
        y: ArrayLike,
        *,
        color: ColorLike | ColorSequence | None = None,
        lw: float = 1.6,
        linewidth: float | None = None,
        ls: str = "-",
        linestyle: str | None = None,
        alpha: float = 0.9,
        arrows: int = 3,
        n_arrows: int | None = None,
        arrow_positions: object = None,
        arrow_size: float = 7.0,
        start_marker: bool = False,
        end_marker: bool = False,
        label: str | None = None,
        zorder: int | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
    ) -> Axes:
        """Plot a NaN-safe phase-space trajectory with arc-length-spaced directional arrows.

        Parameters
        ----------
        x : array-like of float
            1D sequence or NumPy array of horizontal state-space coordinates
            (``NaN`` entries split discontinuous trajectory segments).
        y : array-like of float
            1D sequence or NumPy array of vertical state-space coordinates
            matching ``x`` in length.
        color : str, tuple, or None, optional
            Trajectory stroke and arrowhead color specification (hex/CSS color
            or RGB/RGBA tuple); defaults to the active color cycle.
        lw : float, default 1.6
            Trajectory line width in points.
        linewidth : float or None, optional
            Alias for ``lw`` overriding trajectory line width in points.
        ls : str, default "-"
            Trajectory line style (for example ``"-"``, ``"--"``, ``":"``).
        linestyle : str or None, optional
            Alias for ``ls`` overriding trajectory line style.
        alpha : float, default 0.9
            Stroke and arrowhead opacity in ``[0.0, 1.0]``.
        arrows : int, default 3
            Number of evenly spaced directional arrowheads along the curve.
        n_arrows : int or None, optional
            Alias for ``arrows`` overriding the directional arrowhead count.
        arrow_positions : sequence of float or None, optional
            Optional explicit fractional arc-length positions in ``(0, 1)``
            where directional arrowheads should be placed along the trajectory.
        arrow_size : float, default 7.0
            Directional arrowhead size in points.
        start_marker, end_marker : bool, default False
            Mark the initial and/or terminal point of the trajectory.
        label : str or None, optional
            Legend entry label for this trajectory.
        zorder : int or None, optional
            Drawing order layer for the trajectory and arrowheads.
        legend : bool, str, or None, optional
            Legend placement specifier (such as ``True`` or ``"ur"``) forwarded
            to ``ax.legend(...)`` when truthy.
        legend_kw : dict or None, optional
            Extra keyword arguments passed to ``ax.legend(...)``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 4.0 * np.pi, 200)
        >>> decay = np.exp(-0.12 * t)
        >>> fig, ax = plt.subplots()
        >>> ax.trajectory(decay * np.cos(t), decay * np.sin(t), arrows=4, start_marker=True, end_marker=True)
        >>> ax.format(xlabel="State ($x_1$)", ylabel="State ($x_2$)")
        >>> assert "<svg" in fig.to_svg()
        """
        eff_lw = float(linewidth) if linewidth is not None else float(lw)
        eff_ls = str(linestyle) if linestyle is not None else str(ls)
        eff_n_arrows = int(n_arrows) if n_arrows is not None else int(arrows)
        self._handle.add_trajectory(
            self._id,
            x,
            y,
            color=_coerce_single_color(color),
            linewidth=eff_lw,
            linestyle=eff_ls,
            alpha=float(alpha),
            n_arrows=eff_n_arrows,
            arrow_positions=arrow_positions,
            arrow_size=float(arrow_size),
            start_marker=bool(start_marker),
            end_marker=bool(end_marker),
            label=str(label) if label is not None else None,
            zorder=int(zorder) if zorder is not None else None,
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return cast("Axes", self)

    def choropleth(
        self,
        geometries: object,
        values: ArrayLike | None = None,
        **kwargs: Any,
    ) -> Mappable:
        """Draw color-mapped geographic polygons on Cartesian or projected geo axes.

        Supports pure-Rust Natural Earth 110m country choropleths (``country=True``),
        pure-Rust GeoJSON choropleths (GeoJSON string/path + property name),
        GeoDataFrames, and raw polygon rings.

        Parameters
        ----------
        geometries : Mapping, str, Path, GeoDataFrame, or sequence of polygon specs
            Country value mapping/codes (with ``country=True``), GeoJSON string/path,
            GeoDataFrame, or polygon rings.
        values : array-like or str, optional
            Scalar values per geometry, a GeoJSON/GeoDataFrame property name, or
            omitted when ``geometries`` is a country-to-value mapping.
        **kwargs : Any
            Optional ``country``, ``cmap``, ``vmin``, ``vmax``, ``edgecolor``,
            ``edgewidth``, ``alpha``, ``missing_kw``, ``colorbar``, ``colorbar_kw``,
            ``label``, and ``zorder``.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``colorbar(...)``.

        Examples
        --------
        >>> import plotato as plt
        >>> values = {"USA": 82.0, "FRA": 74.0, "NOR": 91.0, "BRA": 66.0, "JPN": 88.0}
        >>> fig, ax = plt.subplots(proj="robinson", refwidth=4.6)
        >>> m = ax.choropleth(values, country=True, cmap="Viridis")
        >>> ax.colorbar(m, loc="b", label="Index ($I$)")
        >>> assert "<svg" in fig.to_svg()
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.choropleth(self, geometries, values, **kwargs)
