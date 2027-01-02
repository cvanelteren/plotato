"""Public `Axes.format` entry point preserving full signature and docstring."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import functools
import inspect
from typing import TYPE_CHECKING
from ._axes_format_locators import _FAST_FORMAT_KEYS
from ._typing import (
    AbcLoc,
    AxesExtraFormatKwargs,
    AxisLimit,
    BasemapName,
    BoundsLike,
    ColorLike,
    CycleLike,
    FormatterLike,
    LocatorLike,
    NormLike,
    ScaleLike,
    TickDir,
    TitleLoc,
    Unpack,
)

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesFormatPublicMixin(_MixinBase):
    """Public `Axes.format` entry point preserving full signature and docstring."""

    def format(
        self,
        *,
        title: str | None = None,
        centertitle: str | None = None,
        title_align: str | None = None,
        titleloc: TitleLoc | str | None = None,
        titleabove: bool | None = None,
        ltitle: str | None = None,
        lefttitle: str | None = None,
        rtitle: str | None = None,
        righttitle: str | None = None,
        ultitle: str | None = None,
        upperlefttitle: str | None = None,
        uctitle: str | None = None,
        uppercentertitle: str | None = None,
        urtitle: str | None = None,
        upperrighttitle: str | None = None,
        lltitle: str | None = None,
        lowerlefttitle: str | None = None,
        lctitle: str | None = None,
        lowercentertitle: str | None = None,
        lrtitle: str | None = None,
        lowerrighttitle: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        zlabel: str | None = None,
        xlim: AxisLimit | None = None,
        ylim: AxisLimit | None = None,
        zlim: AxisLimit | None = None,
        xmin: float | None = None,
        xmax: float | None = None,
        ymin: float | None = None,
        ymax: float | None = None,
        xbounds: BoundsLike | None = None,
        ybounds: BoundsLike | None = None,
        inbounds: bool | None = None,
        xscale: ScaleLike | None = None,
        yscale: ScaleLike | None = None,
        zscale: ScaleLike | None = None,
        grid: bool | None = None,
        xgrid: bool | None = None,
        ygrid: bool | None = None,
        minor: bool | None = None,
        xminor: bool | None = None,
        yminor: bool | None = None,
        gridminor: bool | None = None,
        xgridminor: bool | None = None,
        ygridminor: bool | None = None,
        tickminor: bool | None = None,
        xtickminor: bool | None = None,
        ytickminor: bool | None = None,
        spines: bool | str | Mapping[str, bool] | None = None,
        xrotation: float | None = None,
        yrotation: float | None = None,
        tick_rotation_x: float | None = None,
        tick_rotation_y: float | None = None,
        xloc: str | tuple[str, float] | None = None,
        yloc: str | tuple[str, float] | None = None,
        xtickloc: str | bool | None = None,
        ytickloc: str | bool | None = None,
        xticklabelloc: str | bool | None = None,
        yticklabelloc: str | bool | None = None,
        ticklabelloc: str | bool | None = None,
        tickdir: TickDir | str | None = None,
        xtickdir: TickDir | str | None = None,
        ytickdir: TickDir | str | None = None,
        tickdirection: TickDir | str | None = None,
        xtickdirection: TickDir | str | None = None,
        ytickdirection: TickDir | str | None = None,
        ticklen: float | str | None = None,
        xticklen: float | str | None = None,
        yticklen: float | str | None = None,
        tickminorlen: float | str | None = None,
        xtickminorlen: float | str | None = None,
        ytickminorlen: float | str | None = None,
        ticklenratio: float | None = None,
        xticklenratio: float | None = None,
        yticklenratio: float | None = None,
        tickwidth: float | str | None = None,
        xtickwidth: float | str | None = None,
        ytickwidth: float | str | None = None,
        linewidth: float | str | None = None,
        titlepad: float | str | None = None,
        abcpad: float | str | None = None,
        titleborder: bool | None = None,
        titlebbox: bool | None = None,
        abcborder: bool | None = None,
        abcbbox: bool | None = None,
        xspineloc: str | tuple[str, float] | None = None,
        yspineloc: str | tuple[str, float] | None = None,
        fontsize: float | str | None = None,
        labelsize: float | str | None = None,
        xlabelsize: float | str | None = None,
        ylabelsize: float | str | None = None,
        xlabelrotation: float | str | None = None,
        ylabelrotation: float | str | None = None,
        labelweight: str | None = None,
        labelcolor: ColorLike | None = None,
        xlabelcolor: ColorLike | None = None,
        ylabelcolor: ColorLike | None = None,
        color: ColorLike | None = None,
        xcolor: ColorLike | None = None,
        ycolor: ColorLike | None = None,
        ticklabelsize: float | str | None = None,
        xticklabelsize: float | str | None = None,
        yticklabelsize: float | str | None = None,
        abc: bool | int | str | None = None,
        abcloc: AbcLoc | str | None = None,
        aspect: float | str | None = None,
        xticks: LocatorLike | None = None,
        yticks: LocatorLike | None = None,
        xticklabels: Sequence[str] | None = None,
        yticklabels: Sequence[str] | None = None,
        xlocator: LocatorLike | None = None,
        ylocator: LocatorLike | None = None,
        xminorlocator: LocatorLike | None = None,
        yminorlocator: LocatorLike | None = None,
        xformatter: FormatterLike | None = None,
        yformatter: FormatterLike | None = None,
        facecolor: ColorLike | None = None,
        margin: float | None = None,
        xmargin: float | None = None,
        ymargin: float | None = None,
        cycle: CycleLike | None = None,
        xreverse: bool | None = None,
        invert_x: bool | None = None,
        yreverse: bool | None = None,
        invert_y: bool | None = None,
        norm: NormLike | None = None,
        color_norm: NormLike | None = None,
        hatch: str | None = None,
        # Polar / Taylor convenience kwargs
        rlim: BoundsLike | None = None,
        rmin: float | None = None,
        rmax: float | None = None,
        r0: float | None = None,
        rlines: LocatorLike | None = None,
        rlabelpos: float | None = None,
        rborder: bool | None = None,
        rscale: ScaleLike | None = None,
        theta0: float | str | None = None,
        thetadir: float | int | str | None = None,
        thetalim: BoundsLike | None = None,
        thetamin: float | None = None,
        thetamax: float | None = None,
        thetalines: LocatorLike | None = None,
        theta_step_deg: float | None = None,
        rgrid: bool | None = None,
        thetagrid: bool | None = None,
        rlabel: str | None = None,
        tlabel: str | None = None,
        llabel: str | None = None,
        alabel: str | None = None,
        blabel: str | None = None,
        clabel: str | None = None,
        thetalabel: str | None = None,
        corrlabel: str | None = None,
        thetaunit: str | None = None,
        quadrant: int | str | None = None,
        corrlocator: LocatorLike | None = None,
        corr_ticks: Sequence[float] | None = None,
        ref_std: float | None = None,
        refstd: float | None = None,
        show_rmsd: bool | None = None,
        # Geo convenience kwargs
        lon0: float | None = None,
        center_lon: float | None = None,
        lonlim: BoundsLike | None = None,
        latlim: BoundsLike | None = None,
        boundinglat: float | None = None,
        extent: Sequence[float] | None = None,
        lonlines: LocatorLike | None = None,
        lon_step: float | None = None,
        latlines: LocatorLike | None = None,
        lat_step: float | None = None,
        lonlocator: LocatorLike | None = None,
        latlocator: LocatorLike | None = None,
        lonminorlocator: LocatorLike | None = None,
        latminorlocator: LocatorLike | None = None,
        lonformatter: FormatterLike | None = None,
        latformatter: FormatterLike | None = None,
        lonticklen: float | str | None = None,
        latticklen: float | str | None = None,
        inlinelabels: bool | None = None,
        coast: bool | None = None,
        borders: bool | None = None,
        innerborders: bool | ColorLike | None = None,
        rivers: bool | None = None,
        lakes: bool | None = None,
        land: bool | ColorLike | None = None,
        landcolor: ColorLike | None = None,
        ocean: bool | ColorLike | None = None,
        oceancolor: ColorLike | None = None,
        coastcolor: ColorLike | None = None,
        bordercolor: ColorLike | None = None,
        innerborderscolor: ColorLike | None = None,
        rivercolor: ColorLike | None = None,
        lakecolor: ColorLike | None = None,
        longrid: bool | None = None,
        latgrid: bool | None = None,
        geogridminor: bool | None = None,
        labels: bool | str | Sequence[bool] | None = None,
        lonlabels: bool | str | Sequence[bool] | None = None,
        latlabels: bool | str | Sequence[bool] | None = None,
        rotate_labels: bool | None = None,
        rotatelabels: bool | None = None,
        dms: bool | None = None,
        round: bool | None = None,
        round_boundary: bool | None = None,
        basemap: BasemapName | str | None = None,
        **extra_format_kwargs: Unpack[AxesExtraFormatKwargs],
    ) -> Axes:
        """Configure axes titles, limits, scales, ticks, grids, spines, polar/ternary, and map features.

        Parameters
        ----------
        title, centertitle : str, optional
            Centered outer subplot title (``centertitle`` is an UltraPlot alias).
        title_align : {'left', 'center', 'right'}, optional
            Horizontal alignment of ``title``.
        titleloc : {'l', 'left', 'c', 'center', 'r', 'right', 'ul', 'uc', 'ur', 'll', 'lc', 'lr'}, optional
            Placement location for ``title`` (outer edge or inner corner).
        titleabove : bool, optional
            Force outer titles above top panels/colorbars when ``True``.
        ltitle, lefttitle : str, optional
            Outer left-aligned subplot title (``lefttitle`` is a verbose alias).
        rtitle, righttitle : str, optional
            Outer right-aligned subplot title (``righttitle`` is a verbose alias).
        ultitle, upperlefttitle : str, optional
            Inner upper-left subplot title (``upperlefttitle`` is a verbose alias).
        uctitle, uppercentertitle : str, optional
            Inner upper-center subplot title (``uppercentertitle`` is a verbose alias).
        urtitle, upperrighttitle : str, optional
            Inner upper-right subplot title (``upperrighttitle`` is a verbose alias).
        lltitle, lowerlefttitle : str, optional
            Inner lower-left subplot title (``lowerlefttitle`` is a verbose alias).
        lctitle, lowercentertitle : str, optional
            Inner lower-center subplot title (``lowercentertitle`` is a verbose alias).
        lrtitle, lowerrighttitle : str, optional
            Inner lower-right subplot title (``lowerrighttitle`` is a verbose alias).
        xlabel : str, optional
            Horizontal x-axis label text (supports Plotato mathtext and Typst markup).
        ylabel : str, optional
            Vertical y-axis label text (supports Plotato mathtext and Typst markup).
        zlabel : str, optional
            Depth z-axis label text on 3D axes.
        xlim : tuple of (float, float), optional
            Explicit horizontal data limits ``(xmin, xmax)`` (reversed bounds invert x).
        ylim : tuple of (float, float), optional
            Explicit vertical data limits ``(ymin, ymax)`` (reversed bounds invert y).
        zlim : tuple of (float, float), optional
            Explicit z-axis data limits ``(zmin, zmax)`` on 3D axes.
        xmin : float, optional
            Lower horizontal data limit (preserves current upper limit if ``xmax`` is omitted).
        xmax : float, optional
            Upper horizontal data limit (preserves current lower limit if ``xmin`` is omitted).
        ymin : float, optional
            Lower vertical data limit (preserves current upper limit if ``ymax`` is omitted).
        ymax : float, optional
            Upper vertical data limit (preserves current lower limit if ``ymin`` is omitted).
        xbounds : tuple of (float, float), optional
            Explicit data-coordinate span ``(lo, hi)`` for the bottom/top spines (Tufte range frame).
        ybounds : tuple of (float, float), optional
            Explicit data-coordinate span ``(lo, hi)`` for the left/right spines (Tufte range frame).
        inbounds : bool, optional
            Autoscale each axis strictly to data within the other axis's explicit limits.
        xscale : str, Scale, or dict, optional
            Horizontal scale (``"linear"``, ``"log"``, ``"symlog"``, ``"logit"``, ``"datetime"``, or :class:`Scale`).
        yscale : str, Scale, or dict, optional
            Vertical scale (``"linear"``, ``"log"``, ``"symlog"``, ``"logit"``, ``"datetime"``, or :class:`Scale`).
        zscale : str, Scale, or dict, optional
            Depth z-axis scale on 3D axes (``"linear"``, ``"log"``, or :class:`Scale` spec).
        grid : bool, optional
            Toggle major gridlines on both x and y axes.
        xgrid : bool, optional
            Toggle major vertical gridlines along the x-axis.
        ygrid : bool, optional
            Toggle major horizontal gridlines along the y-axis.
        minor : bool, optional
            Toggle both minor ticks and minor gridlines on x and y axes.
        xminor : bool, optional
            Toggle minor ticks on the x-axis.
        yminor : bool, optional
            Toggle minor ticks on the y-axis.
        gridminor : bool, optional
            Toggle minor gridlines on both x and y axes.
        xgridminor : bool, optional
            Toggle minor vertical gridlines along the x-axis.
        ygridminor : bool, optional
            Toggle minor horizontal gridlines along the y-axis.
        tickminor : bool, optional
            Toggle minor tick marks on both x and y axes.
        xtickminor : bool, optional
            Toggle minor tick marks on the x-axis.
        ytickminor : bool, optional
            Toggle minor tick marks on the y-axis.
        spines : bool, str, sequence of str, or dict, optional
            Spine visibility (``True``, ``False``, ``"none"``, ``"box"``, ``"bl"``, or side mapping).
        xrotation : float, optional
            Rotation angle in degrees for x-axis tick labels.
        yrotation : float, optional
            Rotation angle in degrees for y-axis tick labels.
        tick_rotation_x : float, optional
            Native alias for ``xrotation`` in degrees.
        tick_rotation_y : float, optional
            Native alias for ``yrotation`` in degrees.
        xloc : str or tuple, optional
            X-spine/tick position (``"bottom"``, ``"top"``, ``"both"``, ``"neither"``, ``"zero"``, or ``("data", v)``).
        yloc : str or tuple, optional
            Y-spine/tick position (``"left"``, ``"right"``, ``"both"``, ``"neither"``, ``"zero"``, or ``("data", v)``).
        xtickloc : str or bool, optional
            Sides drawing x-axis tick marks (``"bottom"``, ``"top"``, ``"both"``, ``"neither"``).
        ytickloc : str or bool, optional
            Sides drawing y-axis tick marks (``"left"``, ``"right"``, ``"both"``, ``"neither"``).
        xticklabelloc : str or bool, optional
            Sides drawing x-axis tick labels (``"bottom"``, ``"top"``, ``"both"``, ``"neither"``).
        yticklabelloc : str or bool, optional
            Sides drawing y-axis tick labels (``"left"``, ``"right"``, ``"both"``, ``"neither"``).
        ticklabelloc : str or bool, optional
            Combined tick label visibility shorthand applied to both x and y axes.
        tickdir : {'in', 'out', 'inout'}, optional
            Direction of tick marks on both x and y axes.
        xtickdir : {'in', 'out', 'inout'}, optional
            Direction of x-axis tick marks.
        ytickdir : {'in', 'out', 'inout'}, optional
            Direction of y-axis tick marks.
        tickdirection : {'in', 'out', 'inout'}, optional
            Verbose alias for ``tickdir``.
        xtickdirection : {'in', 'out', 'inout'}, optional
            Verbose alias for ``xtickdir``.
        ytickdirection : {'in', 'out', 'inout'}, optional
            Verbose alias for ``ytickdir``.
        ticklen : float or str, optional
            Major tick length on both axes in points or unit string.
        xticklen : float or str, optional
            Major tick length on the x-axis in points or unit string.
        yticklen : float or str, optional
            Major tick length on the y-axis in points or unit string.
        tickminorlen : float or str, optional
            Minor tick length on both axes in points or unit string.
        xtickminorlen : float or str, optional
            Minor tick length on the x-axis in points or unit string.
        ytickminorlen : float or str, optional
            Minor tick length on the y-axis in points or unit string.
        ticklenratio : float, optional
            Ratio of minor tick length to major tick length on both axes.
        xticklenratio : float, optional
            Ratio of minor to major tick length on the x-axis.
        yticklenratio : float, optional
            Ratio of minor to major tick length on the y-axis.
        tickwidth : float or str, optional
            Stroke width of tick marks on both axes in points or unit string.
        xtickwidth : float or str, optional
            Stroke width of x-axis tick marks in points or unit string.
        ytickwidth : float or str, optional
            Stroke width of y-axis tick marks in points or unit string.
        linewidth : float or str, optional
            Stroke width of axes spines in points or unit string.
        titlepad : float or str, optional
            Gap between the axes top edge and outer titles in points or unit string.
        abcpad : float or str, optional
            Padding offset for panel ``abc`` labels in points or unit string.
        titleborder : bool, optional
            Draw a contrasting text halo around inner titles.
        titlebbox : bool, optional
            Draw a background box behind inner titles.
        abcborder : bool, optional
            Draw a contrasting text halo around the subplot ``abc`` panel label.
        abcbbox : bool, optional
            Draw a background box behind the subplot ``abc`` panel label.
        xspineloc : str or tuple, optional
            Explicit x-spine position (``"bottom"``, ``"top"``, ``"zero"``, ``("outward", 6)``, or ``("data", 0.0)``).
        yspineloc : str or tuple, optional
            Explicit y-spine position (``"left"``, ``"right"``, ``"zero"``, ``("outward", 6)``, or ``("data", 0.0)``).
        fontsize : float or str, optional
            Base font size override in points or named size for axes text elements.
        labelsize : float or str, optional
            Font size in points or named size for both x and y axis labels.
        xlabelsize : float or str, optional
            Font size in points or named size for the x-axis label.
        ylabelsize : float or str, optional
            Font size in points or named size for the y-axis label.
        xlabelrotation : float or str, optional
            Rotation angle in degrees (or ``"horizontal"`` / ``"vertical"``) for the x-axis label.
        ylabelrotation : float or str, optional
            Rotation angle in degrees (or ``"horizontal"`` / ``"vertical"``) for the y-axis label.
        labelweight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``) for axis labels.
        labelcolor : str, optional
            Color override for both x and y axis labels.
        xlabelcolor : str, optional
            Color override for the x-axis label.
        ylabelcolor : str, optional
            Color override for the y-axis label.
        color : str, optional
            Unified color override for spines, ticks, tick labels, and axis labels.
        xcolor : str, optional
            Unified color override for the x-axis spine, ticks, tick labels, and label.
        ycolor : str, optional
            Unified color override for the y-axis spine, ticks, tick labels, and label.
        ticklabelsize : float or str, optional
            Font size in points or named size for tick labels on both axes.
        xticklabelsize : float or str, optional
            Font size in points or named size for x-axis tick labels.
        yticklabelsize : float or str, optional
            Font size in points or named size for y-axis tick labels.
        abc : bool or str, optional
            Enable or customize the figure-level subplot label format (e.g. ``"a."``).
        abcloc : str, optional
            Anchor corner or edge for the subplot ``abc`` panel label.
        aspect : {'auto', 'equal'} or float, optional
            Data-unit aspect ratio (``"equal"``, ``"auto"``, or numeric ``dy / dx`` ratio).
        xticks : sequence of float, optional
            Explicit numeric major tick positions along the x-axis.
        yticks : sequence of float, optional
            Explicit numeric major tick positions along the y-axis.
        xticklabels : sequence of str, optional
            Explicit tick label strings corresponding to x-axis ticks.
        yticklabels : sequence of str, optional
            Explicit tick label strings corresponding to y-axis ticks.
        xlocator : Locator, float, int, sequence, str, or dict, optional
            Major x-axis tick locator (step float, preset name, tick sequence, or :class:`Locator`).
        ylocator : Locator, float, int, sequence, str, or dict, optional
            Major y-axis tick locator (step float, preset name, tick sequence, or :class:`Locator`).
        xminorlocator : Locator, float, int, sequence, str, or dict, optional
            Minor x-axis tick locator (subdivision count, step size, or :class:`Locator`).
        yminorlocator : Locator, float, int, sequence, str, or dict, optional
            Minor y-axis tick locator (subdivision count, step size, or :class:`Locator`).
        xformatter : Formatter, str, callable, sequence, or dict, optional
            X-axis tick label formatter (format string, preset, callable, or :class:`Formatter`).
        yformatter : Formatter, str, callable, sequence, or dict, optional
            Y-axis tick label formatter (format string, preset, callable, or :class:`Formatter`).
        facecolor : str, optional
            Axes interior background fill color (CSS/hex string or ``"none"``).
        margin : float, optional
            Fractional autoscale data padding applied to both x and y axes.
        xmargin : float, optional
            Fractional autoscale data padding along the x-axis.
        ymargin : float, optional
            Fractional autoscale data padding along the y-axis.
        cycle : str, Cycle, or sequence of color, optional
            Property/color cycle applied to subsequent series drawn on this axes.
        xreverse, invert_x : bool, optional
            Invert the horizontal x-axis direction when ``True``.
        yreverse, invert_y : bool, optional
            Invert the vertical y-axis direction when ``True``.
        norm : Norm or dict, optional
            Default color normalization applied to subsequent color-mapped series.
        color_norm : Norm or dict, optional
            Native alias for ``norm`` specifying the default color normalization spec.
        hatch : str, optional
            Default hatch pattern hint recorded for subsequent filled artists.
        rlim : tuple of (float, float), optional
            Radial data limits ``(rmin, rmax)`` on polar or Taylor axes.
        rmin : float, optional
            Inner radial limit on polar or Taylor axes.
        rmax : float, optional
            Outer radial limit on polar or Taylor axes.
        r0 : float, optional
            Radial origin value at the center of polar axes.
        rlines : sequence of float or float, optional
            Explicit radial gridline values or step spacing on polar axes.
        rlabelpos : float, optional
            Angular position in degrees at which radial tick labels are placed on polar axes.
        rborder : bool, optional
            Draw the outer circular boundary spine on polar axes.
        rscale : {'linear', 'log'}, optional
            Radial scale on polar axes.
        theta0 : float or str, optional
            Zero-angle orientation on polar axes (degrees or compass string ``"N"``, ``"E"``, ``"S"``, ``"W"``).
        thetadir : float, int, or str, optional
            Angular increase direction on polar axes (``1`` / ``"ccw"`` or ``-1`` / ``"cw"``).
        thetalim : tuple of (float, float), optional
            Angular sector bounds ``(thetamin, thetamax)`` in degrees on polar axes.
        thetamin : float, optional
            Start angle in degrees for a polar sector.
        thetamax : float, optional
            End angle in degrees for a polar sector.
        thetalines : sequence of float or float, optional
            Explicit angular gridline positions or angular step in degrees on polar axes.
        theta_step_deg : float, optional
            Uniform angular gridline step in degrees on polar axes.
        rgrid : bool, optional
            Toggle radial grid rings on polar axes.
        thetagrid : bool, optional
            Toggle radial spoke gridlines on polar axes.
        rlabel : str, optional
            Radial axis label (polar) or bottom-right vertex label (ternary).
        tlabel : str, optional
            Top vertex label on ternary axes.
        llabel : str, optional
            Bottom-left vertex label on ternary axes.
        alabel : str, optional
            Alias for ``tlabel`` (component A on ternary axes).
        blabel : str, optional
            Alias for ``llabel`` (component B on ternary axes).
        clabel : str, optional
            Alias for ``rlabel`` (component C on ternary axes).
        thetalabel : str, optional
            Angular axis label on polar axes.
        corrlabel : str, optional
            Correlation arc label on Taylor diagrams.
        thetaunit : {'deg', 'rad'}, optional
            Display unit for angular tick labels on polar axes.
        quadrant : int or str, optional
            Taylor diagram angular span (``1`` for ``[0, 1]`` or ``2`` for ``[-1, 1]`` correlations).
        corrlocator, corr_ticks : sequence of float or Locator, optional
            Explicit correlation tick positions along the outer arc of a Taylor diagram.
        ref_std, refstd : float, optional
            Reference standard deviation marked on a Taylor diagram.
        show_rmsd : bool, optional
            Toggle concentric centered-RMSD contours on a Taylor diagram.
        lon0 : float, optional
            Central longitude in degrees for geographic projections.
        center_lon : float, optional
            Alias for ``lon0`` setting the central meridian in degrees.
        lonlim : tuple of (float, float), optional
            Geographic longitude viewport ``(lon_min, lon_max)`` in degrees.
        latlim : tuple of (float, float), optional
            Geographic latitude viewport ``(lat_min, lat_max)`` in degrees.
        boundinglat : float, optional
            Bounding latitude in degrees for polar stereographic maps.
        extent : sequence of 4 float, optional
            Geographic map bounds ``[lon_min, lon_max, lat_min, lat_max]`` in degrees.
        lonlines : sequence of float or float, optional
            Explicit meridian longitudes or longitude gridline step in degrees.
        lon_step : float, optional
            Uniform longitude graticule spacing in degrees.
        latlines : sequence of float or float, optional
            Explicit parallel latitudes or latitude gridline step in degrees.
        lat_step : float, optional
            Uniform latitude graticule spacing in degrees.
        lonlocator : Locator, float, or sequence of float, optional
            Longitude graticule locator (step in degrees, sequence, or :class:`Locator`).
        latlocator : Locator, float, or sequence of float, optional
            Latitude graticule locator (step in degrees, sequence, or :class:`Locator`).
        lonminorlocator : Locator, float, or sequence of float, optional
            Minor longitude graticule locator on geographic axes.
        latminorlocator : Locator, float, or sequence of float, optional
            Minor latitude graticule locator on geographic axes.
        lonformatter : Formatter, str, or callable, optional
            Custom longitude tick label formatter on geographic axes.
        latformatter : Formatter, str, or callable, optional
            Custom latitude tick label formatter on geographic axes.
        lonticklen : float or str, optional
            Tick length for longitude graticule ticks in points or unit string.
        latticklen : float or str, optional
            Tick length for latitude graticule ticks in points or unit string.
        inlinelabels : bool, optional
            Draw geographic graticule labels inline along meridians and parallels.
        coast : bool, optional
            Draw built-in Natural Earth coastlines on geographic axes.
        borders : bool, optional
            Draw international country borders on geographic axes.
        innerborders : bool or str, optional
            Draw sub-national state/province boundaries on geographic axes.
        rivers : bool, optional
            Draw major river networks on geographic axes.
        lakes : bool, optional
            Draw major inland lakes on geographic axes.
        land : bool or str, optional
            Fill landmass polygons on geographic axes (``True`` for default tint or a color string).
        landcolor : str, optional
            Explicit fill color for landmasses on geographic axes.
        ocean : bool or str, optional
            Fill ocean background on geographic axes (``True`` for default tint or a color string).
        oceancolor : str, optional
            Explicit fill color for ocean regions on geographic axes.
        coastcolor : str, optional
            Stroke color for coastline paths on geographic axes.
        bordercolor : str, optional
            Stroke color for country border paths on geographic axes.
        innerborderscolor : str, optional
            Stroke color for state/province boundary paths on geographic axes.
        rivercolor : str, optional
            Stroke color for river paths on geographic axes.
        lakecolor : str, optional
            Fill color for lake polygons on geographic axes.
        longrid : bool, optional
            Toggle meridian graticule lines on geographic axes.
        latgrid : bool, optional
            Toggle parallel graticule lines on geographic axes.
        geogridminor : bool, optional
            Toggle minor graticule lines on geographic axes.
        labels : bool or sequence of bool/str, optional
            Toggle graticule coordinate labels around the geographic map boundary.
        lonlabels : bool or str, optional
            Toggle or place longitude graticule labels (e.g. ``True``, ``"b"``, ``"t"``, ``"bt"``).
        latlabels : bool or str, optional
            Toggle or place latitude graticule labels (e.g. ``True``, ``"l"``, ``"r"``, ``"lr"``).
        rotate_labels, rotatelabels : bool, optional
            Rotate graticule labels tangentially to curved projection boundaries.
        dms : bool, optional
            Format geographic graticule ticks in degrees-minutes-seconds notation.
        round, round_boundary : bool, optional
            Use a circular boundary clip on polar stereographic maps when ``True``.
        basemap : BasemapName or str, optional
            Curated slippy-tile basemap preset (e.g. ``"osm"``, ``"carto_positron"``) on geo axes.
        **extra_format_kwargs : AxesExtraFormatKwargs
            Additional fine-grained typography, grid, tick, and theme formatting options.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 150)
        >>> signal = np.exp(-0.25 * t) * np.cos(2.5 * t)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, signal, color="#2563eb")
        >>> ax.format(
        ...     title="Underdamped Oscillator",
        ...     xlabel="Time ($t$, s)",
        ...     ylabel="Displacement ($x$, mm)",
        ...     xlim=(0.0, 10.0),
        ...     grid=True,
        ... )
        >>> assert ax.get_xlabel() == "Time ($t$, s)"
        """
        _kw = locals()
        _kw.pop("self")
        _extra = _kw.pop("extra_format_kwargs")
        res = self._format_execute(_extra, **_kw)
        _propagate_shared_format(self, {k: v for k, v in _kw.items() if v is not None})
        return res


_SHARED_X_FORMAT_KEYS: frozenset[str] = frozenset(
    {
        "xlim",
        "xmin",
        "xmax",
        "xreverse",
        "invert_x",
        "xscale",
        "xticks",
        "xticklabels",
        "xlocator",
        "xformatter",
    }
)
_SHARED_Y_FORMAT_KEYS: frozenset[str] = frozenset(
    {
        "ylim",
        "ymin",
        "ymax",
        "yreverse",
        "invert_y",
        "yscale",
        "yticks",
        "yticklabels",
        "ylocator",
        "yformatter",
    }
)


def _propagate_shared_format(ax: object, active_kw: dict[str, object]) -> None:
    """Propagate x/y axis formatting kwargs to scoped ``sharex``/``sharey`` peers."""
    if not active_kw:
        return
    for axis, keys in (("x", _SHARED_X_FORMAT_KEYS), ("y", _SHARED_Y_FORMAT_KEYS)):
        grp = getattr(ax, f"_share{axis}_group", None)
        flag = f"_syncing_shared_{axis}"
        if not grp or getattr(ax, flag, False):
            continue
        sub_kw = {k: v for k, v in active_kw.items() if k in keys}
        if not sub_kw:
            continue
        setattr(ax, flag, True)
        try:
            for peer in grp:
                if peer is not ax and not getattr(peer, flag, False):
                    setattr(peer, flag, True)
                    try:
                        peer.format(**sub_kw)
                    finally:
                        setattr(peer, flag, False)
        finally:
            setattr(ax, flag, False)


if not TYPE_CHECKING:
    _ORIG_AXES_FORMAT = _AxesFormatPublicMixin.format
    _AXES_FORMAT_SIG = inspect.signature(_ORIG_AXES_FORMAT)
    _AXES_FORMAT_KNOWN_PARAMS: frozenset[str] = frozenset(
        name
        for name, p in _AXES_FORMAT_SIG.parameters.items()
        if name != "self" and p.kind is inspect.Parameter.KEYWORD_ONLY
    )

    @functools.wraps(_ORIG_AXES_FORMAT)
    def _fast_axes_format(self: object, **kwargs: object) -> object:
        if not kwargs:
            return self
        if kwargs.keys() <= _FAST_FORMAT_KEYS and self._format_fast_apply(kwargs):  # type: ignore[attr-defined]
            _propagate_shared_format(self, kwargs)
            return self
        named: dict[str, object] = {}
        extra: dict[str, object] = {}
        known = _AXES_FORMAT_KNOWN_PARAMS
        for k, v in kwargs.items():
            if k in known:
                named[k] = v
            else:
                extra[k] = v
        res = self._format_execute(extra, **named)  # type: ignore[attr-defined]
        _propagate_shared_format(self, named)
        return res

    _fast_axes_format.__signature__ = _AXES_FORMAT_SIG  # type: ignore[attr-defined]
    _AxesFormatPublicMixin.format = _fast_axes_format  # type: ignore[method-assign]
