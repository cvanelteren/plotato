"""Lightweight structural static typing definitions for Plotato.

Zero heavy runtime dependencies -- only stdlib ``datetime``, ``sys``,
``collections.abc``, and ``typing`` are imported at module load time.
Compatible with Python 3.10+ (``Unpack`` is guarded for Python 3.10 without
requiring ``typing_extensions`` at runtime).

Structural protocols, mixin host protocols, and scientific data/visual aliases
live in :mod:`plotato._typing_protocols` and are re-exported here alongside
literal option aliases and ``TypedDict`` keyword completion tables.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypedDict

from ._typing_protocols import (
    AlphaLike,
    ArrayLike,
    ArrayLike1D,
    ArrayLike2D,
    BoundsLike,
    ColorLike,
    ColormapLike,
    ColorSequence,
    CycleLike,
    DashTuple,
    DataContainer,
    DataKeyOrArray,
    FormatterLike,
    GeoProjectionName,
    GuidePlacement,
    LabelLike,
    LegendLoc,
    LevelsLike,
    LineStyleLike,
    LineStyleName,
    LocatorLike,
    MarkerLike,
    MarkerName,
    NormLike,
    NumericScalar,
    PanelSide,
    ProjectionName,
    RGBAColor,
    RGBColor,
    ScalarValue,
    ScaleLike,
    ScaleName,
    SizeLike,
    TransformLike,
    UpSetMembershipsLike,
    _ColormapProtocol,
    _FormatterProtocol,
    _LocatorProtocol,
    _NormProtocol,
    _ScaleProtocol,
    _SupportsArray,
    _SupportsArrowArray,
    _SupportsCRS,
    _SupportsDataFrame,
    _SupportsSeries,
    _SupportsToList,
)

if TYPE_CHECKING:
    if sys.version_info >= (3, 11):
        from typing import Unpack
    else:
        from typing_extensions import Unpack

    from ._typing_protocols import (
        _AxesMixinHost as _AxesMixinHost,  # noqa: PLC0414
    )
    from ._typing_protocols import (
        _FigureMixinHost as _FigureMixinHost,  # noqa: PLC0414
    )
elif sys.version_info >= (3, 11):
    from typing import Unpack
else:

    class _UnpackFallback:
        def __class_getitem__(cls, item: Any) -> Any:
            return item

    Unpack = _UnpackFallback  # type: ignore[misc, assignment]


# ---------------------------------------------------------------------------
# Common Literal aliases
# ---------------------------------------------------------------------------

ViolinSide: TypeAlias = Literal["both", "low", "high"]

BackendName: TypeAlias = Literal["wgpu", "cpu", "svg", "pdf", "typst", "html"]

BasemapName: TypeAlias = Literal[
    "physical",
    "dark",
    "minimal",
    "voyager",
    "ocean",
    "blueprint",
]

ScalebarUnits: TypeAlias = Literal["km", "mi"]

StabilityKind: TypeAlias = Literal["stable", "unstable", "saddle", "bifurcation"]

TitleLoc: TypeAlias = Literal[
    "c",
    "l",
    "r",
    "ul",
    "uc",
    "ur",
    "ll",
    "lc",
    "lr",
    "center",
    "left",
    "right",
    "upper left",
    "upper center",
    "upper right",
    "lower left",
    "lower center",
    "lower right",
]

AbcLoc: TypeAlias = Literal[
    "ul",
    "uc",
    "ur",
    "ll",
    "lc",
    "lr",
    "l",
    "r",
    "c",
    "upper left",
    "upper center",
    "upper right",
    "lower left",
    "lower center",
    "lower right",
    "left",
    "right",
    "center",
]

TickDir: TypeAlias = Literal["in", "out", "inout"]

ExtendKind: TypeAlias = Literal["neither", "min", "max", "both"]

StepWhere: TypeAlias = Literal["pre", "mid", "post"]

OrientationKind: TypeAlias = Literal["vertical", "horizontal"]

AxisLimit: TypeAlias = tuple[float | None, float | None] | Sequence[float | None]


# ---------------------------------------------------------------------------
# TypedDict keyword completions for format() and violinplot()
# ---------------------------------------------------------------------------


class AxesExtraFormatKwargs(TypedDict, total=False):
    """Additional ``Axes.format(...)`` keyword options accepted via ``**extra_format_kwargs``."""

    suptitle: str | None
    suptitlesize: float | str | None
    suptitleweight: str | None
    suptitlepad: float | str | None
    ctitle: str | None
    titlesize: float | str | None
    titleweight: str | None
    titlecolor: ColorLike | None
    gridalpha: float | None
    gridcolor: ColorLike | None
    gridlinestyle: LineStyleLike | None
    gridlinewidth: float | None
    gridwhich: Literal["major", "minor", "both"] | str | None
    abcstyle: str | None
    abcsize: float | str | None
    abcweight: str | None
    abccolor: ColorLike | None
    labelpad: float | str | None
    xlabelpad: float | str | None
    ylabelpad: float | str | None
    xlabel_rotation: float | str | None
    ylabel_rotation: float | str | None
    tickcolor: ColorLike | None
    xtickcolor: ColorLike | None
    ytickcolor: ColorLike | None
    ticklabelcolor: ColorLike | None
    xticklabelcolor: ColorLike | None
    yticklabelcolor: ColorLike | None
    tickwidthratio: float | None
    xtickwidthratio: float | None
    ytickwidthratio: float | None
    fc: ColorLike | None
    edgecolor: ColorLike | None
    axeslinewidth: float | str | None
    lw: float | str | None
    latmax: float | None
    latmin: float | None
    lonmax: float | None
    lonmin: float | None
    std_max: float | None
    text_mode: Literal["mathtext", "typst", "plain"] | str | None
    typst_preamble: str | None


class _FigureAxesBroadcastKwargs(TypedDict, total=False):
    """Axes-level ``format(...)`` kwargs broadcast by ``Figure.format(...)`` (non-overlapping with Figure params)."""

    # Titles
    title: str | None
    centertitle: str | None
    ctitle: str | None
    title_align: Literal["left", "center", "right"] | str | None
    titleloc: TitleLoc | str | None
    titleabove: bool | None
    titlesize: float | str | None
    titleweight: str | None
    titlecolor: ColorLike | None
    titlepad: float | str | None
    titleborder: bool | None
    titlebbox: bool | None
    ltitle: str | None
    lefttitle: str | None
    rtitle: str | None
    righttitle: str | None
    ultitle: str | None
    upperlefttitle: str | None
    uctitle: str | None
    uppercentertitle: str | None
    urtitle: str | None
    upperrighttitle: str | None
    lltitle: str | None
    lowerlefttitle: str | None
    lctitle: str | None
    lowercentertitle: str | None
    lrtitle: str | None
    lowerrighttitle: str | None
    # Labels & limits
    xlabel: str | None
    ylabel: str | None
    zlabel: str | None
    xlim: AxisLimit | None
    ylim: AxisLimit | None
    zlim: AxisLimit | None
    xmin: float | None
    xmax: float | None
    ymin: float | None
    ymax: float | None
    xbounds: BoundsLike | None
    ybounds: BoundsLike | None
    inbounds: bool | None
    # Scales & inversion
    xscale: ScaleLike | None
    yscale: ScaleLike | None
    zscale: ScaleLike | None
    xreverse: bool | None
    invert_x: bool | None
    yreverse: bool | None
    invert_y: bool | None
    # Ticks, locators & formatters
    xticks: LocatorLike | None
    yticks: LocatorLike | None
    xticklabels: Sequence[str] | None
    yticklabels: Sequence[str] | None
    xlocator: LocatorLike | None
    ylocator: LocatorLike | None
    xminorlocator: LocatorLike | None
    yminorlocator: LocatorLike | None
    xformatter: FormatterLike | None
    yformatter: FormatterLike | None
    xrotation: float | None
    yrotation: float | None
    tick_rotation_x: float | None
    tick_rotation_y: float | None
    xloc: str | tuple[str, float] | None
    yloc: str | tuple[str, float] | None
    xtickloc: str | bool | None
    ytickloc: str | bool | None
    xticklabelloc: str | bool | None
    yticklabelloc: str | bool | None
    ticklabelloc: str | bool | None
    tickdir: TickDir | str | None
    xtickdir: TickDir | str | None
    ytickdir: TickDir | str | None
    ticklen: float | str | None
    xticklen: float | str | None
    yticklen: float | str | None
    tickwidth: float | str | None
    xtickwidth: float | str | None
    ytickwidth: float | str | None
    tickwidthratio: float | None
    xtickwidthratio: float | None
    ytickwidthratio: float | None
    tickminor: bool | None
    xtickminor: bool | None
    ytickminor: bool | None
    labelpad: float | str | None
    xlabelpad: float | str | None
    ylabelpad: float | str | None
    xlabel_rotation: float | str | None
    ylabel_rotation: float | str | None
    # Grid & spines
    grid: bool | None
    xgrid: bool | None
    ygrid: bool | None
    minor: bool | None
    xminor: bool | None
    yminor: bool | None
    gridminor: bool | None
    xgridminor: bool | None
    ygridminor: bool | None
    gridalpha: float | None
    gridcolor: ColorLike | None
    gridlinestyle: LineStyleLike | None
    gridlinewidth: float | None
    gridwhich: Literal["major", "minor", "both"] | str | None
    spines: bool | str | Mapping[str, bool] | None
    xspineloc: str | tuple[str, float] | None
    yspineloc: str | tuple[str, float] | None
    # Appearance & geometry
    facecolor: ColorLike | None
    fc: ColorLike | None
    edgecolor: ColorLike | None
    linewidth: float | str | None
    axeslinewidth: float | str | None
    lw: float | str | None
    aspect: Literal["auto", "equal"] | float | str | None
    margin: float | None
    xmargin: float | None
    ymargin: float | None
    cycle: CycleLike | None
    norm: NormLike | None
    color_norm: NormLike | None
    hatch: str | None
    # Typography & colors
    fontsize: float | str | None
    labelsize: float | str | None
    xlabelsize: float | str | None
    ylabelsize: float | str | None
    labelweight: str | None
    labelcolor: ColorLike | None
    xlabelcolor: ColorLike | None
    ylabelcolor: ColorLike | None
    color: ColorLike | None
    xcolor: ColorLike | None
    ycolor: ColorLike | None
    ticklabelsize: float | str | None
    xticklabelsize: float | str | None
    yticklabelsize: float | str | None
    tickcolor: ColorLike | None
    xtickcolor: ColorLike | None
    ytickcolor: ColorLike | None
    ticklabelcolor: ColorLike | None
    xticklabelcolor: ColorLike | None
    yticklabelcolor: ColorLike | None
    abcstyle: str | None
    # Polar / Taylor
    rlim: BoundsLike | None
    rmin: float | None
    rmax: float | None
    std_max: float | None
    r0: float | None
    rlines: LocatorLike | None
    rlabelpos: float | None
    rborder: bool | None
    rscale: ScaleLike | None
    theta0: float | str | None
    thetadir: float | int | str | None
    thetalim: BoundsLike | None
    thetamin: float | None
    thetamax: float | None
    thetalines: LocatorLike | None
    rgrid: bool | None
    thetagrid: bool | None
    rlabel: str | None
    thetalabel: str | None
    # Geographic / cartographic
    lon0: float | None
    center_lon: float | None
    lonlim: BoundsLike | None
    latlim: BoundsLike | None
    lonmin: float | None
    lonmax: float | None
    latmin: float | None
    latmax: float | None
    boundinglat: float | None
    extent: Sequence[float] | None
    lonlines: LocatorLike | None
    latlines: LocatorLike | None
    lonlocator: LocatorLike | None
    latlocator: LocatorLike | None
    lonminorlocator: LocatorLike | None
    latminorlocator: LocatorLike | None
    lonformatter: FormatterLike | None
    latformatter: FormatterLike | None
    coast: bool | None
    land: bool | ColorLike | None
    ocean: bool | ColorLike | None
    borders: bool | None
    innerborders: bool | ColorLike | None
    rivers: bool | None
    lakes: bool | None
    landcolor: ColorLike | None
    oceancolor: ColorLike | None
    coastcolor: ColorLike | None
    bordercolor: ColorLike | None
    innerborderscolor: ColorLike | None
    rivercolor: ColorLike | None
    lakecolor: ColorLike | None
    longrid: bool | None
    latgrid: bool | None
    geogridminor: bool | None
    labels: bool | str | Sequence[bool] | None
    lonlabels: bool | str | Sequence[bool] | None
    latlabels: bool | str | Sequence[bool] | None
    rotate_labels: bool | None
    rotatelabels: bool | None
    inlinelabels: bool | None
    dms: bool | None
    round: bool | None
    round_boundary: bool | None
    basemap: BasemapName | str | None
    # Super-axis labels (optional convenience aliases)
    supxlabel: str | None
    supylabel: str | None


class AxesFormatKwargs(_FigureAxesBroadcastKwargs, total=False):
    """Complete ``TypedDict`` of ``Axes.format(...)`` keyword options for IDE autocomplete."""

    suptitle: str | None
    abc: bool | int | str | None
    abcloc: AbcLoc | str | None
    abcborder: bool | None
    abcbbox: bool | None
    abcsize: float | str | None
    abcweight: str | None
    abccolor: ColorLike | None
    abcpad: float | str | None


class FigureFormatKwargs(AxesFormatKwargs, total=False):
    """Complete ``TypedDict`` of ``Figure.format(...)`` and ``SubplotGrid.format(...)`` options."""

    axs: int | Sequence[int] | Any | None
    figtitle: str | None
    suptitlesize: float | str | None
    suptitleweight: str | None
    suptitlepad: float | str | None
    suptitlecolor: ColorLike | None
    abc_loc: AbcLoc | str | None
    align_row_titles: bool | None
    theme: str | None
    dpi: float | None
    size_in: tuple[float | str, float | str] | None
    figsize: tuple[float | str, float | str] | None
    leftlabels: LabelLike | None
    rightlabels: LabelLike | None
    toplabels: LabelLike | None
    bottomlabels: LabelLike | None
    collabels: LabelLike | None
    rowlabels: LabelLike | None
    toplabelweight: str | None
    leftlabelweight: str | None
    rightlabelweight: str | None
    bottomlabelweight: str | None
    toplabelsize: float | str | None
    leftlabelsize: float | str | None
    rightlabelsize: float | str | None
    bottomlabelsize: float | str | None
    wspace: float | str | Sequence[float | str] | None
    hspace: float | str | Sequence[float | str] | None
    space: float | str | Sequence[float | str] | None
    left: float | str | None
    right: float | str | None
    top: float | str | None
    bottom: float | str | None
    outerpad: float | str | None
    innerpad: float | str | None
    panelpad: float | str | None
    tight: bool | None
    includepanels: bool | None
    text_mode: Literal["mathtext", "typst", "plain"] | str | None
    typst_preamble: str | None


class ViolinPlotExtraKwargs(TypedDict, total=False):
    """Additional ``Axes.violinplot(...)`` keyword options accepted via ``**extra_kwargs``."""

    bandwidth: float | None
    bw: float | None
    points: int | None
    kde_points: int | None
    showextrema: bool | None
    showmeans: bool | None
    quantiles: Sequence[float] | Sequence[Sequence[float]] | None
    ec: ColorLike | None
    edgewidth: float | None
    legend: GuidePlacement | None
    legend_kw: dict[str, Any] | None
    colorbar: GuidePlacement | None
    colorbar_kw: dict[str, Any] | None


class ViolinPlotKwargs(ViolinPlotExtraKwargs, total=False):
    """Complete ``TypedDict`` of ``Axes.violinplot(...)`` keyword options."""

    widths: float | None
    vert: bool
    width: float | None
    horizontal: bool | None
    side: ViolinSide
    split: bool
    showmedians: bool
    show_median: bool | None
    show_box: bool
    means: bool
    mean: bool
    medians: bool | None
    median: bool | None
    barstds: bool | float | Sequence[float] | None
    boxstds: bool | float | Sequence[float] | None
    shadestds: bool | float | Sequence[float] | None
    whiskerprops: Mapping[str, Any] | None
    boxprops: Mapping[str, Any] | None
    medianprops: Mapping[str, Any] | None
    meanprops: Mapping[str, Any] | None
    hatch: str | Sequence[str] | None
    hatches: Sequence[str] | None
    fillalpha: AlphaLike | None
    lw: float | None
    linewidth: float | None
    data: DataContainer | None
    x: DataKeyOrArray | None
    y: DataKeyOrArray | None
    hue: DataKeyOrArray | None
    by: DataKeyOrArray | None
    color: ColorLike | ColorSequence | None
    fillcolor: ColorLike | ColorSequence | None
    facecolor: ColorLike | ColorSequence | None
    fc: ColorLike | ColorSequence | None
    edgecolor: ColorLike | None
    alpha: AlphaLike | None
    label: LabelLike | None
    labels: Sequence[str] | None
    zorder: int | None
    cycle: CycleLike | None
    cycle_kw: dict[str, Any] | None


__all__ = [
    "AbcLoc",
    "AlphaLike",
    "ArrayLike",
    "ArrayLike1D",
    "ArrayLike2D",
    "AxesExtraFormatKwargs",
    "AxesFormatKwargs",
    "AxisLimit",
    "BackendName",
    "BasemapName",
    "BoundsLike",
    "ColorLike",
    "ColorSequence",
    "ColormapLike",
    "CycleLike",
    "DashTuple",
    "DataContainer",
    "DataKeyOrArray",
    "ExtendKind",
    "FigureFormatKwargs",
    "FormatterLike",
    "GeoProjectionName",
    "GuidePlacement",
    "LabelLike",
    "LegendLoc",
    "LevelsLike",
    "LineStyleLike",
    "LineStyleName",
    "LocatorLike",
    "MarkerLike",
    "MarkerName",
    "NormLike",
    "NumericScalar",
    "OrientationKind",
    "PanelSide",
    "ProjectionName",
    "RGBAColor",
    "RGBColor",
    "ScalarValue",
    "ScaleLike",
    "ScaleName",
    "ScalebarUnits",
    "SizeLike",
    "StabilityKind",
    "StepWhere",
    "TickDir",
    "TitleLoc",
    "TransformLike",
    "Unpack",
    "UpSetMembershipsLike",
    "ViolinPlotExtraKwargs",
    "ViolinPlotKwargs",
    "ViolinSide",
    "_ColormapProtocol",
    "_FormatterProtocol",
    "_LocatorProtocol",
    "_NormProtocol",
    "_ScaleProtocol",
    "_SupportsArray",
    "_SupportsArrowArray",
    "_SupportsCRS",
    "_SupportsDataFrame",
    "_SupportsSeries",
    "_SupportsToList",
]
