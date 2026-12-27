"""Lightweight static typing definitions for Plotato IDE hover and autocomplete.

Zero heavy runtime dependencies — only stdlib ``sys``, ``collections.abc``, and ``typing``.
Compatible with Python 3.10+ (``Unpack`` is guarded for Python 3.10 without requiring
``typing_extensions`` at runtime).
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypedDict

if TYPE_CHECKING:
    if sys.version_info >= (3, 11):
        from typing import Unpack as Unpack
    else:
        from typing_extensions import Unpack as Unpack
elif sys.version_info >= (3, 11):
    from typing import Unpack as Unpack
else:

    class _UnpackFallback:
        def __class_getitem__(cls, item: Any) -> Any:
            return item

    Unpack = _UnpackFallback  # type: ignore[misc, assignment]


# ---------------------------------------------------------------------------
# Common Literal aliases
# ---------------------------------------------------------------------------

LegendLoc: TypeAlias = Literal[
    "best",
    "upper right",
    "upper left",
    "lower left",
    "lower right",
    "right",
    "center left",
    "center right",
    "lower center",
    "upper center",
    "center",
    "ur",
    "ul",
    "ll",
    "lr",
    "uc",
    "lc",
    "cl",
    "cr",
    "c",
    "l",
    "r",
    "t",
    "b",
    "left",
    "top",
    "bottom",
    "outer left",
    "outer right",
    "outer top",
    "outer bottom",
]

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

ScaleName: TypeAlias = Literal[
    "linear",
    "log",
    "symlog",
    "logit",
    "asinh",
    "power",
    "exp",
    "inverse",
    "cutoff",
    "func",
    "mercator",
    "sine",
    "datetime",
    "logicle",
    "biexponential",
]

GeoProjectionName: TypeAlias = Literal[
    # Canonical built-in names (51) + globe + presets (6)
    "plate_carree",
    "mercator",
    "robinson",
    "mollweide",
    "orthographic",
    "equal_earth",
    "hammer",
    "aitoff",
    "sinusoidal",
    "eckert_iv",
    "north_polar_stereo",
    "south_polar_stereo",
    "kavrayskiy_vii",
    "winkel_tripel",
    "north_polar_azimuthal_equidistant",
    "south_polar_azimuthal_equidistant",
    "north_polar_lambert_azimuthal_equal_area",
    "south_polar_lambert_azimuthal_equal_area",
    "north_polar_gnomonic",
    "south_polar_gnomonic",
    "lambert_conformal",
    "albers_equal_area",
    "lambert_azimuthal_equal_area",
    "azimuthal_equidistant",
    "stereographic",
    "gnomonic",
    "transverse_mercator",
    "miller",
    "equidistant_conic",
    "geostationary",
    "rotated_pole",
    "interrupted_goode_homolosine",
    "utm",
    "nearside_perspective",
    "eckert_i",
    "eckert_ii",
    "eckert_iii",
    "eckert_v",
    "eckert_vi",
    "cassini",
    "polyconic",
    "cylindrical_equal_area",
    "healpix",
    "spilhaus",
    "oblique_mercator",
    "natural_earth",
    "natural_earth2",
    "wagner4",
    "wagner7",
    "bonne",
    "two_point_equidistant",
    "globe",
    "gall_peters",
    "behrmann",
    "lambert_cylindrical",
    "hobo_dyer",
    "europp",
    "osgb",
    # Common short & Cartopy-compatible aliases
    "geo",
    "eqc",
    "longlat",
    "pcarree",
    "cyl",
    "platecarree",
    "equirectangular",
    "merc",
    "robin",
    "moll",
    "ortho",
    "eqearth",
    "sinu",
    "eck4",
    "eckert4",
    "npstere",
    "spstere",
    "kav7",
    "wintri",
    "npaeqd",
    "spaeqd",
    "nplaea",
    "splaea",
    "npgnom",
    "spgnom",
    "lcc",
    "aea",
    "laea",
    "aeqd",
    "stere",
    "gnom",
    "tmerc",
    "mill",
    "eqdc",
    "geos",
    "rotpole",
    "igh",
    "goode",
    "nsper",
    "eck1",
    "eck2",
    "eck3",
    "eck5",
    "eck6",
    "cass",
    "poly",
    "cea",
    "gall",
    "peters",
    "globe3d",
    "hpx",
    "omerc",
    "hotine",
    "natearth",
    "natearth2",
    "ne1",
    "ne2",
    "wag4",
    "wag7",
    "werner",
    "tpeqd",
    "bng",
]

ProjectionName: TypeAlias = Literal[
    "2d",
    "3d",
    "cartesian",
    "polar",
    "taylor",
    "ternary",
    "simplex",
    "wcs",
    "astro",
    GeoProjectionName,
]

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

PanelSide: TypeAlias = Literal["l", "r", "t", "b", "left", "right", "top", "bottom"]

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
    titlecolor: str | None
    gridalpha: float | None
    gridcolor: str | None
    gridlinestyle: str | None
    gridlinewidth: float | None
    gridwhich: Literal["major", "minor", "both"] | str | None
    abcstyle: str | None
    abcsize: float | str | None
    abcweight: str | None
    abccolor: str | None
    labelpad: float | str | None
    xlabelpad: float | str | None
    ylabelpad: float | str | None
    xlabel_rotation: float | str | None
    ylabel_rotation: float | str | None
    tickcolor: str | None
    xtickcolor: str | None
    ytickcolor: str | None
    ticklabelcolor: str | None
    xticklabelcolor: str | None
    yticklabelcolor: str | None
    tickwidthratio: float | None
    xtickwidthratio: float | None
    ytickwidthratio: float | None
    fc: str | None
    edgecolor: str | None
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
    titlecolor: str | None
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
    xbounds: tuple[float, float] | None
    ybounds: tuple[float, float] | None
    inbounds: bool | None
    # Scales & inversion
    xscale: ScaleName | str | Any
    yscale: ScaleName | str | Any
    zscale: ScaleName | str | Any
    xreverse: bool | None
    invert_x: bool | None
    yreverse: bool | None
    invert_y: bool | None
    # Ticks, locators & formatters
    xticks: Any
    yticks: Any
    xticklabels: Sequence[str] | None
    yticklabels: Sequence[str] | None
    xlocator: Any
    ylocator: Any
    xminorlocator: Any
    yminorlocator: Any
    xformatter: Any
    yformatter: Any
    xrotation: float | None
    yrotation: float | None
    tick_rotation_x: float | None
    tick_rotation_y: float | None
    xloc: Any
    yloc: Any
    xtickloc: Any
    ytickloc: Any
    xticklabelloc: Any
    yticklabelloc: Any
    ticklabelloc: Any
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
    gridcolor: str | None
    gridlinestyle: str | None
    gridlinewidth: float | None
    gridwhich: Literal["major", "minor", "both"] | str | None
    spines: bool | str | Mapping[str, bool] | None
    xspineloc: Any
    yspineloc: Any
    # Appearance & geometry
    facecolor: str | None
    fc: str | None
    edgecolor: str | None
    linewidth: float | str | None
    axeslinewidth: float | str | None
    lw: float | str | None
    aspect: Literal["auto", "equal"] | float | str | None
    margin: float | None
    xmargin: float | None
    ymargin: float | None
    cycle: Any
    norm: Any
    color_norm: Any
    hatch: str | None
    # Typography & colors
    fontsize: float | str | None
    labelsize: float | str | None
    xlabelsize: float | str | None
    ylabelsize: float | str | None
    labelweight: str | None
    labelcolor: str | None
    xlabelcolor: str | None
    ylabelcolor: str | None
    color: str | None
    xcolor: str | None
    ycolor: str | None
    ticklabelsize: float | str | None
    xticklabelsize: float | str | None
    yticklabelsize: float | str | None
    tickcolor: str | None
    xtickcolor: str | None
    ytickcolor: str | None
    ticklabelcolor: str | None
    xticklabelcolor: str | None
    yticklabelcolor: str | None
    abcstyle: str | None
    # Polar / Taylor
    rlim: tuple[float, float] | None
    rmin: float | None
    rmax: float | None
    std_max: float | None
    r0: float | None
    rlines: Any
    rlabelpos: float | None
    rborder: bool | None
    rscale: str | None
    theta0: float | str | None
    thetadir: float | int | str | None
    thetalim: tuple[float, float] | None
    thetamin: float | None
    thetamax: float | None
    thetalines: Any
    rgrid: bool | None
    thetagrid: bool | None
    rlabel: str | None
    thetalabel: str | None
    # Geographic / cartographic
    lon0: float | None
    center_lon: float | None
    lonlim: tuple[float, float] | None
    latlim: tuple[float, float] | None
    lonmin: float | None
    lonmax: float | None
    latmin: float | None
    latmax: float | None
    boundinglat: float | None
    extent: Sequence[float] | None
    lonlines: Any
    latlines: Any
    lonlocator: Any
    latlocator: Any
    lonminorlocator: Any
    latminorlocator: Any
    lonformatter: Any
    latformatter: Any
    coast: bool | None
    land: bool | str | None
    ocean: bool | str | None
    borders: bool | None
    innerborders: bool | str | None
    rivers: bool | None
    lakes: bool | None
    landcolor: str | None
    oceancolor: str | None
    coastcolor: str | None
    bordercolor: str | None
    innerborderscolor: str | None
    rivercolor: str | None
    lakecolor: str | None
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
    abccolor: str | None
    abcpad: float | str | None


class FigureFormatKwargs(AxesFormatKwargs, total=False):
    """Complete ``TypedDict`` of ``Figure.format(...)`` and ``SubplotGrid.format(...)`` options."""

    axs: Any
    figtitle: str | None
    suptitlesize: float | str | None
    suptitleweight: str | None
    suptitlepad: float | str | None
    suptitlecolor: str | None
    abc_loc: AbcLoc | str | None
    align_row_titles: bool | None
    theme: str | None
    dpi: float | None
    size_in: tuple[float | str, float | str] | None
    figsize: tuple[float | str, float | str] | None
    leftlabels: str | Sequence[str] | None
    rightlabels: str | Sequence[str] | None
    toplabels: str | Sequence[str] | None
    bottomlabels: str | Sequence[str] | None
    collabels: str | Sequence[str] | None
    rowlabels: str | Sequence[str] | None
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
    ec: str | None
    edgewidth: float | None
    legend: Any
    legend_kw: dict[str, Any] | None
    colorbar: Any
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
    barstds: Any
    boxstds: Any
    shadestds: Any
    whiskerprops: Mapping[str, Any] | None
    boxprops: Mapping[str, Any] | None
    medianprops: Mapping[str, Any] | None
    meanprops: Mapping[str, Any] | None
    hatch: Any
    hatches: Any
    fillalpha: Any
    lw: float | None
    linewidth: float | None
    data: Any
    x: Any
    y: Any
    hue: Any
    by: Any
    color: Any
    fillcolor: Any
    facecolor: Any
    fc: Any
    edgecolor: str | None
    alpha: Any
    label: str | None
    labels: list[str] | None
    zorder: int | None
    cycle: Any
    cycle_kw: dict[str, Any] | None


__all__ = [
    "AbcLoc",
    "AxesExtraFormatKwargs",
    "AxesFormatKwargs",
    "AxisLimit",
    "BackendName",
    "BasemapName",
    "ExtendKind",
    "FigureFormatKwargs",
    "GeoProjectionName",
    "LegendLoc",
    "OrientationKind",
    "PanelSide",
    "ProjectionName",
    "ScaleName",
    "ScalebarUnits",
    "StabilityKind",
    "StepWhere",
    "TickDir",
    "TitleLoc",
    "Unpack",
    "ViolinPlotExtraKwargs",
    "ViolinPlotKwargs",
    "ViolinSide",
]
