"""Lightweight structural static typing definitions for Plotato.

Zero heavy runtime dependencies -- only stdlib ``datetime``, ``sys``,
``collections.abc``, and ``typing`` are imported at module load time.
Compatible with Python 3.10+ (``Unpack`` is guarded for Python 3.10 without
requiring ``typing_extensions`` at runtime).
"""

from __future__ import annotations

import datetime as _dt
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Protocol,
    TypeAlias,
    TypedDict,
    runtime_checkable,
)

if TYPE_CHECKING:
    if sys.version_info >= (3, 11):
        from typing import Unpack
    else:
        from typing_extensions import Unpack

    from ._axes_helpers import (
        Mappable,
        _ArtistHandle,
        _AxisProxy,
        _GridlinerProxy,
        _SpineProxy,
        _TextProxy,
    )
    from ._figure_grid import AxesGrid
    from ._plotato import FigureHandle
    from .axes import Axes
    from .colors import Colormap
    from .figure import Figure
elif sys.version_info >= (3, 11):
    from typing import Unpack
else:

    class _UnpackFallback:
        def __class_getitem__(cls, item: Any) -> Any:
            return item

    Unpack = _UnpackFallback  # type: ignore[misc, assignment]


# ---------------------------------------------------------------------------
# Structural Duck-Type Protocols (zero third-party runtime imports)
# ---------------------------------------------------------------------------


@runtime_checkable
class _SupportsArray(Protocol):
    """NumPy ndarray, masked arrays, xarray DataArray, Pint Quantity, cupy/jax."""

    def __array__(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class _SupportsArrowArray(Protocol):
    """PyArrow Array/ChunkedArray and Polars Series via Arrow PyCapsule protocol."""

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]: ...


@runtime_checkable
class _SupportsSeries(Protocol):
    """Polars Series, Pandas Series, or cuDF Series exposing ``.to_numpy()``."""

    def to_numpy(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class _SupportsToList(Protocol):
    """Sequence-like numeric or temporal objects exposing ``.tolist()``."""

    def tolist(self) -> Any: ...


@runtime_checkable
class _SupportsDataFrame(Protocol):
    """Tabular or labeled containers (Pandas/Polars DataFrame, xarray Dataset, DuckDB)."""

    def __getitem__(self, key: Any) -> Any: ...


@runtime_checkable
class _SupportsCRS(Protocol):
    """Cartopy CRS, pyproj CRS, or Plotato projection descriptor."""

    def to_proj4(self) -> str: ...


@runtime_checkable
class _ColormapProtocol(Protocol):
    """Plotato or Matplotlib Colormap instance."""

    @property
    def name(self) -> str: ...

    def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class _NormProtocol(Protocol):
    """Plotato or Matplotlib color normalization instance."""

    @property
    def vmin(self) -> float | None: ...

    @property
    def vmax(self) -> float | None: ...

    def __call__(self, value: Any, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class _ScaleProtocol(Protocol):
    """Plotato BaseScale or custom registered scale instance."""

    @property
    def name(self) -> str: ...

    def to_plotato_spec(self) -> Any: ...


@runtime_checkable
class _LocatorProtocol(Protocol):
    """Tick locator descriptor or callable."""

    def to_plotato_spec(self) -> Any: ...


@runtime_checkable
class _FormatterProtocol(Protocol):
    """Tick formatter descriptor or callable."""

    def to_plotato_spec(self) -> Any: ...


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
# Core Scientific Data & Visual Type Aliases
# ---------------------------------------------------------------------------

ScalarValue: TypeAlias = (
    int | float | bool | str | _dt.date | _dt.datetime | _dt.timedelta | complex
)

NumericScalar: TypeAlias = int | float

ArrayLike: TypeAlias = (
    _SupportsArray
    | _SupportsSeries
    | _SupportsArrowArray
    | _SupportsToList
    | Sequence[Any]
)

ArrayLike1D: TypeAlias = ArrayLike

ArrayLike2D: TypeAlias = ArrayLike

DataKeyOrArray: TypeAlias = str | ArrayLike

DataContainer: TypeAlias = Mapping[str, Any] | _SupportsDataFrame

RGBColor: TypeAlias = tuple[float, float, float]

RGBAColor: TypeAlias = tuple[float, float, float, float]

ColorLike: TypeAlias = str | RGBColor | RGBAColor

ColorSequence: TypeAlias = Sequence[ColorLike] | ArrayLike

LineStyleName: TypeAlias = Literal[
    "-",
    "--",
    "-.",
    ":",
    "solid",
    "dashed",
    "dashdot",
    "dotted",
    "none",
    "None",
    "",
]

DashTuple: TypeAlias = tuple[float | None, Sequence[float] | None]

LineStyleLike: TypeAlias = LineStyleName | DashTuple | str

MarkerName: TypeAlias = Literal[
    "o",
    "s",
    "^",
    "v",
    "<",
    ">",
    "D",
    "d",
    "p",
    "h",
    "H",
    "*",
    "+",
    "x",
    "X",
    ".",
    ",",
    "|",
    "_",
    "none",
    "None",
    "",
]

MarkerLike: TypeAlias = MarkerName | str

ColormapLike: TypeAlias = str | _ColormapProtocol | Sequence[ColorLike]

CycleLike: TypeAlias = str | Sequence[ColorLike] | _ColormapProtocol

NormLike: TypeAlias = str | _NormProtocol | Mapping[str, Any]

ScaleLike: TypeAlias = ScaleName | str | _ScaleProtocol | tuple[Any, ...]

BoundsLike: TypeAlias = tuple[float, float] | Sequence[float]

SizeLike: TypeAlias = float | int | str | ArrayLike

AlphaLike: TypeAlias = float | Sequence[float] | ArrayLike

LevelsLike: TypeAlias = int | Sequence[float] | ArrayLike

LabelLike: TypeAlias = str | Sequence[str]

GuidePlacement: TypeAlias = bool | PanelSide | LegendLoc | str

TransformLike: TypeAlias = str | _SupportsCRS | Mapping[str, Any]

LocatorLike: TypeAlias = str | float | Sequence[float] | _LocatorProtocol | ArrayLike

FormatterLike: TypeAlias = str | Sequence[str] | _FormatterProtocol

UpSetMembershipsLike: TypeAlias = (
    Mapping[str, Iterable[Any]] | Sequence[Iterable[Any]] | DataContainer
)


# ---------------------------------------------------------------------------
# Static Mixin Host Protocols (TYPE_CHECKING only -- zero runtime MRO impact)
# ---------------------------------------------------------------------------

if TYPE_CHECKING:

    class _AxesMixinHost(Protocol):  # noqa: PYI046
        """Static host protocol describing attributes/methods provided by ``Axes`` to mixins."""

        _figure: Figure | None
        _handle: FigureHandle
        _id: int
        _is_3d: bool
        _is_ternary: bool
        _ternary_cfg: dict[str, Any]
        _last_mappable: Mappable | None
        _invert_x: bool
        _invert_y: bool
        _auto_inverted_x: bool
        _auto_inverted_y: bool
        _seen_non_decreasing_x: bool
        _seen_non_decreasing_y: bool
        _user_xlim: bool
        _user_ylim: bool
        _user_invert_x: bool
        _user_invert_y: bool
        _user_aspect: bool
        _is_datetime_x: bool
        _is_datetime_y: bool
        _x_unit: Any
        _y_unit: Any
        _datashade_layers: list[dict[str, Any]]
        _insets: list[Axes]
        _twins: list[Axes]
        _color_norm_kind: str | None
        _is_inset: bool
        _call_cycle_state: tuple[Any, int] | None
        _wcs_frame: str | None
        _yrotation: float | None
        _format_meta: dict[str, Any]
        _tick_params_meta: dict[str, Any]
        _spine_offsets: dict[str, Any]
        _is_twin_x: bool
        _is_twin_y: bool
        _last_legend_entries: list[dict[str, Any]] | None
        _last_legend_ref: Any
        _cmap_counter: int
        _registered_cmaps: dict[str, Colormap]
        _facecolor: str | None
        _spines_proxy: dict[str, _SpineProxy] | None
        _xaxis_proxy: _AxisProxy | None
        _yaxis_proxy: _AxisProxy | None
        _external: bool
        _minorlocator: Any
        _xticklen_pt: float
        _yticklen_pt: float
        _xtickwidth_pt: float
        _ytickwidth_pt: float
        texts: list[_TextProxy]
        containers: list[Any]
        collections: list[Any]
        patches: list[Any]
        lines: list[Any]
        _labeled_handles: list[_ArtistHandle]
        _panel_dict: dict[str, list[Axes]]
        _panel_side: str | None
        _panel_parent: Axes | None
        _gridlines_major: _GridlinerProxy | None
        _gridlines_minor: _GridlinerProxy | None
        _gridliner_overrides: dict[str, bool]
        _xlabel_visible: bool
        _ylabel_visible: bool
        _axisbelow: bool | str
        _axis_on: bool
        _frame_on: bool
        _deleted: bool

        @property
        def figure(self) -> Figure | None: ...

        @property
        def number(self) -> int: ...

        @property
        def spines(self) -> dict[str, _SpineProxy]: ...

        def format(self, **kwargs: Any) -> Axes: ...

        def plot(self, *args: Any, **kwargs: Any) -> Any: ...

        def get_xlim(self) -> tuple[float, float]: ...

        def get_ylim(self) -> tuple[float, float]: ...

        def set_xlim(
            self,
            left: float | tuple[float | None, float | None] | None = None,
            right: float | None = None,
            **kwargs: Any,
        ) -> tuple[float, float]: ...

        def set_ylim(
            self,
            bottom: float | tuple[float | None, float | None] | None = None,
            top: float | None = None,
            **kwargs: Any,
        ) -> tuple[float, float]: ...

        def _maybe_add_guides(self, *args: Any, **kwargs: Any) -> None: ...

        def _apply_auto_axis_types(self, *args: Any, **kwargs: Any) -> None: ...

        def _register_cmap(self, cmap: Any) -> str: ...

        def _resolve_2d_style(self, *args: Any, **kwargs: Any) -> Any: ...

        def _resolve_call_cycle(self, *args: Any, **kwargs: Any) -> Any: ...

    class _FigureMixinHost(Protocol):  # noqa: PYI046
        """Static host protocol describing attributes/methods provided by ``Figure`` to mixins."""

        _handle: FigureHandle
        _nrows: int
        _ncols: int
        _backend: str | None
        _text_mode_explicit: bool
        _typst_preamble_explicit: bool
        _figure_defaults: dict[str, Any]
        _axes: list[Axes]
        _grid: AxesGrid | None
        _external_slots: dict[int, Any]
        _datashade_axes: dict[int, Any]
        _guide_queue: dict[tuple[str, tuple[Any, ...], str], dict[str, Any]]
        _pending_1d_colorbars: dict[tuple[tuple[Any, ...], str], dict[str, Any]]
        _layout_options: dict[str, Any]
        _tight_effective: bool
        _wspace_explicit: bool
        _hspace_explicit: bool
        _wspace_derived: bool
        _hspace_derived: bool
        _innerpad_pt: float | None
        _is_fresh_figure: bool
        _refnum: int
        _refwidth_target: float | None
        _refheight_target: float | None
        _refaspect_target: float
        _refaspect_explicit: bool
        _dpi: float
        stale: bool
        _last_legend_entries: list[dict[str, Any]] | None
        _last_legend_ref: Any
        _has_streams: bool
        patches: list[Any]
        artists: list[Any]
        lines: list[Any]
        _added_axes: list[Axes]

        def _flush_guide_queue(self) -> None: ...

        def _snapshot_flushed_handle(self) -> FigureHandle: ...

        def _export_text_mode_context(self) -> Any: ...

        def _ensure_typst_cli(self) -> str: ...

        def _effective_backend(self, backend: str | None = None) -> str: ...

        def _effective_repr_dpi(self) -> float: ...

        def _emit_colorbar_from_kw(self, *args: Any, **kwargs: Any) -> Any: ...

        def to_svg(self, *args: Any, **kwargs: Any) -> str: ...

        def to_pdf(self, *args: Any, **kwargs: Any) -> bytes: ...

        def to_png(self, *args: Any, **kwargs: Any) -> bytes: ...

        def to_rgba(self, *args: Any, **kwargs: Any) -> Any: ...

        def to_typst(self, *args: Any, **kwargs: Any) -> str: ...

        def format(self, **kwargs: Any) -> Figure: ...

        def save(self, path: Any, *args: Any, **kwargs: Any) -> None: ...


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
