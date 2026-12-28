"""Structural duck-typed protocols, mixin hosts, and scientific type aliases for Plotato.

Zero heavy runtime dependencies -- only stdlib ``datetime``,
``collections.abc``, and ``typing`` are imported at module load time.
Re-exported by :mod:`plotato._typing` and :mod:`plotato.typing`.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias, runtime_checkable

if TYPE_CHECKING:
    from ._typing_hosts import (
        _AxesMixinHost as _AxesMixinHost,  # noqa: PLC0414
    )
    from ._typing_hosts import (
        _FigureMixinHost as _FigureMixinHost,  # noqa: PLC0414
    )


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
class _SupportsTransform(Protocol):
    """Plotato or Matplotlib coordinate transform exposing ``.transform(...)``."""

    def transform(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class _SupportsProj(Protocol):
    """Plotato ``Proj`` specification exposing ``.name`` and ``.to_dict()``."""

    @property
    def name(self) -> str: ...

    def to_dict(self) -> dict[str, Any]: ...


@runtime_checkable
class _CycleProtocol(Protocol):
    """Plotato ``Cycle`` or Matplotlib ``Cycler`` exposing ``.by_key()``."""

    def by_key(self) -> Mapping[str, Any]: ...


@runtime_checkable
class _ColormapProtocol(Protocol):
    """Plotato or Matplotlib Colormap instance."""

    @property
    def name(self) -> str: ...

    def __call__(self, x: Any, /) -> Any: ...


@runtime_checkable
class _NormProtocol(Protocol):
    """Plotato or Matplotlib color normalization instance."""

    @property
    def vmin(self) -> float | None: ...

    @property
    def vmax(self) -> float | None: ...

    def __call__(self, value: Any, /) -> Any: ...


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
# Foundational Literal Aliases Shared With Scientific Aliases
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

PanelSide: TypeAlias = Literal["l", "r", "t", "b", "left", "right", "top", "bottom"]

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

CycleLike: TypeAlias = str | Sequence[ColorLike] | _ColormapProtocol | _CycleProtocol

NormLike: TypeAlias = str | _NormProtocol | _LocatorProtocol | Mapping[str, Any]

ScaleLike: TypeAlias = ScaleName | str | _ScaleProtocol | tuple[Any, ...]

BoundsLike: TypeAlias = tuple[float, float] | Sequence[float]

SizeLike: TypeAlias = float | int | str | ArrayLike

AlphaLike: TypeAlias = float | Sequence[float] | ArrayLike

LevelsLike: TypeAlias = int | Sequence[float] | ArrayLike

LabelLike: TypeAlias = str | Sequence[str]

GuidePlacement: TypeAlias = bool | PanelSide | LegendLoc | str

TransformLike: TypeAlias = (
    str | _SupportsCRS | _SupportsTransform | _SupportsProj | Mapping[str, Any]
)

LocatorLike: TypeAlias = str | float | Sequence[float] | _LocatorProtocol | ArrayLike

FormatterLike: TypeAlias = (
    str | bool | Sequence[str] | _FormatterProtocol | Callable[..., Any]
)

UpSetMembershipsLike: TypeAlias = (
    Mapping[str, Iterable[Any]] | Sequence[Iterable[Any]] | DataContainer
)


# Static Mixin Host Protocols (_AxesMixinHost, _FigureMixinHost) live in
# ``plotato._typing_hosts`` and are re-exported above under ``if TYPE_CHECKING:``.

__all__ = [
    "AlphaLike",
    "ArrayLike",
    "ArrayLike1D",
    "ArrayLike2D",
    "BoundsLike",
    "ColorLike",
    "ColorSequence",
    "ColormapLike",
    "CycleLike",
    "DashTuple",
    "DataContainer",
    "DataKeyOrArray",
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
    "PanelSide",
    "ProjectionName",
    "RGBAColor",
    "RGBColor",
    "ScalarValue",
    "ScaleLike",
    "ScaleName",
    "SizeLike",
    "TransformLike",
    "UpSetMembershipsLike",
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
