"""Plotato — High-speed Rust scientific plotting engine with UltraPlot defaults."""

from __future__ import annotations

import warnings as _stdlib_warnings
from collections.abc import Iterator
from typing import Any

from ._plotato import (
    available_backends,
    available_colormaps,
    available_cycles,
    available_geo_projections,
    available_themes,
    version,
)
from .animation import ArtistAnimation, FuncAnimation, save_gif
from .axes import Axes, Mappable
from . import backends
from .backends import (
    BackendSpec,
    backend_context,
    get_backend_spec,
    list_backends,
    register_backend,
    render_figure,
    unregister_backend,
)
from .plot3d import bar3d, contour3d, quiver3d, voxels
from .card import CardHandle, draw_card
from . import patches
from .patches import (
    Arc,
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Line2D,
    Patch,
    Polygon,
    Rectangle,
    RegularPolygon,
    Wedge,
)
from .ternary import barycentric_to_cartesian, cartesian_to_barycentric
from .colors import (
    Colormap,
    ContinuousColormap,
    Cycle,
    DiscreteColormap,
    PerceptualColormap,
    contrasting_text_color,
    get_colors,
    parse_color_rgba,
    register_cmaps,
    register_colors,
    register_cycles,
    register_fonts,
    relative_luminance,
    resolve_cmap_name,
    resolve_cycle_spec,
    rgba_to_hex,
    scale_luminance,
    scale_saturation,
    set_alpha,
    set_hue,
    set_luminance,
    set_saturation,
    shift_hue,
    to_hex,
    to_rgb,
    to_rgba,
    to_xyz,
    to_xyza,
)
from .demos import (
    show_channels,
    show_cmaps,
    show_colors,
    show_colorspaces,
    show_cycles,
    show_fonts,
)
from .deprecations import (
    PlotatoDeprecationWarning,
    deprecated,
    warn_deprecated,
)
from .external import from_matplotlib
from .extra_plots import (
    acorr,
    align_text,
    angle_spectrum,
    arrow,
    axline,
    bar_label,
    broken_barh,
    clabel,
    cohere,
    csd,
    curvedtext,
    ecdf,
    eventplot,
    fill,
    magnitude_spectrum,
    phase_spectrum,
    psd,
    quiverkey,
    specgram,
    stairs,
    table,
    triplot,
    xcorr,
)
from .gridspec import GridSpec, SubplotSpec
from .figure import (
    AlbersEqualArea,
    AxesGrid,
    AzimuthalEquidistant,
    EckertIV,
    EqualEarth,
    Figure,
    Geostationary,
    KavrayskiyVII,
    LambertAzimuthalEqualArea,
    LambertConformal,
    Mercator,
    Miller,
    Mollweide,
    NorthPolarStereo,
    Orthographic,
    PlateCarree,
    Proj,
    Robinson,
    RotatedPole,
    SouthPolarStereo,
    Stereographic,
    TransverseMercator,
    WinkelTripel,
    close,
    figure,
    get_backend,
    get_notebook_format,
    get_show_mode,
    ioff,
    ion,
    isinteractive,
    legend,
    set_backend,
    set_notebook_format,
    set_show_mode,
    show,
    subplot,
    subplots,
    switch_backend,
    use_style,
)

SubplotGrid = AxesGrid
from .legends import (
    LegendEntry,
    _resolve_country_geometry as _legend_resolve_country_geometry,
    catlegend,
    entrylegend,
    geolegend,
    numlegend,
    sizelegend,
)

legend._resolve_country_geometry = _legend_resolve_country_geometry  # type: ignore[attr-defined]
from .magic import load_ipython_extension, try_auto_register_magic
from .rc import (
    load_plotatorc,
    load_ultraplotrc,
    load_user_rc,
    rc,
    rc_matplotlib,
    rc_ultraplot,
)

# Auto-load user/project plotatorc (and ultraplotrc fallback) unless PLOTATO_NO_RC=1
load_user_rc()
from .scales import (
    AsinhScale,
    BaseScale,
    BoundaryNorm,
    CenteredNorm,
    CutoffScale,
    DatetimeScale,
    DiscreteNorm,
    DivergingNorm,
    ExpScale,
    FuncScale,
    InverseScale,
    LinearNorm,
    LinearScale,
    LogitScale,
    LogNorm,
    LogScale,
    MercatorLatitudeScale,
    NoNorm,
    Norm,
    Normalize,
    PowerNorm,
    PowerScale,
    Scale,
    SegmentedNorm,
    SineLatitudeScale,
    SymLogNorm,
    SymmetricalLogScale,
    SymlogScale,
    TwoSlopeNorm,
)
from .tickers import (
    AutoFormatter,
    AutoLocator,
    BaseFormatter,
    BaseLocator,
    CFDatetimeFormatter,
    DegreeFormatter,
    DegreeLocator,
    DiscreteLocator,
    FixedLocator,
    Formatter,
    FracFormatter,
    IndexFormatter,
    IndexLocator,
    LatitudeFormatter,
    LatitudeLocator,
    LinearLocator,
    Locator,
    LogFormatter,
    LogLocator,
    LongitudeFormatter,
    LongitudeLocator,
    MaxNLocator,
    MultipleLocator,
    NullFormatter,
    NullLocator,
    PercentFormatter,
    SciFormatter,
    SigFigFormatter,
    SimpleFormatter,
)
from .units import arange, edges, edges2d, units

__version__: str = version()


class _WarningsProxy:
    """Wrapper around stdlib `warnings` exposing `UltraPlotWarning` for drop-in parity."""

    UltraPlotWarning = UserWarning
    PlotatoDeprecationWarning = PlotatoDeprecationWarning

    def __getattr__(self, name: str) -> Any:
        return getattr(_stdlib_warnings, name)

    def __repr__(self) -> str:
        return "<plotato.warnings proxy>"


warnings = _WarningsProxy()


class _ColormapsProxy:
    """Dictionary-like registry proxy returning `Colormap` instances by name."""

    def keys(self) -> list[str]:
        from .colors import _BUILTIN_COLORMAPS, _CUSTOM_CMAPS

        seen: set[str] = set()
        out: list[str] = []
        for candidate in (
            list(available_colormaps()),
            [canon for canon, _ in _BUILTIN_COLORMAPS.values()],
            list(_CUSTOM_CMAPS.keys()),
        ):
            for name in candidate:
                if name not in seen:
                    seen.add(name)
                    out.append(name)
        return out

    def get_cmap(self, name: str | Colormap | None = None) -> Colormap:
        if name is None:
            name = str(rc["cmap"])
        if isinstance(name, Colormap):
            return name
        return Colormap(name)

    def get(self, name: str, default: Any = None) -> Colormap | Any:
        try:
            return self[name]
        except KeyError:
            return default

    def __getitem__(self, name: str) -> Colormap:
        try:
            return Colormap(name)
        except (ValueError, TypeError) as exc:
            raise KeyError(name) from exc

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        try:
            Colormap(name)
            return True
        except (ValueError, TypeError):
            return False

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self.keys())

    def __repr__(self) -> str:
        return f"_ColormapsProxy({len(self)} colormaps)"


colormaps = _ColormapsProxy()

# Automatically register `%plotato` when imported inside IPython / Jupyter / Zed REPL.
try_auto_register_magic()

__all__ = [
    # Figure / Axes / Top-level helpers
    "subplots",
    "subplot",
    "figure",
    "legend",
    "close",
    "show",
    "use_style",
    "ion",
    "ioff",
    "isinteractive",
    "switch_backend",
    "from_matplotlib",
    "Figure",
    "Axes",
    "AxesGrid",
    "SubplotGrid",
    "Proj",
    "PlateCarree",
    "Mercator",
    "Robinson",
    "Mollweide",
    "Orthographic",
    "EqualEarth",
    "NorthPolarStereo",
    "SouthPolarStereo",
    "LambertConformal",
    "AlbersEqualArea",
    "Stereographic",
    "KavrayskiyVII",
    "WinkelTripel",
    "AzimuthalEquidistant",
    "LambertAzimuthalEqualArea",
    "TransverseMercator",
    "Miller",
    "Geostationary",
    "RotatedPole",
    "EckertIV",
    "GridSpec",
    "SubplotSpec",
    "Mappable",
    "FuncAnimation",
    "ArtistAnimation",
    "save_gif",
    "rc",
    "rc_matplotlib",
    "rc_ultraplot",
    "load_plotatorc",
    "load_ultraplotrc",
    "load_user_rc",
    "bar3d",
    "quiver3d",
    "contour3d",
    "voxels",
    "backends",
    "BackendSpec",
    "list_backends",
    "get_backend_spec",
    "register_backend",
    "unregister_backend",
    "backend_context",
    "render_figure",
    "align_text",
    "stairs",
    "ecdf",
    "triplot",
    "bar_label",
    "clabel",
    "quiverkey",
    "broken_barh",
    "eventplot",
    "axline",
    "arrow",
    "fill",
    "table",
    "specgram",
    "psd",
    "csd",
    "cohere",
    "acorr",
    "xcorr",
    "magnitude_spectrum",
    "phase_spectrum",
    "angle_spectrum",
    # Colors
    "Colormap",
    "ContinuousColormap",
    "DiscreteColormap",
    "PerceptualColormap",
    "Cycle",
    "to_rgb",
    "to_rgba",
    "to_hex",
    "to_xyz",
    "to_xyza",
    "scale_luminance",
    "scale_saturation",
    "set_alpha",
    "set_hue",
    "set_luminance",
    "set_saturation",
    "shift_hue",
    "get_colors",
    "register_cmaps",
    "register_cycles",
    "register_colors",
    "register_fonts",
    "parse_color_rgba",
    "rgba_to_hex",
    "relative_luminance",
    "contrasting_text_color",
    "resolve_cmap_name",
    "resolve_cycle_spec",
    "colormaps",
    "warnings",
    "PlotatoDeprecationWarning",
    "warn_deprecated",
    "deprecated",
    # Units & grid helpers
    "units",
    "arange",
    "edges",
    "edges2d",
    # Scales & norms
    "BaseScale",
    "LinearScale",
    "LogScale",
    "SymmetricalLogScale",
    "SymlogScale",
    "LogitScale",
    "PowerScale",
    "ExpScale",
    "InverseScale",
    "CutoffScale",
    "AsinhScale",
    "FuncScale",
    "MercatorLatitudeScale",
    "SineLatitudeScale",
    "DatetimeScale",
    "Scale",
    "LinearNorm",
    "DiscreteNorm",
    "DivergingNorm",
    "SegmentedNorm",
    "LogNorm",
    "PowerNorm",
    "SymLogNorm",
    "CenteredNorm",
    "NoNorm",
    "TwoSlopeNorm",
    "BoundaryNorm",
    "Norm",
    "Normalize",
    # Tick locators & formatters
    "BaseLocator",
    "AutoLocator",
    "MaxNLocator",
    "MultipleLocator",
    "DiscreteLocator",
    "FixedLocator",
    "LinearLocator",
    "LogLocator",
    "NullLocator",
    "IndexLocator",
    "DegreeLocator",
    "LongitudeLocator",
    "LatitudeLocator",
    "Locator",
    "BaseFormatter",
    "AutoFormatter",
    "SimpleFormatter",
    "SciFormatter",
    "SigFigFormatter",
    "FracFormatter",
    "DegreeFormatter",
    "LongitudeFormatter",
    "LatitudeFormatter",
    "IndexFormatter",
    "CFDatetimeFormatter",
    "LogFormatter",
    "NullFormatter",
    "PercentFormatter",
    "Formatter",
    # Semantic legends
    "LegendEntry",
    "curvedtext",
    "entrylegend",
    "catlegend",
    "numlegend",
    "sizelegend",
    "geolegend",
    # Gallery demos & artists
    "patches",
    "Patch",
    "Rectangle",
    "Circle",
    "Ellipse",
    "Polygon",
    "RegularPolygon",
    "Wedge",
    "Arc",
    "FancyBboxPatch",
    "FancyArrowPatch",
    "Line2D",
    "CardHandle",
    "draw_card",
    "barycentric_to_cartesian",
    "cartesian_to_barycentric",
    "show_cmaps",
    "show_cycles",
    "show_colors",
    "show_channels",
    "show_colorspaces",
    "show_fonts",
    # Runtime / backend / metadata
    "set_backend",
    "get_backend",
    "set_notebook_format",
    "get_notebook_format",
    "set_show_mode",
    "get_show_mode",
    "load_ipython_extension",
    "available_backends",
    "available_geo_projections",
    "available_colormaps",
    "available_cycles",
    "available_themes",
    "__version__",
]
