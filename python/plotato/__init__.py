"""Plotato — High-speed Rust scientific plotting engine with UltraPlot defaults."""

from __future__ import annotations

import importlib
import sys
import types
import warnings as _stdlib_warnings
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from ._plotato import (
    available_backends,
    available_colormaps,
    available_cycles,
    available_geo_projections,
    available_themes,
    version,
)
from .deprecations import (
    PlotatoDeprecationWarning,
    deprecated,
    warn_deprecated,
)
from .rc import (
    load_plotatorc,
    load_ultraplotrc,
    load_user_rc,
    rc,
    rc_matplotlib,
    rc_ultraplot,
)

if TYPE_CHECKING:
    from .colors import Colormap

# Auto-load user/project plotatorc (and ultraplotrc fallback) unless PLOTATO_NO_RC=1
load_user_rc()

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
        from .colors import Colormap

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
        from .colors import Colormap

        try:
            return Colormap(name)
        except (ValueError, TypeError) as exc:
            raise KeyError(name) from exc

    def __contains__(self, name: object) -> bool:
        from .colors import Colormap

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

# Register `%plotato` only when IPython is already loaded in this process.
if "IPython" in sys.modules:
    from .magic import try_auto_register_magic as _try_auto_register_magic

    _try_auto_register_magic()

# Map top-level symbol names to (relative_module, attribute_name) for PEP 562 lazy loading.
_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    # Animation
    "ArtistAnimation": (".animation", "ArtistAnimation"),
    "FuncAnimation": (".animation", "FuncAnimation"),
    "save_gif": (".animation", "save_gif"),
    # Axes
    "Axes": (".axes", "Axes"),
    "Mappable": (".axes", "Mappable"),
    # Backends
    "BackendSpec": (".backends", "BackendSpec"),
    "backend_context": (".backends", "backend_context"),
    "get_backend_spec": (".backends", "get_backend_spec"),
    "list_backends": (".backends", "list_backends"),
    "register_backend": (".backends", "register_backend"),
    "render_figure": (".backends", "render_figure"),
    "unregister_backend": (".backends", "unregister_backend"),
    # 3D & ternary helpers
    "bar3d": (".plot3d", "bar3d"),
    "contour3d": (".plot3d", "contour3d"),
    "quiver3d": (".plot3d", "quiver3d"),
    "voxels": (".plot3d", "voxels"),
    "barycentric_to_cartesian": (".ternary", "barycentric_to_cartesian"),
    "cartesian_to_barycentric": (".ternary", "cartesian_to_barycentric"),
    # Colors
    "Colormap": (".colors", "Colormap"),
    "ContinuousColormap": (".colors", "ContinuousColormap"),
    "Cycle": (".colors", "Cycle"),
    "DiscreteColormap": (".colors", "DiscreteColormap"),
    "PerceptualColormap": (".colors", "PerceptualColormap"),
    "contrasting_text_color": (".colors", "contrasting_text_color"),
    "get_colors": (".colors", "get_colors"),
    "parse_color_rgba": (".colors", "parse_color_rgba"),
    "register_cmaps": (".colors", "register_cmaps"),
    "register_colors": (".colors", "register_colors"),
    "register_cycles": (".colors", "register_cycles"),
    "register_fonts": (".colors", "register_fonts"),
    "relative_luminance": (".colors", "relative_luminance"),
    "resolve_cmap_name": (".colors", "resolve_cmap_name"),
    "resolve_cycle_spec": (".colors", "resolve_cycle_spec"),
    "rgba_to_hex": (".colors", "rgba_to_hex"),
    "scale_luminance": (".colors", "scale_luminance"),
    "scale_saturation": (".colors", "scale_saturation"),
    "set_alpha": (".colors", "set_alpha"),
    "set_hue": (".colors", "set_hue"),
    "set_luminance": (".colors", "set_luminance"),
    "set_saturation": (".colors", "set_saturation"),
    "shift_hue": (".colors", "shift_hue"),
    "to_hex": (".colors", "to_hex"),
    "to_rgb": (".colors", "to_rgb"),
    "to_rgba": (".colors", "to_rgba"),
    "to_xyz": (".colors", "to_xyz"),
    "to_xyza": (".colors", "to_xyza"),
    # Gallery demos
    "show_channels": (".demos", "show_channels"),
    "show_cmaps": (".demos", "show_cmaps"),
    "show_colors": (".demos", "show_colors"),
    "show_colorspaces": (".demos", "show_colorspaces"),
    "show_cycles": (".demos", "show_cycles"),
    "show_fonts": (".demos", "show_fonts"),
    # External interop
    "from_matplotlib": (".external", "from_matplotlib"),
    # Extra plots
    "acorr": (".extra_plots", "acorr"),
    "align_text": (".extra_plots", "align_text"),
    "angle_spectrum": (".extra_plots", "angle_spectrum"),
    "arrow": (".extra_plots", "arrow"),
    "axline": (".extra_plots", "axline"),
    "bar_label": (".extra_plots", "bar_label"),
    "broken_barh": (".extra_plots", "broken_barh"),
    "clabel": (".extra_plots", "clabel"),
    "cohere": (".extra_plots", "cohere"),
    "csd": (".extra_plots", "csd"),
    "curvedtext": (".extra_plots", "curvedtext"),
    "ecdf": (".extra_plots", "ecdf"),
    "eventplot": (".extra_plots", "eventplot"),
    "fill": (".extra_plots", "fill"),
    "magnitude_spectrum": (".extra_plots", "magnitude_spectrum"),
    "phase_spectrum": (".extra_plots", "phase_spectrum"),
    "psd": (".extra_plots", "psd"),
    "quiverkey": (".extra_plots", "quiverkey"),
    "specgram": (".extra_plots", "specgram"),
    "stairs": (".extra_plots", "stairs"),
    "table": (".extra_plots", "table"),
    "triplot": (".extra_plots", "triplot"),
    "xcorr": (".extra_plots", "xcorr"),
    # GridSpec
    "GridSpec": (".gridspec", "GridSpec"),
    "SubplotSpec": (".gridspec", "SubplotSpec"),
    # Figure, projections, & top-level helpers
    "AlbersEqualArea": (".figure", "AlbersEqualArea"),
    "AxesGrid": (".figure", "AxesGrid"),
    "SubplotGrid": (".figure", "AxesGrid"),
    "AzimuthalEquidistant": (".figure", "AzimuthalEquidistant"),
    "EckertIV": (".figure", "EckertIV"),
    "EqualEarth": (".figure", "EqualEarth"),
    "Figure": (".figure", "Figure"),
    "Geostationary": (".figure", "Geostationary"),
    "KavrayskiyVII": (".figure", "KavrayskiyVII"),
    "LambertAzimuthalEqualArea": (".figure", "LambertAzimuthalEqualArea"),
    "LambertConformal": (".figure", "LambertConformal"),
    "Mercator": (".figure", "Mercator"),
    "Miller": (".figure", "Miller"),
    "Mollweide": (".figure", "Mollweide"),
    "NorthPolarStereo": (".figure", "NorthPolarStereo"),
    "Orthographic": (".figure", "Orthographic"),
    "PlateCarree": (".figure", "PlateCarree"),
    "Proj": (".figure", "Proj"),
    "Robinson": (".figure", "Robinson"),
    "RotatedPole": (".figure", "RotatedPole"),
    "SouthPolarStereo": (".figure", "SouthPolarStereo"),
    "Stereographic": (".figure", "Stereographic"),
    "TransverseMercator": (".figure", "TransverseMercator"),
    "WinkelTripel": (".figure", "WinkelTripel"),
    "close": (".figure", "close"),
    "figure": (".figure", "figure"),
    "get_backend": (".figure", "get_backend"),
    "get_notebook_format": (".figure", "get_notebook_format"),
    "get_show_mode": (".figure", "get_show_mode"),
    "ioff": (".figure", "ioff"),
    "ion": (".figure", "ion"),
    "isinteractive": (".figure", "isinteractive"),
    "legend": (".figure", "legend"),
    "set_backend": (".figure", "set_backend"),
    "set_notebook_format": (".figure", "set_notebook_format"),
    "set_show_mode": (".figure", "set_show_mode"),
    "show": (".figure", "show"),
    "subplot": (".figure", "subplot"),
    "subplots": (".figure", "subplots"),
    "switch_backend": (".figure", "switch_backend"),
    "use_style": (".figure", "use_style"),
    # Semantic legends
    "LegendEntry": (".legends", "LegendEntry"),
    "catlegend": (".legends", "catlegend"),
    "entrylegend": (".legends", "entrylegend"),
    "geolegend": (".legends", "geolegend"),
    "numlegend": (".legends", "numlegend"),
    "sizelegend": (".legends", "sizelegend"),
    # Runtime / backend / metadata
    "register_xarray_accessor": (".xarray_accessor", "register_xarray_accessor"),
    "xarray_plot": (".xarray_accessor", "xarray_plot"),
    "load_ipython_extension": (".magic", "load_ipython_extension"),
    "try_auto_register_magic": (".magic", "try_auto_register_magic"),
    # Scales & norms
    "AsinhScale": (".scales", "AsinhScale"),
    "BaseScale": (".scales", "BaseScale"),
    "BoundaryNorm": (".scales", "BoundaryNorm"),
    "CenteredNorm": (".scales", "CenteredNorm"),
    "CutoffScale": (".scales", "CutoffScale"),
    "DatetimeScale": (".scales", "DatetimeScale"),
    "DiscreteNorm": (".scales", "DiscreteNorm"),
    "DivergingNorm": (".scales", "DivergingNorm"),
    "ExpScale": (".scales", "ExpScale"),
    "FuncScale": (".scales", "FuncScale"),
    "InverseScale": (".scales", "InverseScale"),
    "LinearNorm": (".scales", "LinearNorm"),
    "LinearScale": (".scales", "LinearScale"),
    "LogitScale": (".scales", "LogitScale"),
    "LogNorm": (".scales", "LogNorm"),
    "LogScale": (".scales", "LogScale"),
    "MercatorLatitudeScale": (".scales", "MercatorLatitudeScale"),
    "NoNorm": (".scales", "NoNorm"),
    "Norm": (".scales", "Norm"),
    "Normalize": (".scales", "Normalize"),
    "PowerNorm": (".scales", "PowerNorm"),
    "PowerScale": (".scales", "PowerScale"),
    "Scale": (".scales", "Scale"),
    "SegmentedNorm": (".scales", "SegmentedNorm"),
    "SineLatitudeScale": (".scales", "SineLatitudeScale"),
    "SymLogNorm": (".scales", "SymLogNorm"),
    "SymmetricalLogScale": (".scales", "SymmetricalLogScale"),
    "SymlogScale": (".scales", "SymlogScale"),
    "TwoSlopeNorm": (".scales", "TwoSlopeNorm"),
    # Tick locators & formatters
    "AutoFormatter": (".tickers", "AutoFormatter"),
    "AutoLocator": (".tickers", "AutoLocator"),
    "BaseFormatter": (".tickers", "BaseFormatter"),
    "BaseLocator": (".tickers", "BaseLocator"),
    "CFDatetimeFormatter": (".tickers", "CFDatetimeFormatter"),
    "ConciseDateFormatter": (".tickers", "ConciseDateFormatter"),
    "DateFormatter": (".tickers", "DateFormatter"),
    "DateLocator": (".tickers", "DateLocator"),
    "DegreeFormatter": (".tickers", "DegreeFormatter"),
    "DegreeLocator": (".tickers", "DegreeLocator"),
    "DiscreteLocator": (".tickers", "DiscreteLocator"),
    "FixedLocator": (".tickers", "FixedLocator"),
    "Formatter": (".tickers", "Formatter"),
    "FracFormatter": (".tickers", "FracFormatter"),
    "IndexFormatter": (".tickers", "IndexFormatter"),
    "IndexLocator": (".tickers", "IndexLocator"),
    "LatitudeFormatter": (".tickers", "LatitudeFormatter"),
    "LatitudeLocator": (".tickers", "LatitudeLocator"),
    "LinearLocator": (".tickers", "LinearLocator"),
    "Locator": (".tickers", "Locator"),
    "LogFormatter": (".tickers", "LogFormatter"),
    "LogLocator": (".tickers", "LogLocator"),
    "LongitudeFormatter": (".tickers", "LongitudeFormatter"),
    "LongitudeLocator": (".tickers", "LongitudeLocator"),
    "MaxNLocator": (".tickers", "MaxNLocator"),
    "MultipleLocator": (".tickers", "MultipleLocator"),
    "NullFormatter": (".tickers", "NullFormatter"),
    "NullLocator": (".tickers", "NullLocator"),
    "PercentFormatter": (".tickers", "PercentFormatter"),
    "SciFormatter": (".tickers", "SciFormatter"),
    "SigFigFormatter": (".tickers", "SigFigFormatter"),
    "SimpleFormatter": (".tickers", "SimpleFormatter"),
    # Units & grid helpers
    "arange": (".units", "arange"),
    "edges": (".units", "edges"),
    "edges2d": (".units", "edges2d"),
    "units": (".units", "units"),
    # Artists, patches & rounded callout cards
    "Arc": (".patches", "Arc"),
    "CardHandle": (".card", "CardHandle"),
    "Circle": (".patches", "Circle"),
    "Ellipse": (".patches", "Ellipse"),
    "FancyArrowPatch": (".patches", "FancyArrowPatch"),
    "FancyBboxPatch": (".patches", "FancyBboxPatch"),
    "Line2D": (".patches", "Line2D"),
    "Patch": (".patches", "Patch"),
    "Polygon": (".patches", "Polygon"),
    "Rectangle": (".patches", "Rectangle"),
    "RegularPolygon": (".patches", "RegularPolygon"),
    "Wedge": (".patches", "Wedge"),
    "draw_card": (".card", "draw_card"),
}

# Submodules accessible lazily as `plotato.<submodule>` (excluding names shadowed by top-level exports).
_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "animation",
        "annotate_helpers",
        "axes",
        "backends",
        "card",
        "colors",
        "data",
        "demos",
        "external",
        "extra_plots",
        "gridspec",
        "hsluv",
        "legends",
        "magic",
        "norms",
        "pandas_backend",
        "patches",
        "plot3d",
        "plot_types",
        "rosti",
        "scales",
        "ternary",
        "tickers",
        "viewer",
        "wcs",
        "xarray_accessor",
    }
)

# Top-level exports whose names match a submodule filename so submodule loading never shadows them.
_SHADOWED_SUBMODULES: dict[str, tuple[str, str]] = {
    "figure": (".figure", "figure"),
    "rc": (".rc", "rc"),
    "units": (".units", "units"),
}


class _PlotatoModule(types.ModuleType):
    """Package module protecting top-level exports shadowed by submodule names."""

    def __setattr__(self, name: str, value: Any) -> None:
        shadow = _SHADOWED_SUBMODULES.get(name)
        if shadow is not None and isinstance(value, types.ModuleType):
            mod_name, attr_name = shadow
            if value.__name__ == f"{self.__name__}{mod_name}":
                resolved = getattr(value, attr_name, None)
                if resolved is not None:
                    super().__setattr__(name, resolved)
                    return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _PlotatoModule


def __getattr__(name: str) -> Any:
    target = _LAZY_IMPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(
        set(globals()) | set(_LAZY_IMPORTS) | set(_LAZY_SUBMODULES) | set(__all__)
    )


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
    "DateLocator",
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
    "DateFormatter",
    "ConciseDateFormatter",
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
    "pandas_backend",
    "xarray_accessor",
    "xarray_plot",
    "register_xarray_accessor",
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
