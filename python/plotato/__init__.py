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
    available_journals,
    available_palettes,
    available_themes,
    transform_vectors as _rust_transform_vectors,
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
    from ._plotato import (
        available_basemaps as available_basemaps,
        builtin_countries as builtin_countries,
        haversine_km as haversine_km,
        hypsometric_colormaps as hypsometric_colormaps,
    )
    from . import (
        animation as animation,
        annotate_helpers as annotate_helpers,
        axes as axes,
    )
    from . import backends as backends, basemaps as basemaps, bio as bio, card as card
    from . import chem as chem, codemode as codemode, colors as colors, cvd as cvd
    from . import data as data, demos as demos, errors as errors, external as external
    from . import (
        extra_plots as extra_plots,
        geo_io as geo_io,
        geo_recipes as geo_recipes,
    )
    from . import geo_seismo_strat as geo_seismo_strat, grammar_plus as grammar_plus
    from . import (
        gridspec as gridspec,
        hsluv as hsluv,
        legends as legends,
        magic as magic,
    )
    from . import norms as norms, palettes as palettes, pandas_backend as pandas_backend
    from . import patches as patches, plot3d as plot3d, plot_types as plot_types
    from . import (
        plugins as plugins,
        quarto as quarto,
        recipes as recipes,
        rosti as rosti,
    )
    from . import scales as scales, sci_proj as sci_proj, sphinx_ext as sphinx_ext
    from . import streaming as streaming, terrain as terrain, ternary as ternary
    from . import tickers as tickers, viewer as viewer, wcs as wcs, widget as widget
    from . import xarray_accessor as xarray_accessor, xarray_cf as xarray_cf
    from .geo_io import (
        add_cyclic as add_cyclic,
        list_geopackage_layers as list_geopackage_layers,
        normalize_lon_180 as normalize_lon_180,
        read_geopackage as read_geopackage,
        read_geoparquet as read_geoparquet,
        read_shapefile as read_shapefile,
        split_antimeridian_polygon as split_antimeridian_polygon,
        split_antimeridian_polyline as split_antimeridian_polyline,
    )
    from .basemaps import available_basemap_providers as available_basemap_providers
    from .geo_seismo_strat import moment_tensor_from_sdr as moment_tensor_from_sdr
    from .errors import (
        PlotatoBackendError as PlotatoBackendError,
        PlotatoDataError as PlotatoDataError,
        PlotatoDependencyError as PlotatoDependencyError,
        PlotatoError as PlotatoError,
        PlotatoExportError as PlotatoExportError,
        PlotatoFileNotFoundError as PlotatoFileNotFoundError,
        PlotatoIOError as PlotatoIOError,
        PlotatoLayoutError as PlotatoLayoutError,
        PlotatoPluginError as PlotatoPluginError,
        PlotatoSpecError as PlotatoSpecError,
    )
    from .plugins import PluginAPI as PluginAPI, PluginLoadResult as PluginLoadResult
    from .plugins import (
        list_plugins as list_plugins,
        list_projections as list_projections,
    )
    from .plugins import list_scales as list_scales, load_plugins as load_plugins
    from .plugins import register_colormap as register_colormap
    from .plugins import register_control as register_control
    from .plugins import register_projection as register_projection
    from .plugins import register_recipe as register_recipe
    from .plugins import register_scale as register_scale
    from .plugins import unregister_control as unregister_control
    from .plugins import unregister_projection as unregister_projection
    from .plugins import unregister_recipe as unregister_recipe
    from .plugins import unregister_scale as unregister_scale
    from .recipes import BasePlotRecipe as BasePlotRecipe, CoordSpace as CoordSpace
    from .recipes import DisplayList as DisplayList, DisplayRect as DisplayRect
    from .recipes import FillStyle as FillStyle, PlotRecipe as PlotRecipe
    from .recipes import RecipeContext as RecipeContext, StrokeStyle as StrokeStyle
    from .recipes import TextStyle as TextStyle
    from .animation import (
        Animation as Animation,
        ArtistAnimation as ArtistAnimation,
        FuncAnimation as FuncAnimation,
        animation_runtime_js as animation_runtime_js,
        animation_script_tag as animation_script_tag,
        save_animation as save_animation,
        save_gif as save_gif,
    )
    from .widget import PlotatoWidget as PlotatoWidget
    from .streaming import StreamLoopStats as StreamLoopStats, StreamPlot as StreamPlot
    from .streaming import StreamSyncInfo as StreamSyncInfo
    from .axes import Axes as Axes, Mappable as Mappable
    from .backends import (
        BackendSpec as BackendSpec,
        backend_context as backend_context,
        get_backend_spec as get_backend_spec,
        list_backends as list_backends,
        register_backend as register_backend,
        render_figure as render_figure,
        unregister_backend as unregister_backend,
    )
    from .card import CardHandle as CardHandle, draw_card as draw_card
    from .colors import (
        Colormap as Colormap,
        ContinuousColormap as ContinuousColormap,
        Cycle as Cycle,
        DiscreteColormap as DiscreteColormap,
        PerceptualColormap as PerceptualColormap,
        contrasting_text_color as contrasting_text_color,
        get_colors as get_colors,
        parse_color_rgba as parse_color_rgba,
        register_cmaps as register_cmaps,
        register_colors as register_colors,
        register_cycles as register_cycles,
        relative_luminance as relative_luminance,
        resolve_cmap_name as resolve_cmap_name,
        resolve_cycle_spec as resolve_cycle_spec,
        rgba_to_hex as rgba_to_hex,
        scale_luminance as scale_luminance,
        scale_saturation as scale_saturation,
        set_alpha as set_alpha,
        set_hue as set_hue,
        set_luminance as set_luminance,
        set_saturation as set_saturation,
        shift_hue as shift_hue,
        to_hex as to_hex,
        to_rgb as to_rgb,
        to_rgba as to_rgba,
        to_xyz as to_xyz,
        to_xyza as to_xyza,
    )
    from .compose import (
        ComposeGroup as ComposeGroup,
        Spacer as Spacer,
        compose as compose,
        spacer as spacer,
    )
    from .cvd import (
        CheckFinding as CheckFinding,
        CheckReport as CheckReport,
        QaIssue as QaIssue,
        QaReport as QaReport,
        check_palette as check_palette,
        figure_spec_schema as figure_spec_schema,
        journal_qa_presets as journal_qa_presets,
        perceptual_delta_e as perceptual_delta_e,
        simulate_cvd as simulate_cvd,
        validate_figure_spec as validate_figure_spec,
        wcag_contrast as wcag_contrast,
    )
    from .demos import (
        register_fonts as register_fonts,
        show_channels as show_channels,
        show_cmaps as show_cmaps,
        show_colors as show_colors,
        show_colorspaces as show_colorspaces,
        show_cycles as show_cycles,
        show_fonts as show_fonts,
    )
    from .external import (
        from_matplotlib as from_matplotlib,
    )
    from .extra_plots import (
        acorr as acorr,
        align_text as align_text,
        angle_spectrum as angle_spectrum,
        arrow as arrow,
        axline as axline,
        bar_label as bar_label,
        broken_barh as broken_barh,
        clabel as clabel,
        cohere as cohere,
        csd as csd,
        curvedtext as curvedtext,
        ecdf as ecdf,
        eventplot as eventplot,
        fill as fill,
        magnitude_spectrum as magnitude_spectrum,
        phase_spectrum as phase_spectrum,
        psd as psd,
        quiverkey as quiverkey,
        specgram as specgram,
        stairs as stairs,
        table as table,
        triplot as triplot,
        xcorr as xcorr,
    )
    from .facet import FacetGrid as FacetGrid, facet as facet
    from ._grammar import Grammar as Grammar, grammar as grammar
    from .grammar_plus import (
        Aes as Aes,
        GeomLayer as GeomLayer,
        GrammarComponent as GrammarComponent,
        aes as aes,
        facet_grid as facet_grid,
        facet_wrap as facet_wrap,
        geom_area as geom_area,
        geom_bar as geom_bar,
        geom_boxplot as geom_boxplot,
        geom_col as geom_col,
        geom_density as geom_density,
        geom_histogram as geom_histogram,
        geom_hline as geom_hline,
        geom_line as geom_line,
        geom_point as geom_point,
        geom_ribbon as geom_ribbon,
        geom_smooth as geom_smooth,
        geom_violin as geom_violin,
        geom_vline as geom_vline,
        ggplot as ggplot,
        labs as labs,
        lims as lims,
        scale_color_cmap as scale_color_cmap,
        scale_x_log10 as scale_x_log10,
        scale_y_log10 as scale_y_log10,
        theme_plotato as theme_plotato,
    )
    from .figure import (
        AlbersEqualArea as AlbersEqualArea,
        AxesGrid as AxesGrid,
        AxesGrid as SubplotGrid,
        AzimuthalEquidistant as AzimuthalEquidistant,
        EckertIV as EckertIV,
        EqualEarth as EqualEarth,
        Figure as Figure,
        Geostationary as Geostationary,
        KavrayskiyVII as KavrayskiyVII,
        LambertAzimuthalEqualArea as LambertAzimuthalEqualArea,
        LambertConformal as LambertConformal,
        Mercator as Mercator,
        Miller as Miller,
        Mollweide as Mollweide,
        NorthPolarStereo as NorthPolarStereo,
        Orthographic as Orthographic,
        PlateCarree as PlateCarree,
        Proj as Proj,
        Robinson as Robinson,
        RotatedPole as RotatedPole,
        SouthPolarStereo as SouthPolarStereo,
        Stereographic as Stereographic,
        TransverseMercator as TransverseMercator,
        WinkelTripel as WinkelTripel,
        close as close,
        embed_html_runtime_js as embed_html_runtime_js,
        embed_html_script_tag as embed_html_script_tag,
        figure as figure,
        get_backend as get_backend,
        get_notebook_format as get_notebook_format,
        get_show_mode as get_show_mode,
        ioff as ioff,
        ion as ion,
        isinteractive as isinteractive,
        journal_preset as journal_preset,
        legend as legend,
        set_backend as set_backend,
        set_notebook_format as set_notebook_format,
        set_show_mode as set_show_mode,
        show as show,
        subplot as subplot,
        subplots as subplots,
        switch_backend as switch_backend,
        use_style as use_style,
        adjust_text as adjust_text,
    )
    from .gridspec import GridSpec as GridSpec, SubplotSpec as SubplotSpec
    from .legends import LegendEntry as LegendEntry, catlegend as catlegend
    from .legends import entrylegend as entrylegend, geolegend as geolegend
    from .legends import numlegend as numlegend, sizelegend as sizelegend
    from .magic import load_ipython_extension as load_ipython_extension
    from .magic import try_auto_register_magic as try_auto_register_magic
    from .quarto import (
        QuartoEmbed as QuartoEmbed,
        disable_quarto as disable_quarto,
        enable_quarto as enable_quarto,
        is_quarto_enabled as is_quarto_enabled,
        quarto_embed as quarto_embed,
        quarto_figure_options as quarto_figure_options,
        reset_quarto_runtime as reset_quarto_runtime,
    )
    from .patches import (
        Arc as Arc,
        Circle as Circle,
        Ellipse as Ellipse,
        FancyArrowPatch as FancyArrowPatch,
        FancyBboxPatch as FancyBboxPatch,
        Line2D as Line2D,
        Patch as Patch,
        Polygon as Polygon,
        Rectangle as Rectangle,
        RegularPolygon as RegularPolygon,
        Wedge as Wedge,
    )
    from .plot3d import bar3d as bar3d, contour3d as contour3d
    from .plot3d import quiver3d as quiver3d, voxels as voxels
    from .scales import (
        AsinhScale as AsinhScale,
        BaseScale as BaseScale,
        BoundaryNorm as BoundaryNorm,
        CenteredNorm as CenteredNorm,
        CutoffScale as CutoffScale,
        DatetimeScale as DatetimeScale,
        DiscreteNorm as DiscreteNorm,
        DivergingNorm as DivergingNorm,
        ExpScale as ExpScale,
        FuncScale as FuncScale,
        InverseScale as InverseScale,
        LinearNorm as LinearNorm,
        LinearScale as LinearScale,
        LogicleScale as LogicleScale,
        LogitScale as LogitScale,
        LogNorm as LogNorm,
        LogScale as LogScale,
        MercatorLatitudeScale as MercatorLatitudeScale,
        NoNorm as NoNorm,
        Norm as Norm,
        Normalize as Normalize,
        PowerNorm as PowerNorm,
        PowerScale as PowerScale,
        Scale as Scale,
        SeaLevelNorm as SeaLevelNorm,
        SegmentedNorm as SegmentedNorm,
        SineLatitudeScale as SineLatitudeScale,
        SymLogNorm as SymLogNorm,
        SymlogScale as SymlogScale,
        SymmetricalLogScale as SymmetricalLogScale,
        TwoSlopeNorm as TwoSlopeNorm,
    )
    from .terrain import LightSource as LightSource
    from .ternary import (
        barycentric_to_cartesian as barycentric_to_cartesian,
        cartesian_to_barycentric as cartesian_to_barycentric,
    )
    from .tickers import (
        AutoFormatter as AutoFormatter,
        AutoLocator as AutoLocator,
        BaseFormatter as BaseFormatter,
        BaseLocator as BaseLocator,
        CFDatetimeFormatter as CFDatetimeFormatter,
        ConciseDateFormatter as ConciseDateFormatter,
        DateFormatter as DateFormatter,
        DateLocator as DateLocator,
        DegreeFormatter as DegreeFormatter,
        DegreeLocator as DegreeLocator,
        DiscreteLocator as DiscreteLocator,
        FixedLocator as FixedLocator,
        Formatter as Formatter,
        FracFormatter as FracFormatter,
        FuncFormatter as FuncFormatter,
        IndexFormatter as IndexFormatter,
        IndexLocator as IndexLocator,
        LatitudeFormatter as LatitudeFormatter,
        LatitudeLocator as LatitudeLocator,
        LinearLocator as LinearLocator,
        Locator as Locator,
        LogFormatter as LogFormatter,
        LogLocator as LogLocator,
        LongitudeFormatter as LongitudeFormatter,
        LongitudeLocator as LongitudeLocator,
        MaxNLocator as MaxNLocator,
        MultipleLocator as MultipleLocator,
        NullFormatter as NullFormatter,
        NullLocator as NullLocator,
        PercentFormatter as PercentFormatter,
        SciFormatter as SciFormatter,
        SigFigFormatter as SigFigFormatter,
        SimpleFormatter as SimpleFormatter,
    )
    from .units import (
        arange as arange,
        edges as edges,
        edges2d as edges2d,
        units as units,
    )
    from .xarray_accessor import (
        register_xarray_accessor as register_xarray_accessor,
        xarray_plot as xarray_plot,
    )
    from .xarray_cf import CFMetadata as CFMetadata, cf_plot as cf_plot
    from .xarray_cf import extract_cf_metadata as extract_cf_metadata
    from .xarray_cf import format_cf_label as format_cf_label
    from .bio.clustermap import clustermap as clustermap
    from .bio.genomics import upset as upset
    from .bio.survival_dose import kaplan_meier as kaplan_meier
    from .chem.electrochem import bode as bode
    from .chem.formula import ce as ce
    from .sci_proj.broken_axis import broken_axes as broken_axes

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
    "Animation": (".animation", "Animation"),
    "ArtistAnimation": (".animation", "ArtistAnimation"),
    "FuncAnimation": (".animation", "FuncAnimation"),
    "animation_runtime_js": (".animation", "animation_runtime_js"),
    "animation_script_tag": (".animation", "animation_script_tag"),
    "save_animation": (".animation", "save_animation"),
    "save_gif": (".animation", "save_gif"),
    # Interactive Jupyter widget
    "PlotatoWidget": (".widget", "PlotatoWidget"),
    # Ring-buffer streaming telemetry
    "StreamPlot": (".streaming", "StreamPlot"),
    "StreamSyncInfo": (".streaming", "StreamSyncInfo"),
    "StreamLoopStats": (".streaming", "StreamLoopStats"),
    # Axes
    "Axes": (".axes", "Axes"),
    "Mappable": (".axes", "Mappable"),
    # Patchwork composition
    "compose": (".compose", "compose"),
    "spacer": (".compose", "spacer"),
    "Spacer": (".compose", "Spacer"),
    "ComposeGroup": (".compose", "ComposeGroup"),
    # Color Vision Deficiency (CVD) & publication linter
    "CheckFinding": (".cvd", "CheckFinding"),
    "CheckReport": (".cvd", "CheckReport"),
    "QaIssue": (".cvd", "QaIssue"),
    "QaReport": (".cvd", "QaReport"),
    "check_palette": (".cvd", "check_palette"),
    "figure_spec_schema": (".cvd", "figure_spec_schema"),
    "journal_qa_presets": (".cvd", "journal_qa_presets"),
    "perceptual_delta_e": (".cvd", "perceptual_delta_e"),
    "simulate_cvd": (".cvd", "simulate_cvd"),
    "validate_figure_spec": (".cvd", "validate_figure_spec"),
    "wcag_contrast": (".cvd", "wcag_contrast"),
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
    "register_fonts": (".demos", "register_fonts"),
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
    # Declarative faceting
    "FacetGrid": (".facet", "FacetGrid"),
    "facet": (".facet", "facet"),
    "Grammar": ("._grammar", "Grammar"),
    "grammar": ("._grammar", "grammar"),
    # Additive `+` Grammar of Graphics
    "Aes": (".grammar_plus", "Aes"),
    "GeomLayer": (".grammar_plus", "GeomLayer"),
    "GrammarComponent": (".grammar_plus", "GrammarComponent"),
    "ggplot": (".grammar_plus", "ggplot"),
    "aes": (".grammar_plus", "aes"),
    "geom_point": (".grammar_plus", "geom_point"),
    "geom_line": (".grammar_plus", "geom_line"),
    "geom_bar": (".grammar_plus", "geom_bar"),
    "geom_col": (".grammar_plus", "geom_col"),
    "geom_area": (".grammar_plus", "geom_area"),
    "geom_ribbon": (".grammar_plus", "geom_ribbon"),
    "geom_histogram": (".grammar_plus", "geom_histogram"),
    "geom_density": (".grammar_plus", "geom_density"),
    "geom_boxplot": (".grammar_plus", "geom_boxplot"),
    "geom_violin": (".grammar_plus", "geom_violin"),
    "geom_smooth": (".grammar_plus", "geom_smooth"),
    "geom_hline": (".grammar_plus", "geom_hline"),
    "geom_vline": (".grammar_plus", "geom_vline"),
    "facet_wrap": (".grammar_plus", "facet_wrap"),
    "facet_grid": (".grammar_plus", "facet_grid"),
    "labs": (".grammar_plus", "labs"),
    "lims": (".grammar_plus", "lims"),
    "scale_x_log10": (".grammar_plus", "scale_x_log10"),
    "scale_y_log10": (".grammar_plus", "scale_y_log10"),
    "scale_color_cmap": (".grammar_plus", "scale_color_cmap"),
    "theme_plotato": (".grammar_plus", "theme_plotato"),
    # Figure, projections, & top-level helpers
    "AlbersEqualArea": (".figure", "AlbersEqualArea"),
    "AxesGrid": (".figure", "AxesGrid"),
    "SubplotGrid": (".figure", "AxesGrid"),
    "AzimuthalEquidistant": (".figure", "AzimuthalEquidistant"),
    "EckertIV": (".figure", "EckertIV"),
    "EqualEarth": (".figure", "EqualEarth"),
    "Figure": (".figure", "Figure"),
    "adjust_text": (".figure", "adjust_text"),
    "journal_preset": (".figure", "journal_preset"),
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
    "embed_html_runtime_js": (".figure", "embed_html_runtime_js"),
    "embed_html_script_tag": (".figure", "embed_html_script_tag"),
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
    "CFMetadata": (".xarray_cf", "CFMetadata"),
    "cf_plot": (".xarray_cf", "cf_plot"),
    "extract_cf_metadata": (".xarray_cf", "extract_cf_metadata"),
    "format_cf_label": (".xarray_cf", "format_cf_label"),
    # Geoscience recipes & slippy basemaps
    "available_basemap_providers": (".basemaps", "available_basemap_providers"),
    "moment_tensor_from_sdr": (".geo_seismo_strat", "moment_tensor_from_sdr"),
    "load_ipython_extension": (".magic", "load_ipython_extension"),
    "try_auto_register_magic": (".magic", "try_auto_register_magic"),
    # Quarto integration
    "QuartoEmbed": (".quarto", "QuartoEmbed"),
    "disable_quarto": (".quarto", "disable_quarto"),
    "enable_quarto": (".quarto", "enable_quarto"),
    "is_quarto_enabled": (".quarto", "is_quarto_enabled"),
    "quarto_embed": (".quarto", "quarto_embed"),
    "quarto_figure_options": (".quarto", "quarto_figure_options"),
    "reset_quarto_runtime": (".quarto", "reset_quarto_runtime"),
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
    "LogicleScale": (".scales", "LogicleScale"),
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
    "SeaLevelNorm": (".scales", "SeaLevelNorm"),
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
    "FuncFormatter": (".tickers", "FuncFormatter"),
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
    # Geographic & cartographic helpers
    "add_cyclic": (".geo_io", "add_cyclic"),
    "available_basemaps": ("._plotato", "available_basemaps"),
    "builtin_countries": ("._plotato", "builtin_countries"),
    "haversine_km": ("._plotato", "haversine_km"),
    "list_geopackage_layers": (".geo_io", "list_geopackage_layers"),
    "normalize_lon_180": (".geo_io", "normalize_lon_180"),
    "read_geopackage": (".geo_io", "read_geopackage"),
    "read_geoparquet": (".geo_io", "read_geoparquet"),
    "read_shapefile": (".geo_io", "read_shapefile"),
    "split_antimeridian_polygon": (".geo_io", "split_antimeridian_polygon"),
    "split_antimeridian_polyline": (".geo_io", "split_antimeridian_polyline"),
    "hypsometric_colormaps": ("._plotato", "hypsometric_colormaps"),
    "LightSource": (".terrain", "LightSource"),
    # Multi-axes domain figures & scientific utilities
    "broken_axes": (".sci_proj.broken_axis", "broken_axes"),
    "clustermap": (".bio.clustermap", "clustermap"),
    "upset": (".bio.genomics", "upset"),
    "bode": (".chem.electrochem", "bode"),
    "ce": (".chem.formula", "ce"),
    "kaplan_meier": (".bio.survival_dose", "kaplan_meier"),
}
_ERROR_NAMES = "PlotatoError PlotatoSpecError PlotatoDataError PlotatoLayoutError PlotatoBackendError PlotatoExportError PlotatoIOError PlotatoFileNotFoundError PlotatoPluginError PlotatoDependencyError".split()
_RECIPE_NAMES = "BasePlotRecipe CoordSpace DisplayList DisplayRect FillStyle PlotRecipe RecipeContext StrokeStyle TextStyle".split()
_PLUGIN_NAMES = "PluginAPI PluginLoadResult list_plugins list_projections list_scales load_plugins register_colormap register_control register_projection register_recipe register_scale unregister_control unregister_projection unregister_recipe unregister_scale".split()
_LAZY_IMPORTS.update({k: (".errors", k) for k in _ERROR_NAMES})
_LAZY_IMPORTS.update({k: (".recipes", k) for k in _RECIPE_NAMES})
_LAZY_IMPORTS.update({k: (".plugins", k) for k in _PLUGIN_NAMES})

# Submodules accessible lazily as `plotato.<submodule>` (excluding names shadowed by top-level exports).
_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "animation",
        "annotate_helpers",
        "axes",
        "backends",
        "basemaps",
        "bio",
        "card",
        "chem",
        "codemode",
        "colors",
        "data",
        "demos",
        "errors",
        "external",
        "extra_plots",
        "geo_io",
        "geo_recipes",
        "geo_seismo_strat",
        "grammar_plus",
        "gridspec",
        "hsluv",
        "legends",
        "magic",
        "norms",
        "palettes",
        "pandas_backend",
        "patches",
        "plot3d",
        "plot_types",
        "plugins",
        "quarto",
        "recipes",
        "rosti",
        "scales",
        "sci_proj",
        "sphinx_ext",
        "streaming",
        "terrain",
        "ternary",
        "tickers",
        "viewer",
        "wcs",
        "widget",
        "xarray_accessor",
        "xarray_cf",
    }
)


def transform_vectors(
    projection: str,
    lon: Any,
    lat: Any,
    u: Any,
    v: Any,
    *,
    center_lon: float | None = None,
    center_lat: float | None = None,
) -> tuple[Any, Any]:
    """Rotate zonal/meridional ``(u, v)`` vectors into a geographic map projection's tangent frame.

    Uses Plotato's pure-Rust 3D unit-sphere finite-difference Jacobian pushforward to preserve
    true vector magnitude and exact local geodesic tangent direction across all 51 projections,
    including near the poles and antimeridian.

    Parameters
    ----------
    projection : str
        Canonical projection name or alias (e.g. ``"npstere"``, ``"lcc"``, ``"robin"``).
    lon, lat : array-like
        Geographic longitudes and latitudes in degrees.
    u, v : array-like
        Zonal (eastward) and meridional (northward) vector components.
    center_lon, center_lat : float, optional
        Central longitude and latitude in degrees for parameterized projections.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Transformed ``(u_proj, v_proj)`` arrays matching the broadcasted input shape.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> lon = np.linspace(-120.0, 120.0, 9)
    >>> lat = np.linspace(-45.0, 45.0, 9)
    >>> u_proj, v_proj = plt.transform_vectors("robin", lon, lat, np.full_like(lon, 10.0), np.full_like(lat, 2.5))
    >>> assert u_proj.shape == lon.shape and v_proj.shape == lat.shape
    """
    import numpy as np

    lon_a, lat_a, u_a, v_a = np.broadcast_arrays(
        np.asarray(lon, dtype=np.float64),
        np.asarray(lat, dtype=np.float64),
        np.asarray(u, dtype=np.float64),
        np.asarray(v, dtype=np.float64),
    )
    shape = u_a.shape
    ut, vt = _rust_transform_vectors(
        projection,
        lon_a.ravel(),
        lat_a.ravel(),
        u_a.ravel(),
        v_a.ravel(),
        center_lon=center_lon,
        center_lat=center_lat,
    )
    return (
        np.asarray(ut, dtype=np.float64).reshape(shape),
        np.asarray(vt, dtype=np.float64).reshape(shape),
    )


# Top-level exports whose names match a submodule filename so submodule loading never shadows them.
_SHADOWED_SUBMODULES: dict[str, tuple[str, str]] = {
    "compose": (".compose", "compose"),
    "facet": (".facet", "facet"),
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


if not TYPE_CHECKING:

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
    "compose",
    "spacer",
    "Spacer",
    "ComposeGroup",
    "facet",
    "FacetGrid",
    "grammar",
    "Grammar",
    "ggplot",
    "aes",
    "Aes",
    "GeomLayer",
    "GrammarComponent",
    "geom_point",
    "geom_line",
    "geom_bar",
    "geom_col",
    "geom_area",
    "geom_ribbon",
    "geom_histogram",
    "geom_density",
    "geom_boxplot",
    "geom_violin",
    "geom_smooth",
    "geom_hline",
    "geom_vline",
    "facet_wrap",
    "facet_grid",
    "labs",
    "lims",
    "scale_x_log10",
    "scale_y_log10",
    "scale_color_cmap",
    "theme_plotato",
    "legend",
    "close",
    "embed_html_runtime_js",
    "embed_html_script_tag",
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
    "Animation",
    "FuncAnimation",
    "ArtistAnimation",
    "animation_runtime_js",
    "animation_script_tag",
    "save_animation",
    "save_gif",
    "PlotatoWidget",
    "StreamPlot",
    "StreamSyncInfo",
    "StreamLoopStats",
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
    "simulate_cvd",
    "wcag_contrast",
    "perceptual_delta_e",
    "check_palette",
    "CheckFinding",
    "CheckReport",
    "QaIssue",
    "QaReport",
    "figure_spec_schema",
    "validate_figure_spec",
    "journal_qa_presets",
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
    "LogicleScale",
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
    "SeaLevelNorm",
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
    "FuncFormatter",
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
    "xarray_cf",
    "CFMetadata",
    "cf_plot",
    "extract_cf_metadata",
    "format_cf_label",
    "set_backend",
    "get_backend",
    "set_notebook_format",
    "get_notebook_format",
    "set_show_mode",
    "get_show_mode",
    "load_ipython_extension",
    "quarto",
    "QuartoEmbed",
    "enable_quarto",
    "disable_quarto",
    "is_quarto_enabled",
    "quarto_embed",
    "quarto_figure_options",
    "reset_quarto_runtime",
    "available_backends",
    "available_basemaps",
    "available_basemap_providers",
    "moment_tensor_from_sdr",
    "available_geo_projections",
    "available_journals",
    "available_colormaps",
    "available_cycles",
    "available_palettes",
    "available_themes",
    "palettes",
    "journal_preset",
    "adjust_text",
    "add_cyclic",
    "builtin_countries",
    "haversine_km",
    "list_geopackage_layers",
    "normalize_lon_180",
    "read_geopackage",
    "read_geoparquet",
    "read_shapefile",
    "split_antimeridian_polygon",
    "split_antimeridian_polyline",
    "transform_vectors",
    "hypsometric_colormaps",
    "LightSource",
    # Scientific projections, chemistry & biology subpackages & top-level helpers
    "sci_proj",
    "chem",
    "bio",
    "broken_axes",
    "clustermap",
    "upset",
    "bode",
    "ce",
    "kaplan_meier",
    "errors",
    "plugins",
    "recipes",
    *_ERROR_NAMES,
    *_RECIPE_NAMES,
    *_PLUGIN_NAMES,
    "__version__",
]
