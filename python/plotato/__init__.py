"""Plotato — High-speed Rust scientific plotting engine with UltraPlot defaults."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._init_exports import _PUBLIC_ALL as __all__
from ._init_lazy import _ERROR_NAMES as _ERROR_NAMES
from ._init_lazy import _LAZY_IMPORTS as _LAZY_IMPORTS
from ._init_lazy import _LAZY_SUBMODULES as _LAZY_SUBMODULES
from ._init_lazy import _PLUGIN_NAMES as _PLUGIN_NAMES
from ._init_lazy import _RECIPE_NAMES as _RECIPE_NAMES
from ._init_proxies import _SHADOWED_SUBMODULES as _SHADOWED_SUBMODULES
from ._init_proxies import _ColormapsProxy as _ColormapsProxy
from ._init_proxies import _PlotatoModule as _PlotatoModule
from ._init_proxies import _WarningsProxy as _WarningsProxy
from ._init_proxies import colormaps as colormaps
from ._init_proxies import transform_vectors as transform_vectors
from ._init_proxies import warnings as warnings
from ._plotato import available_backends as available_backends
from ._plotato import available_colormaps as available_colormaps
from ._plotato import available_cycles as available_cycles
from ._plotato import available_geo_projections as available_geo_projections
from ._plotato import available_journals as available_journals
from ._plotato import available_palettes as available_palettes
from ._plotato import available_themes as available_themes
from ._plotato import version as version

if TYPE_CHECKING:
    from . import animation as animation
    from . import annotate_helpers as annotate_helpers
    from . import axes as axes
    from . import backends as backends
    from . import basemaps as basemaps
    from . import bio as bio
    from . import card as card
    from . import chem as chem
    from . import codemode as codemode
    from . import colors as colors
    from . import cvd as cvd
    from . import data as data
    from . import demos as demos
    from . import deprecations as deprecations
    from . import errors as errors
    from . import external as external
    from . import extra_plots as extra_plots
    from . import geo_io as geo_io
    from . import geo_recipes as geo_recipes
    from . import geo_seismo_strat as geo_seismo_strat
    from . import grammar_plus as grammar_plus
    from . import gridspec as gridspec
    from . import hsluv as hsluv
    from . import legends as legends
    from . import magic as magic
    from . import norms as norms
    from . import palettes as palettes
    from . import pandas_backend as pandas_backend
    from . import patches as patches
    from . import plot3d as plot3d
    from . import plot_types as plot_types
    from . import plugins as plugins
    from . import quarto as quarto
    from . import recipes as recipes
    from . import rosti as rosti
    from . import scales as scales
    from . import sci_proj as sci_proj
    from . import sphinx_ext as sphinx_ext
    from . import streaming as streaming
    from . import ternary as ternary
    from . import terrain as terrain
    from . import tickers as tickers
    from . import viewer as viewer
    from . import wcs as wcs
    from . import widget as widget
    from . import xarray_accessor as xarray_accessor
    from . import xarray_cf as xarray_cf
    from ._grammar import Grammar as Grammar
    from ._grammar import grammar as grammar
    from ._plotato import available_basemaps as available_basemaps
    from ._plotato import builtin_countries as builtin_countries
    from ._plotato import haversine_km as haversine_km
    from ._plotato import hypsometric_colormaps as hypsometric_colormaps
    from .animation import Animation as Animation
    from .animation import ArtistAnimation as ArtistAnimation
    from .animation import FuncAnimation as FuncAnimation
    from .animation import animation_runtime_js as animation_runtime_js
    from .animation import animation_script_tag as animation_script_tag
    from .animation import save_animation as save_animation
    from .animation import save_gif as save_gif
    from .axes import Axes as Axes
    from .axes import Mappable as Mappable
    from .backends import BackendSpec as BackendSpec
    from .backends import backend_context as backend_context
    from .backends import get_backend_spec as get_backend_spec
    from .backends import list_backends as list_backends
    from .backends import register_backend as register_backend
    from .backends import render_figure as render_figure
    from .backends import unregister_backend as unregister_backend
    from .basemaps import available_basemap_providers as available_basemap_providers
    from .bio.clustermap import clustermap as clustermap
    from .bio.genomics import upset as upset
    from .bio.survival_dose import kaplan_meier as kaplan_meier
    from .card import CardHandle as CardHandle
    from .card import draw_card as draw_card
    from .chem.electrochem import bode as bode
    from .chem.formula import ce as ce
    from .colors import Colormap as Colormap
    from .colors import ContinuousColormap as ContinuousColormap
    from .colors import Cycle as Cycle
    from .colors import DiscreteColormap as DiscreteColormap
    from .colors import PerceptualColormap as PerceptualColormap
    from .colors import contrasting_text_color as contrasting_text_color
    from .colors import get_colors as get_colors
    from .colors import parse_color_rgba as parse_color_rgba
    from .colors import register_cmaps as register_cmaps
    from .colors import register_colors as register_colors
    from .colors import register_cycles as register_cycles
    from .colors import relative_luminance as relative_luminance
    from .colors import resolve_cmap_name as resolve_cmap_name
    from .colors import resolve_cycle_spec as resolve_cycle_spec
    from .colors import rgba_to_hex as rgba_to_hex
    from .colors import scale_luminance as scale_luminance
    from .colors import scale_saturation as scale_saturation
    from .colors import set_alpha as set_alpha
    from .colors import set_hue as set_hue
    from .colors import set_luminance as set_luminance
    from .colors import set_saturation as set_saturation
    from .colors import shift_hue as shift_hue
    from .colors import to_hex as to_hex
    from .colors import to_rgb as to_rgb
    from .colors import to_rgba as to_rgba
    from .colors import to_xyz as to_xyz
    from .colors import to_xyza as to_xyza
    from .compose import ComposeGroup as ComposeGroup
    from .compose import Spacer as Spacer
    from .compose import compose as compose
    from .compose import spacer as spacer
    from .cvd import CheckFinding as CheckFinding
    from .cvd import CheckReport as CheckReport
    from .cvd import QaIssue as QaIssue
    from .cvd import QaReport as QaReport
    from .cvd import check_palette as check_palette
    from .cvd import figure_spec_schema as figure_spec_schema
    from .cvd import journal_qa_presets as journal_qa_presets
    from .cvd import perceptual_delta_e as perceptual_delta_e
    from .cvd import simulate_cvd as simulate_cvd
    from .cvd import validate_figure_spec as validate_figure_spec
    from .cvd import wcag_contrast as wcag_contrast
    from .demos import register_fonts as register_fonts
    from .demos import show_channels as show_channels
    from .demos import show_cmaps as show_cmaps
    from .demos import show_colors as show_colors
    from .demos import show_colorspaces as show_colorspaces
    from .demos import show_cycles as show_cycles
    from .demos import show_fonts as show_fonts
    from .deprecations import PlotatoDeprecationWarning as PlotatoDeprecationWarning
    from .deprecations import deprecated as deprecated
    from .deprecations import warn_deprecated as warn_deprecated
    from .errors import PlotatoBackendError as PlotatoBackendError
    from .errors import PlotatoDataError as PlotatoDataError
    from .errors import PlotatoDependencyError as PlotatoDependencyError
    from .errors import PlotatoError as PlotatoError
    from .errors import PlotatoExportError as PlotatoExportError
    from .errors import PlotatoFileNotFoundError as PlotatoFileNotFoundError
    from .errors import PlotatoIOError as PlotatoIOError
    from .errors import PlotatoLayoutError as PlotatoLayoutError
    from .errors import PlotatoPluginError as PlotatoPluginError
    from .errors import PlotatoSpecError as PlotatoSpecError
    from .external import from_matplotlib as from_matplotlib
    from .extra_plots import acorr as acorr
    from .extra_plots import align_text as align_text
    from .extra_plots import angle_spectrum as angle_spectrum
    from .extra_plots import arrow as arrow
    from .extra_plots import axline as axline
    from .extra_plots import bar_label as bar_label
    from .extra_plots import broken_barh as broken_barh
    from .extra_plots import clabel as clabel
    from .extra_plots import cohere as cohere
    from .extra_plots import csd as csd
    from .extra_plots import curvedtext as curvedtext
    from .extra_plots import ecdf as ecdf
    from .extra_plots import eventplot as eventplot
    from .extra_plots import fill as fill
    from .extra_plots import magnitude_spectrum as magnitude_spectrum
    from .extra_plots import phase_spectrum as phase_spectrum
    from .extra_plots import psd as psd
    from .extra_plots import quiverkey as quiverkey
    from .extra_plots import specgram as specgram
    from .extra_plots import stairs as stairs
    from .extra_plots import table as table
    from .extra_plots import triplot as triplot
    from .extra_plots import xcorr as xcorr
    from .facet import FacetGrid as FacetGrid
    from .facet import facet as facet
    from .figure import AlbersEqualArea as AlbersEqualArea
    from .figure import AxesGrid as AxesGrid
    from .figure import AxesGrid as SubplotGrid  # noqa: F401
    from .figure import AzimuthalEquidistant as AzimuthalEquidistant
    from .figure import EckertIV as EckertIV
    from .figure import EqualEarth as EqualEarth
    from .figure import Figure as Figure
    from .figure import Geostationary as Geostationary
    from .figure import KavrayskiyVII as KavrayskiyVII
    from .figure import LambertAzimuthalEqualArea as LambertAzimuthalEqualArea
    from .figure import LambertConformal as LambertConformal
    from .figure import Mercator as Mercator
    from .figure import Miller as Miller
    from .figure import Mollweide as Mollweide
    from .figure import NorthPolarStereo as NorthPolarStereo
    from .figure import Orthographic as Orthographic
    from .figure import PlateCarree as PlateCarree
    from .figure import Proj as Proj
    from .figure import Robinson as Robinson
    from .figure import RotatedPole as RotatedPole
    from .figure import SouthPolarStereo as SouthPolarStereo
    from .figure import Stereographic as Stereographic
    from .figure import TransverseMercator as TransverseMercator
    from .figure import WinkelTripel as WinkelTripel
    from .figure import adjust_text as adjust_text
    from .figure import close as close
    from .figure import embed_html_runtime_js as embed_html_runtime_js
    from .figure import embed_html_script_tag as embed_html_script_tag
    from .figure import figure as figure
    from .figure import get_backend as get_backend
    from .figure import get_notebook_format as get_notebook_format
    from .figure import get_show_mode as get_show_mode
    from .figure import ioff as ioff
    from .figure import ion as ion
    from .figure import isinteractive as isinteractive
    from .figure import journal_preset as journal_preset
    from .figure import legend as legend
    from .figure import set_backend as set_backend
    from .figure import set_notebook_format as set_notebook_format
    from .figure import set_show_mode as set_show_mode
    from .figure import show as show
    from .figure import subplot as subplot
    from .figure import subplots as subplots
    from .figure import switch_backend as switch_backend
    from .figure import use_style as use_style
    from .geo_io import add_cyclic as add_cyclic
    from .geo_io import list_geopackage_layers as list_geopackage_layers
    from .geo_io import normalize_lon_180 as normalize_lon_180
    from .geo_io import read_geopackage as read_geopackage
    from .geo_io import read_geoparquet as read_geoparquet
    from .geo_io import read_shapefile as read_shapefile
    from .geo_io import split_antimeridian_polygon as split_antimeridian_polygon
    from .geo_io import split_antimeridian_polyline as split_antimeridian_polyline
    from .geo_seismo_strat import moment_tensor_from_sdr as moment_tensor_from_sdr
    from .grammar_plus import Aes as Aes
    from .grammar_plus import GeomLayer as GeomLayer
    from .grammar_plus import GrammarComponent as GrammarComponent
    from .grammar_plus import aes as aes
    from .grammar_plus import facet_grid as facet_grid
    from .grammar_plus import facet_wrap as facet_wrap
    from .grammar_plus import geom_area as geom_area
    from .grammar_plus import geom_bar as geom_bar
    from .grammar_plus import geom_boxplot as geom_boxplot
    from .grammar_plus import geom_col as geom_col
    from .grammar_plus import geom_density as geom_density
    from .grammar_plus import geom_histogram as geom_histogram
    from .grammar_plus import geom_hline as geom_hline
    from .grammar_plus import geom_line as geom_line
    from .grammar_plus import geom_point as geom_point
    from .grammar_plus import geom_ribbon as geom_ribbon
    from .grammar_plus import geom_smooth as geom_smooth
    from .grammar_plus import geom_violin as geom_violin
    from .grammar_plus import geom_vline as geom_vline
    from .grammar_plus import ggplot as ggplot
    from .grammar_plus import labs as labs
    from .grammar_plus import lims as lims
    from .grammar_plus import scale_color_cmap as scale_color_cmap
    from .grammar_plus import scale_x_log10 as scale_x_log10
    from .grammar_plus import scale_y_log10 as scale_y_log10
    from .grammar_plus import theme_plotato as theme_plotato
    from .gridspec import GridSpec as GridSpec
    from .gridspec import SubplotSpec as SubplotSpec
    from .legends import LegendEntry as LegendEntry
    from .legends import catlegend as catlegend
    from .legends import entrylegend as entrylegend
    from .legends import geolegend as geolegend
    from .legends import numlegend as numlegend
    from .legends import sizelegend as sizelegend
    from .magic import load_ipython_extension as load_ipython_extension
    from .magic import try_auto_register_magic as try_auto_register_magic
    from .patches import Arc as Arc
    from .patches import Circle as Circle
    from .patches import Ellipse as Ellipse
    from .patches import FancyArrowPatch as FancyArrowPatch
    from .patches import FancyBboxPatch as FancyBboxPatch
    from .patches import Line2D as Line2D
    from .patches import Patch as Patch
    from .patches import Polygon as Polygon
    from .patches import Rectangle as Rectangle
    from .patches import RegularPolygon as RegularPolygon
    from .patches import Wedge as Wedge
    from .plot3d import bar3d as bar3d
    from .plot3d import contour3d as contour3d
    from .plot3d import quiver3d as quiver3d
    from .plot3d import voxels as voxels
    from .plugins import PluginAPI as PluginAPI
    from .plugins import PluginLoadResult as PluginLoadResult
    from .plugins import list_plugins as list_plugins
    from .plugins import list_projections as list_projections
    from .plugins import list_scales as list_scales
    from .plugins import load_plugins as load_plugins
    from .plugins import register_colormap as register_colormap
    from .plugins import register_control as register_control
    from .plugins import register_projection as register_projection
    from .plugins import register_recipe as register_recipe
    from .plugins import register_scale as register_scale
    from .plugins import unregister_colormap as unregister_colormap
    from .plugins import unregister_control as unregister_control
    from .plugins import unregister_projection as unregister_projection
    from .plugins import unregister_recipe as unregister_recipe
    from .plugins import unregister_scale as unregister_scale
    from .quarto import QuartoEmbed as QuartoEmbed
    from .quarto import disable_quarto as disable_quarto
    from .quarto import enable_quarto as enable_quarto
    from .quarto import is_quarto_enabled as is_quarto_enabled
    from .quarto import quarto_embed as quarto_embed
    from .quarto import quarto_figure_options as quarto_figure_options
    from .quarto import reset_quarto_runtime as reset_quarto_runtime
    from .rc import load_plotatorc as load_plotatorc
    from .rc import load_ultraplotrc as load_ultraplotrc
    from .rc import load_user_rc as load_user_rc
    from .rc import rc as rc
    from .rc import rc_matplotlib as rc_matplotlib
    from .rc import rc_ultraplot as rc_ultraplot
    from .recipes import BasePlotRecipe as BasePlotRecipe
    from .recipes import CoordSpace as CoordSpace
    from .recipes import DisplayList as DisplayList
    from .recipes import DisplayRect as DisplayRect
    from .recipes import FillStyle as FillStyle
    from .recipes import PlotRecipe as PlotRecipe
    from .recipes import RecipeContext as RecipeContext
    from .recipes import StrokeStyle as StrokeStyle
    from .recipes import TextStyle as TextStyle
    from .scales import AsinhScale as AsinhScale
    from .scales import BaseScale as BaseScale
    from .scales import BoundaryNorm as BoundaryNorm
    from .scales import CenteredNorm as CenteredNorm
    from .scales import CutoffScale as CutoffScale
    from .scales import DatetimeScale as DatetimeScale
    from .scales import DiscreteNorm as DiscreteNorm
    from .scales import DivergingNorm as DivergingNorm
    from .scales import ExpScale as ExpScale
    from .scales import FuncScale as FuncScale
    from .scales import InverseScale as InverseScale
    from .scales import LinearNorm as LinearNorm
    from .scales import LinearScale as LinearScale
    from .scales import LogicleScale as LogicleScale
    from .scales import LogitScale as LogitScale
    from .scales import LogNorm as LogNorm
    from .scales import LogScale as LogScale
    from .scales import MercatorLatitudeScale as MercatorLatitudeScale
    from .scales import NoNorm as NoNorm
    from .scales import Norm as Norm
    from .scales import Normalize as Normalize
    from .scales import PowerNorm as PowerNorm
    from .scales import PowerScale as PowerScale
    from .scales import Scale as Scale
    from .scales import SeaLevelNorm as SeaLevelNorm
    from .scales import SegmentedNorm as SegmentedNorm
    from .scales import SineLatitudeScale as SineLatitudeScale
    from .scales import SymLogNorm as SymLogNorm
    from .scales import SymlogScale as SymlogScale
    from .scales import SymmetricalLogScale as SymmetricalLogScale
    from .scales import TwoSlopeNorm as TwoSlopeNorm
    from .sci_proj.broken_axis import broken_axes as broken_axes
    from .streaming import StreamLoopStats as StreamLoopStats
    from .streaming import StreamPlot as StreamPlot
    from .streaming import StreamSyncInfo as StreamSyncInfo
    from .ternary import barycentric_to_cartesian as barycentric_to_cartesian
    from .ternary import cartesian_to_barycentric as cartesian_to_barycentric
    from .terrain import LightSource as LightSource
    from .tickers import AutoFormatter as AutoFormatter
    from .tickers import AutoLocator as AutoLocator
    from .tickers import BaseFormatter as BaseFormatter
    from .tickers import BaseLocator as BaseLocator
    from .tickers import CFDatetimeFormatter as CFDatetimeFormatter
    from .tickers import ConciseDateFormatter as ConciseDateFormatter
    from .tickers import DateFormatter as DateFormatter
    from .tickers import DateLocator as DateLocator
    from .tickers import DegreeFormatter as DegreeFormatter
    from .tickers import DegreeLocator as DegreeLocator
    from .tickers import DiscreteLocator as DiscreteLocator
    from .tickers import FixedLocator as FixedLocator
    from .tickers import Formatter as Formatter
    from .tickers import FracFormatter as FracFormatter
    from .tickers import FuncFormatter as FuncFormatter
    from .tickers import IndexFormatter as IndexFormatter
    from .tickers import IndexLocator as IndexLocator
    from .tickers import LatitudeFormatter as LatitudeFormatter
    from .tickers import LatitudeLocator as LatitudeLocator
    from .tickers import LinearLocator as LinearLocator
    from .tickers import Locator as Locator
    from .tickers import LogFormatter as LogFormatter
    from .tickers import LogLocator as LogLocator
    from .tickers import LongitudeFormatter as LongitudeFormatter
    from .tickers import LongitudeLocator as LongitudeLocator
    from .tickers import MaxNLocator as MaxNLocator
    from .tickers import MultipleLocator as MultipleLocator
    from .tickers import NullFormatter as NullFormatter
    from .tickers import NullLocator as NullLocator
    from .tickers import PercentFormatter as PercentFormatter
    from .tickers import SciFormatter as SciFormatter
    from .tickers import SigFigFormatter as SigFigFormatter
    from .tickers import SimpleFormatter as SimpleFormatter
    from .units import arange as arange
    from .units import edges as edges
    from .units import edges2d as edges2d
    from .units import units as units
    from .widget import PlotatoWidget as PlotatoWidget
    from .xarray_accessor import register_xarray_accessor as register_xarray_accessor
    from .xarray_accessor import xarray_plot as xarray_plot
    from .xarray_cf import CFMetadata as CFMetadata
    from .xarray_cf import cf_plot as cf_plot
    from .xarray_cf import extract_cf_metadata as extract_cf_metadata
    from .xarray_cf import format_cf_label as format_cf_label

if "unregister_colormap" not in _LAZY_IMPORTS:
    _LAZY_IMPORTS["unregister_colormap"] = (".plugins", "unregister_colormap")
if "unregister_colormap" not in __all__:
    __all__ = [*__all__, "unregister_colormap"]

__version__: str = version()

sys.modules[__name__].__class__ = _PlotatoModule


def _bootstrap_startup() -> None:
    """Load user rc files (if present) and register IPython magic without eager imports."""
    if os.environ.get("PLOTATO_NO_RC", "").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        home = Path.home()
        local = Path.cwd()
        candidates = [
            home / ".ultraplot" / "ultraplotrc",
            home / ".ultraplotrc",
            home / ".config" / "plotato" / "plotatorc",
            home / ".plotato" / "plotatorc",
            home / ".plotatorc",
            local / "ultraplotrc",
            local / ".ultraplotrc",
            local / "plotatorc",
            local / ".plotatorc",
        ]
        env_rc = os.environ.get("PLOTATORC", "").strip()
        if env_rc:
            candidates.append(Path(os.path.expanduser(env_rc)))
        if any(c.is_file() for c in candidates):
            from .rc import load_user_rc as _load_user_rc

            _load_user_rc()

    # Register `%plotato` only when IPython is already loaded in this process.
    if "IPython" in sys.modules:
        from .magic import try_auto_register_magic as _try_auto_register_magic

        _try_auto_register_magic()


_bootstrap_startup()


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
