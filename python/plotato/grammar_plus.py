"""Immutable ggplot2 / plotnine-style additive `+` Grammar of Graphics for Plotato.

Compiles additive layer, facet, scale, label, and theme compositions directly
onto Plotato's zero-copy pure-Rust Arrow Grammar engine (`plotato-grammar`).

Examples
--------
>>> import numpy as np
>>> import plotato as plt
>>> t = np.tile(np.linspace(0.0, 5.0, 20), 2)
>>> df = {"t": t, "y": np.sin(t) + np.repeat([0.0, 0.4], 20), "grp": np.repeat(["A", "B"], 20), "panel": np.repeat(["Run 1", "Run 2"], 20)}
>>> p = (
...     plt.ggplot(df, plt.aes(x="t", y="y", color="grp"))
...     + plt.geom_line()
...     + plt.geom_point(alpha=0.85)
...     + plt.facet_wrap("panel")
...     + plt.labs(title="Additive Plotato Grammar", x="Time ($t$)", y="Signal ($y$)")
... )
>>> fig = p.render()
>>> assert len(fig.to_svg()) > 0
"""

from __future__ import annotations

from ._grammar_plus_core import _VALID_AES_FIELDS as _VALID_AES_FIELDS
from ._grammar_plus_core import Aes as Aes
from ._grammar_plus_core import GrammarComponent as GrammarComponent
from ._grammar_plus_core import _coerce_mapping as _coerce_mapping
from ._grammar_plus_core import _column_to_categories as _column_to_categories
from ._grammar_plus_core import _column_to_float_array as _column_to_float_array
from ._grammar_plus_core import _compute_gaussian_kde as _compute_gaussian_kde
from ._grammar_plus_core import _extract_columns_dict as _extract_columns_dict
from ._grammar_plus_core import _resolve_fixed_color as _resolve_fixed_color
from ._grammar_plus_core import aes as aes
from ._grammar_plus_core import ggplot as ggplot
from ._grammar_plus_density import (
    _compile_density_only_grammar as _compile_density_only_grammar,
)
from ._grammar_plus_density import _overlay_density_layers as _overlay_density_layers
from ._grammar_plus_facets import FacetGrid as FacetGrid
from ._grammar_plus_facets import FacetWrap as FacetWrap
from ._grammar_plus_facets import Labs as Labs
from ._grammar_plus_facets import Lims as Lims
from ._grammar_plus_facets import ScaleAxis as ScaleAxis
from ._grammar_plus_facets import ScaleColorCmap as ScaleColorCmap
from ._grammar_plus_facets import ThemePlotato as ThemePlotato
from ._grammar_plus_facets import _validate_lim_pair as _validate_lim_pair
from ._grammar_plus_facets import facet_grid as facet_grid
from ._grammar_plus_facets import facet_wrap as facet_wrap
from ._grammar_plus_facets import labs as labs
from ._grammar_plus_facets import lims as lims
from ._grammar_plus_facets import scale_color_cmap as scale_color_cmap
from ._grammar_plus_facets import scale_x_log10 as scale_x_log10
from ._grammar_plus_facets import scale_y_log10 as scale_y_log10
from ._grammar_plus_facets import theme_plotato as theme_plotato
from ._grammar_plus_geoms_a import GeomLayer as GeomLayer
from ._grammar_plus_geoms_a import geom_area as geom_area
from ._grammar_plus_geoms_a import geom_bar as geom_bar
from ._grammar_plus_geoms_a import geom_col as geom_col
from ._grammar_plus_geoms_a import geom_line as geom_line
from ._grammar_plus_geoms_a import geom_point as geom_point
from ._grammar_plus_geoms_a import geom_ribbon as geom_ribbon
from ._grammar_plus_geoms_b import geom_boxplot as geom_boxplot
from ._grammar_plus_geoms_b import geom_density as geom_density
from ._grammar_plus_geoms_b import geom_histogram as geom_histogram
from ._grammar_plus_geoms_b import geom_hline as geom_hline
from ._grammar_plus_geoms_b import geom_smooth as geom_smooth
from ._grammar_plus_geoms_b import geom_violin as geom_violin
from ._grammar_plus_geoms_b import geom_vline as geom_vline

__all__ = [
    "Aes",
    "FacetGrid",
    "FacetWrap",
    "GeomLayer",
    "GrammarComponent",
    "Labs",
    "Lims",
    "ScaleAxis",
    "ScaleColorCmap",
    "ThemePlotato",
    "aes",
    "facet_grid",
    "facet_wrap",
    "geom_area",
    "geom_bar",
    "geom_boxplot",
    "geom_col",
    "geom_density",
    "geom_histogram",
    "geom_hline",
    "geom_line",
    "geom_point",
    "geom_ribbon",
    "geom_smooth",
    "geom_violin",
    "geom_vline",
    "ggplot",
    "labs",
    "lims",
    "scale_color_cmap",
    "scale_x_log10",
    "scale_y_log10",
    "theme_plotato",
]
