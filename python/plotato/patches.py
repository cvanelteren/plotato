"""Native Matplotlib-compatible artist and patch primitives for Plotato.

Zero Matplotlib runtime dependency: provides clean, typed ``Patch`` subclasses,
``Line2D``, geometry helpers (including ``rounded_rect_vertices``), and the
``draw_patch`` / ``draw_artist`` dispatchers that render both Plotato primitives
and duck-typed ``matplotlib.patches.*`` / ``matplotlib.lines.Line2D`` instances
directly onto a Plotato ``Axes`` via its Rust backend handle.

Examples
--------
>>> import plotato as plt
>>> from plotato import patches
>>> fig, ax = plt.subplots(refwidth=3.6)
>>> ax.add_patch(patches.Rectangle((0.15, 0.2), 0.35, 0.45, facecolor="#38bdf8", edgecolor="#0f172a"))
>>> ax.add_patch(patches.Circle((0.72, 0.55), 0.16, facecolor="#f97316", alpha=0.8))
>>> ax.format(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xlabel="Position ($x$)", ylabel="Position ($y$)")
>>> assert "<svg" in fig.to_svg()
"""

from __future__ import annotations

from ._patches_base import Patch as Patch
from ._patches_base import Rectangle as Rectangle
from ._patches_coerce import _MARKER_ALIASES as _MARKER_ALIASES
from ._patches_coerce import _NO_LINE_STYLES as _NO_LINE_STYLES
from ._patches_coerce import _SOLID_LINE_STYLES as _SOLID_LINE_STYLES
from ._patches_coerce import _SUPPORTED_HATCH_CHARS as _SUPPORTED_HATCH_CHARS
from ._patches_coerce import _SUPPORTED_MARKERS as _SUPPORTED_MARKERS
from ._patches_coerce import _TRANSPARENT_NAMES as _TRANSPARENT_NAMES
from ._patches_coerce import _apply_alpha_to_color as _apply_alpha_to_color
from ._patches_coerce import _axes_limits as _axes_limits
from ._patches_coerce import _coerce_color as _coerce_color
from ._patches_coerce import _is_axes_transform as _is_axes_transform
from ._patches_coerce import _is_geo_or_wcs_transform as _is_geo_or_wcs_transform
from ._patches_coerce import _is_none_color as _is_none_color
from ._patches_coerce import _needs_point_transform as _needs_point_transform
from ._patches_coerce import _normalize_hatch as _normalize_hatch
from ._patches_coerce import _normalize_linestyle as _normalize_linestyle
from ._patches_coerce import _normalize_marker as _normalize_marker
from ._patches_coerce import _transform_points as _transform_points
from ._patches_coerce import (
    _transform_points_with_state as _transform_points_with_state,
)
from ._patches_curves import _ellipse_points as _ellipse_points
from ._patches_curves import _fancy_bbox_vertices as _fancy_bbox_vertices
from ._patches_curves import _parse_arrowstyle as _parse_arrowstyle
from ._patches_curves import _parse_boxstyle as _parse_boxstyle
from ._patches_curves import _parse_connectionstyle as _parse_connectionstyle
from ._patches_curves import _parse_style_spec as _parse_style_spec
from ._patches_curves import _polar_deg_to_eccentric_rad as _polar_deg_to_eccentric_rad
from ._patches_curves import _quadratic_bezier_points as _quadratic_bezier_points
from ._patches_curves import _quadratic_bezier_tangent as _quadratic_bezier_tangent
from ._patches_curves import _wedge_vertices as _wedge_vertices
from ._patches_curves import rounded_rect_vertices as rounded_rect_vertices
from ._patches_dispatch import draw_artist as draw_artist
from ._patches_dispatch import draw_patch as draw_patch
from ._patches_draw_arrow import _draw_fancy_arrow as _draw_fancy_arrow
from ._patches_draw_arrow import _draw_line2d as _draw_line2d
from ._patches_draw_arrow import _fallback_cartesian_state as _fallback_cartesian_state
from ._patches_draw_shapes import _draw_arc as _draw_arc
from ._patches_draw_shapes import _draw_circle as _draw_circle
from ._patches_draw_shapes import _draw_ellipse as _draw_ellipse
from ._patches_draw_shapes import _draw_fancy_bbox as _draw_fancy_bbox
from ._patches_draw_shapes import _draw_polygon as _draw_polygon
from ._patches_draw_shapes import _draw_rectangle as _draw_rectangle
from ._patches_draw_shapes import _draw_regular_polygon as _draw_regular_polygon
from ._patches_draw_shapes import _draw_wedge as _draw_wedge
from ._patches_emit import _coerce_zorder as _coerce_zorder
from ._patches_emit import _emit_closed_polygon as _emit_closed_polygon
from ._patches_emit import _extract_artist_transform as _extract_artist_transform
from ._patches_emit import _extract_patch_style as _extract_patch_style
from ._patches_emit import _is_visible as _is_visible
from ._patches_emit import _next_patch_idx as _next_patch_idx
from ._patches_emit import _next_series_idx as _next_series_idx
from ._patches_emit import _record_collection as _record_collection
from ._patches_emit import _record_label as _record_label
from ._patches_emit import (
    _register_transformed_patch_record as _register_transformed_patch_record,
)
from ._patches_fancy import FancyArrowPatch as FancyArrowPatch
from ._patches_fancy import FancyBboxPatch as FancyBboxPatch
from ._patches_line2d import Line2D as Line2D
from ._patches_scale_bridge import (
    _collect_live_figure_axes as _collect_live_figure_axes,
)
from ._patches_scale_bridge import (
    _compute_fancy_arrow_display_geometry as _compute_fancy_arrow_display_geometry,
)
from ._patches_scale_bridge import _data_to_display_pt as _data_to_display_pt
from ._patches_scale_bridge import _display_to_data_pt as _display_to_data_pt
from ._patches_scale_bridge import (
    _extract_cartesian_transform_state as _extract_cartesian_transform_state,
)
from ._patches_scale_bridge import (
    _register_fancy_arrow_record as _register_fancy_arrow_record,
)
from ._patches_scale_bridge import _scale_forward_scalar as _scale_forward_scalar
from ._patches_scale_bridge import _scale_inverse_scalar as _scale_inverse_scalar
from ._patches_shapes import Arc as Arc
from ._patches_shapes import Circle as Circle
from ._patches_shapes import Ellipse as Ellipse
from ._patches_shapes import Polygon as Polygon
from ._patches_shapes import RegularPolygon as RegularPolygon
from ._patches_shapes import Wedge as Wedge
from ._patches_sync import sync_fancy_arrows_in_handle as sync_fancy_arrows_in_handle
from ._patches_sync import sync_fancy_arrows_in_spec as sync_fancy_arrows_in_spec
from ._patches_sync import (
    sync_transformed_patches_in_spec as sync_transformed_patches_in_spec,
)
from ._spec_tree import (
    find_axes_spec_with_host as _find_axes_spec_and_host,  # noqa: F401
)

__all__ = [
    "Arc",
    "Circle",
    "Ellipse",
    "FancyArrowPatch",
    "FancyBboxPatch",
    "Line2D",
    "Patch",
    "Polygon",
    "Rectangle",
    "RegularPolygon",
    "Wedge",
    "draw_artist",
    "draw_patch",
    "rounded_rect_vertices",
]
