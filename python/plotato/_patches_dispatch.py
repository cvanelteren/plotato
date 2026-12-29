"""Public draw_patch and draw_artist dispatch entrypoints."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._patches_base import Patch, Rectangle
from ._patches_coerce import _needs_point_transform, _transform_points
from ._patches_draw_arrow import _draw_fancy_arrow, _draw_line2d
from ._patches_draw_shapes import (
    _draw_arc,
    _draw_circle,
    _draw_ellipse,
    _draw_fancy_bbox,
    _draw_polygon,
    _draw_rectangle,
    _draw_regular_polygon,
    _draw_wedge,
)
from ._patches_emit import (
    _emit_closed_polygon,
    _extract_patch_style,
    _is_visible,
    _record_collection,
    _record_label,
)
from ._patches_fancy import FancyArrowPatch, FancyBboxPatch
from ._patches_line2d import Line2D
from ._patches_shapes import Arc, Circle, Ellipse, Polygon, RegularPolygon, Wedge

# ---------------------------------------------------------------------------
# Public dispatchers
# ---------------------------------------------------------------------------


_NATIVE_PATCH_DISPATCH = {
    Rectangle: _draw_rectangle,
    Circle: _draw_circle,
    Polygon: _draw_polygon,
    Ellipse: _draw_ellipse,
    RegularPolygon: _draw_regular_polygon,
    Wedge: _draw_wedge,
    Arc: _draw_arc,
    FancyBboxPatch: _draw_fancy_bbox,
    FancyArrowPatch: _draw_fancy_arrow,
}


def draw_patch(ax: Axes, patch: Any) -> Any:
    """Render a Plotato ``Patch`` or duck-typed ``matplotlib.patches.*`` object onto ``ax``.

    Dispatches native Plotato patches (``Rectangle``, ``Circle``, ``Ellipse``,
    ``Polygon``, ``RegularPolygon``, ``Wedge``, ``Arc``, ``FancyBboxPatch``,
    ``FancyArrowPatch``), Matplotlib patches, and custom objects exposing
    ``get_verts()`` directly onto the Rust axes handle.

    Parameters
    ----------
    ax : Axes
        Destination Plotato ``Axes`` receiving the rendered patch geometry.
    patch : Patch or matplotlib.patches.Patch
        Native Plotato patch instance or duck-typed Matplotlib patch object.

    Returns
    -------
    Any
        The input ``patch`` instance (matching Matplotlib's ``ax.add_patch``).
    """
    _record_collection(ax, patch, is_line=False)
    _record_label(ax, patch)
    is_fancy_arrow = (
        isinstance(patch, FancyArrowPatch)
        or type(patch).__name__ == "FancyArrowPatch"
        or hasattr(patch, "_posA_posB")
        or hasattr(patch, "_path_original")
    )
    if not _is_visible(patch) and not is_fancy_arrow:
        return patch

    native_fn = _NATIVE_PATCH_DISPATCH.get(type(patch))
    if native_fn is not None:
        native_fn(ax, patch)
        return patch

    # Native Plotato subclasses (ordered subclass-before-base).
    if isinstance(patch, FancyArrowPatch):
        _draw_fancy_arrow(ax, patch)
        return patch
    if isinstance(patch, FancyBboxPatch):
        _draw_fancy_bbox(ax, patch)
        return patch
    if isinstance(patch, Arc):
        _draw_arc(ax, patch)
        return patch
    if isinstance(patch, Wedge):
        _draw_wedge(ax, patch)
        return patch
    if isinstance(patch, Circle):
        _draw_circle(ax, patch)
        return patch
    if isinstance(patch, Ellipse):
        _draw_ellipse(ax, patch)
        return patch
    if isinstance(patch, RegularPolygon):
        _draw_regular_polygon(ax, patch)
        return patch
    if isinstance(patch, Polygon):
        _draw_polygon(ax, patch)
        return patch
    if isinstance(patch, Rectangle):
        _draw_rectangle(ax, patch)
        return patch

    # Exact class-name dispatch first (prevents Matplotlib 3.8+ Rectangle, which defines
    # `get_center()`/`get_width()`/`get_height()`, from falling into structural Ellipse checks).
    cls_name = type(patch).__name__
    if cls_name == "FancyArrowPatch":
        _draw_fancy_arrow(ax, patch)
        return patch
    if cls_name == "FancyBboxPatch":
        _draw_fancy_bbox(ax, patch)
        return patch
    if cls_name == "Arc":
        _draw_arc(ax, patch)
        return patch
    if cls_name == "Wedge":
        _draw_wedge(ax, patch)
        return patch
    if cls_name == "Circle":
        _draw_circle(ax, patch)
        return patch
    if cls_name == "Ellipse":
        _draw_ellipse(ax, patch)
        return patch
    if cls_name == "RegularPolygon":
        _draw_regular_polygon(ax, patch)
        return patch
    if cls_name == "Polygon":
        _draw_polygon(ax, patch)
        return patch
    if cls_name == "Rectangle":
        _draw_rectangle(ax, patch)
        return patch

    # Structural duck-typing fallback for custom/mock patch classes.
    if hasattr(patch, "_posA_posB") or hasattr(patch, "_path_original"):
        _draw_fancy_arrow(ax, patch)
        return patch
    if callable(getattr(patch, "get_boxstyle", None)):
        _draw_fancy_bbox(ax, patch)
        return patch
    if (
        hasattr(patch, "r")
        and hasattr(patch, "theta1")
        and hasattr(patch, "theta2")
        and hasattr(patch, "center")
    ):
        _draw_wedge(ax, patch)
        return patch
    if callable(getattr(patch, "get_radius", None)) and callable(
        getattr(patch, "get_center", None)
    ):
        _draw_circle(ax, patch)
        return patch
    if hasattr(patch, "numVertices"):
        _draw_regular_polygon(ax, patch)
        return patch
    if callable(getattr(patch, "get_xy", None)) and callable(
        getattr(patch, "get_closed", None)
    ):
        _draw_polygon(ax, patch)
        return patch
    if (
        callable(getattr(patch, "get_xy", None))
        and callable(getattr(patch, "get_width", None))
        and callable(getattr(patch, "get_height", None))
    ):
        _draw_rectangle(ax, patch)
        return patch
    if (
        callable(getattr(patch, "get_center", None))
        and callable(getattr(patch, "get_width", None))
        and callable(getattr(patch, "get_height", None))
    ):
        _draw_ellipse(ax, patch)
        return patch

    # Generic fallback for any custom patch exposing `get_verts()`.
    get_verts = getattr(patch, "get_verts", None)
    if callable(get_verts):
        style = _extract_patch_style(patch)
        raw_verts = np.asarray(get_verts(), dtype=np.float64).reshape(-1, 2)
        raw_pts = [(float(r[0]), float(r[1])) for r in raw_verts]
        needs_tf = _needs_point_transform(ax, style["transform"])
        pts = _transform_points(ax, raw_pts, style["transform"])
        _emit_closed_polygon(
            ax,
            pts,
            style,
            raw_pts=raw_pts if needs_tf else None,
            exclude_from_bounds=needs_tf,
        )
    return patch


def draw_artist(ax: Axes, artist: object) -> object:
    """Render a Plotato or duck-typed Matplotlib ``Line2D`` or ``Patch`` onto ``ax``.

    Parameters
    ----------
    ax : Axes
        Destination Plotato ``Axes`` receiving the rendered artist.
    artist : Line2D, Patch, or matplotlib.artist.Artist
        Native Plotato ``Line2D``/``Patch`` or duck-typed Matplotlib line/patch
        object.

    Returns
    -------
    Any
        The input ``artist`` instance (matching Matplotlib's ``ax.add_artist``).
    """
    cls_name = type(artist).__name__
    if (
        isinstance(artist, Line2D)
        or cls_name == "Line2D"
        or (
            callable(getattr(artist, "get_xdata", None))
            and callable(getattr(artist, "get_ydata", None))
        )
    ):
        _record_collection(ax, artist, is_line=True)
        _record_label(ax, artist)
        if _is_visible(artist):
            _draw_line2d(ax, artist)
        return artist

    from ._patches_collections import _is_line_collection

    if _is_line_collection(artist):
        return ax.add_collection(artist)

    if (
        isinstance(artist, Patch)
        or cls_name
        in {
            "Rectangle",
            "Circle",
            "Ellipse",
            "Polygon",
            "RegularPolygon",
            "Wedge",
            "Arc",
            "FancyBboxPatch",
            "FancyArrowPatch",
            "Patch",
        }
        or callable(getattr(artist, "get_facecolor", None))
    ):
        return draw_patch(ax, artist)

    _record_label(ax, artist)
    return artist
