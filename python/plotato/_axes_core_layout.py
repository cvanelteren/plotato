"""Border detection, tick-label visibility, gridliner, and draw helpers for ``Axes``."""

from __future__ import annotations

import json
import logging
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

from ._axes_helpers import _find_axes_layout_entry

_LOGGER = logging.getLogger("plotato")


def _axes_border_flags(self: Axes | _AxesMixinHost) -> dict[str, bool]:
    """Compute whether this axes sits on the top/bottom/left/right outer border of its figure."""
    flags = {"top": True, "bottom": True, "left": True, "right": True}
    try:
        full_layout = json.loads(self._handle.layout_json())
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to read layout_json for border flags: %s", exc)
        return flags
    all_boxes: list[tuple[int, dict[str, float]]] = []
    for ax_lay in full_layout.get("axes", ()):
        pb = ax_lay.get("plot_box")
        if isinstance(pb, dict):
            all_boxes.append((int(ax_lay.get("axes_id", -1)), pb))
    my_box = None
    for aid, pb in all_boxes:
        if aid == self._id:
            my_box = pb
            break
    if my_box is None or len(all_boxes) <= 1:
        return flags
    mx0 = float(my_box["x"])
    my0 = float(my_box["y"])
    mx1 = mx0 + float(my_box["width"])
    my1 = my0 + float(my_box["height"])
    eps = 1.0
    for aid, pb in all_boxes:
        if aid == self._id:
            continue
        ox0 = float(pb["x"])
        oy0 = float(pb["y"])
        ox1 = ox0 + float(pb["width"])
        oy1 = oy0 + float(pb["height"])
        x_overlap = min(mx1, ox1) - max(mx0, ox0) > eps
        y_overlap = min(my1, oy1) - max(my0, oy0) > eps
        if x_overlap:
            if oy1 <= my0 + eps:
                flags["top"] = False
            if oy0 >= my1 - eps:
                flags["bottom"] = False
        if y_overlap:
            if ox1 <= mx0 + eps:
                flags["left"] = False
            if ox0 >= mx1 - eps:
                flags["right"] = False
    return flags


def _axes_get_size_inches(self: Axes | _AxesMixinHost) -> tuple[float, float]:
    """Return `(width_in, height_in)` of this axes' solved `plot_box` in inches."""
    try:
        full_layout = json.loads(self._handle.layout_json())
        ax_lay = _find_axes_layout_entry(full_layout, self._id)
        if ax_lay is not None and "plot_box" in ax_lay:
            pb = ax_lay["plot_box"]
            return (float(pb["width"]) / 72.0, float(pb["height"]) / 72.0)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to compute axes plot_box inches from layout: %s", exc)
    return (4.0, 3.0)


def _axes_is_ticklabel_on(self: Axes | _AxesMixinHost, side: str) -> bool:
    """Return whether tick labels on `side` (`'labelleft'`/`'left'`, etc.) are visible."""
    key = str(side).strip().lower()
    norm_map = {
        "labelleft": "left",
        "left": "left",
        "l": "left",
        "labelright": "right",
        "right": "right",
        "r": "right",
        "labeltop": "top",
        "top": "top",
        "t": "top",
        "labelbottom": "bottom",
        "bottom": "bottom",
        "b": "bottom",
    }
    norm_side = norm_map.get(key, key)
    if norm_side in self._gridliner_overrides:
        return bool(self._gridliner_overrides[norm_side])
    if self._is_geo_projection() and self._gridlines_major is not None:
        attr = f"{norm_side}_labels"
        if hasattr(self._gridlines_major, attr):
            return bool(getattr(self._gridlines_major, attr))

    ax_lay: dict[str, object] | None = None
    try:
        full_layout = json.loads(self._handle.layout_json())
        ax_lay = _find_axes_layout_entry(full_layout, self._id)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to read axes layout entry: %s", exc)
        ax_lay = None

    def _parse_loc_sides(raw: object, default_side: str) -> set[str]:
        if raw is None:
            return {default_side}
        if raw is False:
            return set()
        if raw is True:
            return {default_side}
        s = str(raw).strip().lower()
        if s in ("none", "neither", "off", "false", ""):
            return set()
        if s in ("both", "all"):
            return (
                {"top", "bottom"}
                if default_side in ("top", "bottom")
                else {"left", "right"}
            )
        if s in ("t", "top"):
            return {"top"}
        if s in ("b", "bottom"):
            return {"bottom"}
        if s in ("l", "left"):
            return {"left"}
        if s in ("r", "right"):
            return {"right"}
        return {default_side}

    raw_xloc = self._format_meta.get(
        "xticklabelloc",
        self._format_meta.get(
            "xtickloc",
            ax_lay.get("x_tick_loc") if ax_lay is not None else None,
        ),
    )
    raw_yloc = self._format_meta.get(
        "yticklabelloc",
        self._format_meta.get(
            "ytickloc",
            ax_lay.get("y_tick_loc") if ax_lay is not None else None,
        ),
    )
    x_sides = _parse_loc_sides(raw_xloc, "bottom")
    y_sides = _parse_loc_sides(raw_yloc, "left")

    if norm_side in ("top", "bottom"):
        if norm_side not in x_sides:
            return False
        if norm_side == "bottom":
            return (
                bool(ax_lay.get("show_x_ticklabels", True))
                if ax_lay is not None
                else True
            )
        # top
        if self._panel_dict.get("top"):
            return False
        if self._figure is not None and hasattr(self._figure, "_get_border_axes"):
            try:
                top_border = self._figure._get_border_axes().get("top", ())
                return any(
                    a is self or getattr(a, "_id", -1) == self._id for a in top_border
                )
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _LOGGER.debug("Failed to inspect top border axes: %s", exc)
        return self._border_flags().get("top", True)
    if norm_side in ("left", "right"):
        if norm_side not in y_sides:
            return False
        if norm_side == "left":
            return (
                bool(ax_lay.get("show_y_ticklabels", True))
                if ax_lay is not None
                else True
            )
        # right
        if self._panel_dict.get("right"):
            return False
        if self._figure is not None and hasattr(self._figure, "_get_border_axes"):
            try:
                right_border = self._figure._get_border_axes().get("right", ())
                return any(
                    a is self or getattr(a, "_id", -1) == self._id for a in right_border
                )
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _LOGGER.debug("Failed to inspect right border axes: %s", exc)
        return self._border_flags().get("right", True)
    return False


def _axes_toggle_gridliner_labels(
    self: Axes | _AxesMixinHost, *args: object, **kwargs: object
) -> None:
    """Update Geo gridliner label visibility flags (compatible with UltraPlot's CartopyAxes)."""
    gl = self.gridlines_major
    norm_map = {
        "labelleft": "left",
        "left": "left",
        "left_labels": "left",
        "labelright": "right",
        "right": "right",
        "right_labels": "right",
        "labeltop": "top",
        "top": "top",
        "top_labels": "top",
        "labelbottom": "bottom",
        "bottom": "bottom",
        "bottom_labels": "bottom",
    }
    for k, v in kwargs.items():
        side = norm_map.get(str(k).strip().lower())
        if side is not None and v is not None:
            bval = bool(v)
            self._gridliner_overrides[side] = bval
            setattr(gl, f"{side}_labels", bval)


def _axes_draw(self: Axes | _AxesMixinHost, renderer: Any = None) -> None:
    """Apply axis label sharing and geographic gridliner synchronization on draw.

    Parameters
    ----------
    renderer : Any, optional
        Optional Matplotlib renderer placeholder accepted for compatibility.
    """
    fig = self._figure
    if fig is None:
        return
    try:
        full_layout = json.loads(self._handle.layout_json())
        spec_doc = json.loads(self._handle.spec_meta_json())
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug(
            "Failed to read layout/spec metadata for tick visibility: %s", exc
        )
        return
    grid_cfg = spec_doc.get("grid", {}) if isinstance(spec_doc, dict) else {}
    share_x_lvl = int(grid_cfg.get("share_x_level", 0) or 0)
    share_y_lvl = int(grid_cfg.get("share_y_level", 0) or 0)
    ax_lay = _find_axes_layout_entry(full_layout, self._id)
    if ax_lay is not None:
        bflags = self._border_flags()
        show_x = bool(ax_lay.get("show_x_ticklabels", True))
        show_y = bool(ax_lay.get("show_y_ticklabels", True))
        hide_x_label = (not show_x) or (
            share_x_lvl >= 1 and not bflags.get("bottom", True)
        )
        hide_y_label = (not show_y) or (
            share_y_lvl >= 1 and not bflags.get("left", True)
        )
        self._xlabel_visible = not hide_x_label
        self._ylabel_visible = not hide_y_label
        # Propagate shared x/y labels across sibling axes in the same column/row
        # matching UltraPlot's share="labels" semantics.
        all_axes = list(getattr(fig, "_axes", ()))
        if len(all_axes) > 1:
            my_pb = ax_lay.get("plot_box", {})
            mx = float(my_pb.get("x", 0.0))
            my = float(my_pb.get("y", 0.0))
            if hide_x_label:
                my_xl = self.get_xlabel()
                if my_xl:
                    # Find bottom-most axes in same column
                    best_ax = None
                    best_y = -1e9
                    for other in all_axes:
                        o_lay = _find_axes_layout_entry(full_layout, other._id)
                        if o_lay is None:
                            continue
                        o_pb = o_lay.get("plot_box", {})
                        if abs(float(o_pb.get("x", -999.0)) - mx) < 5.0:
                            oy = float(o_pb.get("y", 0.0))
                            if oy > best_y:
                                best_y = oy
                                best_ax = other
                    if best_ax is not None and best_ax is not self:
                        best_ax.set_xlabel(my_xl)
                        best_ax._xlabel_visible = True
            if hide_y_label:
                my_yl = self.get_ylabel()
                if my_yl:
                    # Find left-most axes in same row
                    best_ax = None
                    best_x = 1e9
                    for other in all_axes:
                        o_lay = _find_axes_layout_entry(full_layout, other._id)
                        if o_lay is None:
                            continue
                        o_pb = o_lay.get("plot_box", {})
                        if abs(float(o_pb.get("y", -999.0)) - my) < 5.0:
                            ox = float(o_pb.get("x", 0.0))
                            if ox < best_x:
                                best_x = ox
                                best_ax = other
                    if best_ax is not None and best_ax is not self:
                        best_ax.set_ylabel(my_yl)
                        best_ax._ylabel_visible = True
