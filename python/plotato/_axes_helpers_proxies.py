"""Tick label, text, and axis label proxy classes for Plotato Axes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any
from ._typing import ColorLike, ColorSequence, SizeLike

if TYPE_CHECKING:
    from .axes import Axes
from ._axes_helpers_bbox import _Bbox
from ._axes_helpers_coercion import _coerce_fontsize_pt, _coerce_single_color
from ._axes_helpers_text import (
    _coerce_font_family,
    _coerce_fontstyle_italic,
    _coerce_mpl_rotation_to_svg_deg,
    _map_font_weight_spec,
    _map_text_align_spec,
    _map_text_valign_spec,
    _resolve_text_style,
    _rgba_dict_from_color,
)

_DEFAULT_LINESPACING = 1.2


class _TickLabelProxy:
    """Lightweight tick label text proxy returned by `get_xticklabels()` / `get_yticklabels()`."""

    def __init__(
        self,
        text: str,
        visible: bool = True,
        *,
        ax: Axes | None = None,
        axis: str | None = None,
        index: int | None = None,
    ) -> None:
        self._text = str(text)
        self._visible = bool(visible)
        self._ax = ax
        self._axis = axis
        self._index = index
        self._rotation: object = 0.0
        self._ha: str = "center"
        self._va: str = "baseline"
        self._color: object = None
        self._fontsize: object = 8.5
        self._fontweight: object = "normal"

    def get_text(self) -> str:
        return self._text

    def set_text(self, s: object) -> None:
        self._text = str(s)

    def get_visible(self) -> bool:
        if (
            self._ax is not None
            and self._axis in ("x", "y")
            and self._index is not None
        ):
            attr = "_xticklabel_visible" if self._axis == "x" else "_yticklabel_visible"
            vis_list = getattr(self._ax, attr, None)
            if isinstance(vis_list, list) and 0 <= self._index < len(vis_list):
                return bool(vis_list[self._index])
        return self._visible

    def set_visible(self, b: bool) -> None:
        vis = bool(b)
        self._visible = vis
        if (
            self._ax is not None
            and self._axis in ("x", "y")
            and self._index is not None
        ):
            attr = "_xticklabel_visible" if self._axis == "x" else "_yticklabel_visible"
            vis_list = getattr(self._ax, attr, None)
            if isinstance(vis_list, list) and 0 <= self._index < len(vis_list):
                vis_list[self._index] = vis
                self._ax._handle.set_ticklabel_visibility(
                    self._ax._id, self._axis, [bool(v) for v in vis_list]
                )

    def get_children(self) -> list[object]:
        return []

    def set_rotation(self, angle: Any) -> None:
        self._rotation = angle
        if self._ax is not None and self._axis in ("x", "y") and angle is not None:
            rot_val = (
                90.0
                if str(angle).lower() == "vertical"
                else (0.0 if str(angle).lower() == "horizontal" else float(angle))
            )
            if self._axis == "x":
                self._ax._handle.format_axes(self._ax._id, tick_rotation_x=rot_val)
            else:
                self._ax._handle.format_axes(self._ax._id, tick_rotation_y=rot_val)

    def get_rotation(self) -> object:
        return self._rotation

    def set_horizontalalignment(self, ha: str) -> None:
        self._ha = str(ha)

    set_ha = set_horizontalalignment

    def get_horizontalalignment(self) -> str:
        return self._ha

    get_ha = get_horizontalalignment

    def set_verticalalignment(self, va: str) -> None:
        self._va = str(va)

    set_va = set_verticalalignment

    def get_verticalalignment(self) -> str:
        return self._va

    get_va = get_verticalalignment

    def set_fontweight(self, weight: object) -> None:
        self._fontweight = weight
        if self._ax is not None and self._axis in ("x", "y") and weight is not None:
            w_str = str(weight)
            if self._axis == "x":
                self._ax._format_meta["xticklabelweight"] = w_str
                self._ax._handle.format_axes(self._ax._id, tick_label_weight_x=w_str)
            else:
                self._ax._format_meta["yticklabelweight"] = w_str
                self._ax._handle.format_axes(self._ax._id, tick_label_weight_y=w_str)

    set_weight = set_fontweight

    def get_fontweight(self) -> object:
        return self._fontweight

    get_weight = get_fontweight

    def set_color(self, color: ColorLike | ColorSequence) -> None:
        self._color = color
        if self._ax is not None and self._axis in ("x", "y") and color is not None:
            col_str = _coerce_single_color(color) or str(color)
            if self._axis == "x":
                self._ax._format_meta["xticklabelcolor"] = col_str
                self._ax._handle.format_axes(self._ax._id, tick_label_color_x=col_str)
            else:
                self._ax._format_meta["yticklabelcolor"] = col_str
                self._ax._handle.format_axes(self._ax._id, tick_label_color_y=col_str)

    def get_color(self) -> object:
        return self._color

    def set_fontsize(self, size: SizeLike) -> None:
        self._fontsize = size
        if self._ax is not None and self._axis in ("x", "y") and size is not None:
            fs_pt = _coerce_fontsize_pt(size)
            if fs_pt is not None:
                if self._axis == "x":
                    self._ax._format_meta["xticklabelsize"] = fs_pt
                    self._ax._handle.format_axes(self._ax._id, tick_label_size_x=fs_pt)
                else:
                    self._ax._format_meta["yticklabelsize"] = fs_pt
                    self._ax._handle.format_axes(self._ax._id, tick_label_size_y=fs_pt)

    set_size = set_fontsize

    def get_fontsize(self) -> object:
        return self._fontsize

    get_size = get_fontsize

    def update(self, props: Mapping[str, object]) -> None:
        for k, v in props.items():
            setter = getattr(self, f"set_{k}", None)
            if callable(setter):
                setter(v)

    def set(self, **kwargs: object) -> None:
        self.update(kwargs)

    def get_window_extent(self, renderer: object = None) -> _Bbox:
        return _Bbox.from_bounds(0.0, 0.0, max(6.0, 6.0 * len(self._text)), 10.0)

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return f"Text({self._text!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _TickLabelProxy):
            return self._text == other._text
        if isinstance(other, str):
            return self._text == other
        return NotImplemented


class _TextProxy:
    """Mutable Matplotlib-compatible text artist proxy stored in ``Axes.texts`` and ``Figure.texts``."""

    def __init__(
        self,
        text: str,
        position: tuple[float, float] = (0.0, 0.0),
        fontfamily: object = None,
        fontname: str | None = None,
        visible: bool = True,
        *,
        color: object = None,
        alpha: float | None = None,
        fontsize: object = 8.5,
        fontweight: object = "normal",
        fontstyle: str = "normal",
        linespacing: float | None = None,
        rotation: object = 0.0,
        ha: str = "center",
        va: str = "baseline",
        zorder: float = 3.0,
        clip_on: bool | None = None,
        bbox: dict[str, Any] | bool | None = None,
    ) -> None:
        self._text = str(text)
        self._position = (float(position[0]), float(position[1]))
        if isinstance(fontfamily, (list, tuple)):
            self._fontfamily = [str(f) for f in fontfamily]
        elif fontfamily is not None:
            self._fontfamily = [str(fontfamily)]
        else:
            self._fontfamily = [str(fontname)] if fontname else ["sans-serif"]
        self._fontname = str(fontname) if fontname else self._fontfamily[0]
        self._visible = bool(visible)
        self._rotation: object = rotation
        self._ha: str = str(ha)
        self._va: str = str(va)
        self._color: object = color
        self._alpha: float | None = (
            None if alpha is None else max(0.0, min(1.0, float(alpha)))
        )
        self._fontsize: object = fontsize
        self._fontweight: object = fontweight
        self._fontstyle: str = str(fontstyle)
        self._linespacing: float | None = (
            None if linespacing is None else float(linespacing)
        )
        self._zorder: float = float(zorder)
        self._clip_on: bool | None = None if clip_on is None else bool(clip_on)
        self._bbox: dict[str, Any] | bool | None = bbox
        self._removed: bool = False
        self._detached: bool = False
        self._dirty_fields: set[str] = set()
        # Live Rust spec binding populated by Axes.text() / Figure.text().
        self._bind_fig: Any = None
        self._bind_axes: object = None
        self._bind_handle: Any = None
        self._bind_kind: str | None = None
        self._bind_axes_id: int | None = None
        self._bind_ann_idx: int | None = None
        self._bind_generation: int = 0
        self._bind_in_axes_fraction: bool = False
        self._bind_containers: list[list[Any]] = []
        self._bind_blended_record: dict[str, Any] | None = None
        self._init_fingerprint: tuple[str, float, float] | None = None
        # Optional persistence hook (e.g. live legend label proxies from `ax.get_texts()`).
        self._on_color_change: object = None

    def _bind_to_spec(
        self,
        *,
        owner_fig: Any,
        owner_handle: Any,
        kind: str,
        ann_idx: int | None,
        axes_id: int | None = None,
        owner_axes: object = None,
        bind_generation: int = 0,
        in_axes_fraction: bool = False,
        container: list[Any] | None = None,
        blended_record: dict[str, Any] | None = None,
        init_fingerprint: tuple[str, float, float] | None = None,
    ) -> None:
        self._detached = False
        self._bind_fig = owner_fig
        self._bind_axes = owner_axes
        self._bind_handle = owner_handle
        self._bind_kind = kind
        self._bind_axes_id = None if axes_id is None else int(axes_id)
        self._bind_ann_idx = ann_idx
        self._bind_generation = int(bind_generation)
        self._bind_in_axes_fraction = bool(in_axes_fraction)
        self._bind_containers = [container] if container is not None else []
        self._bind_blended_record = blended_record
        self._init_fingerprint = init_fingerprint

    def _add_container(self, container: list[Any]) -> None:
        if not any(existing is container for existing in self._bind_containers):
            self._bind_containers.append(container)

    def _detach(self) -> None:
        """Disconnect this proxy from its cleared axes/figure so later edits are local no-ops."""
        self._detached = True
        self._bind_fig = None
        self._bind_axes = None
        self._bind_handle = None
        self._bind_kind = None
        self._bind_axes_id = None
        self._bind_ann_idx = None
        self._bind_containers = []
        self._bind_blended_record = None
        self._init_fingerprint = None
        self._dirty_fields.clear()

    def _is_generation_current(self) -> bool:
        """Return whether the bound axes/figure has not been cleared since creation."""
        if self._detached:
            return False
        if self._bind_kind == "axes" and self._bind_axes is not None:
            cur_gen = int(getattr(self._bind_axes, "_clear_generation", 0))
            if cur_gen != self._bind_generation:
                self._detach()
                return False
        elif self._bind_kind == "figure" and self._bind_fig is not None:
            cur_gen = int(getattr(self._bind_fig, "_clear_generation", 0))
            if cur_gen != self._bind_generation:
                self._detach()
                return False
        return True

    def _mark_dirty(self, field: str) -> None:
        if not self._is_generation_current():
            return
        self._dirty_fields.add(field)
        fig = self._bind_fig
        if fig is None or self._bind_ann_idx is None:
            return
        dirty_list = getattr(fig, "_dirty_text_proxies", None)
        if dirty_list is None:
            dirty_list = []
            fig._dirty_text_proxies = dirty_list
        if not any(existing is self for existing in dirty_list):
            dirty_list.append(self)

    def _coerce_coord(self, val: object, *, axis: str = "x") -> float:
        rec = self._bind_blended_record
        if rec is not None:
            bkind = rec.get("kind")
            if (bkind == "xaxis" and axis == "y") or (bkind == "yaxis" and axis == "x"):
                return float(val)  # type: ignore[arg-type]
            from . import data as _mp_data

            return float(_mp_data.coerce_coord_scalar(val))
        if self._bind_in_axes_fraction or self._bind_kind == "figure":
            return float(val)  # type: ignore[arg-type]
        from . import data as _mp_data

        return float(_mp_data.coerce_coord_scalar(val))

    def _sync_blended_coord(self, axis: str, val: float) -> None:
        rec = self._bind_blended_record
        if rec is None:
            return
        if axis == "x":
            rec["raw_x"] = float(val)
        else:
            rec["raw_y"] = float(val)
        rec["layout_key"] = None

    def get_text(self) -> str:
        return self._text

    def set_text(self, s: object) -> None:
        self._text = str(s)
        self._mark_dirty("text")

    def get_fontfamily(self) -> list[str]:
        return list(self._fontfamily)

    get_family = get_fontfamily

    def set_fontfamily(self, fontname: str | Sequence[str]) -> None:
        if isinstance(fontname, str):
            self._fontfamily = [fontname]
            self._fontname = fontname
        else:
            self._fontfamily = [str(f) for f in fontname]
            if self._fontfamily:
                self._fontname = self._fontfamily[0]
        self._mark_dirty("fontfamily")

    set_family = set_fontfamily

    def get_fontname(self) -> str:
        return self._fontname

    get_name = get_fontname

    def set_fontname(self, fontname: str) -> None:
        name = str(fontname)
        self._fontname = name
        self._fontfamily = [name]
        self._mark_dirty("fontfamily")

    set_name = set_fontname

    def get_position(self) -> tuple[float, float]:
        return self._position

    def set_position(self, xy: Sequence[object]) -> None:
        if len(xy) < 2:
            raise ValueError("set_position() requires a 2-element (x, y) sequence")
        nx = self._coerce_coord(xy[0], axis="x")
        ny = self._coerce_coord(xy[1], axis="y")
        self._position = (nx, ny)
        self._sync_blended_coord("x", nx)
        self._sync_blended_coord("y", ny)
        self._mark_dirty("x")
        self._mark_dirty("y")

    def get_x(self) -> float:
        return self._position[0]

    def set_x(self, x: object) -> None:
        nx = self._coerce_coord(x, axis="x")
        self._position = (nx, self._position[1])
        self._sync_blended_coord("x", nx)
        self._mark_dirty("x")

    def get_y(self) -> float:
        return self._position[1]

    def set_y(self, y: object) -> None:
        ny = self._coerce_coord(y, axis="y")
        self._position = (self._position[0], ny)
        self._sync_blended_coord("y", ny)
        self._mark_dirty("y")

    def get_linespacing(self) -> float:
        return (
            _DEFAULT_LINESPACING
            if self._linespacing is None
            else float(self._linespacing)
        )

    def set_linespacing(self, spacing: float) -> None:
        val = float(spacing)
        if not (math.isfinite(val) and val > 0.0):
            raise ValueError(
                f"linespacing must be a positive finite float, got {spacing!r}"
            )
        self._linespacing = val
        self._mark_dirty("linespacing")

    def get_visible(self) -> bool:
        return self._visible

    def set_visible(self, b: bool) -> None:
        self._visible = bool(b)
        self._mark_dirty("visible")

    def get_children(self) -> list[object]:
        return []

    def set_rotation(self, angle: object) -> None:
        self._rotation = angle
        self._mark_dirty("rotation")

    def get_rotation(self) -> object:
        return self._rotation

    def set_horizontalalignment(self, ha: str) -> None:
        self._ha = str(ha)
        self._mark_dirty("ha")

    set_ha = set_horizontalalignment

    def get_horizontalalignment(self) -> str:
        return self._ha

    get_ha = get_horizontalalignment

    def set_verticalalignment(self, va: str) -> None:
        self._va = str(va)
        self._mark_dirty("va")

    set_va = set_verticalalignment

    def get_verticalalignment(self) -> str:
        return self._va

    get_va = get_verticalalignment

    def set_fontweight(self, weight: object) -> None:
        self._fontweight = weight
        self._mark_dirty("fontweight")

    set_weight = set_fontweight

    def get_fontweight(self) -> object:
        return self._fontweight

    get_weight = get_fontweight

    def set_fontstyle(self, style: str) -> None:
        # Validate eagerly against supported fontstyle values.
        _coerce_fontstyle_italic(fontstyle=str(style))
        self._fontstyle = str(style)
        self._mark_dirty("fontstyle")

    set_style = set_fontstyle

    def get_fontstyle(self) -> str:
        return self._fontstyle

    get_style = get_fontstyle

    def set_color(self, color: ColorLike | ColorSequence) -> None:
        cb = getattr(self, "_on_color_change", None)
        if cb is not None and callable(cb):
            from .colors import _normalize_color_string

            norm = _normalize_color_string(color)
            self._color = norm
            cb(norm)
            return
        self._color = color
        self._mark_dirty("color")

    set_c = set_color

    def get_color(self) -> object:
        return self._color

    get_c = get_color

    def set_alpha(self, alpha: float | None) -> None:
        if alpha is None:
            self._alpha = None
        else:
            val = float(alpha)
            if not math.isfinite(val):
                raise ValueError(f"alpha must be finite, got {alpha!r}")
            self._alpha = max(0.0, min(1.0, val))
        self._mark_dirty("alpha")

    def get_alpha(self) -> float | None:
        return self._alpha

    def set_fontsize(self, size: SizeLike) -> None:
        self._fontsize = size
        self._mark_dirty("fontsize")

    set_size = set_fontsize

    def get_fontsize(self) -> object:
        return self._fontsize

    get_size = get_fontsize

    def set_zorder(self, level: float) -> None:
        self._zorder = float(level)
        self._mark_dirty("zorder")

    def get_zorder(self) -> float:
        return self._zorder

    def set_clip_on(self, b: bool) -> None:
        self._clip_on = bool(b)
        self._mark_dirty("clip_on")

    def get_clip_on(self) -> bool:
        return False if self._clip_on is None else bool(self._clip_on)

    def set_bbox(self, rectprops: dict[str, Any] | bool | None) -> None:
        self._bbox = dict(rectprops) if isinstance(rectprops, Mapping) else rectprops
        self._mark_dirty("bbox")

    def get_bbox_patch(self) -> dict[str, Any] | bool | None:
        return self._bbox

    def remove(self) -> None:
        self._removed = True
        self._visible = False
        if self._detached:
            return
        self._mark_dirty("visible")
        for container in list(self._bind_containers):
            for idx, item in enumerate(container):
                if item is self:
                    del container[idx]
                    break

    def _apply_to_annotation_spec(self, ann: dict[str, Any]) -> bool:
        dirty = self._dirty_fields
        if not dirty:
            return False
        changed = False
        if not self._visible or self._removed:
            if ann.get("text") != "":
                ann["text"] = ""
                changed = True
        elif "text" in dirty or "visible" in dirty:
            if ann.get("text") != self._text:
                ann["text"] = self._text
                changed = True

        if self._bind_blended_record is None:
            if "x" in dirty:
                ann["x"] = float(self._position[0])
                changed = True
            if "y" in dirty:
                ann["y"] = float(self._position[1])
                changed = True
        if "linespacing" in dirty:
            ann["linespacing"] = (
                None if self._linespacing is None else float(self._linespacing)
            )
            changed = True
        if "fontsize" in dirty:
            fs_pt = _coerce_fontsize_pt(self._fontsize)
            if fs_pt is not None:
                ann["font_size"] = float(fs_pt)
                changed = True
        if "color" in dirty or "alpha" in dirty:
            if self._color is not None:
                col_dict = _rgba_dict_from_color(self._color, self._alpha)
                if col_dict is not None:
                    ann["color"] = col_dict
                    changed = True
            elif self._alpha is not None:
                existing = ann.get("color")
                if isinstance(existing, dict):
                    ann["color"] = {
                        "r": float(existing.get("r", 0.0)),
                        "g": float(existing.get("g", 0.0)),
                        "b": float(existing.get("b", 0.0)),
                        "a": float(self._alpha),
                    }
                else:
                    ann["color"] = {
                        "r": 0.0,
                        "g": 0.0,
                        "b": 0.0,
                        "a": float(self._alpha),
                    }
                changed = True
            else:
                ann["color"] = None
                changed = True
        if "ha" in dirty:
            ann["align"] = _map_text_align_spec(self._ha)
            changed = True
        if "va" in dirty:
            ann["valign"] = _map_text_valign_spec(self._va)
            changed = True
        if "fontweight" in dirty:
            ann["font_weight"] = _map_font_weight_spec(self._fontweight)
            changed = True
        if "fontstyle" in dirty:
            ann["italic"] = _coerce_fontstyle_italic(fontstyle=self._fontstyle)
            changed = True
        if "fontfamily" in dirty:
            ann["font_family"] = _coerce_font_family(fontfamily=self._fontfamily)
            changed = True
        if "rotation" in dirty:
            ann["rotation_deg"] = (
                0.0
                if self._rotation is None
                else float(_coerce_mpl_rotation_to_svg_deg(self._rotation))
            )
            changed = True
        if "clip_on" in dirty:
            ann["clip_on"] = None if self._clip_on is None else bool(self._clip_on)
            changed = True
        if "bbox" in dirty:
            if not self._bbox:
                ann["bbox_facecolor"] = None
                ann["bbox_edgecolor"] = None
                ann["bbox_pad"] = 0.0
                ann["bbox_radius_pt"] = None
                ann["bbox_linewidth"] = None
            else:
                fs_pt = _coerce_fontsize_pt(self._fontsize)
                st = _resolve_text_style(bbox=self._bbox, fontsize=fs_pt)
                ann["bbox_facecolor"] = _rgba_dict_from_color(st["bbox_facecolor"])
                ann["bbox_edgecolor"] = _rgba_dict_from_color(st["bbox_edgecolor"])
                ann["bbox_pad"] = (
                    0.0 if st["bbox_pad"] is None else float(st["bbox_pad"])
                )
                ann["bbox_radius_pt"] = st["bbox_radius_pt"]
                ann["bbox_linewidth"] = st["bbox_linewidth"]
            changed = True
        return changed

    def update(self, props: Mapping[str, object]) -> None:
        for k, v in props.items():
            setter = getattr(self, f"set_{k}", None)
            if callable(setter):
                setter(v)

    def set(self, **kwargs: object) -> None:
        self.update(kwargs)

    def get_window_extent(self, renderer: object = None) -> _Bbox:
        return _Bbox.from_bounds(0.0, 0.0, max(6.0, 6.0 * len(self._text)), 10.0)

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return f"Text({self._position[0]}, {self._position[1]}, {self._text!r})"


class _AxisLabelProxy:
    """Lightweight axis label proxy returned by `ax.xaxis.get_label()` / `ax.yaxis.get_label()`."""

    def __init__(self, ax: Axes, which: str) -> None:
        self._ax = ax
        self._which = which

    def get_text(self) -> str:
        return self._ax.get_xlabel() if self._which == "x" else self._ax.get_ylabel()

    def set_text(self, s: object) -> None:
        if self._which == "x":
            self._ax.set_xlabel(str(s))
        else:
            self._ax.set_ylabel(str(s))

    def get_visible(self) -> bool:
        return bool(
            self._ax._xlabel_visible if self._which == "x" else self._ax._ylabel_visible
        )

    def set_visible(self, b: bool) -> None:
        if self._which == "x":
            self._ax._xlabel_visible = bool(b)
        else:
            self._ax._ylabel_visible = bool(b)

    def __str__(self) -> str:
        return self.get_text()

    def __repr__(self) -> str:
        return f"Text({self.get_text()!r})"
