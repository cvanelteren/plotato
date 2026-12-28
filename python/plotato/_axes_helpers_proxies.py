"""Tick label, text, and axis label proxy classes for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any
from ._typing import ColorLike, ColorSequence, SizeLike

if TYPE_CHECKING:
    from .axes import Axes
from ._axes_helpers_bbox import _Bbox
from ._axes_helpers_coercion import _coerce_fontsize_pt, _coerce_single_color


class _TickLabelProxy:
    """Lightweight tick label text proxy returned by `get_xticklabels()` / `get_yticklabels()`."""

    def __init__(
        self,
        text: str,
        visible: bool = True,
        *,
        ax: Axes | None = None,
        axis: str | None = None,
    ) -> None:
        self._text = str(text)
        self._visible = bool(visible)
        self._ax = ax
        self._axis = axis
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
        return self._visible

    def set_visible(self, b: bool) -> None:
        self._visible = bool(b)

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
    """Lightweight text artist proxy stored in `Axes.texts`."""

    def __init__(
        self,
        text: str,
        position: tuple[float, float] = (0.0, 0.0),
        fontfamily: object = None,
        fontname: str | None = None,
        visible: bool = True,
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
        self._rotation: object = 0.0
        self._ha: str = "center"
        self._va: str = "baseline"
        self._color: object = None
        self._fontsize: object = 8.5
        self._fontweight: object = "normal"
        # Optional persistence hook (e.g. live legend label proxies from `ax.get_texts()`).
        self._on_color_change: object = None

    def get_text(self) -> str:
        return self._text

    def set_text(self, s: object) -> None:
        self._text = str(s)

    def get_fontfamily(self) -> list[str]:
        return list(self._fontfamily)

    def get_fontname(self) -> str:
        return self._fontname

    def get_position(self) -> tuple[float, float]:
        return self._position

    def get_visible(self) -> bool:
        return self._visible

    def set_visible(self, b: bool) -> None:
        self._visible = bool(b)

    def get_children(self) -> list[object]:
        return []

    def set_rotation(self, angle: object) -> None:
        self._rotation = angle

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

    set_weight = set_fontweight

    def get_fontweight(self) -> object:
        return self._fontweight

    get_weight = get_fontweight

    def set_color(self, color: ColorLike | ColorSequence) -> None:
        cb = getattr(self, "_on_color_change", None)
        if cb is None:
            self._color = color
            return
        from .colors import _normalize_color_string

        norm = _normalize_color_string(color)
        self._color = norm
        cb(norm)

    def get_color(self) -> object:
        return self._color

    def set_fontsize(self, size: SizeLike) -> None:
        self._fontsize = size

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
