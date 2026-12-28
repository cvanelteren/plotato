"""Fluent 2D ``DisplayList`` paint IR builder for Plotato recipes and plugins."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np

from ._typing import ArrayLike, ColorLike

if TYPE_CHECKING:
    from .recipes import CoordSpace, DisplayRect, FillStyle, StrokeStyle, TextStyle

_SpaceLike: TypeAlias = "CoordSpace | str | tuple[str, float, float]"
_RectLike: TypeAlias = "DisplayRect | Sequence[float]"

_INTERP_MAP: dict[str, str] = {
    "nearest": "Nearest",
    "none": "Nearest",
    "bilinear": "Bilinear",
    "linear": "Bilinear",
}


def _json_points(points: ArrayLike) -> list[list[float | None]]:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) point sequence, got shape {arr.shape}")
    out: list[list[float | None]] = []
    for x_v, y_v in arr:
        xf, yf = float(x_v), float(y_v)
        out.append(
            [
                xf if math.isfinite(xf) else None,
                yf if math.isfinite(yf) else None,
            ]
        )
    return out


def _coerce_rect(rect: _RectLike) -> DisplayRect:
    from .recipes import DisplayRect

    if isinstance(rect, DisplayRect):
        return rect
    vals = tuple(float(v) for v in rect)
    if len(vals) != 4:
        raise ValueError(
            f"Expected DisplayRect or 4-tuple (x, y, width, height), got {len(vals)}"
        )
    return DisplayRect(*vals)


def _coerce_space(space: _SpaceLike) -> CoordSpace:
    from .recipes import CoordSpace

    if isinstance(space, CoordSpace):
        return space
    if isinstance(space, str):
        key = space.strip().lower()
        if key == "data":
            return CoordSpace.DATA
        if key in ("axes_fraction", "axes", "fraction"):
            return CoordSpace.AXES_FRACTION
        raise ValueError(f"Unknown coordinate space {space!r}")
    if (
        isinstance(space, tuple)
        and len(space) == 3
        and str(space[0]).strip().lower()
        in ("points_offset", "points_offset_from_data", "offset")
    ):
        return CoordSpace.points_offset(float(space[1]), float(space[2]))
    raise ValueError(f"Invalid coordinate space {space!r}")


def _check_finite_rect(rect: dict[str, object], label: str) -> None:
    if not all(
        math.isfinite(float(rect[k]))  # type: ignore[arg-type]
        for k in ("x", "y", "width", "height")
    ):
        raise ValueError(f"DisplayList: {label} rect coordinates must be finite")


def _validate_cmd_list(commands: Sequence[object]) -> None:
    depth = 0
    for cmd in commands:
        if cmd == "PopClip":
            if depth == 0:
                raise ValueError("DisplayList: PopClip without matching PushClip")
            depth -= 1
            continue
        if not isinstance(cmd, dict) or len(cmd) != 1:
            raise ValueError(f"DisplayList: malformed command {cmd!r}")
        kind, body = next(iter(cmd.items()))
        if not isinstance(body, dict):
            raise TypeError(f"DisplayList: {kind!r} body must be a dict")
        if kind == "PushClip":
            _check_finite_rect(body["rect"], "PushClip")
            depth += 1
        elif kind == "Group":
            _validate_cmd_list(body.get("commands", []))
        elif kind in ("Circle", "Arc", "Wedge"):
            rad = float(body["radius"])
            if not math.isfinite(rad) or rad < 0.0:
                raise ValueError(
                    f"DisplayList: {kind.lower()} radius must be finite >= 0"
                )
            if kind == "Wedge":
                irad = float(body.get("inner_radius", 0.0))
                if not math.isfinite(irad) or irad < 0.0:
                    raise ValueError(
                        "DisplayList: wedge inner_radius must be finite >= 0"
                    )
        elif kind == "Rect":
            _check_finite_rect(body["rect"], "rect")
        elif kind == "Text":
            fs = float(body["style"]["font_size_pt"])
            if not math.isfinite(fs) or fs <= 0.0:
                raise ValueError(
                    f"DisplayList: text font_size_pt must be finite > 0, got {fs}"
                )
        elif kind == "Raster":
            _check_finite_rect(body["rect"], "raster")
            exp = int(body["width"]) * int(body["height"]) * 4
            if len(body["rgba"]) != exp:
                raise ValueError(
                    f"DisplayList: raster rgba len ({len(body['rgba'])}) != {exp}"
                )
        if body.get("stroke") is not None:
            sw = float(body["stroke"]["width_pt"])
            if not math.isfinite(sw) or sw < 0.0:
                raise ValueError(
                    f"DisplayList: stroke width_pt must be finite >= 0, got {sw}"
                )
    if depth != 0:
        raise ValueError(f"DisplayList: {depth} unclosed PushClip command(s)")


class DisplayList:
    """Fluent builder for Plotato's backend-agnostic 2D paint display list.

    Commands recorded on a ``DisplayList`` render identically across SVG, PDF,
    Typst, direct CPU PNG/TIFF, WGPU, and interactive HTML via
    :meth:`Axes.add_display_list`.

    Examples
    --------
    >>> import plotato as plt
    >>> dl = plt.DisplayList().rect(0.5, 0.5, 3.0, 2.0, facecolor="#2563eb", edgecolor="#111827")
    >>> fig, ax = plt.subplots()
    >>> _ = ax.add_display_list(dl, label="Custom Region")
    >>> assert "<svg" in fig.to_svg()
    """

    def __init__(self) -> None:
        self._commands: list[object] = []
        self._target_stack: list[list[object]] = [self._commands]
        self._bounds_override: (
            tuple[tuple[float, float], tuple[float, float]] | None
        ) = None
        self._exclude_from_bounds: bool = False
        self._fast_raster: (
            tuple[DisplayRect, np.ndarray, CoordSpace, float, str] | None
        ) = None

    def _emit(self, cmd: object) -> DisplayList:
        self._fast_raster = None
        self._target_stack[-1].append(cmd)
        return self

    def _styled(
        self,
        kind: str,
        fields: Mapping[str, object],
        fill: FillStyle | None,
        stroke: StrokeStyle | None,
        fc: ColorLike | None,
        ec: ColorLike | None,
        lw: float,
        alpha: float,
        space: _SpaceLike,
        hatch: str | None = None,
    ) -> DisplayList:
        from .recipes import FillStyle, StrokeStyle

        f_d = (
            fill.to_dict()
            if fill is not None
            else (FillStyle(fc, alpha, hatch).to_dict() if fc is not None else None)
        )
        s_d = (
            stroke.to_dict()
            if stroke is not None
            else (
                StrokeStyle(ec, lw, alpha=alpha).to_dict() if ec is not None else None
            )
        )
        return self._emit(
            {
                kind: {
                    **fields,
                    "fill": f_d,
                    "stroke": s_d,
                    "space": _coerce_space(space).to_dict(),
                }
            }
        )

    def polyline(
        self,
        points: ArrayLike,
        stroke: StrokeStyle | None = None,
        *,
        color: ColorLike | None = None,
        linewidth: float = 1.0,
        dashes: Sequence[float] = (),
        alpha: float = 1.0,
        cap: Literal["butt", "round", "square"] = "butt",
        join: Literal["miter", "round", "bevel"] = "miter",
        closed: bool = False,
        space: _SpaceLike = "data",
    ) -> DisplayList:
        """Append an open or closed stroked polyline (``NaN`` splits subpaths).

        Parameters
        ----------
        points : ArrayLike
            ``(N, 2)`` vertices.
        stroke, color, linewidth, dashes, alpha, cap, join : Any
            Explicit :class:`StrokeStyle` or shorthand stroke options.
        closed : bool, default False
            Close subpaths when ``True``.
        space : CoordSpace or str or tuple, default 'data'
            Coordinate frame.

        Returns
        -------
        DisplayList
            ``self`` for chaining.
        """
        from .recipes import StrokeStyle

        st = stroke or StrokeStyle(
            color if color is not None else "#22252A",
            linewidth,
            dashes,
            alpha,
            cap,
            join,
        )
        return self._emit(
            {
                "Polyline": {
                    "points": _json_points(points),
                    "stroke": st.to_dict(),
                    "closed": bool(closed),
                    "space": _coerce_space(space).to_dict(),
                }
            }
        )

    def polygon(
        self,
        exterior: ArrayLike,
        *,
        holes: Sequence[ArrayLike] | None = None,
        fill: FillStyle | None = None,
        stroke: StrokeStyle | None = None,
        facecolor: ColorLike | None = None,
        edgecolor: ColorLike | None = None,
        linewidth: float = 1.0,
        hatch: str | None = None,
        alpha: float = 1.0,
        space: _SpaceLike = "data",
    ) -> DisplayList:
        """Append a filled and/or stroked polygon with optional interior holes and hatching.

        Parameters
        ----------
        exterior, holes : ArrayLike
            Outer ``(N, 2)`` ring and optional interior hole rings.
        fill, stroke, facecolor, edgecolor, linewidth, hatch, alpha : Any
            Explicit styles or shorthand fill/stroke/hatch options.
        space : CoordSpace or str or tuple, default 'data'
            Coordinate frame.

        Returns
        -------
        DisplayList
            ``self`` for chaining.
        """
        pts = {
            "exterior": _json_points(exterior),
            "holes": [_json_points(h) for h in (holes or ())],
        }
        return self._styled(
            "Polygon",
            pts,
            fill,
            stroke,
            facecolor,
            edgecolor,
            linewidth,
            alpha,
            space,
            hatch,
        )

    def circle(
        self,
        cx: float,
        cy: float,
        radius: float,
        *,
        fill: FillStyle | None = None,
        stroke: StrokeStyle | None = None,
        facecolor: ColorLike | None = None,
        edgecolor: ColorLike | None = None,
        linewidth: float = 1.0,
        alpha: float = 1.0,
        space: _SpaceLike = "data",
    ) -> DisplayList:
        """Append a circle centered at ``(cx, cy)`` with radius ``radius``.

        Parameters
        ----------
        cx, cy, radius : float
            Center coordinates and non-negative radius.
        fill, stroke, facecolor, edgecolor, linewidth, alpha : Any
            Explicit styles or shorthand fill/stroke options.
        space : CoordSpace or str or tuple, default 'data'
            Coordinate frame.

        Returns
        -------
        DisplayList
            ``self`` for chaining.
        """
        fields = {"cx": float(cx), "cy": float(cy), "radius": float(radius)}
        return self._styled(
            "Circle",
            fields,
            fill,
            stroke,
            facecolor,
            edgecolor,
            linewidth,
            alpha,
            space,
        )

    def arc(
        self,
        cx: float,
        cy: float,
        radius: float,
        start_deg: float,
        end_deg: float,
        *,
        stroke: StrokeStyle | None = None,
        color: ColorLike | None = None,
        linewidth: float = 1.0,
        dashes: Sequence[float] = (),
        alpha: float = 1.0,
        space: _SpaceLike = "data",
    ) -> DisplayList:
        """Append an open circular arc swept CCW from ``start_deg`` to ``end_deg``.

        Parameters
        ----------
        cx, cy, radius, start_deg, end_deg : float
            Center, radius, and CCW sweep angles in degrees.
        stroke, color, linewidth, dashes, alpha : Any
            Explicit :class:`StrokeStyle` or shorthand stroke options.
        space : CoordSpace or str or tuple, default 'data'
            Coordinate frame.

        Returns
        -------
        DisplayList
            ``self`` for chaining.
        """
        from .recipes import StrokeStyle

        st = stroke or StrokeStyle(
            color if color is not None else "#22252A", linewidth, dashes, alpha
        )
        return self._emit(
            {
                "Arc": {
                    "cx": float(cx),
                    "cy": float(cy),
                    "radius": float(radius),
                    "start_deg": float(start_deg),
                    "end_deg": float(end_deg),
                    "stroke": st.to_dict(),
                    "space": _coerce_space(space).to_dict(),
                }
            }
        )

    def wedge(
        self,
        cx: float,
        cy: float,
        radius: float,
        start_deg: float,
        end_deg: float,
        *,
        inner_radius: float = 0.0,
        fill: FillStyle | None = None,
        stroke: StrokeStyle | None = None,
        facecolor: ColorLike | None = None,
        edgecolor: ColorLike | None = None,
        linewidth: float = 1.0,
        alpha: float = 1.0,
        space: _SpaceLike = "data",
    ) -> DisplayList:
        """Append a solid or annular circular sector wedge.

        Parameters
        ----------
        cx, cy, radius, start_deg, end_deg, inner_radius : float
            Center, outer/inner radii, and CCW sweep angles in degrees.
        fill, stroke, facecolor, edgecolor, linewidth, alpha : Any
            Explicit styles or shorthand fill/stroke options.
        space : CoordSpace or str or tuple, default 'data'
            Coordinate frame.

        Returns
        -------
        DisplayList
            ``self`` for chaining.
        """
        fields = {
            "cx": float(cx),
            "cy": float(cy),
            "radius": float(radius),
            "inner_radius": float(inner_radius),
            "start_deg": float(start_deg),
            "end_deg": float(end_deg),
        }
        return self._styled(
            "Wedge", fields, fill, stroke, facecolor, edgecolor, linewidth, alpha, space
        )

    def rect(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        *,
        fill: FillStyle | None = None,
        stroke: StrokeStyle | None = None,
        facecolor: ColorLike | None = None,
        edgecolor: ColorLike | None = None,
        linewidth: float = 1.0,
        alpha: float = 1.0,
        space: _SpaceLike = "data",
    ) -> DisplayList:
        """Append a filled and/or stroked axis-aligned rectangle.

        Parameters
        ----------
        x, y, width, height : float
            Rectangle origin and dimensions.
        fill, stroke, facecolor, edgecolor, linewidth, alpha : Any
            Explicit styles or shorthand fill/stroke options.
        space : CoordSpace or str or tuple, default 'data'
            Coordinate frame.

        Returns
        -------
        DisplayList
            ``self`` for chaining.
        """
        from .recipes import DisplayRect

        fields = {
            "rect": DisplayRect(
                float(x), float(y), float(width), float(height)
            ).to_dict()
        }
        return self._styled(
            "Rect", fields, fill, stroke, facecolor, edgecolor, linewidth, alpha, space
        )

    def text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        style: TextStyle | None = None,
        fontsize: float = 8.0,
        color: ColorLike = "#22252A",
        bold: bool = False,
        italic: bool = False,
        ha: Literal["left", "center", "right"] = "center",
        va: Literal["center", "top", "bottom", "baseline"] = "center",
        rotation: float = 0.0,
        alpha: float = 1.0,
        space: _SpaceLike = "data",
    ) -> DisplayList:
        """Append a positioned text or mathtext label.

        Parameters
        ----------
        x, y : float
            Anchor coordinates in ``space``.
        text : str
            Label text (supports mathtext).
        style, fontsize, color, bold, italic, ha, va, rotation, alpha : Any
            Explicit :class:`TextStyle` or shorthand typography options.
        space : CoordSpace or str or tuple, default 'data'
            Coordinate frame.

        Returns
        -------
        DisplayList
            ``self`` for chaining.
        """
        from .recipes import TextStyle

        ts = style or TextStyle(fontsize, color, bold, italic, ha, va, rotation, alpha)
        return self._emit(
            {
                "Text": {
                    "x": float(x),
                    "y": float(y),
                    "text": str(text),
                    "style": ts.to_dict(),
                    "space": _coerce_space(space).to_dict(),
                }
            }
        )

    def raster(
        self,
        rect: _RectLike,
        rgba: ArrayLike,
        *,
        alpha: float = 1.0,
        interpolation: Literal["nearest", "bilinear", "linear", "none"] = "bilinear",
        space: _SpaceLike = "data",
    ) -> DisplayList:
        """Append a straight-alpha ``(H, W, 4)`` ``uint8`` RGBA raster image.

        Parameters
        ----------
        rect : DisplayRect or sequence of 4 float
            Target placement rectangle ``(x, y, width, height)``.
        rgba : ArrayLike
            ``(H, W, 4)`` ``uint8`` straight-alpha RGBA image (row 0 = top).
        alpha, interpolation, space : Any
            Opacity in ``[0, 1]``, resampling filter, and coordinate frame.

        Returns
        -------
        DisplayList
            ``self`` for chaining.
        """
        arr = np.ascontiguousarray(rgba, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 4 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(
                f"DisplayList.raster expects non-empty (H, W, 4) uint8 array, got {arr.shape}"
            )
        ik = str(interpolation).strip().lower()
        if ik not in _INTERP_MAP:
            raise ValueError(f"Unknown raster interpolation {interpolation!r}")
        dr, sp = _coerce_rect(rect), _coerce_space(space)
        can_fast = len(self._target_stack) == 1 and len(self._commands) == 0
        self._emit(
            {
                "Raster": {
                    "rect": dr.to_dict(),
                    "width": int(arr.shape[1]),
                    "height": int(arr.shape[0]),
                    "rgba": arr.ravel().tolist(),
                    "alpha": float(alpha),
                    "interpolation": _INTERP_MAP[ik],
                    "space": sp.to_dict(),
                }
            }
        )
        if can_fast:
            self._fast_raster = (dr, arr, sp, float(alpha), ik)
        return self

    def push_clip(self, rect: _RectLike, *, space: _SpaceLike = "data") -> DisplayList:
        """Push a rectangular clip region onto the active clip stack.

        Parameters
        ----------
        rect, space : Any
            Clip rectangle ``(x, y, width, height)`` and coordinate frame.

        Returns
        -------
        DisplayList
            ``self`` for chaining.
        """
        return self._emit(
            {
                "PushClip": {
                    "rect": _coerce_rect(rect).to_dict(),
                    "space": _coerce_space(space).to_dict(),
                }
            }
        )

    def pop_clip(self) -> DisplayList:
        """Pop the most recent clip region pushed by :meth:`push_clip`.

        Returns
        -------
        DisplayList
            ``self`` for chaining.
        """
        return self._emit("PopClip")

    @contextmanager
    def clip(
        self, rect: _RectLike, *, space: _SpaceLike = "data"
    ) -> Iterator[DisplayList]:
        """Context manager pushing ``rect`` on entry and guaranteeing :meth:`pop_clip` on exit.

        Parameters
        ----------
        rect, space : Any
            Clip rectangle ``(x, y, width, height)`` and coordinate frame.

        Yields
        ------
        DisplayList
            ``self`` for recording clipped commands.
        """
        self.push_clip(rect, space=space)
        try:
            yield self
        finally:
            self.pop_clip()

    @contextmanager
    def group(
        self,
        *,
        id: str | None = None,
        zorder: int | None = None,
        clip_on: bool = True,
    ) -> Iterator[DisplayList]:
        """Context manager grouping nested commands under a logical ``PaintCmd::Group``.

        Parameters
        ----------
        id, zorder, clip_on : Any
            Optional SVG group identifier, z-order hint, and plot-box clipping flag.

        Yields
        ------
        DisplayList
            ``self`` routed so nested commands belong to the group.
        """
        nested: list[object] = []
        self._target_stack.append(nested)
        try:
            yield self
        finally:
            self._target_stack.pop()
        self._emit(
            {
                "Group": {
                    "id": str(id) if id is not None else None,
                    "zorder": int(zorder) if zorder is not None else None,
                    "clip_on": bool(clip_on),
                    "commands": nested,
                }
            }
        )

    def bounds_override(
        self, xlim: tuple[float, float], ylim: tuple[float, float]
    ) -> DisplayList:
        """Set explicit data-space autoscale bounds ``(xlim, ylim)``.

        Parameters
        ----------
        xlim, ylim : tuple of 2 float
            Explicit finite ``(min, max)`` data bounds.

        Returns
        -------
        DisplayList
            ``self`` for chaining.
        """
        x0, x1 = float(xlim[0]), float(xlim[1])
        y0, y1 = float(ylim[0]), float(ylim[1])
        if not all(math.isfinite(v) for v in (x0, x1, y0, y1)):
            raise ValueError("DisplayList.bounds_override limits must be finite")
        self._bounds_override, self._fast_raster = ((x0, x1), (y0, y1)), None
        return self

    def exclude_from_bounds(self, flag: bool = True) -> DisplayList:
        """Control whether this display list participates in axes autoscale bounds.

        Parameters
        ----------
        flag : bool, default True
            Omit from autoscale bounds when ``True``.

        Returns
        -------
        DisplayList
            ``self`` for chaining.
        """
        self._exclude_from_bounds = bool(flag)
        if self._exclude_from_bounds:
            self._fast_raster = None
        return self

    def validate(self) -> DisplayList:
        """Validate structural invariants (balanced clips, finite bounds, raster sizes).

        Returns
        -------
        DisplayList
            ``self`` when valid.
        """
        _validate_cmd_list(self._commands)
        return self

    def to_dict(self) -> dict[str, object]:
        """Serialize this display list to a Python dict matching Rust ``DisplayList``.

        Returns
        -------
        dict of str to object
            JSON-ready dictionary.
        """
        out: dict[str, object] = {"commands": list(self._commands)}
        if self._bounds_override is not None:
            (x0, x1), (y0, y1) = self._bounds_override
            out["bounds_override"] = [[x0, x1], [y0, y1]]
        if self._exclude_from_bounds:
            out["exclude_from_bounds"] = True
        return out

    def to_json(self) -> str:
        """Validate and serialize this display list to canonical UTF-8 JSON.

        Returns
        -------
        str
            Compact UTF-8 JSON string accepted by Rust ``plotato_core::DisplayList``.
        """
        self.validate()
        return json.dumps(self.to_dict(), allow_nan=False, separators=(",", ":"))
