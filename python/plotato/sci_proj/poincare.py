"""Poincare disk hyperbolic geometry helpers for Plotato.

Wraps Plotato's native Rust Poincare disk primitives (``add_poincare_grid``,
``add_poincare_geodesics``, and ``add_poincare_nodes``) for NumPy, Pandas,
Polars, PyArrow, and Python sequences.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict

import numpy as np
import numpy.typing as npt

from ..colors import Colormap, rgba_to_hex
from ..data import (
    _get_column,
    _is_pandas_dataframe,
    _is_polars_dataframe,
    _is_polars_series,
)
from ._common import (
    coerce_1d_float64 as _common_coerce_1d_float64,
    coerce_single_color_str as _coerce_color,
    first_not_none,
    is_missing_scalar as _is_null_scalar,
    mark_user_bounds,
    maybe_add_guides,
    resolve_axes_handle,
    to_float64_ndarray as _to_float64_ndarray,
    unwrap_container as _unwrap_container,
)

if TYPE_CHECKING:
    from ..axes import Axes

ArrayLike1D: TypeAlias = Sequence[float | int | None] | npt.NDArray[Any] | Any
ColorLike: TypeAlias = str | Sequence[float] | npt.NDArray[Any]
ColorSequenceLike: TypeAlias = (
    ColorLike | Colormap | Sequence[ColorLike] | npt.NDArray[Any] | Any
)
Point2DLike: TypeAlias = (
    Sequence[float | int] | npt.NDArray[Any] | Mapping[str, Any] | Any
)
Points2DLike: TypeAlias = (
    Sequence[Sequence[float | int | None]] | npt.NDArray[Any] | Mapping[str, Any] | Any
)
EdgeLike: TypeAlias = (
    tuple[Sequence[float | int | None], Sequence[float | int | None]]
    | Sequence[float | int | None]
    | Mapping[str, Any]
)
EdgesLike: TypeAlias = Sequence[EdgeLike] | npt.NDArray[Any] | Mapping[str, Any] | Any
HorocycleLike: TypeAlias = tuple[float, float] | Sequence[float] | Mapping[str, Any]
LabelsLike: TypeAlias = Sequence[Any] | npt.NDArray[Any] | str | Any


class HyperbolicTilingSpec(TypedDict, total=False):
    """Typed dictionary configuring a regular ``{p, q}`` hyperbolic tiling."""

    p: int
    q: int
    depth: int
    rotation_rad: float
    color: ColorLike | None
    linewidth: float
    alpha: float


TilingLike: TypeAlias = tuple[int, int, int] | Sequence[int] | HyperbolicTilingSpec


def _resolve_axes(ax: Any) -> Any:
    return resolve_axes_handle(ax, allow_1x1_grid=True)[0]


def _coerce_1d_float64(values: Any, *, name: str = "values") -> npt.NDArray[np.float64]:
    return _common_coerce_1d_float64(values, name=name, allow_scalar=True)


def _is_numeric_rgb_tuple(obj: Any) -> bool:
    return (
        isinstance(obj, (tuple, list))
        and len(obj) in (3, 4)
        and all(
            isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
            for v in obj
        )
    )


def _has_column(container: Any, key: str) -> bool:
    if container is None:
        return False
    native = _unwrap_container(container)
    if isinstance(native, Mapping):
        return key in native
    if _is_pandas_dataframe(native) or _is_polars_dataframe(native):
        return key in native.columns
    return hasattr(native, "column_names") and key in native.column_names


def _iter_1d_items(raw: Any, *, type_err: str) -> Iterable[Any]:
    if isinstance(raw, np.ndarray):
        return raw.ravel().tolist()
    if _is_polars_series(raw) or (hasattr(raw, "to_list") and callable(raw.to_list)):
        return raw.to_list()
    if hasattr(raw, "tolist") and callable(raw.tolist):
        return raw.tolist()
    if isinstance(raw, Iterable):
        return raw
    raise TypeError(type_err)


def _is_df(raw: Any) -> bool:
    return _is_pandas_dataframe(raw) or _is_polars_dataframe(raw)


def _extract_named_columns(
    raw: Any,
    key_tuples: Sequence[tuple[str, ...]],
    *,
    allow_positional_n: int | None = None,
) -> list[Any] | None:
    """Extract matching columns from a DataFrame or Mapping, returning ``None`` if absent."""
    if _is_df(raw):
        cols = [str(c) for c in raw.columns]
        if not cols:
            return []
        for keys in key_tuples:
            if all(k in cols for k in keys):
                return [_get_column(raw, k) for k in keys]
        if allow_positional_n is not None and len(cols) == allow_positional_n:
            return [_get_column(raw, c) for c in cols]
        return None
    if isinstance(raw, Mapping):
        for keys in key_tuples:
            if all(k in raw for k in keys):
                return [raw[k] for k in keys]
    return None


def _coerce_color_sequence(
    colors: ColorSequenceLike | None,
    *,
    count: int,
    source: Any = None,
) -> list[str] | None:
    if colors is None:
        return None
    if isinstance(colors, Colormap):
        return colors.colors(max(1, count))
    if isinstance(colors, str):
        if _has_column(source, colors):
            colors = _get_column(source, colors)
        else:
            coerced = _coerce_color(colors)
            return [coerced] if coerced is not None else None
    if _is_numeric_rgb_tuple(colors):
        return [
            rgba_to_hex(
                tuple(float(v) for v in colors), include_alpha=(len(colors) == 4)
            )
        ]

    raw = _unwrap_container(colors)
    if isinstance(raw, np.ndarray):
        if raw.size == 0:
            return []
        if raw.ndim == 1 and raw.size in (3, 4) and np.issubdtype(raw.dtype, np.number):
            return [
                rgba_to_hex(tuple(float(v) for v in raw), include_alpha=(raw.size == 4))
            ]
        if (
            raw.ndim == 2
            and raw.shape[1] in (3, 4)
            and np.issubdtype(raw.dtype, np.number)
        ):
            return [
                rgba_to_hex(
                    tuple(float(v) for v in row), include_alpha=(raw.shape[1] == 4)
                )
                for row in raw
            ]
        items: Iterable[Any] = raw.tolist()
    else:
        items = _iter_1d_items(
            raw,
            type_err=f"colors must be a color sequence, Colormap, or array, got {type(colors).__name__}",
        )
    return [c for item in items if (c := _coerce_color(item)) is not None]


def _coerce_origin(origin: Point2DLike | None) -> tuple[float, float] | None:
    if origin is None:
        return None
    raw = _unwrap_container(origin)
    if isinstance(raw, Mapping):
        for kx, ky in (("x", "y"), ("re", "im"), ("real", "imag")):
            if kx in raw and ky in raw:
                return (float(raw[kx]), float(raw[ky]))
        raise ValueError("origin mapping must contain ('x', 'y') or ('re', 'im') keys")
    arr = _coerce_1d_float64(raw, name="origin")
    if arr.size != 2:
        raise ValueError(f"origin must contain exactly 2 coordinates, got {arr.size}")
    return (float(arr[0]), float(arr[1]))


def _coerce_horocycles(horocycles: Any | None) -> list[tuple[float, float]] | None:
    if horocycles is None:
        return None
    raw = _unwrap_container(horocycles)

    if _is_df(raw) or isinstance(raw, Mapping):
        cols = _extract_named_columns(
            raw, (("angle_rad", "radius"), ("angle", "radius")), allow_positional_n=2
        )
        if cols is None:
            raise ValueError(
                "horocycles must contain ('angle_rad', 'radius') or ('angle', 'radius') (or 2 columns)"
            )
        if not cols:
            return []
        a_val, r_val = cols
        if isinstance(a_val, (int, float, np.number)) and isinstance(
            r_val, (int, float, np.number)
        ):
            return [(float(a_val), float(r_val))]
        angles = _coerce_1d_float64(a_val, name="angle_rad")
        radii = _coerce_1d_float64(r_val, name="radius")
        if angles.size != radii.size:
            raise ValueError(
                f"horocycles angle and radius lengths differ: {angles.size} vs {radii.size}"
            )
        return [(float(a), float(r)) for a, r in zip(angles, radii)]

    if isinstance(raw, np.ndarray):
        arr = _to_float64_ndarray(raw)
        if arr.size == 0:
            return []
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(
                f"horocycles array must have shape (K, 2), got {arr.shape}"
            )
        return [(float(row[0]), float(row[1])) for row in arr]

    out: list[tuple[float, float]] = []
    for idx, item in enumerate(raw):
        if isinstance(item, Mapping):
            cols = _extract_named_columns(
                item, (("angle_rad", "radius"), ("angle", "radius"))
            )
            if cols is None:
                raise ValueError(
                    f"horocycle mapping at index {idx} must have 'angle_rad' and 'radius'"
                )
            out.append((float(cols[0]), float(cols[1])))
        else:
            pair = _coerce_1d_float64(item, name=f"horocycles[{idx}]")
            if pair.size != 2:
                raise ValueError(
                    f"horocycle at index {idx} must have 2 values (angle_rad, radius), got {pair.size}"
                )
            out.append((float(pair[0]), float(pair[1])))
    return out


def _coerce_tiling(
    tiling: TilingLike | None,
) -> tuple[int, int, int] | dict[str, Any] | None:
    if tiling is None:
        return None
    if isinstance(tiling, Mapping):
        cfg: dict[str, Any] = {}
        for key in ("p", "q", "depth"):
            if key in tiling and tiling[key] is not None:
                val = int(tiling[key])
                if val < 0:
                    raise ValueError(f"tiling['{key}'] must be non-negative, got {val}")
                cfg[key] = val
        for key in ("rotation_rad", "linewidth", "alpha"):
            if key in tiling and tiling[key] is not None:
                cfg[key] = float(tiling[key])
        if tiling.get("color") is not None:
            cfg["color"] = _coerce_color(tiling["color"])
        return cfg

    seq = list(tiling)
    if len(seq) != 3:
        raise ValueError(
            f"tiling tuple must have 3 elements (p, q, depth), got {len(seq)}"
        )
    p, q, depth = int(seq[0]), int(seq[1]), int(seq[2])
    if p < 0 or q < 0 or depth < 0:
        raise ValueError(
            f"tiling (p, q, depth) entries must be non-negative, got {(p, q, depth)}"
        )
    return (p, q, depth)


def _coerce_points_2d(points: Points2DLike | None) -> npt.NDArray[np.float64]:
    if points is None:
        return np.empty((0, 2), dtype=np.float64)
    raw = _unwrap_container(points)

    if _is_df(raw) or isinstance(raw, Mapping):
        cols = _extract_named_columns(
            raw,
            (("x", "y"), ("u", "v"), ("x0", "x1"), ("dim0", "dim1")),
            allow_positional_n=2,
        )
        if cols is None:
            raise ValueError(
                "points must contain ('x', 'y') / ('u', 'v') columns or have exactly 2 columns"
            )
        if not cols:
            return np.empty((0, 2), dtype=np.float64)
        xs = _coerce_1d_float64(cols[0], name="x")
        ys = _coerce_1d_float64(cols[1], name="y")
        if xs.size != ys.size:
            raise ValueError(f"points x and y lengths differ: {xs.size} vs {ys.size}")
        if xs.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        return np.ascontiguousarray(np.column_stack((xs, ys)), dtype=np.float64)

    arr = _to_float64_ndarray(raw)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _coerce_edges(edges: EdgesLike | None) -> npt.NDArray[np.float64]:
    if edges is None:
        return np.empty((0, 4), dtype=np.float64)
    raw = _unwrap_container(edges)

    if _is_df(raw) or isinstance(raw, Mapping):
        quad = _extract_named_columns(
            raw,
            (
                ("u0", "u1", "v0", "v1"),
                ("x0", "y0", "x1", "y1"),
                ("x1", "y1", "x2", "y2"),
                ("src_x", "src_y", "dst_x", "dst_y"),
            ),
            allow_positional_n=4,
        )
        if quad is not None:
            if not quad:
                return np.empty((0, 4), dtype=np.float64)
            arrs = [
                _coerce_1d_float64(c, name=f"edges[{i}]") for i, c in enumerate(quad)
            ]
            if len({a.size for a in arrs}) != 1:
                raise ValueError("edges mapping columns must have equal lengths")
            if arrs[0].size == 0:
                return np.empty((0, 4), dtype=np.float64)
            return np.ascontiguousarray(np.column_stack(arrs), dtype=np.float64)

        pair = _extract_named_columns(
            raw, (("u", "v"), ("src", "dst"), ("start", "end"))
        )
        if pair is not None:
            if _is_df(raw):
                u_l = (
                    pair[0].to_list() if hasattr(pair[0], "to_list") else list(pair[0])
                )
                v_l = (
                    pair[1].to_list() if hasattr(pair[1], "to_list") else list(pair[1])
                )
                return _coerce_edges(list(zip(u_l, v_l)))
            u_pts, v_pts = _coerce_points_2d(pair[0]), _coerce_points_2d(pair[1])
            if u_pts.shape[0] != v_pts.shape[0]:
                raise ValueError(
                    f"edges endpoint counts differ: {u_pts.shape[0]} vs {v_pts.shape[0]}"
                )
            if u_pts.shape[0] == 0:
                return np.empty((0, 4), dtype=np.float64)
            return np.ascontiguousarray(np.hstack((u_pts, v_pts)), dtype=np.float64)

        raise ValueError(
            "edges must have ('u0','u1','v0','v1') / ('x0','y0','x1','y1'), "
            "('u','v') pair columns, or exactly 4 columns"
        )

    if isinstance(raw, np.ndarray):
        arr = _to_float64_ndarray(raw)
        if arr.size == 0:
            return np.empty((0, 4), dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 4:
            return np.ascontiguousarray(arr, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[1:] == (2, 2):
            return np.ascontiguousarray(arr.reshape(arr.shape[0], 4), dtype=np.float64)
        raise ValueError(
            f"edges array must have shape (M, 4) or (M, 2, 2), got {arr.shape}"
        )

    seq = raw if isinstance(raw, Sequence) else list(raw)
    if not seq:
        return np.empty((0, 4), dtype=np.float64)

    rows: list[list[float]] = []
    for idx, item in enumerate(seq):
        if isinstance(item, Mapping):
            cols = _extract_named_columns(item, (("u", "v"), ("start", "end")))
            if cols is None:
                raise ValueError(
                    f"edge mapping at index {idx} must contain 'u' and 'v' keys"
                )
            u_arr = _coerce_1d_float64(cols[0], name=f"edges[{idx}].u")
            v_arr = _coerce_1d_float64(cols[1], name=f"edges[{idx}].v")
            if u_arr.size != 2 or v_arr.size != 2:
                raise ValueError(
                    f"edge at index {idx} endpoints must have 2 coordinates each"
                )
            rows.append(
                [float(u_arr[0]), float(u_arr[1]), float(v_arr[0]), float(v_arr[1])]
            )
            continue

        item_seq = item if isinstance(item, (Sequence, np.ndarray)) else list(item)
        if isinstance(item_seq, np.ndarray) and item_seq.shape in ((4,), (2, 2)):
            vals = _to_float64_ndarray(item_seq).reshape(4)
            rows.append(
                [float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])]
            )
        elif len(item_seq) == 4:
            rows.append([float(v) for v in item_seq])
        elif len(item_seq) == 2:
            u_arr = _coerce_1d_float64(item_seq[0], name=f"edges[{idx}][0]")
            v_arr = _coerce_1d_float64(item_seq[1], name=f"edges[{idx}][1]")
            if u_arr.size != 2 or v_arr.size != 2:
                raise ValueError(
                    f"edge at index {idx} endpoints must have 2 coordinates each"
                )
            rows.append(
                [float(u_arr[0]), float(u_arr[1]), float(v_arr[0]), float(v_arr[1])]
            )
        else:
            raise ValueError(
                f"invalid geodesic edge at index {idx}: expected ((u0, u1), (v0, v1)) or (u0, u1, v0, v1)"
            )
    return np.asarray(rows, dtype=np.float64)


def _coerce_labels(
    labels: LabelsLike | None, *, source: Any = None
) -> list[str] | None:
    if labels is None:
        return None
    if isinstance(labels, str):
        if _has_column(source, labels):
            labels = _get_column(source, labels)
        else:
            return [labels]
    items = _iter_1d_items(
        _unwrap_container(labels),
        type_err=f"labels must be a sequence or Series, got {type(labels).__name__}",
    )
    return ["" if _is_null_scalar(v) else str(v) for v in items]


def poincare_grid(
    ax: Axes,
    distance_rings: ArrayLike1D | None = None,
    *,
    n_radial_rays: int = 12,
    show_ring_labels: bool = True,
    ring_label_angle_deg: float = 45.0,
    disk_facecolor: ColorLike | None = None,
    fc: ColorLike | None = None,
    disk_face_alpha: float = 0.12,
    boundary_color: ColorLike | None = None,
    boundary_linewidth: float = 1.4,
    grid_color: ColorLike | None = None,
    grid_linewidth: float = 0.65,
    grid_alpha: float = 0.38,
    grid_linestyle: str = "--",
    horocycles: Sequence[HorocycleLike]
    | Mapping[str, Any]
    | npt.NDArray[Any]
    | Any
    | None = None,
    horocycle_color: ColorLike | None = None,
    horocycle_linewidth: float = 0.85,
    horocycle_alpha: float = 0.55,
    tiling: TilingLike | None = None,
    origin: Point2DLike | None = None,
    pad: float = 0.08,
    n_circle_pts: int = 180,
) -> Axes:
    """Configure an ``Axes`` as a Poincare disk and draw its hyperbolic reference grid."""
    target = _resolve_axes(ax)
    eff_origin = _coerce_origin(origin)
    eff_pad = float(pad)

    target._handle.add_poincare_grid(
        int(target._id),
        distance_rings=(
            _coerce_1d_float64(distance_rings, name="distance_rings")
            if distance_rings is not None
            else None
        ),
        n_radial_rays=max(0, int(n_radial_rays)),
        show_ring_labels=bool(show_ring_labels),
        ring_label_angle_deg=float(ring_label_angle_deg),
        disk_facecolor=_coerce_color(first_not_none(fc, disk_facecolor)),
        disk_face_alpha=float(disk_face_alpha),
        boundary_color=_coerce_color(boundary_color),
        boundary_linewidth=float(boundary_linewidth),
        grid_color=_coerce_color(grid_color),
        grid_linewidth=float(grid_linewidth),
        grid_alpha=float(grid_alpha),
        grid_linestyle=str(grid_linestyle),
        horocycles=_coerce_horocycles(horocycles),
        horocycle_color=_coerce_color(horocycle_color),
        horocycle_linewidth=float(horocycle_linewidth),
        horocycle_alpha=float(horocycle_alpha),
        tiling=_coerce_tiling(tiling),
        origin=eff_origin,
        pad=eff_pad,
        n_circle_pts=max(24, int(n_circle_pts)),
    )

    target._poincare_cfg = {"origin": eff_origin, "pad": eff_pad}
    mark_user_bounds(target, aspect=True)
    return target


def poincare_geodesics(
    ax: Axes,
    edges: EdgesLike,
    *,
    color: ColorLike | None = None,
    colors: ColorSequenceLike | None = None,
    linewidth: float = 1.2,
    lw: float | None = None,
    linestyle: str = "-",
    ls: str | None = None,
    alpha: float = 0.82,
    n_pts: int = 48,
    origin: Point2DLike | None = None,
    label: str | None = None,
    zorder: int = 10,
    legend: Any = None,
    legend_kw: dict[str, Any] | None = None,
) -> Axes:
    """Plot hyperbolic geodesic arcs between point pairs in the Poincare disk."""
    target = _resolve_axes(ax)
    edge_arr = _coerce_edges(edges)
    if edge_arr.shape[0] == 0:
        return target

    target._handle.add_poincare_geodesics(
        int(target._id),
        edge_arr,
        color=_coerce_color(color),
        colors=_coerce_color_sequence(colors, count=edge_arr.shape[0], source=edges),
        linewidth=float(first_not_none(lw, linewidth)),
        linestyle=str(first_not_none(ls, linestyle)),
        alpha=float(alpha),
        n_pts=max(2, int(n_pts)),
        origin=_coerce_origin(origin),
        label=str(label) if label is not None else None,
        zorder=int(zorder),
    )

    if legend is not None and legend is not False:
        maybe_add_guides(target, None, legend=legend, legend_kw=legend_kw)
    return target


def poincare_nodes(
    ax: Axes,
    points: Points2DLike,
    labels: LabelsLike | None = None,
    *,
    color: ColorLike | None = None,
    colors: ColorSequenceLike | None = None,
    marker: str = "o",
    marker_size: float = 42.0,
    s: float | None = None,
    scale_by_conformal_factor: bool = False,
    min_marker_size: float = 6.0,
    edgecolor: ColorLike | None = None,
    ec: ColorLike | None = None,
    edgewidth: float = 0.8,
    ew: float | None = None,
    alpha: float = 0.95,
    label: str | None = None,
    show_labels: bool = True,
    label_fontsize: float = 8.0,
    label_color: ColorLike | None = None,
    label_offset: float = 0.045,
    origin: Point2DLike | None = None,
    zorder: int = 15,
    legend: Any = None,
    legend_kw: dict[str, Any] | None = None,
) -> Axes:
    """Plot hyperbolic nodes and optional annotations in the Poincare disk."""
    target = _resolve_axes(ax)
    pts = _coerce_points_2d(points)
    if pts.shape[0] == 0:
        return target

    target._handle.add_poincare_nodes(
        int(target._id),
        pts,
        labels=_coerce_labels(labels, source=points),
        color=_coerce_color(color),
        colors=_coerce_color_sequence(colors, count=pts.shape[0], source=points),
        marker=str(marker),
        marker_size=float(first_not_none(s, marker_size)),
        scale_by_conformal_factor=bool(scale_by_conformal_factor),
        min_marker_size=float(min_marker_size),
        edgecolor=_coerce_color(first_not_none(ec, edgecolor)),
        edgewidth=float(first_not_none(ew, edgewidth)),
        alpha=float(alpha),
        label=str(label) if label is not None else None,
        show_labels=bool(show_labels),
        label_fontsize=float(label_fontsize),
        label_color=_coerce_color(label_color),
        label_offset=float(label_offset),
        origin=_coerce_origin(origin),
        zorder=int(zorder),
    )

    if legend is not None and legend is not False:
        maybe_add_guides(target, None, legend=legend, legend_kw=legend_kw)
    return target


__all__ = [
    "HyperbolicTilingSpec",
    "poincare_geodesics",
    "poincare_grid",
    "poincare_nodes",
]
